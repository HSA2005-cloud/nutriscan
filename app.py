"""
Calorie Detector — Real-time fruit & vegetable calorie estimation
Uses Flask + Google Gemini Vision API for accurate food recognition.
"""

import os
import json
import base64
import io
import re
import time
import hashlib
from collections import OrderedDict
from datetime import datetime

from flask import Flask, render_template, request, jsonify
from flask_socketio import SocketIO, emit
from dotenv import load_dotenv
from PIL import Image
import google.generativeai as genai

from verifier import verifier

# ── Config ────────────────────────────────────────────────────────────────────
load_dotenv()

app = Flask(__name__)
app.config["SECRET_KEY"] = os.urandom(24).hex()
socketio = SocketIO(app, cors_allowed_origins="*", max_http_buffer_size=10 * 1024 * 1024)

# Gemini setup
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
gemini_model = None

if GEMINI_API_KEY and GEMINI_API_KEY != "your_gemini_api_key_here":
    # REST transport: the default gRPC transport hangs on some macOS setups
    genai.configure(api_key=GEMINI_API_KEY, transport="rest")
    gemini_model = genai.GenerativeModel("gemini-2.5-flash-lite")
    print("✅ Gemini Vision API configured successfully")
else:
    print("⚠️  No Gemini API key found. Create a .env file with GEMINI_API_KEY=your_key")
    print("   Get a free key at: https://aistudio.google.com/apikey")

# ── Rate Limiting ─────────────────────────────────────────────────────────────
MIN_REQUEST_INTERVAL = 12  # Minimum seconds between requests per client
client_last_request = {}   # {session_id: timestamp}
client_processing = {}     # {session_id: bool}

# Global rate limiting — protects against multiple clients exhausting quota
GLOBAL_MAX_CALLS_PER_MIN = 10
global_call_timestamps = []  # list of timestamps of recent API calls

def check_global_rate_limit():
    """Return True if under the global limit, False if exhausted."""
    now = time.time()
    # Prune timestamps older than 60 seconds
    global global_call_timestamps
    global_call_timestamps = [t for t in global_call_timestamps if now - t < 60]
    return len(global_call_timestamps) < GLOBAL_MAX_CALLS_PER_MIN

def record_global_call():
    """Record that an API call was made."""
    global_call_timestamps.append(time.time())

# ── Response Caching ──────────────────────────────────────────────────────────
IMAGE_CACHE_MAX = 200
image_cache = OrderedDict()

# ── Image Optimization ────────────────────────────────────────────────────────
MAX_IMAGE_SIZE = 512  # Max dimension — 512px is the sweet spot for Gemini accuracy vs token cost

def optimize_image(image):
    """Resize image to reduce Gemini input token usage dramatically."""
    w, h = image.size
    if max(w, h) > MAX_IMAGE_SIZE:
        ratio = MAX_IMAGE_SIZE / max(w, h)
        new_size = (int(w * ratio), int(h * ratio))
        image = image.resize(new_size, Image.LANCZOS)
    # Convert to RGB if needed (drop alpha channel)
    if image.mode != "RGB":
        image = image.convert("RGB")
    return image

def hash_image(image):
    """Perceptual hash: downsample to 64x64 + lower quality so similar webcam frames hit cache."""
    thumb = image.copy().resize((64, 64), Image.LANCZOS)
    buffer = io.BytesIO()
    thumb.save(buffer, format="JPEG", quality=50)
    return hashlib.sha256(buffer.getvalue()).hexdigest()


def is_rate_limit_error(err):
    text = str(err).lower()
    if getattr(err, "status_code", None) == 429 or getattr(err, "status", None) == 429:
        return True
    return "429" in text or "rate limit" in text or "quota" in text


def cache_result(image_hash, result):
    image_cache[image_hash] = json.loads(json.dumps(result))
    image_cache.move_to_end(image_hash)
    if len(image_cache) > IMAGE_CACHE_MAX:
        image_cache.popitem(last=False)


def get_cached_result(image_hash):
    cached = image_cache.get(image_hash)
    return json.loads(json.dumps(cached)) if cached else None
DETECTION_PROMPT = """Analyze this image for ANY food items — fruits, vegetables, cooked dishes, snacks, beverages, grains, dairy, meat, etc. Return ONLY raw JSON, no markdown.

If the image shows a DISH or MEAL with multiple ingredients (e.g. a salad, curry, sandwich, pizza, biryani), list EACH visible ingredient/component as a separate item in the "items" array.

If food found: {"detected":true,"items":[{"name":"Name","category":"fruit/vegetable/grain/dairy/meat/seafood/beverage/snack/dish/dessert","confidence":0-1,"calories_per_100g":N,"estimated_weight_g":N,"estimated_total_calories":N,"nutrients":{"protein_g":N,"carbs_g":N,"fat_g":N,"fiber_g":N,"sugar_g":N,"vitamin_c_mg":N,"potassium_mg":N},"health_benefits":["b1","b2","b3"],"fun_fact":"fact"}]}

If no food: {"detected":false,"message":"No food items detected in the image."}

Rules:
- Be specific: distinguish moosambi vs lemon, paneer vs tofu, basmati vs brown rice
- For dishes: If you can clearly identify the individual ingredients (e.g. Patty, Cheese, Bun, Tomato), list ONLY the individual ingredients so their calories can be accurately summed. Do NOT list the overall dish as a separate item to avoid double-counting calories. If you cannot identify the ingredients, just list the overall dish.
- Estimate weight visually (apple~180g, roti~40g, bowl of rice~200g, chicken breast~150g)
- Return ONLY JSON"""

# ── Intelligent Offline Fallback Classifier ───────────────────────────────────
# Removed because color-averaging the whole webcam frame (including background)
# leads to highly inaccurate predictions that frustrate the user when API limits are hit.

# ── Multi-Model Quota Fallback Chain ──────────────────────────────────────────
def generate_with_fallback(image):
    """Try to generate content using multiple Gemini models.
    
    Each model has its OWN separate quota bucket on the free tier,
    so if gemini-2.5-flash-lite is exhausted, gemini-3.1-flash-lite may
    still have quota remaining. We try cheapest models first.
    """
    models_to_try = [
        "gemini-2.5-flash-lite",   # cheapest, try first
        "gemini-3.1-flash-lite",   # separate quota bucket
        "gemini-3.5-flash-lite",   # newer lite model
        "gemini-2.5-flash",        # more capable fallback
    ]
    
    last_err = None
    retry_wait = None  # seconds to wait if API suggests a retry time
    
    for model_name in models_to_try:
        try:
            print(f"🔮 Attempting detection with {model_name}...")
            model = genai.GenerativeModel(model_name)
            response = model.generate_content(
                [DETECTION_PROMPT, image],
                generation_config=genai.types.GenerationConfig(
                    temperature=0.1,
                    max_output_tokens=2048,
                ),
                request_options={"timeout": 30},
            )
            if response and hasattr(response, 'text') and response.text:
                print(f"✅ Success with {model_name}!")
                return response.text
            else:
                print(f"⚠️ {model_name} returned empty response, trying next model...")
                last_err = RuntimeError(f"{model_name} returned empty response")
                continue
        except Exception as e:
            err_str = str(e)
            last_err = e

            if is_rate_limit_error(e):
                # Extract retry delay if the API tells us
                match = re.search(r'retry in ([\d.]+)s', err_str)
                if match:
                    retry_wait = float(match.group(1))
                print(f"⚠️ {model_name} rate limited, trying next model...")
            else:
                print(f"⚠️ {model_name} failed: {err_str[:100]}")
            continue

    # If ALL models are rate-limited but API gave a short wait time, do ONE retry
    if retry_wait and retry_wait <= 30:
        wait_secs = min(retry_wait + 1, 30)  # add 1s buffer, cap at 30s
        print(f"⏳ All models exhausted. Waiting {wait_secs:.0f}s for quota reset, then retrying...")
        time.sleep(wait_secs)
        # Retry with the first (cheapest) model
        try:
            model = genai.GenerativeModel(models_to_try[0])
            response = model.generate_content(
                [DETECTION_PROMPT, image],
                generation_config=genai.types.GenerationConfig(
                    temperature=0.1,
                    max_output_tokens=512,
                )
            )
            if response and hasattr(response, 'text') and response.text:
                print(f"✅ Retry succeeded with {models_to_try[0]}!")
                return response.text
        except Exception as e:
            last_err = e
            print(f"⚠️ Retry also failed: {str(e)[:100]}")

    raise last_err if last_err else RuntimeError("All Gemini models failed")


# ── Nutritional Fallback Database ─────────────────────────────────────────────
NUTRITION_DB = {
    "apple":      {"calories_per_100g": 52,  "protein": 0.3, "carbs": 13.8, "fat": 0.2, "fiber": 2.4, "sugar": 10.4, "vitamin_c": 4.6,  "potassium": 107, "weight": 182, "benefits": ["Heart health", "Blood sugar regulation", "Gut health"], "fact": "Apples float because they are 25% air."},
    "banana":     {"calories_per_100g": 89,  "protein": 1.1, "carbs": 22.8, "fat": 0.3, "fiber": 2.6, "sugar": 12.2, "vitamin_c": 8.7,  "potassium": 358, "weight": 118, "benefits": ["Energy boost", "Muscle recovery", "Mood enhancement"], "fact": "Bananas are berries, but strawberries aren't!"},
    "orange":     {"calories_per_100g": 47,  "protein": 0.9, "carbs": 11.8, "fat": 0.1, "fiber": 2.4, "sugar": 9.4,  "vitamin_c": 53.2, "potassium": 181, "weight": 131, "benefits": ["Immune support", "Skin health", "Iron absorption"], "fact": "The word 'orange' comes from Sanskrit 'nāranga'."},
    "tomato":     {"calories_per_100g": 18,  "protein": 0.9, "carbs": 3.9,  "fat": 0.2, "fiber": 1.2, "sugar": 2.6,  "vitamin_c": 13.7, "potassium": 237, "weight": 123, "benefits": ["Lycopene antioxidant", "Heart health", "Skin protection"], "fact": "Tomatoes were once thought to be poisonous in Europe."},
    "carrot":     {"calories_per_100g": 41,  "protein": 0.9, "carbs": 9.6,  "fat": 0.2, "fiber": 2.8, "sugar": 4.7,  "vitamin_c": 5.9,  "potassium": 320, "weight": 61,  "benefits": ["Vision health", "Antioxidant-rich", "Immune support"], "fact": "Carrots were originally purple, not orange!"},
    "strawberry": {"calories_per_100g": 32,  "protein": 0.7, "carbs": 7.7,  "fat": 0.3, "fiber": 2.0, "sugar": 4.9,  "vitamin_c": 58.8, "potassium": 153, "weight": 12,  "benefits": ["Anti-inflammatory", "Heart health", "Brain function"], "fact": "Strawberries have more vitamin C than oranges."},
    "grape":      {"calories_per_100g": 69,  "protein": 0.7, "carbs": 18.1, "fat": 0.2, "fiber": 0.9, "sugar": 15.5, "vitamin_c": 3.2,  "potassium": 191, "weight": 5,   "benefits": ["Heart health", "Anti-aging", "Brain function"], "fact": "It takes about 2.5 pounds of grapes to make one bottle of wine."},
    "mango":      {"calories_per_100g": 60,  "protein": 0.8, "carbs": 15.0, "fat": 0.4, "fiber": 1.6, "sugar": 13.7, "vitamin_c": 36.4, "potassium": 168, "weight": 200, "benefits": ["Digestive health", "Immune boost", "Eye health"], "fact": "Mango is the national fruit of India, Pakistan, and the Philippines."},
    "cucumber":   {"calories_per_100g": 15,  "protein": 0.7, "carbs": 3.6,  "fat": 0.1, "fiber": 0.5, "sugar": 1.7,  "vitamin_c": 2.8,  "potassium": 147, "weight": 301, "benefits": ["Hydration", "Weight management", "Skin health"], "fact": "Cucumbers are 96% water — the most of any food."},
    "broccoli":   {"calories_per_100g": 34,  "protein": 2.8, "carbs": 6.6,  "fat": 0.4, "fiber": 2.6, "sugar": 1.7,  "vitamin_c": 89.2, "potassium": 316, "weight": 148, "benefits": ["Cancer prevention", "Bone health", "Detoxification"], "fact": "Broccoli contains more protein per calorie than steak."},
    "lemon":      {"calories_per_100g": 29,  "protein": 1.1, "carbs": 9.3,  "fat": 0.3, "fiber": 2.8, "sugar": 2.5,  "vitamin_c": 53.0, "potassium": 138, "weight": 58,  "benefits": ["Immune support", "Digestion aid", "Detoxification"], "fact": "Lemons can power a small LED light due to their citric acid."},
    "watermelon": {"calories_per_100g": 30,  "protein": 0.6, "carbs": 7.6,  "fat": 0.2, "fiber": 0.4, "sugar": 6.2,  "vitamin_c": 8.1,  "potassium": 112, "weight": 286, "benefits": ["Hydration", "Muscle recovery", "Heart health"], "fact": "Watermelon is both a fruit AND a vegetable — it's in the cucumber family."},
    "potato":     {"calories_per_100g": 77,  "protein": 2.0, "carbs": 17.5, "fat": 0.1, "fiber": 2.2, "sugar": 0.8,  "vitamin_c": 19.7, "potassium": 421, "weight": 150, "benefits": ["Energy source", "Gut health", "Blood pressure"], "fact": "Potatoes were the first food grown in space (1995)."},
    "onion":      {"calories_per_100g": 40,  "protein": 1.1, "carbs": 9.3,  "fat": 0.1, "fiber": 1.7, "sugar": 4.2,  "vitamin_c": 7.4,  "potassium": 146, "weight": 110, "benefits": ["Anti-inflammatory", "Heart health", "Blood sugar control"], "fact": "Onions make you cry because they release a sulfur-based gas."},
    "pineapple":  {"calories_per_100g": 50,  "protein": 0.5, "carbs": 13.1, "fat": 0.1, "fiber": 1.4, "sugar": 9.9,  "vitamin_c": 47.8, "potassium": 109, "weight": 905, "benefits": ["Digestion aid", "Anti-inflammatory", "Immune support"], "fact": "Pineapples take 2-3 years to grow from a single plant."},
    "avocado":    {"calories_per_100g": 160, "protein": 2.0, "carbs": 8.5,  "fat": 14.7,"fiber": 6.7, "sugar": 0.7,  "vitamin_c": 10.0, "potassium": 485, "weight": 150, "benefits": ["Heart health", "Brain function", "Nutrient absorption"], "fact": "Avocados are technically a berry and contain more potassium than bananas."},
    "spinach":    {"calories_per_100g": 23,  "protein": 2.9, "carbs": 3.6,  "fat": 0.4, "fiber": 2.2, "sugar": 0.4,  "vitamin_c": 28.1, "potassium": 558, "weight": 30,  "benefits": ["Iron-rich", "Bone health", "Eye health"], "fact": "Spinach loses 90% of its nutrients within 24 hours of being harvested."},
    "bell pepper": {"calories_per_100g": 31, "protein": 1.0, "carbs": 6.0,  "fat": 0.3, "fiber": 2.1, "sugar": 4.2,  "vitamin_c": 127.7,"potassium": 211, "weight": 119, "benefits": ["Immune support", "Eye health", "Skin health"], "fact": "Red bell peppers have 3x more vitamin C than green ones."},
    "kiwi":       {"calories_per_100g": 61,  "protein": 1.1, "carbs": 14.7, "fat": 0.5, "fiber": 3.0, "sugar": 9.0,  "vitamin_c": 92.7, "potassium": 312, "weight": 76,  "benefits": ["Digestive health", "Sleep improvement", "Immune boost"], "fact": "Kiwi skin is edible and packed with fiber and vitamin C."},
    "pear":       {"calories_per_100g": 57,  "protein": 0.4, "carbs": 15.2, "fat": 0.1, "fiber": 3.1, "sugar": 9.8,  "vitamin_c": 4.3,  "potassium": 116, "weight": 178, "benefits": ["Gut health", "Anti-inflammatory", "Heart health"], "fact": "Pears ripen from the inside out — they're picked unripe on purpose."},
}


# ── Dataset Verification ──────────────────────────────────────────────────────
def verify_safely(image, result):
    """Check Gemini's result against the trained model + INDB. Never raises:
    a verification failure must not break the Gemini prediction."""
    try:
        t = time.time()
        report = verifier.verify(image, result)
        print(f"🧪 Verification: {report.get('summary', 'unavailable')} ({time.time() - t:.2f}s)")
        return report
    except Exception as e:
        print(f"⚠️ Verification failed: {str(e)[:150]}")
        return {"available": False, "reason": "Verification error"}


# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    """Serve the main detection page."""
    return render_template("index.html")


@app.route("/api/status")
def status():
    """Check if the Gemini API is configured."""
    return jsonify({
        "gemini_configured": gemini_model is not None,
        "verifier_available": verifier.available,
        "timestamp": datetime.now().isoformat()
    })


@app.route("/api/nutrition")
def get_nutrition():
    """Provide local database for offline interactive correction."""
    return jsonify(NUTRITION_DB)


# ── WebSocket Events ─────────────────────────────────────────────────────────
@socketio.on("connect")
def handle_connect():
    """Client connected."""
    print(f"🔌 Client connected: {request.sid}")
    emit("connection_status", {
        "status": "connected",
        "gemini_available": gemini_model is not None
    })


@socketio.on("disconnect")
def handle_disconnect():
    """Client disconnected."""
    print(f"🔌 Client disconnected: {request.sid}")


@socketio.on("detect_frame")
def handle_detect_frame(data):
    """
    Receive a webcam frame, analyze it with Gemini Vision API,
    and return calorie/nutrition data.
    """
    print("SCAN FUNCTION CALLED")
    if not gemini_model:
        emit("detection_result", {
            "error": True,
            "message": "Gemini API not configured. Please add your API key to the .env file."
        })
        return

    sid = request.sid
    if client_processing.get(sid):
        emit("detection_result", {
            "error": True,
            "busy": True,
            "message": "A previous scan is still processing. Please wait a moment before trying again."
        })
        return

    try:
        # Decode the base64 image from the client
        image_data = data.get("image", "")
        if "," in image_data:
            image_data = image_data.split(",")[1]

        image_bytes = base64.b64decode(image_data)
        image = Image.open(io.BytesIO(image_bytes))

        # ── Optimize image to reduce token usage ──
        image = optimize_image(image)
        image_hash = hash_image(image)
        print(f"📐 Image optimized to {image.size[0]}x{image.size[1]}")

        cached_result = get_cached_result(image_hash)
        if cached_result:
            cached_result["cached"] = True
            cached_result["timestamp"] = datetime.now().isoformat()
            cached_result["error"] = False
            cached_result["offline_mode"] = False
            emit("detection_result", cached_result)
            return

        # ── Server-side rate limiting ──
        now = time.time()
        last = client_last_request.get(sid, 0)
        wait = MIN_REQUEST_INTERVAL - (now - last)
        if wait > 0:
            emit("detection_result", {
                "error": True,
                "rate_limited": True,
                "retry_after": round(wait, 1),
                "message": f"Please wait {round(wait)}s before scanning again (free tier limit)."
            })
            return

        # ── Global rate limit check ──
        if not check_global_rate_limit():
            emit("detection_result", {
                "error": True,
                "rate_limited": True,
                "retry_after": 30,
                "message": "Server is cooling down to protect API quota. Please wait 30 seconds."
            })
            return

        client_processing[sid] = True
        client_last_request[sid] = now
        record_global_call()

        try:
            result_text = generate_with_fallback(image).strip()
            print(f"📝 Raw response ({len(result_text)} chars): {result_text[:200]}...")

            # Clean markdown fences if present (```json ... ``` or ``` ... ```)
            if result_text.startswith("```"):
                # Remove first line (```json or ```) and last line (```)
                lines = result_text.split("\n")
                result_text = "\n".join(lines[1:])
                if result_text.rstrip().endswith("```"):
                    result_text = result_text.rstrip()[:-3].rstrip()

            # If there's still non-JSON text, try to extract the JSON object
            if not result_text.startswith("{"):
                start = result_text.find("{")
                if start != -1:
                    result_text = result_text[start:]
            # Trim any trailing text after the JSON closing brace
            if result_text.startswith("{"):
                depth = 0
                end_pos = -1
                for i, ch in enumerate(result_text):
                    if ch == "{":
                        depth += 1
                    elif ch == "}":
                        depth -= 1
                        if depth == 0:
                            end_pos = i
                            break
                if end_pos != -1:
                    result_text = result_text[:end_pos + 1]

            result = json.loads(result_text)
            result["error"] = False
            result["offline_mode"] = False
            result["timestamp"] = datetime.now().isoformat()
            result["verification"] = verify_safely(image, result)
            cache_result(image_hash, result)

        except Exception as api_err:
            if is_rate_limit_error(api_err):
                print(f"🚨 API quota fully exhausted across all models.")
                emit("detection_result", {
                    "error": True,
                    "rate_limited": True,
                    "retry_after": 60,
                    "message": "Gemini API Quota Exceeded. You have hit the free-tier rate limit. The AI cannot analyze images until the quota resets. Please wait a minute and try again."
                })
            elif isinstance(api_err, json.JSONDecodeError):
                print(f"🚨 Gemini returned non-JSON response: {str(api_err)[:100]}")
                emit("detection_result", {
                    "error": True,
                    "message": "AI returned an unexpected response format. Please try again."
                })
            else:
                print(f"🚨 API error: {str(api_err)[:150]}")
                emit("detection_result", {
                    "error": True,
                    "message": f"Detection failed: {str(api_err)[:200]}"
                })
            return

        emit("detection_result", result)

    except Exception as e:
        error_str = str(e)
        print(f"❌ General detection pipeline error: {e}")
        emit("detection_result", {
            "error": True,
            "message": f"Pipeline error: {error_str}"
        })
    finally:
        client_processing[sid] = False


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  🍎 Calorie Detector — Live Food Recognition")
    print("=" * 60)
    print(f"  Gemini API: {'✅ Ready' if gemini_model else '❌ Not configured'}")
    print(f"  Server:     http://localhost:5001")
    print("=" * 60 + "\n")

    # Load the local model + INDB in the background so the first scan isn't slow
    def _preload():
        ok = verifier.load()
        print("🧪 Dataset verifier: " + ("✅ Ready" if ok else f"❌ Unavailable ({verifier.error})"))
    # With debug=True the reloader runs this file twice; only load in the serving child process
    if os.environ.get("WERKZEUG_RUN_MAIN") == "true":
        import threading
        threading.Thread(target=_preload, daemon=True).start()

    socketio.run(app, debug=True, host="0.0.0.0", port=5001, allow_unsafe_werkzeug=True)
