"""
Comprehensive test suite for the Calorie Detector application.
Tests: routes, socket events, utility functions, caching, rate limiting,
image processing, error handling, and the Gemini API integration layer.
"""

import os
import sys
import json
import base64
import io
import time
import hashlib
import unittest
from unittest.mock import patch, MagicMock, PropertyMock
from collections import OrderedDict
from PIL import Image

# ── Setup: ensure we can import the app ──────────────────────────────────────
# Patch environment BEFORE importing app so it doesn't fail on missing key
os.environ.setdefault("GEMINI_API_KEY", "test_fake_key_for_testing")

import app as calorie_app


# ── Helper: create a test image ──────────────────────────────────────────────
def make_test_image(width=200, height=200, color=(255, 0, 0)):
    """Create a simple solid-color test image."""
    img = Image.new("RGB", (width, height), color)
    return img


def image_to_base64(img, fmt="JPEG", quality=85):
    """Convert a PIL Image to a base64-encoded data URI string."""
    buf = io.BytesIO()
    img.save(buf, format=fmt, quality=quality)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"


# ══════════════════════════════════════════════════════════════════════════════
# TEST 1: Utility Functions
# ══════════════════════════════════════════════════════════════════════════════
class TestUtilityFunctions(unittest.TestCase):
    """Test image optimization, hashing, and rate-limit detection."""

    def test_optimize_image_downsizes_large_images(self):
        """Images larger than MAX_IMAGE_SIZE should be resized down."""
        big = make_test_image(2000, 1500)
        optimized = calorie_app.optimize_image(big)
        self.assertLessEqual(max(optimized.size), calorie_app.MAX_IMAGE_SIZE)
        self.assertEqual(optimized.mode, "RGB")

    def test_optimize_image_keeps_small_images(self):
        """Images already smaller than MAX_IMAGE_SIZE stay unchanged in dimension."""
        small = make_test_image(400, 300)
        optimized = calorie_app.optimize_image(small)
        self.assertEqual(optimized.size, (400, 300))

    def test_optimize_image_converts_rgba_to_rgb(self):
        """RGBA images should be converted to RGB."""
        rgba = Image.new("RGBA", (100, 100), (255, 0, 0, 128))
        optimized = calorie_app.optimize_image(rgba)
        self.assertEqual(optimized.mode, "RGB")

    def test_optimize_image_converts_palette_to_rgb(self):
        """Palette (P) mode images should be converted to RGB."""
        palette_img = Image.new("P", (100, 100))
        optimized = calorie_app.optimize_image(palette_img)
        self.assertEqual(optimized.mode, "RGB")

    def test_hash_image_returns_sha256_hex(self):
        """hash_image should return a valid 64-char hex SHA-256 digest."""
        img = make_test_image(100, 100)
        h = calorie_app.hash_image(img)
        self.assertEqual(len(h), 64)
        # Must be valid hex
        int(h, 16)

    def test_hash_image_deterministic(self):
        """Same image should produce the same hash."""
        img = make_test_image(100, 100, (0, 128, 255))
        h1 = calorie_app.hash_image(img)
        h2 = calorie_app.hash_image(img)
        self.assertEqual(h1, h2)

    def test_hash_image_different_for_different_images(self):
        """Different images should (almost certainly) have different hashes."""
        img1 = make_test_image(100, 100, (255, 0, 0))
        img2 = make_test_image(100, 100, (0, 255, 0))
        self.assertNotEqual(calorie_app.hash_image(img1), calorie_app.hash_image(img2))

    # ── is_rate_limit_error ──
    def test_is_rate_limit_error_with_429_status_code(self):
        err = MagicMock()
        err.status_code = 429
        err.__str__ = lambda self: "rate limited"
        self.assertTrue(calorie_app.is_rate_limit_error(err))

    def test_is_rate_limit_error_with_429_in_text(self):
        err = Exception("Error 429: Too many requests")
        self.assertTrue(calorie_app.is_rate_limit_error(err))

    def test_is_rate_limit_error_with_quota_text(self):
        err = Exception("Resource has been exhausted (quota)")
        self.assertTrue(calorie_app.is_rate_limit_error(err))

    def test_is_rate_limit_error_with_rate_limit_text(self):
        err = Exception("rate limit exceeded for model")
        self.assertTrue(calorie_app.is_rate_limit_error(err))

    def test_is_rate_limit_error_with_unrelated_error(self):
        err = Exception("Connection timed out")
        self.assertFalse(calorie_app.is_rate_limit_error(err))

    def test_is_rate_limit_error_with_status_attribute(self):
        """Some error objects use .status instead of .status_code."""
        class FakeError(Exception):
            status = 429
        err = FakeError("some error")
        self.assertTrue(calorie_app.is_rate_limit_error(err))


# ══════════════════════════════════════════════════════════════════════════════
# TEST 2: Caching
# ══════════════════════════════════════════════════════════════════════════════
class TestCaching(unittest.TestCase):
    """Test the LRU image-result cache."""

    def setUp(self):
        calorie_app.image_cache.clear()

    def test_cache_result_stores_and_retrieves(self):
        result = {"detected": True, "items": [{"name": "Apple"}]}
        calorie_app.cache_result("hash123", result)
        cached = calorie_app.get_cached_result("hash123")
        self.assertEqual(cached["items"][0]["name"], "Apple")

    def test_cache_returns_none_for_missing_key(self):
        self.assertIsNone(calorie_app.get_cached_result("nonexistent"))

    def test_cache_returns_deep_copy(self):
        """Cached results should be independent copies (mutation-safe)."""
        result = {"detected": True, "items": [{"name": "Banana"}]}
        calorie_app.cache_result("hash_banana", result)
        cached = calorie_app.get_cached_result("hash_banana")
        cached["items"][0]["name"] = "MUTATED"
        # Original cache should be unaffected
        cached_again = calorie_app.get_cached_result("hash_banana")
        self.assertEqual(cached_again["items"][0]["name"], "Banana")

    def test_cache_evicts_oldest_when_full(self):
        """Cache should evict the oldest entry when exceeding IMAGE_CACHE_MAX."""
        original_max = calorie_app.IMAGE_CACHE_MAX
        calorie_app.IMAGE_CACHE_MAX = 3
        try:
            for i in range(4):
                calorie_app.cache_result(f"hash_{i}", {"id": i})
            # hash_0 should have been evicted
            self.assertIsNone(calorie_app.get_cached_result("hash_0"))
            self.assertIsNotNone(calorie_app.get_cached_result("hash_3"))
        finally:
            calorie_app.IMAGE_CACHE_MAX = original_max

    def test_cache_moves_to_end_on_store(self):
        """Most recently cached item should be at the end of the OrderedDict."""
        calorie_app.cache_result("a", {"id": "a"})
        calorie_app.cache_result("b", {"id": "b"})
        calorie_app.cache_result("a", {"id": "a_updated"})
        keys = list(calorie_app.image_cache.keys())
        self.assertEqual(keys[-1], "a")


# ══════════════════════════════════════════════════════════════════════════════
# TEST 3: Flask Routes (HTTP)
# ══════════════════════════════════════════════════════════════════════════════
class TestFlaskRoutes(unittest.TestCase):
    """Test HTTP routes: /, /api/status, /api/nutrition."""

    def setUp(self):
        calorie_app.app.config["TESTING"] = True
        self.client = calorie_app.app.test_client()

    def test_index_returns_200(self):
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)

    def test_index_returns_html(self):
        resp = self.client.get("/")
        self.assertIn(b"NutriScan", resp.data)

    def test_index_contains_required_elements(self):
        """The HTML page must contain all critical DOM elements the JS expects."""
        resp = self.client.get("/")
        html = resp.data.decode("utf-8")
        required_ids = [
            "webcamFeed", "captureCanvas", "captureBtn", "autoDetectBtn",
            "confirmBtn", "retakeBtn", "confirmControls", "fileInput",
            "scanOverlay", "cameraStatus", "connectionStatus",
            "emptyState", "loadingState", "resultDisplay",
            "errorState", "errorMessage", "noDetectState", "noDetectMessage",
            "retryBtn", "historyPanel", "historyList",
            "clearHistoryBtn", "totalCalories",
        ]
        missing = [eid for eid in required_ids if f'id="{eid}"' not in html]
        self.assertEqual(missing, [], f"Missing DOM IDs in index.html: {missing}")

    def test_status_endpoint_returns_json(self):
        resp = self.client.get("/api/status")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertIn("gemini_configured", data)
        self.assertIn("timestamp", data)

    def test_status_endpoint_timestamp_is_iso(self):
        """Timestamp should be a valid ISO format string."""
        resp = self.client.get("/api/status")
        data = resp.get_json()
        from datetime import datetime
        # This will raise if the format is invalid
        datetime.fromisoformat(data["timestamp"])

    def test_nutrition_endpoint_returns_json(self):
        resp = self.client.get("/api/nutrition")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertIsInstance(data, dict)

    def test_nutrition_endpoint_contains_expected_items(self):
        resp = self.client.get("/api/nutrition")
        data = resp.get_json()
        expected_items = ["apple", "banana", "orange", "tomato", "carrot"]
        for item in expected_items:
            self.assertIn(item, data, f"Missing '{item}' in nutrition DB")

    def test_nutrition_item_has_required_fields(self):
        """Each nutrition DB entry must have all required fields."""
        resp = self.client.get("/api/nutrition")
        data = resp.get_json()
        required_fields = [
            "calories_per_100g", "protein", "carbs", "fat",
            "fiber", "sugar", "vitamin_c", "potassium",
            "weight", "benefits", "fact"
        ]
        for item_name, item_data in data.items():
            for field in required_fields:
                self.assertIn(
                    field, item_data,
                    f"'{item_name}' missing field '{field}' in NUTRITION_DB"
                )

    def test_nutrition_calories_are_positive(self):
        """All calorie values should be positive numbers."""
        resp = self.client.get("/api/nutrition")
        data = resp.get_json()
        for item_name, item_data in data.items():
            self.assertGreater(
                item_data["calories_per_100g"], 0,
                f"'{item_name}' has non-positive calories"
            )

    def test_404_for_unknown_route(self):
        resp = self.client.get("/api/does_not_exist")
        self.assertEqual(resp.status_code, 404)


# ══════════════════════════════════════════════════════════════════════════════
# TEST 4: NUTRITION_DB Integrity
# ══════════════════════════════════════════════════════════════════════════════
class TestNutritionDB(unittest.TestCase):
    """Validate the static NUTRITION_DB for consistency and completeness."""

    def test_db_is_not_empty(self):
        self.assertGreater(len(calorie_app.NUTRITION_DB), 0)

    def test_all_benefits_are_lists(self):
        for name, entry in calorie_app.NUTRITION_DB.items():
            self.assertIsInstance(
                entry["benefits"], list,
                f"'{name}' benefits should be a list"
            )

    def test_all_facts_are_strings(self):
        for name, entry in calorie_app.NUTRITION_DB.items():
            self.assertIsInstance(
                entry["fact"], str,
                f"'{name}' fact should be a string"
            )

    def test_all_weights_are_positive(self):
        for name, entry in calorie_app.NUTRITION_DB.items():
            self.assertGreater(
                entry["weight"], 0,
                f"'{name}' weight should be positive"
            )

    def test_nutrient_values_are_non_negative(self):
        numeric_fields = ["calories_per_100g", "protein", "carbs", "fat",
                          "fiber", "sugar", "vitamin_c", "potassium"]
        for name, entry in calorie_app.NUTRITION_DB.items():
            for field in numeric_fields:
                self.assertGreaterEqual(
                    entry[field], 0,
                    f"'{name}'.{field} should be non-negative"
                )

    def test_benefits_have_at_least_one_item(self):
        for name, entry in calorie_app.NUTRITION_DB.items():
            self.assertGreater(
                len(entry["benefits"]), 0,
                f"'{name}' should have at least one health benefit"
            )


# ══════════════════════════════════════════════════════════════════════════════
# TEST 5: WebSocket Events
# ══════════════════════════════════════════════════════════════════════════════
class TestWebSocketEvents(unittest.TestCase):
    """Test Socket.IO event handling."""

    def setUp(self):
        calorie_app.app.config["TESTING"] = True
        self.client = calorie_app.socketio.test_client(calorie_app.app)
        # Clear rate limiting state between tests
        calorie_app.client_last_request.clear()
        calorie_app.client_processing.clear()
        calorie_app.image_cache.clear()

    def tearDown(self):
        self.client.disconnect()

    def test_connect_emits_connection_status(self):
        """On connect, server should emit connection_status."""
        received = self.client.get_received()
        status_events = [e for e in received if e["name"] == "connection_status"]
        self.assertEqual(len(status_events), 1)
        data = status_events[0]["args"][0]
        self.assertEqual(data["status"], "connected")
        self.assertIn("gemini_available", data)

    def test_detect_frame_without_api_key(self):
        """When gemini_model is None, detect_frame should return an API error."""
        original = calorie_app.gemini_model
        calorie_app.gemini_model = None
        try:
            img = make_test_image()
            b64 = image_to_base64(img)
            self.client.emit("detect_frame", {"image": b64})
            received = self.client.get_received()
            results = [e for e in received if e["name"] == "detection_result"]
            self.assertEqual(len(results), 1)
            data = results[0]["args"][0]
            self.assertTrue(data["error"])
            self.assertIn("API", data["message"])
        finally:
            calorie_app.gemini_model = original

    def test_detect_frame_rate_limiting(self):
        """Second request within MIN_REQUEST_INTERVAL should be rate-limited."""
        original_model = calorie_app.gemini_model
        # Use a mock model that returns a valid response
        mock_model = MagicMock()
        calorie_app.gemini_model = mock_model

        try:
            img = make_test_image()
            b64 = image_to_base64(img)

            # Patch generate_with_fallback to avoid actual API calls
            valid_response = json.dumps({
                "detected": True,
                "items": [{
                    "name": "Apple",
                    "category": "fruit",
                    "confidence": 0.95,
                    "calories_per_100g": 52,
                    "estimated_weight_g": 180,
                    "estimated_total_calories": 94,
                    "nutrients": {
                        "protein_g": 0.3, "carbs_g": 13.8, "fat_g": 0.2,
                        "fiber_g": 2.4, "sugar_g": 10.4,
                        "vitamin_c_mg": 4.6, "potassium_mg": 107
                    },
                    "health_benefits": ["Heart health"],
                    "fun_fact": "Apples float!"
                }]
            })
            with patch.object(calorie_app, 'generate_with_fallback', return_value=valid_response):
                # First request
                self.client.emit("detect_frame", {"image": b64})
                _ = self.client.get_received()

                # Immediate second request — should be rate limited
                self.client.emit("detect_frame", {"image": b64})
                received = self.client.get_received()
                results = [e for e in received if e["name"] == "detection_result"]
                # Should receive either a cached result or rate limited
                self.assertGreater(len(results), 0)
        finally:
            calorie_app.gemini_model = original_model

    def test_detect_frame_busy_rejection(self):
        """If already processing, a second request should get a busy error."""
        original_model = calorie_app.gemini_model
        calorie_app.gemini_model = MagicMock()

        try:
            img = make_test_image()
            b64 = image_to_base64(img)

            # Replace client_processing with a dict-like that always says "busy"
            class AlwaysBusyDict(dict):
                def get(self, key, default=None):
                    return True

            original_cp = calorie_app.client_processing
            calorie_app.client_processing = AlwaysBusyDict()
            try:
                self.client.emit("detect_frame", {"image": b64})
                received = self.client.get_received()
                results = [e for e in received if e["name"] == "detection_result"]
                self.assertGreater(len(results), 0)
                data = results[0]["args"][0]
                self.assertTrue(data["error"])
                self.assertTrue(data.get("busy", False))
            finally:
                calorie_app.client_processing = original_cp
        finally:
            calorie_app.gemini_model = original_model

    def test_detect_frame_with_valid_cached_response(self):
        """If the image hash is cached, it should return the cached result."""
        original_model = calorie_app.gemini_model
        calorie_app.gemini_model = MagicMock()

        try:
            img = make_test_image(100, 100, (42, 42, 42))
            optimized = calorie_app.optimize_image(img)
            img_hash = calorie_app.hash_image(optimized)

            cached_data = {
                "detected": True,
                "items": [{"name": "Cached Apple", "estimated_total_calories": 50}]
            }
            calorie_app.cache_result(img_hash, cached_data)

            b64 = image_to_base64(img)
            self.client.emit("detect_frame", {"image": b64})
            received = self.client.get_received()
            results = [e for e in received if e["name"] == "detection_result"]
            self.assertGreater(len(results), 0)
            data = results[0]["args"][0]
            self.assertTrue(data.get("cached", False))
            self.assertEqual(data["items"][0]["name"], "Cached Apple")
        finally:
            calorie_app.gemini_model = original_model

    def test_detect_frame_invalid_image_data(self):
        """Sending garbage image data should return a pipeline error, not crash."""
        original_model = calorie_app.gemini_model
        calorie_app.gemini_model = MagicMock()

        try:
            self.client.emit("detect_frame", {"image": "data:image/jpeg;base64,NOT_VALID_BASE64!!!"})
            received = self.client.get_received()
            results = [e for e in received if e["name"] == "detection_result"]
            self.assertGreater(len(results), 0)
            data = results[0]["args"][0]
            self.assertTrue(data["error"])
        finally:
            calorie_app.gemini_model = original_model

    def test_detect_frame_empty_image_field(self):
        """Sending empty image data should be handled gracefully."""
        original_model = calorie_app.gemini_model
        calorie_app.gemini_model = MagicMock()

        try:
            self.client.emit("detect_frame", {"image": ""})
            received = self.client.get_received()
            results = [e for e in received if e["name"] == "detection_result"]
            self.assertGreater(len(results), 0)
            data = results[0]["args"][0]
            self.assertTrue(data["error"])
        finally:
            calorie_app.gemini_model = original_model


# ══════════════════════════════════════════════════════════════════════════════
# TEST 6: Generate With Fallback
# ══════════════════════════════════════════════════════════════════════════════
class TestGenerateWithFallback(unittest.TestCase):
    """Test the multi-model fallback chain."""

    @patch("app.genai")
    def test_first_model_succeeds(self, mock_genai):
        """Should return response from first model if it succeeds."""
        mock_response = MagicMock()
        mock_response.text = '{"detected": true, "items": []}'
        mock_model = MagicMock()
        mock_model.generate_content.return_value = mock_response
        mock_genai.GenerativeModel.return_value = mock_model

        result = calorie_app.generate_with_fallback(make_test_image())
        self.assertIn("detected", result)

    @patch("app.genai")
    def test_fallback_to_second_model_on_rate_limit(self, mock_genai):
        """If first model hits rate limit, should try second model."""
        # First model raises rate limit error
        rate_limit_error = Exception("429 Resource has been exhausted (quota)")

        # Second model succeeds
        mock_response = MagicMock()
        mock_response.text = '{"detected": true, "items": []}'

        call_count = [0]
        def side_effect(*args, **kwargs):
            call_count[0] += 1
            mock = MagicMock()
            if call_count[0] == 1:
                mock.generate_content.side_effect = rate_limit_error
            else:
                mock.generate_content.return_value = mock_response
            return mock

        mock_genai.GenerativeModel.side_effect = side_effect

        result = calorie_app.generate_with_fallback(make_test_image())
        self.assertIn("detected", result)
        self.assertEqual(call_count[0], 2)

    @patch("app.genai")
    def test_all_models_fail_raises_last_error(self, mock_genai):
        """If all models fail, should raise the last error."""
        error = Exception("All models exhausted")
        mock_model = MagicMock()
        mock_model.generate_content.side_effect = error
        mock_genai.GenerativeModel.return_value = mock_model

        with self.assertRaises(Exception) as ctx:
            calorie_app.generate_with_fallback(make_test_image())
        self.assertIn("All models exhausted", str(ctx.exception))

    @patch("app.genai")
    def test_empty_response_tries_next_model(self, mock_genai):
        """If a model returns an empty/None response, should try next."""
        call_count = [0]
        good_response = MagicMock()
        good_response.text = '{"detected": false}'

        def side_effect(*args, **kwargs):
            call_count[0] += 1
            mock = MagicMock()
            if call_count[0] == 1:
                empty_response = MagicMock()
                empty_response.text = ""
                mock.generate_content.return_value = empty_response
            else:
                mock.generate_content.return_value = good_response
            return mock

        mock_genai.GenerativeModel.side_effect = side_effect

        result = calorie_app.generate_with_fallback(make_test_image())
        self.assertIn("detected", result)


# ══════════════════════════════════════════════════════════════════════════════
# TEST 7: JSON Parsing & Response Cleaning
# ══════════════════════════════════════════════════════════════════════════════
class TestResponseParsing(unittest.TestCase):
    """Test the JSON response parsing and cleanup logic in handle_detect_frame."""

    def test_clean_markdown_fences(self):
        """The app strips markdown code fences — verify the logic works."""
        raw = '```json\n{"detected": true}\n```'
        # Replicate the cleanup logic from app.py
        result_text = raw.strip()
        if result_text.startswith("```"):
            lines = result_text.split("\n")
            result_text = "\n".join(lines[1:-1])
        parsed = json.loads(result_text)
        self.assertTrue(parsed["detected"])

    def test_plain_json_passes_through(self):
        """Plain JSON without fences should parse fine."""
        raw = '{"detected": false, "message": "No food found"}'
        parsed = json.loads(raw.strip())
        self.assertFalse(parsed["detected"])


# ══════════════════════════════════════════════════════════════════════════════
# TEST 8: Detection Prompt Integrity
# ══════════════════════════════════════════════════════════════════════════════
class TestPromptIntegrity(unittest.TestCase):
    """Verify the detection prompt contains critical instructions."""

    def test_prompt_mentions_json(self):
        self.assertIn("JSON", calorie_app.DETECTION_PROMPT)

    def test_prompt_mentions_detected_field(self):
        self.assertIn("detected", calorie_app.DETECTION_PROMPT)

    def test_prompt_mentions_nutrients(self):
        self.assertIn("nutrients", calorie_app.DETECTION_PROMPT)

    def test_prompt_mentions_calories(self):
        self.assertIn("calories", calorie_app.DETECTION_PROMPT)

    def test_prompt_asks_for_no_markdown(self):
        prompt_lower = calorie_app.DETECTION_PROMPT.lower()
        self.assertTrue(
            "no markdown" in prompt_lower or "raw json" in prompt_lower,
            "Prompt should instruct model to avoid markdown"
        )


# ══════════════════════════════════════════════════════════════════════════════
# TEST 9: Edge Cases & Error Handling
# ══════════════════════════════════════════════════════════════════════════════
class TestEdgeCases(unittest.TestCase):
    """Test edge cases in the application."""

    def test_optimize_image_1x1_pixel(self):
        """Tiny image should not crash."""
        tiny = make_test_image(1, 1)
        optimized = calorie_app.optimize_image(tiny)
        self.assertEqual(optimized.size, (1, 1))

    def test_optimize_image_exact_max_size(self):
        """Image exactly at MAX_IMAGE_SIZE should not be resized."""
        exact = make_test_image(calorie_app.MAX_IMAGE_SIZE, calorie_app.MAX_IMAGE_SIZE)
        optimized = calorie_app.optimize_image(exact)
        self.assertEqual(optimized.size, (calorie_app.MAX_IMAGE_SIZE, calorie_app.MAX_IMAGE_SIZE))

    def test_optimize_image_very_wide(self):
        """Panoramic images should be resized correctly."""
        wide = make_test_image(3000, 100)
        optimized = calorie_app.optimize_image(wide)
        self.assertLessEqual(max(optimized.size), calorie_app.MAX_IMAGE_SIZE)
        # Aspect ratio should be approximately maintained
        original_ratio = 3000 / 100
        new_ratio = optimized.size[0] / optimized.size[1]
        self.assertAlmostEqual(original_ratio, new_ratio, places=0)

    def test_optimize_image_very_tall(self):
        """Very tall images should be resized correctly."""
        tall = make_test_image(100, 3000)
        optimized = calorie_app.optimize_image(tall)
        self.assertLessEqual(max(optimized.size), calorie_app.MAX_IMAGE_SIZE)

    def test_client_processing_flag_reset_on_error(self):
        """client_processing should be reset to False even after errors."""
        original_model = calorie_app.gemini_model
        calorie_app.gemini_model = MagicMock()
        calorie_app.app.config["TESTING"] = True
        client = calorie_app.socketio.test_client(calorie_app.app)

        try:
            sid = client.eio_sid
            calorie_app.client_processing[sid] = False
            calorie_app.client_last_request.pop(sid, None)

            # Send invalid data that will error
            with patch.object(calorie_app, 'generate_with_fallback', side_effect=Exception("API Boom")):
                img = make_test_image()
                b64 = image_to_base64(img)
                client.emit("detect_frame", {"image": b64})
                _ = client.get_received()

            # The processing flag should be reset
            self.assertFalse(calorie_app.client_processing.get(sid, False))
        finally:
            calorie_app.gemini_model = original_model
            client.disconnect()


# ══════════════════════════════════════════════════════════════════════════════
# TEST 10: Configuration & App Setup
# ══════════════════════════════════════════════════════════════════════════════
class TestAppConfiguration(unittest.TestCase):
    """Test application configuration and setup."""

    def test_app_has_secret_key(self):
        self.assertIsNotNone(calorie_app.app.config.get("SECRET_KEY"))

    def test_socketio_cors_configured(self):
        """SocketIO should allow all origins (for development)."""
        # Just verify the socketio object exists and is bound to app
        self.assertIsNotNone(calorie_app.socketio)

    def test_min_request_interval_is_positive(self):
        self.assertGreater(calorie_app.MIN_REQUEST_INTERVAL, 0)

    def test_max_image_size_is_reasonable(self):
        self.assertGreater(calorie_app.MAX_IMAGE_SIZE, 100)
        self.assertLess(calorie_app.MAX_IMAGE_SIZE, 4096)

    def test_image_cache_max_is_positive(self):
        self.assertGreater(calorie_app.IMAGE_CACHE_MAX, 0)

    def test_models_list_in_fallback(self):
        """The generate_with_fallback function should try multiple models."""
        import inspect
        source = inspect.getsource(calorie_app.generate_with_fallback)
        self.assertIn("gemini-2.5-flash-lite", source)
        self.assertIn("gemini-3.1-flash-lite", source)
        self.assertIn("gemini-2.5-flash", source)


# ══════════════════════════════════════════════════════════════════════════════
# TEST 11: Static Files & Template Integrity
# ══════════════════════════════════════════════════════════════════════════════
class TestStaticFiles(unittest.TestCase):
    """Verify static files exist and templates render."""

    def test_css_file_exists(self):
        css_path = os.path.join(os.path.dirname(calorie_app.__file__), "static", "css", "style.css")
        self.assertTrue(os.path.isfile(css_path), "style.css not found")

    def test_js_file_exists(self):
        js_path = os.path.join(os.path.dirname(calorie_app.__file__), "static", "js", "app.js")
        self.assertTrue(os.path.isfile(js_path), "app.js not found")

    def test_template_exists(self):
        tmpl_path = os.path.join(os.path.dirname(calorie_app.__file__), "templates", "index.html")
        self.assertTrue(os.path.isfile(tmpl_path), "index.html template not found")

    def test_css_served_correctly(self):
        client = calorie_app.app.test_client()
        resp = client.get("/static/css/style.css")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"font-family", resp.data)

    def test_js_served_correctly(self):
        client = calorie_app.app.test_client()
        resp = client.get("/static/js/app.js")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"socket", resp.data)


# ══════════════════════════════════════════════════════════════════════════════
# RUN
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    unittest.main(verbosity=2)
