"""
Dataset verification for Gemini predictions.

Gemini produces the live prediction. This module then checks that prediction against
the project's own datasets, without changing it:

  1. Food check     - the MobileNetV2 model trained on the 43-class Indian food dataset
                      classifies the same image; Gemini's food names are matched to those
                      classes and compared with the model's top-3.
  2. Calorie check  - Gemini's kcal/100 g is compared with the INDB value for the matched class.

If TensorFlow, the model or the database is missing, verification is reported as unavailable
and the app keeps working with Gemini alone.
"""

import json
import re
import sqlite3
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "ml" / "models" / "nutriscan_mobilenetv2.keras"
CLASSES_PATH = ROOT / "ml" / "data" / "class_names.json"
DB_PATH = ROOT / "ml" / "db" / "nutriscan.db"

IMG_SIZE = 224
TOP_K = 3
VERIFY_MIN_PROB = 0.10      # a top-3 class only verifies Gemini if the model gives it at least this
MISMATCH_MIN_CONF = 0.5     # only call it a mismatch if the local model is at least this sure
CALORIE_TOLERANCE = 0.30    # Gemini kcal/100 g within ±30 % of INDB counts as consistent

# Phrases that map a Gemini food name to one of the 43 classes.
# The longest phrase found in the name wins, so "chole bhature" beats "chole".
CLASS_KEYWORDS = {
    "aloo_gobi": ["aloo gobi", "aloo gobhi", "potato cauliflower"],
    "aloo_masala": ["aloo masala", "potato masala", "aloo sabzi", "aloo sabji", "potato curry"],
    "bhindi_masala": ["bhindi", "okra", "lady finger", "ladies finger"],
    "biryani": ["biryani", "biriyani", "biriani"],
    "burger": ["burger"],
    "butter_naan": ["naan"],
    "chai": ["chai", "masala tea", "milk tea", "indian tea"],
    "chapati": ["chapati", "chapathi", "roti", "phulka"],
    "chicken_curry": ["chicken curry", "chicken masala", "chicken gravy"],
    "chole": ["chole", "chana masala", "chickpea curry", "chhole", "chana curry"],
    "chole_bhature": ["chole bhature", "chole bhatura", "bhature", "bhatura"],
    "coconut_chutney": ["coconut chutney"],
    "dal_makhani": ["dal makhani", "dal makhni", "daal makhani", "makhani dal"],
    "dhokla": ["dhokla", "khaman"],
    "dum_aloo": ["dum aloo", "dum alu"],
    "fish_curry": ["fish curry", "machli curry", "machher jhol"],
    "fried_rice": ["fried rice"],
    "ghevar": ["ghevar", "ghewar"],
    "green_chutney": ["green chutney", "mint chutney", "coriander chutney", "hari chutney", "pudina chutney"],
    "gulab_jamun": ["gulab jamun", "gulab jaman"],
    "idli": ["idli", "idly"],
    "jalebi": ["jalebi", "jilebi", "jalabi"],
    "kaathi_rolls": ["kathi roll", "kaathi roll", "kati roll", "frankie"],
    "kadai_paneer": ["kadai paneer", "kadhai paneer", "karahi paneer"],
    "kebab": ["kebab", "kabab", "seekh"],
    "kheer": ["kheer", "payasam", "rice pudding"],
    "kulfi": ["kulfi"],
    "lassi": ["lassi"],
    "masala_dosa": ["dosa", "dosai"],
    "modak": ["modak"],
    "momos": ["momo", "dumpling"],
    "mutton_curry": ["mutton curry", "mutton masala", "lamb curry", "goat curry", "rogan josh"],
    "paani_puri": ["pani puri", "paani puri", "golgappa", "gol gappa", "puchka", "phuchka"],
    "pakode": ["pakora", "pakoda", "pakode", "bhaji", "bhajji", "fritter"],
    "palak_paneer": ["palak paneer", "saag paneer", "spinach paneer"],
    "pav_bhaji": ["pav bhaji", "pao bhaji"],
    "pizza": ["pizza"],
    "poha": ["poha", "pohe", "flattened rice"],
    "rajma_curry": ["rajma", "kidney bean curry", "red kidney beans"],
    "ras_malai": ["ras malai", "rasmalai"],
    "samosa": ["samosa"],
    "shahi_paneer": ["shahi paneer", "paneer butter masala", "butter paneer", "paneer makhani"],
    "white_rice": ["white rice", "steamed rice", "plain rice", "boiled rice", "basmati rice", "jeera rice", "rice"],
}
_KEYWORDS = sorted(((kw, cls) for cls, kws in CLASS_KEYWORDS.items() for kw in kws),
                   key=lambda kc: len(kc[0]), reverse=True)


def normalize(name):
    return " " + re.sub(r"[^a-z]+", " ", str(name).lower()).strip() + " "


def match_class(name):
    """Map a food name from Gemini to one of the 43 dataset classes, or None."""
    text = normalize(name)
    for kw, cls in _KEYWORDS:
        if f" {kw} " in text or f" {kw}s " in text:
            return cls
    return None


def pretty(cls):
    return cls.replace("_", " ").title() if cls else None


def food_status(cls, top):
    """Compare a matched class with the local model's top-k [(class, prob), ...]."""
    if cls is None:
        return "not_covered"
    if any(c == cls and p >= VERIFY_MIN_PROB for c, p in top):
        return "verified"
    if top and top[0][1] >= MISMATCH_MIN_CONF:
        return "mismatch"
    return "uncertain"


def calorie_status(cls, gemini_kcal, nutrition, flagged):
    """Compare Gemini's kcal/100 g with INDB. Returns (status, indb_kcal_per_100g)."""
    if cls is None:
        return "not_covered", None
    if cls in flagged:
        return "unreliable_indb", None
    indb_kcal = (nutrition.get(cls) or {}).get("kcal_per_100g")
    if indb_kcal is None:
        return "no_indb_entry", None
    try:
        g = float(gemini_kcal)
    except (TypeError, ValueError):
        return "no_gemini_value", round(indb_kcal)
    if g <= 0 or indb_kcal <= 0:
        return "no_gemini_value", round(indb_kcal)
    status = "consistent" if abs(g - indb_kcal) / indb_kcal <= CALORIE_TOLERANCE else "differs"
    return status, round(indb_kcal)


def assess(items, top, nutrition, flagged):
    """Build the verification report for a list of Gemini items and the local model's top-k."""
    per_item = []
    for item in items or []:
        cls = match_class(item.get("name", ""))
        fstat = food_status(cls, top)
        cstat, indb_kcal = calorie_status(cls, item.get("calories_per_100g"), nutrition, flagged)
        per_item.append({
            "matched_class": cls,
            "matched_label": pretty(cls),
            "food_status": fstat,
            "calorie_status": cstat,
            "indb_kcal_per_100g": indb_kcal,
        })

    statuses = {p["food_status"] for p in per_item}
    if "verified" in statuses:
        summary = "verified"
        # The model is single-label: it identifies the main dish only, so once the main dish is
        # verified, other items on the plate (chutneys, sides) can't be judged by it.
        for p in per_item:
            if p["food_status"] in ("mismatch", "uncertain"):
                p["food_status"] = "side_item"
    elif "mismatch" in statuses:
        summary = "mismatch"
    elif "uncertain" in statuses:
        summary = "uncertain"
    elif top and top[0][1] >= MISMATCH_MIN_CONF:
        # Gemini listed ingredients or foods outside the 43 classes, but the model
        # confidently recognises the whole dish - report it rather than hide it.
        summary = "dish_identified"
    else:
        summary = "not_covered"

    return {
        "available": True,
        "summary": summary,
        "local_top": [{"class": c, "label": pretty(c), "confidence": round(float(p), 4)} for c, p in top],
        "items": per_item,
    }


class LocalVerifier:
    """Loads the trained model and the INDB database once, then verifies predictions."""

    def __init__(self):
        self._lock = threading.Lock()
        self._loaded = False
        self.error = None
        self.model = None
        self.class_names = []
        self.nutrition = {}
        self.flagged = set()

    def load(self):
        with self._lock:
            if self._loaded:
                return self.error is None
            self._loaded = True
            try:
                # imported lazily: the app still runs (Gemini only) without numpy/TensorFlow
                import numpy as np
                import tensorflow as tf
                self.class_names = json.load(open(CLASSES_PATH))
                self.model = tf.keras.models.load_model(MODEL_PATH)
                self.model.predict(np.zeros((1, IMG_SIZE, IMG_SIZE, 3), np.float32), verbose=0)  # warm-up
                con = sqlite3.connect(DB_PATH)
                con.row_factory = sqlite3.Row
                self.nutrition = {r["class_name"]: dict(r) for r in con.execute("SELECT * FROM class_nutrition")}
                self.flagged = {r[0] for r in con.execute("SELECT class_name FROM data_quality_flags")}
                con.close()
            except Exception as e:  # missing TensorFlow / model / database
                self.error = f"{type(e).__name__}: {e}"
            return self.error is None

    @property
    def available(self):
        return self._loaded and self.error is None

    def classify(self, image):
        """Return the model's top-k [(class, probability), ...] for a PIL image."""
        import numpy as np
        x = np.asarray(image.convert("RGB").resize((IMG_SIZE, IMG_SIZE)), dtype=np.float32)[None]
        probs = self.model.predict(x, verbose=0)[0]
        idx = np.argsort(probs)[::-1][:TOP_K]
        return [(self.class_names[i], float(probs[i])) for i in idx]

    def verify(self, image, result):
        if not self.load():
            return {"available": False, "reason": "Local model not available"}
        if not result.get("detected"):
            return {"available": True, "summary": "no_food", "local_top": [], "items": []}
        return assess(result.get("items", []), self.classify(image), self.nutrition, self.flagged)


verifier = LocalVerifier()
