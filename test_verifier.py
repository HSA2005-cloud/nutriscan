"""Tests for dataset verification (verifier.py) and its integration in the scan handler."""

import os
import json
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

os.environ.setdefault("GEMINI_API_KEY", "test_fake_key_for_testing")

import verifier as v
import app as calorie_app
from test_app import make_test_image, image_to_base64

NUTRITION = {
    "idli": {"kcal_per_100g": 137.5},
    "samosa": {"kcal_per_100g": 577.4},
    "jalebi": {"kcal_per_100g": None},
}
FLAGGED = {"samosa"}


class TestMatchClass(unittest.TestCase):
    def test_exact_names(self):
        self.assertEqual(v.match_class("Idli"), "idli")
        self.assertEqual(v.match_class("Gulab Jamun"), "gulab_jamun")
        self.assertEqual(v.match_class("Palak Paneer"), "palak_paneer")

    def test_synonyms_and_spellings(self):
        self.assertEqual(v.match_class("Chicken Biriyani"), "biryani")
        self.assertEqual(v.match_class("Roti"), "chapati")
        self.assertEqual(v.match_class("Golgappa"), "paani_puri")
        self.assertEqual(v.match_class("Kadhai Paneer"), "kadai_paneer")
        self.assertEqual(v.match_class("Onion Pakoda"), "pakode")

    def test_plurals(self):
        self.assertEqual(v.match_class("Samosas"), "samosa")
        self.assertEqual(v.match_class("Steamed Momos"), "momos")

    def test_longest_phrase_wins(self):
        self.assertEqual(v.match_class("Chole Bhature"), "chole_bhature")
        self.assertEqual(v.match_class("Chole"), "chole")
        self.assertEqual(v.match_class("Pav Bhaji"), "pav_bhaji")
        self.assertEqual(v.match_class("Veg Fried Rice"), "fried_rice")
        self.assertEqual(v.match_class("Basmati Rice"), "white_rice")

    def test_unrelated_foods_not_matched(self):
        for name in ["Apple", "Banana", "Beef Patty", "Cheddar Cheese", "Green Tea", "Bun"]:
            self.assertIsNone(v.match_class(name), name)

    def test_no_partial_word_matches(self):
        # "rice" must not match inside "licorice"; "roti" not inside "rotini"
        self.assertIsNone(v.match_class("Licorice"))
        self.assertIsNone(v.match_class("Rotini pasta"))

    def test_all_classes_reachable(self):
        classes = json.load(open(v.CLASSES_PATH))
        self.assertEqual(set(v.CLASS_KEYWORDS), set(classes))


class TestFoodStatus(unittest.TestCase):
    TOP = [("idli", 0.62), ("dhokla", 0.25), ("poha", 0.03)]

    def test_verified_when_in_top3_with_real_probability(self):
        self.assertEqual(v.food_status("idli", self.TOP), "verified")
        self.assertEqual(v.food_status("dhokla", self.TOP), "verified")

    def test_near_zero_top3_entry_does_not_verify(self):
        # samosa at 0.07% was "verified" before; it must not be
        top = [("kadai_paneer", 0.94), ("kaathi_rolls", 0.06), ("samosa", 0.0007)]
        self.assertEqual(v.food_status("samosa", top), "mismatch")
        self.assertEqual(v.food_status("poha", self.TOP), "mismatch")

    def test_mismatch_when_model_confident(self):
        self.assertEqual(v.food_status("samosa", self.TOP), "mismatch")

    def test_uncertain_when_model_unsure(self):
        top = [("idli", 0.30), ("dhokla", 0.20), ("poha", 0.10)]
        self.assertEqual(v.food_status("samosa", top), "uncertain")

    def test_not_covered(self):
        self.assertEqual(v.food_status(None, self.TOP), "not_covered")


class TestCalorieStatus(unittest.TestCase):
    def test_consistent_within_tolerance(self):
        self.assertEqual(v.calorie_status("idli", 150, NUTRITION, FLAGGED), ("consistent", 138))

    def test_differs_outside_tolerance(self):
        self.assertEqual(v.calorie_status("idli", 300, NUTRITION, FLAGGED)[0], "differs")

    def test_flagged_indb_rows_are_skipped(self):
        self.assertEqual(v.calorie_status("samosa", 260, NUTRITION, FLAGGED), ("unreliable_indb", None))

    def test_missing_indb_entry(self):
        self.assertEqual(v.calorie_status("jalebi", 400, NUTRITION, FLAGGED)[0], "no_indb_entry")

    def test_missing_gemini_value(self):
        self.assertEqual(v.calorie_status("idli", None, NUTRITION, FLAGGED)[0], "no_gemini_value")
        self.assertEqual(v.calorie_status("idli", "n/a", NUTRITION, FLAGGED)[0], "no_gemini_value")

    def test_unmatched_class(self):
        self.assertEqual(v.calorie_status(None, 100, NUTRITION, FLAGGED)[0], "not_covered")


class TestAssess(unittest.TestCase):
    TOP = [("idli", 0.9), ("dhokla", 0.05), ("poha", 0.02)]

    def test_verified_summary(self):
        r = v.assess([{"name": "Idli", "calories_per_100g": 140}], self.TOP, NUTRITION, FLAGGED)
        self.assertTrue(r["available"])
        self.assertEqual(r["summary"], "verified")
        self.assertEqual(r["items"][0]["food_status"], "verified")
        self.assertEqual(r["items"][0]["calorie_status"], "consistent")
        self.assertEqual(r["local_top"][0]["label"], "Idli")

    def test_ingredient_list_with_confident_model_reports_dish(self):
        # Gemini listed ingredients of palak paneer; the model recognises the dish
        items = [{"name": "Paneer"}, {"name": "Spinach"}]
        top = [("palak_paneer", 0.96), ("kadai_paneer", 0.03), ("dhokla", 0.01)]
        r = v.assess(items, top, NUTRITION, FLAGGED)
        self.assertEqual(r["summary"], "dish_identified")
        self.assertEqual(r["items"][0]["food_status"], "not_covered")

    def test_unknown_food_with_unsure_model_is_not_covered(self):
        top = [("pizza", 0.30), ("burger", 0.20), ("momos", 0.10)]
        r = v.assess([{"name": "Apple"}], top, NUTRITION, FLAGGED)
        self.assertEqual(r["summary"], "not_covered")

    def test_side_items_not_flagged_when_main_dish_verified(self):
        # idli plate: chutney is a side, the single-label model can't judge it
        items = [{"name": "Idli"}, {"name": "Coconut Chutney"}, {"name": "Sambar"}]
        r = v.assess(items, self.TOP, NUTRITION, FLAGGED)
        self.assertEqual(r["summary"], "verified")
        self.assertEqual([i["food_status"] for i in r["items"]], ["verified", "side_item", "not_covered"])

    def test_mismatch_summary_without_any_verified_item(self):
        r = v.assess([{"name": "Samosa"}], self.TOP, NUTRITION, FLAGGED)
        self.assertEqual(r["summary"], "mismatch")

    def test_empty_items(self):
        # confident model still reports the dish; unsure model reports nothing
        self.assertEqual(v.assess([], self.TOP, NUTRITION, FLAGGED)["summary"], "dish_identified")
        unsure = [("idli", 0.3), ("poha", 0.2), ("dhokla", 0.1)]
        self.assertEqual(v.assess([], unsure, NUTRITION, FLAGGED)["summary"], "not_covered")


class TestScanIntegration(unittest.TestCase):
    """The scan handler attaches verification and survives verifier failures."""

    GEMINI_JSON = json.dumps({"detected": True, "items": [{"name": "Idli", "calories_per_100g": 140,
                                                           "estimated_total_calories": 56}]})

    def setUp(self):
        calorie_app.app.config["TESTING"] = True
        calorie_app.client_last_request.clear()
        calorie_app.client_processing.clear()
        calorie_app.image_cache.clear()
        self.original_model = calorie_app.gemini_model
        calorie_app.gemini_model = MagicMock()
        self.client = calorie_app.socketio.test_client(calorie_app.app)
        self.client.get_received()

    def tearDown(self):
        self.client.disconnect()
        calorie_app.gemini_model = self.original_model

    def scan(self):
        self.client.emit("detect_frame", {"image": image_to_base64(make_test_image())})
        res = [e for e in self.client.get_received() if e["name"] == "detection_result"]
        return res[0]["args"][0]

    def test_verification_attached_to_result(self):
        fake = {"available": True, "summary": "verified", "local_top": [], "items": []}
        with patch.object(calorie_app, "generate_with_fallback", return_value=self.GEMINI_JSON), \
             patch.object(calorie_app.verifier, "verify", return_value=fake):
            data = self.scan()
        self.assertFalse(data["error"])
        self.assertEqual(data["items"][0]["name"], "Idli")
        self.assertEqual(data["verification"]["summary"], "verified")

    def test_verifier_crash_keeps_gemini_result(self):
        with patch.object(calorie_app, "generate_with_fallback", return_value=self.GEMINI_JSON), \
             patch.object(calorie_app.verifier, "verify", side_effect=RuntimeError("boom")):
            data = self.scan()
        self.assertFalse(data["error"])
        self.assertEqual(data["items"][0]["name"], "Idli")
        self.assertFalse(data["verification"]["available"])


def _tf_available():
    try:
        import tensorflow  # noqa: F401
        return v.MODEL_PATH.exists() and v.DB_PATH.exists()
    except ImportError:
        return False


@unittest.skipUnless(_tf_available(), "TensorFlow, trained model or INDB database not available")
class TestRealModel(unittest.TestCase):
    """Smoke test with the real trained model on held-out test images."""

    @classmethod
    def setUpClass(cls):
        cls.ver = v.LocalVerifier()
        assert cls.ver.load(), cls.ver.error

    def test_loads_database(self):
        self.assertEqual(len(self.ver.nutrition), 43)
        self.assertEqual(len(self.ver.flagged), 6)

    def test_classifies_held_out_images(self):
        from PIL import Image
        test_dir = Path(v.ROOT) / "ml" / "data" / "images" / "test"
        if not test_dir.exists():
            self.skipTest("test images not prepared")
        hits = total = 0
        for cls in ["idli", "jalebi", "samosa", "pizza", "masala_dosa"]:
            for path in sorted((test_dir / cls).glob("*.jpg"))[:4]:
                top = self.ver.classify(Image.open(path))
                self.assertEqual(len(top), 3)
                hits += cls in [c for c, _ in top]
                total += 1
        self.assertGreaterEqual(hits / total, 0.8, f"top-3 hit rate {hits}/{total}")

    def test_verify_end_to_end(self):
        result = {"detected": True, "items": [{"name": "Idli", "calories_per_100g": 140}]}
        report = self.ver.verify(make_test_image(), result)
        self.assertTrue(report["available"])
        self.assertEqual(len(report["local_top"]), 3)
        self.assertEqual(report["items"][0]["matched_class"], "idli")
        self.assertEqual(report["items"][0]["indb_kcal_per_100g"], 138)


if __name__ == "__main__":
    unittest.main(verbosity=2)
