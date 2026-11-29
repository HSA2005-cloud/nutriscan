# NutriScan — AI Food Recognition and Calorie Estimation

NutriScan is a web app where you upload a food photo or capture one with your camera and get the
food's estimated calories, protein, carbs, fat and health notes.

The project has two parts:

| Part | What it does | Where |
|---|---|---|
| **Live prediction** | Flask + Socket.IO app. The **Google Gemini Vision API** produces the food identification and nutrition estimate that the user sees. | `app.py`, `templates/`, `static/` |
| **Dataset verification** | A MobileNetV2 classifier trained on a 43-class Indian food dataset and the INDB nutrition database (SQLite) **check each Gemini prediction** and show whether they agree. They never change Gemini's answer. | `verifier.py`, `ml/` |

## Run the web app

The app runs from the Python 3.12 environment in `ml/.venv`, because the dataset verifier needs TensorFlow
(see [Reproduce](#reproduce) to create it).

```bash
echo "GEMINI_API_KEY=your_key" > .env        # free key: https://aistudio.google.com/apikey
ml/.venv/bin/python app.py                    # http://localhost:5001
ml/.venv/bin/python -m unittest test_app test_verifier   # 97 tests
```

The app also starts from a plain environment with only `requirements.txt` installed; verification is then
reported as unavailable and Gemini works alone.

Features: image upload, camera capture, auto scan, multi-ingredient meal totals, scan history and
dataset verification. The Gemini client uses the REST transport with a 30 s timeout and a fallback chain
of models (`gemini-2.5-flash-lite` → `gemini-3.1-flash-lite` → `gemini-3.5-flash-lite` → `gemini-2.5-flash`).

## Dataset verification (`verifier.py`)

After Gemini answers, the same image goes through the trained model (about 50 ms after start-up) and each
Gemini item is checked:

**Food check.** Gemini's food name is matched to one of the 43 classes (with synonyms such as
roti → chapati, golgappa → paani puri) and compared with the model's top-3 predictions.

| Status | Meaning |
|---|---|
| Verified | The matched class is in the model's top-3 with at least 10 % probability |
| Dataset model disagrees | The model is at least 50 % sure of a different food — a hint to double-check, not proof Gemini is wrong |
| Dataset model unsure | No match, and the model isn't confident either |
| Side item | The main dish was verified; the single-label model can't judge chutneys or sides |
| Not in the 43-class dataset | Gemini's food is outside the dataset, so it can't be checked |

If Gemini lists ingredients (paneer, spinach) instead of a dish, but the model is confident about the whole
dish (palak paneer, 96 %), the result says so.

**Calorie check.** Gemini's kcal/100 g is compared with the INDB value for the matched class; within ±30 %
counts as consistent. Classes with no INDB entry and the six flagged INDB rows (see data-quality note) are
skipped.

Example scans of held-out test photos:

| Photo | Gemini | Dataset check |
|---|---|---|
| Idli plate | Idli, sambar, chutneys | Idli verified (100 %); calories 130 vs INDB 138 kcal/100 g consistent; chutneys marked as side items |
| Jalebi | Jalebi | Verified (100 %); no INDB entry, calorie check skipped |
| Palak paneer | Paneer, spinach curry, chilli | Model identifies the dish as palak paneer (96 %) |
| Samosa | Samosa | Disagrees: the model said kadai paneer (94 %) — an error by the model on this photo |

Limitations: the model recognises 43 foods, one per image, at 89 % test accuracy, so a disagreement is a
prompt to look again, not a verdict.

## Deep learning pipeline (`ml/`)

### Datasets
- **Food images:** [SohlHealth/enhanced-indian-food-classification](https://huggingface.co/datasets/SohlHealth/enhanced-indian-food-classification)
  (Hugging Face, CC-BY-4.0), 43 classes.
- **Nutrition:** ANUVAAD INDB (Indian Nutrient Databank) — 2,109 foods with energy, macronutrients,
  micronutrients and per-serving values.

### Data preparation (`ml/scripts/prepare_data.py`)
The dataset's own validation and test splits contain only 22 of the 43 classes, so evaluating on them
would ignore half the classes. All splits were pooled, **93 exact duplicates were removed**, and a new
**stratified 70/15/15 split (seed 42)** was made so every class appears in every split:

| Split | Images | Classes |
|---|---|---|
| Train | 10,719 | 43 |
| Validation | 2,296 | 43 |
| Test | 2,296 | 43 |

Images are resized to 224×224. Classes are imbalanced (about 90 to 690 images per class), handled
with class weights.

### Model (`ml/scripts/train.py`)
- MobileNetV2 (ImageNet weights) → global average pooling → dropout 0.3 → 43-way softmax.
- Augmentation: horizontal flip, rotation, zoom, contrast, brightness.
- **Phase 1 (epochs 1–8):** backbone frozen, head trained (Adam, lr 1e-3).
- **Phase 2 (epochs 9–23):** top 40 backbone layers unfrozen (BatchNorm kept frozen), lr 1e-4.
- Early stopping, learning-rate reduction on plateau, best-checkpoint saving.
- Trained on CPU (TensorFlow 2.21, Python 3.12).

### Results (`ml/scripts/evaluate.py`, held-out test set, 2,296 images)

| Metric | Value |
|---|---|
| Top-1 accuracy | **89.2%** |
| Top-3 accuracy | **96.4%** |
| Macro precision / recall / F1 | 0.889 / 0.892 / 0.889 |
| Best validation accuracy | 88.7% |

- Training curves: [`ml/reports/training_curves.png`](ml/reports/training_curves.png)
- Confusion matrix: [`ml/reports/confusion_matrix.png`](ml/reports/confusion_matrix.png) and
  [normalised](ml/reports/confusion_matrix_normalized.png)
- Per-class report: [`ml/reports/classification_report.txt`](ml/reports/classification_report.txt)

**Strongest classes:** modak, gulab_jamun, palak_paneer. **Weakest:** chicken_curry (F1 0.60),
fish_curry (0.75), kadai_paneer (0.76). The most common confusions are visually similar foods
(butter_naan ↔ chapati, dal_makhani ↔ chapati, kadai_paneer ↔ shahi_paneer).

**Limitations:** training accuracy reaches about 97% against about 89% validation, so the model
overfits somewhat; more data or stronger augmentation for the weak classes would help. The test set
is drawn from the same dataset as the training set, so accuracy on phone photos in other settings
will likely be lower.

### Nutrition database (`ml/db/nutriscan.db`, built by `ml/scripts/build_nutrition_db.py`)
- `indb_foods` — the full INDB table.
- `class_food_map` — mapping of each of the 43 classes to INDB entries (editable source:
  `ml/data/class_to_indb.csv`). Where several entries fit, the view averages them.
- `class_nutrition` — view with kcal, protein, carbs, fat, fibre per 100 g and per serving.
- `data_quality_flags` — documents suspicious INDB values (below).

Mapping quality: **23 exact, 9 close, 6 approximate, 5 with no INDB entry**
(ghevar, jalebi, modak, momos, paani_puri — left empty rather than guessed).

#### Data-quality note
Six mapped dishes have INDB values that look implausible, for example bhatura at 793 kcal and 83 g fat per
100 g (pure oil is about 884 kcal), and pakoras with a 675 g "plate" serving. The values are kept exactly as
supplied in the dataset and listed in the `data_quality_flags` table, but they should not be used as reliable
nutrition figures: chole_bhature, dum_aloo, pakode, samosa, gulab_jamun and burger.

### Reproduce
```bash
cd ml
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt --override overrides.txt
.venv/bin/python scripts/prepare_data.py                  # downloads dataset, builds splits
.venv/bin/python scripts/train.py
.venv/bin/python scripts/evaluate.py
.venv/bin/python scripts/build_nutrition_db.py /path/to/ANUVAAD_INDB_Calorie_Dataset.xlsx
```
