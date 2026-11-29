"""Evaluate the trained model on the held-out test split; write graphs + reports to ml/reports/."""
import json
from pathlib import Path
import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports"
class_names = json.load(open(ROOT / "data" / "class_names.json"))
hist = json.load(open(REP / "history.json"))

# ── Training curves ──
ep = range(1, len(hist["loss"]) + 1)
p1 = hist["phase1_epochs"]
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
for a, k, t in zip(ax, ["accuracy", "loss"], ["Accuracy", "Loss"]):
    a.plot(ep, hist[k], label="train"); a.plot(ep, hist["val_" + k], label="validation")
    a.axvline(p1 + 0.5, color="gray", ls="--", label="start fine-tuning")
    a.set_title(f"Model {t}"); a.set_xlabel("epoch"); a.set_ylabel(t.lower()); a.legend(); a.grid(alpha=.3)
plt.tight_layout(); plt.savefig(REP / "training_curves.png", dpi=150); plt.close()

# ── Test-set evaluation ──
model = tf.keras.models.load_model(ROOT / "models" / "nutriscan_mobilenetv2.keras")
test = tf.keras.utils.image_dataset_from_directory(
    ROOT / "data" / "images" / "test", class_names=class_names, label_mode="int",
    image_size=(224, 224), batch_size=32, shuffle=False)
y_true = np.concatenate([y.numpy() for _, y in test])
probs = model.predict(test, verbose=0)
y_pred = probs.argmax(1)
top1 = float((y_pred == y_true).mean())
top3 = float(np.mean([t in np.argsort(p)[-3:] for t, p in zip(y_true, probs)]))
print(f"Test top-1 accuracy: {top1:.4f}   top-3 accuracy: {top3:.4f}   ({len(y_true)} images)")

report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0)
json.dump({"top1_accuracy": top1, "top3_accuracy": top3, "n_test": int(len(y_true)), "per_class": report},
          open(REP / "test_metrics.json", "w"), indent=2)
with open(REP / "classification_report.txt", "w") as f:
    f.write(classification_report(y_true, y_pred, target_names=class_names, zero_division=0))

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(18, 15))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names, cbar=False, annot_kws={"size": 6})
plt.xlabel("Predicted"); plt.ylabel("True"); plt.title(f"Confusion matrix (test set, top-1 = {top1:.1%})")
plt.xticks(rotation=90); plt.tight_layout(); plt.savefig(REP / "confusion_matrix.png", dpi=150); plt.close()

cmn = cm / cm.sum(1, keepdims=True)
plt.figure(figsize=(18, 15))
sns.heatmap(cmn, cmap="Blues", xticklabels=class_names, yticklabels=class_names, vmin=0, vmax=1)
plt.xlabel("Predicted"); plt.ylabel("True"); plt.title("Normalised confusion matrix (rows sum to 1)")
plt.xticks(rotation=90); plt.tight_layout(); plt.savefig(REP / "confusion_matrix_normalized.png", dpi=150); plt.close()

# Most confused pairs
off = [(cm[i, j], class_names[i], class_names[j]) for i in range(len(cm)) for j in range(len(cm)) if i != j and cm[i, j] > 0]
print("Most confused (count, true -> predicted):")
for c, a, b in sorted(off, reverse=True)[:8]:
    print(f"  {c:3d}  {a} -> {b}")
