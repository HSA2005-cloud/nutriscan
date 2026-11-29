"""
Build data/images/{train,val,test}/<class>/*.jpg (224x224) from the HF dataset.

The dataset's own validation/test splits only contain 22 of the 43 classes, so all
splits are pooled, exact duplicates are removed, and a fresh stratified
70/15/15 split (seed 42) is made so every class appears in every split.
"""
import json, hashlib, random, shutil
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datasets import load_dataset
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "images"
SIZE, SEED = 224, 42

ds = load_dataset("SohlHealth/enhanced-indian-food-classification", cache_dir=str(ROOT / "data" / "hf_cache"))

def fingerprint(img):
    """Hash of a 16x16 grayscale thumbnail: catches exact/near-exact duplicate copies."""
    t = img.convert("L").resize((16, 16), Image.BILINEAR)
    return hashlib.md5(t.tobytes()).hexdigest()

items, seen, dropped = [], {}, 0
for split in ds:
    for ex in ds[split]:
        img = ex["image"]
        fp = (ex["label"], fingerprint(img))
        if fp in seen:
            dropped += 1
            continue
        seen[fp] = 1
        items.append((ex["label"], img))
print(f"pooled {len(items) + dropped} images, dropped {dropped} duplicates, kept {len(items)}")

names = sorted({l for l, _ in items})
json.dump(names, open(ROOT / "data" / "class_names.json", "w"), indent=2)

by_class = defaultdict(list)
for i, (l, _) in enumerate(items):
    by_class[l].append(i)

rng = random.Random(SEED)
assign = {}
for l, idxs in by_class.items():
    rng.shuffle(idxs)
    n = len(idxs)
    n_test, n_val = max(1, round(n * 0.15)), max(1, round(n * 0.15))
    for j, i in enumerate(idxs):
        assign[i] = "test" if j < n_test else "val" if j < n_test + n_val else "train"

if OUT.exists():
    shutil.rmtree(OUT)

def save(i):
    l, img = items[i]
    d = OUT / assign[i] / l
    d.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").resize((SIZE, SIZE), Image.LANCZOS).save(d / f"{i:06d}.jpg", "JPEG", quality=92)

with ThreadPoolExecutor(8) as ex:
    list(ex.map(save, range(len(items))))

stats = {s: defaultdict(int) for s in ("train", "val", "test")}
for i, s in assign.items():
    stats[s][items[i][0]] += 1
json.dump({s: dict(c) for s, c in stats.items()}, open(ROOT / "data" / "split_stats.json", "w"), indent=2)
for s, c in stats.items():
    print(s, sum(c.values()), "images,", len(c), "classes")
