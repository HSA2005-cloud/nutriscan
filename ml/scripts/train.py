"""MobileNetV2 transfer learning on the 43-class Indian food dataset.

Phase 1: frozen ImageNet backbone, train the new classification head.
Phase 2: unfreeze the top of the backbone and fine-tune with a low learning rate.
"""
import json
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, optimizers

ROOT = Path(__file__).resolve().parents[1]
IMG, BATCH, SEED = 224, 32, 42
EPOCHS_HEAD, EPOCHS_FT, FT_LAYERS = 8, 15, 40
tf.keras.utils.set_random_seed(SEED)

class_names = json.load(open(ROOT / "data" / "class_names.json"))
def load(split, shuffle):
    return tf.keras.utils.image_dataset_from_directory(
        ROOT / "data" / "images" / split, class_names=class_names, label_mode="int",
        image_size=(IMG, IMG), batch_size=BATCH, shuffle=shuffle, seed=SEED)

train_ds, val_ds = load("train", True), load("val", False)
AUTOTUNE = tf.data.AUTOTUNE
train_ds, val_ds = train_ds.prefetch(AUTOTUNE), val_ds.prefetch(AUTOTUNE)

# Class weights to offset imbalance (91 to ~480 training images per class)
counts = np.array([len(list((ROOT / "data/images/train" / c).glob("*.jpg"))) for c in class_names])
class_weight = {i: float(counts.sum() / (len(counts) * n)) for i, n in enumerate(counts)}

augment = tf.keras.Sequential([
    layers.RandomFlip("horizontal"), layers.RandomRotation(0.08),
    layers.RandomZoom(0.15), layers.RandomContrast(0.15), layers.RandomBrightness(0.15),
], name="augmentation")

base = tf.keras.applications.MobileNetV2(input_shape=(IMG, IMG, 3), include_top=False, weights="imagenet")
base.trainable = False
inputs = layers.Input((IMG, IMG, 3))
x = augment(inputs)
x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
x = base(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(len(class_names), activation="softmax")(x)
model = models.Model(inputs, outputs)

ckpt = str(ROOT / "models" / "nutriscan_mobilenetv2.keras")
cbs = lambda: [
    callbacks.ModelCheckpoint(ckpt, monitor="val_accuracy", save_best_only=True),
    callbacks.EarlyStopping(monitor="val_accuracy", patience=4, restore_best_weights=True),
    callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-6),
]

model.compile(optimizer=optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
h1 = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_HEAD, class_weight=class_weight, callbacks=cbs())

base.trainable = True
for layer in base.layers[:-FT_LAYERS]:
    layer.trainable = False
for layer in base.layers:                       # keep BatchNorm statistics frozen
    if isinstance(layer, layers.BatchNormalization):
        layer.trainable = False
model.compile(optimizer=optimizers.Adam(1e-4), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
h2 = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_HEAD + EPOCHS_FT, initial_epoch=len(h1.history["loss"]),
               class_weight=class_weight, callbacks=cbs())

hist = {k: h1.history[k] + h2.history[k] for k in h1.history if k in h2.history}
hist["phase1_epochs"] = len(h1.history["loss"])
json.dump(hist, open(ROOT / "reports" / "history.json", "w"))
model.save(ckpt)
print("best val_accuracy:", max(hist["val_accuracy"]))
