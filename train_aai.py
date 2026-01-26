import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="google.protobuf.runtime_version")

import os, json, itertools, pathlib
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

# Backbone: ResNet50 + its preprocess (stable with ImageNet on your setup)
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input as rn_pre

# ---------- Config ----------
DATA_DIR = "data/train"
IMG_SIZE = (224, 224)
BATCH = 32
VAL_SPLIT = 0.2
SEED = 42
EPOCHS_WARMUP = 3
EPOCHS_TUNE = 10
OUT_DIR = pathlib.Path("artifacts")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------- Datasets (force RGB) ----------
train_ds_raw = tf.keras.preprocessing.image_dataset_from_directory(
    DATA_DIR, image_size=IMG_SIZE, batch_size=BATCH,
    validation_split=VAL_SPLIT, subset="training", seed=SEED,
    color_mode="rgb",
)
val_ds_raw = tf.keras.preprocessing.image_dataset_from_directory(
    DATA_DIR, image_size=IMG_SIZE, batch_size=BATCH,
    validation_split=VAL_SPLIT, subset="validation", seed=SEED,
    color_mode="rgb",
)

# Class names BEFORE mapping
class_names = train_ds_raw.class_names
num_classes = len(class_names)
(OUT_DIR / "labels.json").write_text(json.dumps(class_names, indent=2))
print(f"Classes ({num_classes}):", class_names)

# Safety: ensure RGB; prefetch
def ensure_rgb(x, y):
    return (tf.image.grayscale_to_rgb(x) if x.shape[-1] == 1 else x, y)

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds_raw.map(ensure_rgb).shuffle(1000, seed=SEED).prefetch(AUTOTUNE)
val_ds   = val_ds_raw.map(ensure_rgb).prefetch(AUTOTUNE)

# ---------- Optional: class weights for imbalance ----------
def compute_class_weights(root_dir: str, class_names: list[str]):
    counts = []
    for cname in class_names:
        d = pathlib.Path(root_dir) / cname
        n = sum(1 for _ in d.glob("**/*") if _.suffix.lower() in {".jpg", ".jpeg", ".png"})
        counts.append(n if n > 0 else 1)
    counts = np.array(counts, dtype=np.float32)
    weights = (counts.sum() / (len(counts) * counts))
    weights = (weights / weights.mean()).tolist()
    return {i: float(w) for i, w in enumerate(weights)}

CLASS_WEIGHTS = None  # set to compute_class_weights(DATA_DIR, class_names) to enable

# ---------- Augmentation ----------
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.05),
    layers.RandomZoom(0.1),
    layers.RandomContrast(0.1),
], name="data_aug")

# ---------- Model (ResNet50 backbone) ----------
inputs = layers.Input(shape=IMG_SIZE + (3,), name="image_rgb")
x = data_augmentation(inputs)
x = rn_pre(x)
base = ResNet50(include_top=False, weights="imagenet", input_tensor=x)
base.trainable = False  # warmup
x = base.output
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(num_classes, activation="softmax")(x)
model = models.Model(inputs=inputs, outputs=outputs)

print("DEBUG model.input_shape:", model.input_shape)   # (None, 224, 224, 3)
print("DEBUG base.input_shape:", base.input_shape)     # (None, None, None, 3)

# ---------- Compile ----------
metrics = ["accuracy", tf.keras.metrics.SparseTopKCategoricalAccuracy(k=5, name="top5")]
model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss="sparse_categorical_crossentropy",
              metrics=metrics)

# ---------- Callbacks (use .keras format) ----------
ckpt_path = OUT_DIR / "best_model.keras"
callbacks = [
    tf.keras.callbacks.ModelCheckpoint(filepath=str(ckpt_path),
        monitor="val_accuracy", save_best_only=True, verbose=1),
    tf.keras.callbacks.EarlyStopping(monitor="val_accuracy",
        patience=3, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss",
        factor=0.5, patience=2, min_lr=1e-6, verbose=1),
]

# ---------- Train: warmup ----------
model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_WARMUP,
          callbacks=callbacks, class_weight=CLASS_WEIGHTS)

# ---------- Fine‑tune ----------
base.trainable = True
for layer in base.layers[: int(0.7 * len(base.layers))]:
    layer.trainable = False
model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
              loss="sparse_categorical_crossentropy",
              metrics=metrics)
model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_TUNE,
          callbacks=callbacks, class_weight=CLASS_WEIGHTS)

# ---------- Evaluate (current model already has best weights restored) ----------
print("\nEvaluating current (best-weights-restored) model…")
eval_metrics = model.evaluate(val_ds, verbose=0)
print(f"Val metrics: {dict(zip(model.metrics_names, eval_metrics))}")

# ---------- Confusion matrix (optional) ----------
try:
    from sklearn.metrics import confusion_matrix, classification_report
    y_true, y_pred = [], []
    for imgs, labels in val_ds:
        probs = model.predict(imgs, verbose=0)
        y_true.extend(labels.numpy().tolist())
        y_pred.extend(np.argmax(probs, axis=1).tolist())
    cm = confusion_matrix(y_true, y_pred)
    print("\nClassification report:\n",
          classification_report(y_true, y_pred, target_names=class_names))
    np.save(OUT_DIR / "confusion_matrix.npy", cm)
    with open(OUT_DIR / "confusion_matrix.txt", "w") as f:
        for i, j in itertools.product(range(num_classes), range(num_classes)):
            if j == 0: f.write("\n")
            f.write(f"{cm[i, j]:5d} ")
    print(f"\nSaved confusion matrix to {OUT_DIR/'confusion_matrix.npy'} and .txt")
except Exception as e:
    print("Skipping confusion matrix (install scikit-learn):", e)

# ---------- Save (native Keras + SavedModel + TFLite) ----------
# Native Keras single-file format
model.save(OUT_DIR / "final_fish_model.keras")
print("Saved .keras:", OUT_DIR / "final_fish_model.keras")

# SavedModel for TFLite
model.save(OUT_DIR / "fish_classifier_savedmodel")
print("SavedModel:", OUT_DIR / "fish_classifier_savedmodel")

converter = tf.lite.TFLiteConverter.from_saved_model(str(OUT_DIR / "fish_classifier_savedmodel"))
tflite_model = converter.convert()
with open(OUT_DIR / "fish_classifier.tflite", "wb") as f:
    f.write(tflite_model)
print("TFLite model:", OUT_DIR / "fish_classifier.tflite")
print("Labels JSON:", OUT_DIR / "labels.json")