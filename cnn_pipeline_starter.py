# =============================================================================
# CNN PIPELINE — STARTER TEMPLATE (Graduation Project)
# =============================================================================
# Run this on Google Colab (free GPU: Runtime -> Change runtime type -> T4 GPU).
# It builds the FULL pipeline end to end:
#   1. Load data
#   2. Preprocess it
#   3. Augment it (make extra training copies)
#   4. Build the CNN model
#   5. Train it
#   6. Evaluate it (accuracy + report)
#   7. Save it
#
# Right now it uses CIFAR-10 (60,000 small images, 10 classes) because it
# downloads automatically — zero setup. When you and your teammate pick your
# REAL dataset, only Section 2 changes; everything else stays the same.
# =============================================================================

# ---------- CONFIG: change these freely ----------
IMG_HEIGHT, IMG_WIDTH = 32, 32   # image size the model sees
NUM_CLASSES = 10                 # CIFAR-10 has 10 classes
BATCH_SIZE = 64
EPOCHS = 15                      # early stopping will stop it early if needed
VALIDATION_SPLIT = 0.15          # 15% of training data used for validation
RANDOM_SEED = 42
MODEL_PATH = "cnn_model.keras"   # saved model file
# ------------------------------------------------

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # hide TF info logs

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

print("TensorFlow version:", tf.__version__)
print("GPU available:", bool(tf.config.list_physical_devices("GPU")))

tf.random.set_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


# =============================================================================
# 1. LOAD DATA
# =============================================================================
# CIFAR-10: 50,000 training images + 10,000 test images, 32x32 color.
# >>> WHEN YOU GET YOUR REAL DATASET, replace this function <<<
# Common real-world option:
#   train_ds = keras.utils.image_dataset_from_directory(
#       "path/to/data", image_size=(IMG_HEIGHT, IMG_WIDTH),
#       batch_size=BATCH_SIZE, validation_split=VALIDATION_SPLIT,
#       subset="training", seed=RANDOM_SEED)
def load_data():
    (x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()
    y_train = y_train.flatten()   # shape (50000,) instead of (50000, 1)
    y_test = y_test.flatten()
    print(f"Train: {x_train.shape}, Test: {x_test.shape}")
    class_names = ["airplane", "automobile", "bird", "cat", "deer",
                   "dog", "frog", "horse", "ship", "truck"]
    return (x_train, y_train), (x_test, y_test), class_names


# =============================================================================
# 2. PREPROCESSING
# =============================================================================
# Raw pixels are 0-255. Neural nets learn much better on small numbers,
# so we rescale to 0-1. We also carve out a validation set from training
# data so we can watch for overfitting while training.
def preprocess(x_train, y_train, x_test, y_test):
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    # Hold out part of training data for validation
    n_val = int(len(x_train) * VALIDATION_SPLIT)
    x_val, y_val = x_train[:n_val], y_train[:n_val]
    x_train, y_train = x_train[n_val:], y_train[n_val:]

    print(f"After split -> train: {x_train.shape}, val: {x_val.shape}, "
          f"test: {x_test.shape}")
    print(f"Pixel range: [{x_train.min():.2f}, {x_train.max():.2f}]")
    return (x_train, y_train), (x_val, y_val), (x_test, y_test)


# =============================================================================
# 3. DATA AUGMENTATION
# =============================================================================
# Artificially grow the training set: random flips / rotations / zooms.
# The model sees a "new" image every epoch -> generalizes better.
# These layers run on GPU and are only active during training.
def make_augmentation():
    return keras.Sequential(
        [
            layers.RandomFlip("horizontal", seed=RANDOM_SEED),
            layers.RandomRotation(0.1, seed=RANDOM_SEED),
            layers.RandomZoom(0.1, seed=RANDOM_SEED),
        ],
        name="augmentation",
    )


# =============================================================================
# 4. BUILD THE CNN
# =============================================================================
# Pattern per block: Conv2D (find features) -> BatchNorm (stabilize) ->
# MaxPooling (shrink, keep strongest) -> Dropout (prevent memorizing).
# Early blocks learn edges/textures; deeper blocks learn shapes/objects.
def build_model(input_shape, num_classes):
    augmentation = make_augmentation()
    inputs = keras.Input(shape=input_shape)

    x = augmentation(inputs)                     # only active in training
    x = layers.Rescaling(1.0)(x)                 # placeholder; data already 0-1

    # Block 1: 32x32 -> 16x16
    x = layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Dropout(0.25)(x)

    # Block 2: 16x16 -> 8x8
    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Dropout(0.25)(x)

    # Block 3: 8x8 -> 4x4
    x = layers.Conv2D(128, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Dropout(0.25)(x)

    # Classifier head
    x = layers.GlobalAveragePooling2D()(x)       # 4x4x128 -> 128 numbers
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = keras.Model(inputs, outputs, name="cnn_classifier")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",   # labels are integers 0-9
        metrics=["accuracy"],
    )
    return model


# =============================================================================
# 5 + 6. TRAIN  (with 7. EVALUATE right after)
# =============================================================================
def train_and_evaluate(model, train_data, val_data, test_data, class_names):
    x_train, y_train = train_data
    x_val, y_val = val_data
    x_test, y_test = test_data

    callbacks = [
        # Stop when validation stops improving (saves time, fights overfitting)
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=4, restore_best_weights=True),
        # Keep the best model on disk
        keras.callbacks.ModelCheckpoint(
            MODEL_PATH, monitor="val_accuracy", save_best_only=True),
        # Shrink learning rate when progress stalls
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2),
    ]

    print("\n--- Training ---")
    history = model.fit(
        x_train, y_train,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=(x_val, y_val),
        callbacks=callbacks,
        verbose=2,
    )

    print("\n--- Evaluating on TEST set (never seen during training) ---")
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test accuracy: {test_acc:.4f}  |  Test loss: {test_loss:.4f}")

    # Detailed per-class report (needs scikit-learn; skipped if missing)
    try:
        from sklearn.metrics import classification_report, confusion_matrix
        y_pred = np.argmax(model.predict(x_test, verbose=0), axis=1)
        print("\nPer-class report:")
        print(classification_report(
            y_test, y_pred, target_names=class_names, digits=3))
        cm = confusion_matrix(y_test, y_pred)
        print("Confusion matrix (rows=true, cols=predicted):")
        print(cm)
    except ImportError:
        print("(Install scikit-learn for the detailed report: "
              "!pip install scikit-learn)")

    # Plot training curves (needs matplotlib; skipped if missing)
    try:
        import matplotlib
        matplotlib.use("Agg")  # no display needed; saves to file
        import matplotlib.pyplot as plt
        h = history.history
        plt.figure(figsize=(10, 4))
        plt.subplot(1, 2, 1)
        plt.plot(h["accuracy"], label="train acc")
        plt.plot(h["val_accuracy"], label="val acc")
        plt.legend(); plt.title("Accuracy"); plt.xlabel("epoch")
        plt.subplot(1, 2, 2)
        plt.plot(h["loss"], label="train loss")
        plt.plot(h["val_loss"], label="val loss")
        plt.legend(); plt.title("Loss"); plt.xlabel("epoch")
        plt.tight_layout()
        plt.savefig("training_curves.png")
        print("Saved training_curves.png")
    except ImportError:
        print("(Install matplotlib for the curves plot: "
              "!pip install matplotlib)")

    return history


# =============================================================================
# 8. QUICK DEMO: predict a few test images
# =============================================================================
def demo_predictions(model, x_test, y_test, class_names, n=5):
    idx = np.random.choice(len(x_test), n, replace=False)
    probs = model.predict(x_test[idx], verbose=0)
    print("\n--- Sample predictions ---")
    for i, p in zip(idx, probs):
        pred = class_names[int(np.argmax(p))]
        true = class_names[int(y_test[i])]
        conf = float(np.max(p))
        mark = "OK " if pred == true else "MISS"
        print(f"[{mark}] true={true:10s} predicted={pred:10s} "
              f"(confidence {conf:.0%})")


# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":
    (x_train, y_train), (x_test, y_test), class_names = load_data()
    train_data, val_data, test_data = preprocess(x_train, y_train, x_test, y_test)

    model = build_model(
        input_shape=(IMG_HEIGHT, IMG_WIDTH, 3), num_classes=NUM_CLASSES)
    model.summary()

    history = train_and_evaluate(
        model, train_data, val_data, test_data, class_names)
    demo_predictions(model, test_data[0], test_data[1], class_names)

    print(f"\nDone. Best model saved to {MODEL_PATH}")
    print("Load it later with: keras.models.load_model('cnn_model.keras')")
