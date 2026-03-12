"""
CNN-based Drowsiness Classifier (Deep Learning Module)

Trains a lightweight CNN on eye-region crops to classify:
    0 → Open (alert)
    1 → Closed (drowsy)

Dataset expected layout:
    data/
      train/
        open/   *.jpg
        closed/ *.jpg
      val/
        open/   *.jpg
        closed/ *.jpg

Usage
-----
    python src/train_cnn.py --data data/ --epochs 20 --output models/eye_cnn.h5
"""

import argparse
import os
import numpy as np

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.preprocessing.image import ImageDataGenerator


# ─────────────────────────────────────────────
# Hyper-parameters
# ─────────────────────────────────────────────
IMG_SIZE    = (24, 24)
BATCH_SIZE  = 32
EPOCHS      = 20
LEARNING_RATE = 1e-3


def build_cnn(input_shape=(24, 24, 1)) -> tf.keras.Model:
    """
    Lightweight CNN for eye-state classification.

    Architecture
    ------------
    Block 1: Conv(32) → BN → ReLU → MaxPool
    Block 2: Conv(64) → BN → ReLU → MaxPool
    Block 3: Conv(128)→ BN → ReLU → GlobalAvgPool
    Head:    Dense(64) → Dropout(0.5) → Dense(1, sigmoid)
    """
    model = models.Sequential([
        # Block 1
        layers.Conv2D(32, (3, 3), padding="same", input_shape=input_shape),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.MaxPooling2D((2, 2)),

        # Block 2
        layers.Conv2D(64, (3, 3), padding="same"),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.MaxPooling2D((2, 2)),

        # Block 3
        layers.Conv2D(128, (3, 3), padding="same"),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.GlobalAveragePooling2D(),

        # Classification head
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(1, activation="sigmoid"),
    ], name="EyeStateCNN")

    return model


def get_data_generators(data_dir: str):
    train_gen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
    )
    val_gen = ImageDataGenerator(rescale=1.0 / 255)

    train_flow = train_gen.flow_from_directory(
        os.path.join(data_dir, "train"),
        target_size=IMG_SIZE,
        color_mode="grayscale",
        batch_size=BATCH_SIZE,
        class_mode="binary",
        shuffle=True,
    )
    val_flow = val_gen.flow_from_directory(
        os.path.join(data_dir, "val"),
        target_size=IMG_SIZE,
        color_mode="grayscale",
        batch_size=BATCH_SIZE,
        class_mode="binary",
        shuffle=False,
    )
    return train_flow, val_flow


def train(data_dir: str, epochs: int, output_path: str):
    print("[INFO] Building model...")
    model = build_cnn()
    model.summary()

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    print("[INFO] Loading data generators...")
    train_flow, val_flow = get_data_generators(data_dir)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    cb_list = [
        callbacks.ModelCheckpoint(output_path, save_best_only=True,
                                   monitor="val_accuracy", verbose=1),
        callbacks.EarlyStopping(patience=5, restore_best_weights=True,
                                 monitor="val_accuracy", verbose=1),
        callbacks.ReduceLROnPlateau(factor=0.5, patience=3, verbose=1),
    ]

    print("[INFO] Training started...")
    history = model.fit(
        train_flow,
        epochs=epochs,
        validation_data=val_flow,
        callbacks=cb_list,
    )

    # Final evaluation
    loss, acc = model.evaluate(val_flow)
    print(f"\n[RESULT] Validation accuracy: {acc * 100:.2f}%")
    print(f"[INFO]   Model saved to: {output_path}")
    return history


# ─────────────────────────────────────────────
# CNN Inference helper (used at runtime)
# ─────────────────────────────────────────────

class CNNEyeClassifier:
    """
    Wraps a trained EyeStateCNN for per-frame inference.

    Usage
    -----
    clf = CNNEyeClassifier("models/eye_cnn.h5")
    label, prob = clf.predict(eye_roi_gray)   # eye_roi_gray: numpy (H, W)
    """

    LABELS = {0: "open", 1: "closed"}

    def __init__(self, model_path: str):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"CNN model not found: {model_path}")
        self.model = tf.keras.models.load_model(model_path)

    def predict(self, eye_roi: np.ndarray):
        """
        Parameters
        ----------
        eye_roi : np.ndarray  (grayscale, any size — will be resized)

        Returns
        -------
        label : str    "open" or "closed"
        prob  : float  Probability of "closed" (drowsy)
        """
        import cv2
        resized  = cv2.resize(eye_roi, IMG_SIZE)
        norm     = resized.astype("float32") / 255.0
        tensor   = norm.reshape(1, *IMG_SIZE, 1)
        prob     = float(self.model.predict(tensor, verbose=0)[0][0])
        label    = self.LABELS[int(prob > 0.5)]
        return label, prob


# ─────────────────────────────────────────────
# CLI entry-point
# ─────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train drowsiness CNN")
    parser.add_argument("--data",   default="data/",             help="Dataset root directory")
    parser.add_argument("--epochs", default=EPOCHS, type=int,    help="Training epochs")
    parser.add_argument("--output", default="models/eye_cnn.h5", help="Output model path")
    args = parser.parse_args()

    train(args.data, args.epochs, args.output)
