"""
Pneumonia Detection - Model Training Script
CNN trained on chest X-ray images (Normal vs Pneumonia)
Dataset structure:
    dataset/train/NORMAL/
    dataset/train/PNEUMONIA/
    dataset/test/NORMAL/
    dataset/test/PNEUMONIA/
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam

# ── Configuration ──────────────────────────────────────────────────────────────
IMG_SIZE    = 150          # resize all images to 150x150
BATCH_SIZE  = 32
EPOCHS      = 5
TRAIN_DIR   = "dataset/train"
TEST_DIR    = "dataset/test"
MODEL_PATH  = "model/model.h5"

# ── Data Generators ────────────────────────────────────────────────────────────
# Normalize pixel values to [0, 1]; apply light augmentation on training set
train_datagen = ImageDataGenerator(
    rescale=1.0 / 255.0,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
)

test_datagen = ImageDataGenerator(rescale=1.0 / 255.0)

train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="binary",   # 0 = NORMAL, 1 = PNEUMONIA
)

test_generator = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="binary",
    shuffle=False,
)

print(f"Class indices: {train_generator.class_indices}")
print(f"Training samples : {train_generator.samples}")
print(f"Test samples     : {test_generator.samples}")

# ── Model Architecture ─────────────────────────────────────────────────────────
# Input: 150x150x3
# Conv2D(32, 3x3, ReLU) -> MaxPool
# Conv2D(64, 3x3, ReLU) -> MaxPool
# Flatten -> Dense(128, ReLU) -> Dense(1, Sigmoid)
model = Sequential([
    Conv2D(32, (3, 3), activation="relu", input_shape=(IMG_SIZE, IMG_SIZE, 3)),
    MaxPooling2D(pool_size=(2, 2)),

    Conv2D(64, (3, 3), activation="relu"),
    MaxPooling2D(pool_size=(2, 2)),

    Flatten(),
    Dense(128, activation="relu"),
    Dense(1, activation="sigmoid"),   # binary output
])

model.compile(
    optimizer=Adam(),
    loss="binary_crossentropy",
    metrics=["accuracy"],
)

model.summary()

# ── Training ───────────────────────────────────────────────────────────────────
history = model.fit(
    train_generator,
    epochs=EPOCHS,
    validation_data=test_generator,
)

# ── Save Model ─────────────────────────────────────────────────────────────────
os.makedirs("model", exist_ok=True)
model.save(MODEL_PATH)
print(f"\nModel saved to: {MODEL_PATH}")

# ── Plot Training Curves ───────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(history.history["accuracy"],     label="Train Accuracy")
axes[0].plot(history.history["val_accuracy"], label="Val Accuracy")
axes[0].set_title("Accuracy")
axes[0].set_xlabel("Epoch")
axes[0].legend()

axes[1].plot(history.history["loss"],     label="Train Loss")
axes[1].plot(history.history["val_loss"], label="Val Loss")
axes[1].set_title("Loss")
axes[1].set_xlabel("Epoch")
axes[1].legend()

plt.tight_layout()
os.makedirs("static", exist_ok=True)
plt.savefig("static/training_curves.png")
print("Training curves saved to: static/training_curves.png")
plt.show()
