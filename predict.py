"""
Pneumonia Detection - Standalone Prediction Script
Usage:
    python predict.py --image path/to/xray.jpg
"""

import argparse
import cv2
import numpy as np
from tensorflow.keras.models import load_model

MODEL_PATH = "model/model.h5"
IMG_SIZE   = 150
THRESHOLD  = 0.5


def preprocess_image(image_path: str) -> np.ndarray:
    """Load, resize, and normalise a chest X-ray image."""
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0                          # normalise to [0, 1]
    img = np.expand_dims(img, axis=0)          # add batch dimension -> (1, 150, 150, 3)
    return img


def predict(image_path: str) -> dict:
    """Return prediction label and confidence score."""
    model = load_model(MODEL_PATH)
    img   = preprocess_image(image_path)
    score = float(model.predict(img)[0][0])

    label = "PNEUMONIA DETECTED" if score > THRESHOLD else "NORMAL"
    return {"label": label, "score": round(score, 4)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chest X-ray Pneumonia Classifier")
    parser.add_argument("--image", required=True, help="Path to the X-ray image")
    args = parser.parse_args()

    result = predict(args.image)
    print(f"\nResult : {result['label']}")
    print(f"Score  : {result['score']}  (>0.5 = Pneumonia, ≤0.5 = Normal)")
