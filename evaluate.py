"""
PneumoScan AI - Model Evaluation Script
Run: python evaluate.py
"""

import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import os

MODEL_PATH = "model/model.h5"
TEST_DIR   = "dataset/test"
IMG_SIZE   = 150
BATCH_SIZE = 32

# Load model
print("Loading model...")
model = load_model(MODEL_PATH)

# Test data generator
test_datagen = ImageDataGenerator(rescale=1.0/255.0)
test_gen = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="binary",
    shuffle=False
)

# Evaluate
print("\nEvaluating on test set...")
loss, accuracy = model.evaluate(test_gen, verbose=1)
print(f"\n{'='*40}")
print(f"  Test Loss     : {loss:.4f}")
print(f"  Test Accuracy : {accuracy*100:.2f}%")
print(f"{'='*40}")

# Predictions
y_pred_prob = model.predict(test_gen, verbose=1)
y_pred = (y_pred_prob > 0.5).astype(int).flatten()
y_true = test_gen.classes

# Classification Report
print("\nClassification Report:")
print(classification_report(y_true, y_pred,
      target_names=["NORMAL", "PNEUMONIA"]))

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)
tn, fp, fn, tp = cm.ravel()
print(f"Confusion Matrix:")
print(f"  True Normal    (TN): {tn}")
print(f"  False Pneumonia(FP): {fp}")
print(f"  False Normal   (FN): {fn}")
print(f"  True Pneumonia (TP): {tp}")
print(f"\n  Sensitivity (Recall): {tp/(tp+fn)*100:.2f}%")
print(f"  Specificity         : {tn/(tn+fp)*100:.2f}%")
print(f"  Precision           : {tp/(tp+fp)*100:.2f}%")
