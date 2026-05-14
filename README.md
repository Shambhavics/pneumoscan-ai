# Automated Pneumonia Detection System

A Deep Learning project that classifies chest X-rays as **Normal** or **Pneumonia** using a CNN built with TensorFlow/Keras and served via a Flask web interface.

---

## Project Structure

```
├── app.py                  # Flask web application
├── train.py                # CNN training script
├── predict.py              # Standalone CLI prediction
├── requirements.txt        # Python dependencies
├── model/
│   └── model.h5            # Saved model (generated after training)
├── dataset/
│   ├── train/
│   │   ├── NORMAL/         # ~1341 images
│   │   └── PNEUMONIA/      # ~3875 images
│   └── test/
│       ├── NORMAL/         # ~234 images
│       └── PNEUMONIA/      # ~390 images
├── static/
│   ├── style.css
│   ├── training_curves.png # Generated after training
│   └── uploads/            # Uploaded X-rays stored here
└── templates/
    ├── index.html          # Upload form
    └── result.html         # Prediction result page
```

---

## CNN Architecture

```
Input (150×150×3)
  └─ Conv2D(32 filters, 3×3, ReLU)
  └─ MaxPooling2D(2×2)
  └─ Conv2D(64 filters, 3×3, ReLU)
  └─ MaxPooling2D(2×2)
  └─ Flatten
  └─ Dense(128, ReLU)
  └─ Dense(1, Sigmoid)   ← output: >0.5 = Pneumonia, ≤0.5 = Normal
```

---

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Download the dataset
Get the **Chest X-Ray Images (Pneumonia)** dataset from Kaggle:
https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

Extract and place images into:
```
dataset/train/NORMAL/
dataset/train/PNEUMONIA/
dataset/test/NORMAL/
dataset/test/PNEUMONIA/
```

### 3. Train the model
```bash
python train.py
```
This saves the trained model to `model/model.h5` and plots training curves.

### 4. Run the web app
```bash
python app.py
```
Open http://127.0.0.1:5000 in your browser.

### 5. CLI prediction (optional)
```bash
python predict.py --image path/to/xray.jpg
```

---

## Decision Rule

| Sigmoid Output | Prediction          |
|---------------|---------------------|
| > 0.5         | PNEUMONIA DETECTED  |
| ≤ 0.5         | NORMAL              |

---

## Disclaimer
This tool is for **educational purposes only** and does not constitute medical advice.
