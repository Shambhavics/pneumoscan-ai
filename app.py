"""
PneumoScan AI - Flask Web Application
Features:
  1. Grad-CAM heatmap overlay
  2. PDF report export
  3. Patient name/ID input
  4. X-ray scan loading animation
  5. Prediction history (SQLite)
  6. Statistics dashboard
"""

import os
import cv2
import shutil
import sqlite3
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datetime import datetime
from io import BytesIO

from flask import Flask, render_template, request, send_file, jsonify
from tensorflow.keras.models import load_model
from tensorflow.keras import Model
import tensorflow as tf
from werkzeug.utils import secure_filename
from PIL import Image
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as RLImage, Table, TableStyle, HRFlowable
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT

# ── App Configuration ──────────────────────────────────────────────────────────
app = Flask(__name__)
app.config["UPLOAD_FOLDER"]      = "static/uploads"
app.config["HEATMAP_FOLDER"]     = "static/heatmaps"
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}
MODEL_PATH = "model/model.h5"
DB_PATH    = "database.db"
IMG_SIZE   = 150
THRESHOLD  = 0.5

os.makedirs(app.config["UPLOAD_FOLDER"],  exist_ok=True)
os.makedirs(app.config["HEATMAP_FOLDER"], exist_ok=True)

# ── Database Setup ─────────────────────────────────────────────────────────────
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_name TEXT,
            patient_id   TEXT,
            filename     TEXT,
            result       TEXT,
            score        REAL,
            timestamp    TEXT
        )
    """)
    conn.commit()
    conn.close()

init_db()

# ── Model Loading ──────────────────────────────────────────────────────────────
_model = None

def get_model():
    global _model
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Model not found at '{MODEL_PATH}'. Please run train.py first."
            )
        _model = load_model(MODEL_PATH)
    return _model

# ── Helpers ────────────────────────────────────────────────────────────────────
def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def preprocess_image(image_path):
    img = cv2.imread(image_path)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    return np.expand_dims(img, axis=0).astype(np.float32)


def generate_gradcam(image_path, model, heatmap_filename):
    """Generate Grad-CAM heatmap and save overlay image."""
    try:
        img_array = preprocess_image(image_path)

        # Run a forward pass first so all layers have defined outputs
        _ = model(img_array, training=False)

        # Find last conv layer
        last_conv = None
        for layer in reversed(model.layers):
            if isinstance(layer, tf.keras.layers.Conv2D):
                last_conv = layer.name
                break
        if last_conv is None:
            return None

        # Build grad model using functional API
        grad_model = tf.keras.models.Model(
            inputs=model.inputs,
            outputs=[model.get_layer(last_conv).output, model.output]
        )

        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(img_array, training=False)
            loss = predictions[:, 0]

        grads        = tape.gradient(loss, conv_outputs)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_out     = conv_outputs[0].numpy()
        pooled       = pooled_grads.numpy()

        # Weight feature maps by gradients
        for i in range(pooled.shape[-1]):
            conv_out[:, :, i] *= pooled[i]

        heatmap = np.mean(conv_out, axis=-1)
        heatmap = np.maximum(heatmap, 0)

        if heatmap.max() != 0:
            heatmap /= heatmap.max()

        # Overlay on original image
        orig = cv2.imread(image_path)
        orig = cv2.resize(orig, (300, 300))
        heatmap_resized = cv2.resize(heatmap, (300, 300))
        heatmap_colored = cv2.applyColorMap(
            np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET
        )
        overlay = cv2.addWeighted(orig, 0.6, heatmap_colored, 0.4, 0)

        heatmap_path = os.path.join(app.config["HEATMAP_FOLDER"], heatmap_filename)
        cv2.imwrite(heatmap_path, overlay)
        return f"heatmaps/{heatmap_filename}"

    except Exception as e:
        print(f"Grad-CAM warning (non-fatal): {e}")
        return None


def save_prediction(patient_name, patient_id, filename, result, score):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        INSERT INTO predictions (patient_name, patient_id, filename, result, score, timestamp)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (
        patient_name or "Unknown",
        patient_id   or "N/A",
        filename,
        result,
        score,
        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ))
    conn.commit()
    row_id = c.lastrowid
    conn.close()
    return row_id


def get_history(limit=20):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        SELECT id, patient_name, patient_id, filename, result, score, timestamp
        FROM predictions ORDER BY id DESC LIMIT ?
    """, (limit,))
    rows = c.fetchall()
    conn.close()
    return rows


def get_stats():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT COUNT(*) FROM predictions")
    total = c.fetchone()[0]
    c.execute("SELECT COUNT(*) FROM predictions WHERE result='PNEUMONIA DETECTED'")
    pneumonia = c.fetchone()[0]
    c.execute("SELECT COUNT(*) FROM predictions WHERE result='NORMAL'")
    normal = c.fetchone()[0]
    conn.close()
    return {"total": total, "pneumonia": pneumonia, "normal": normal}


def generate_pdf(record_id):
    """Generate a professional PDF report for a prediction record."""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT * FROM predictions WHERE id=?", (record_id,))
    row = c.fetchone()
    conn.close()

    if not row:
        return None

    _, patient_name, patient_id, filename, result, score, timestamp = row

    buffer = BytesIO()
    doc    = SimpleDocTemplate(buffer, pagesize=A4,
                               topMargin=1.5*cm, bottomMargin=1.5*cm,
                               leftMargin=2*cm, rightMargin=2*cm)
    styles = getSampleStyleSheet()
    story  = []

    # Title
    title_style = ParagraphStyle("title",
        fontSize=22, fontName="Helvetica-Bold",
        textColor=colors.HexColor("#6366f1"),
        alignment=TA_CENTER, spaceAfter=4)
    story.append(Paragraph("PneumoScan AI", title_style))

    sub_style = ParagraphStyle("sub",
        fontSize=11, fontName="Helvetica",
        textColor=colors.HexColor("#94a3b8"),
        alignment=TA_CENTER, spaceAfter=16)
    story.append(Paragraph("Chest X-Ray Pneumonia Detection Report", sub_style))
    story.append(HRFlowable(width="100%", thickness=1,
                            color=colors.HexColor("#6366f1"), spaceAfter=16))

    # Patient Info Table
    info_data = [
        ["Patient Name", patient_name or "Unknown"],
        ["Patient ID",   patient_id   or "N/A"],
        ["Scan Date",    timestamp],
        ["Report ID",    f"RPT-{record_id:04d}"],
    ]
    info_table = Table(info_data, colWidths=[5*cm, 11*cm])
    info_table.setStyle(TableStyle([
        ("BACKGROUND",  (0,0), (0,-1), colors.HexColor("#1e1b4b")),
        ("TEXTCOLOR",   (0,0), (0,-1), colors.HexColor("#a5b4fc")),
        ("TEXTCOLOR",   (1,0), (1,-1), colors.HexColor("#1e293b")),
        ("FONTNAME",    (0,0), (0,-1), "Helvetica-Bold"),
        ("FONTSIZE",    (0,0), (-1,-1), 10),
        ("ROWBACKGROUNDS", (1,0), (1,-1), [colors.HexColor("#f8fafc"), colors.white]),
        ("GRID",        (0,0), (-1,-1), 0.5, colors.HexColor("#e2e8f0")),
        ("PADDING",     (0,0), (-1,-1), 8),
        ("ROUNDEDCORNERS", [4]),
    ]))
    story.append(info_table)
    story.append(Spacer(1, 0.5*cm))

    # Result Box
    result_color = colors.HexColor("#fef2f2") if result == "PNEUMONIA DETECTED" else colors.HexColor("#f0fdf4")
    result_text_color = colors.HexColor("#dc2626") if result == "PNEUMONIA DETECTED" else colors.HexColor("#16a34a")
    result_style = ParagraphStyle("result",
        fontSize=18, fontName="Helvetica-Bold",
        textColor=result_text_color,
        alignment=TA_CENTER, spaceAfter=4, spaceBefore=4)

    result_table = Table([[Paragraph(f"Diagnosis: {result}", result_style)]], colWidths=[16*cm])
    result_table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,-1), result_color),
        ("BOX",        (0,0), (-1,-1), 1.5, result_text_color),
        ("PADDING",    (0,0), (-1,-1), 12),
        ("ROUNDEDCORNERS", [6]),
    ]))
    story.append(result_table)
    story.append(Spacer(1, 0.4*cm))

    # Confidence
    conf_style = ParagraphStyle("conf",
        fontSize=11, fontName="Helvetica",
        textColor=colors.HexColor("#475569"),
        alignment=TA_CENTER, spaceAfter=12)
    story.append(Paragraph(
        f"Pneumonia Probability Score: <b>{round(score*100, 2)}%</b> &nbsp;|&nbsp; Threshold: 50%",
        conf_style
    ))
    story.append(HRFlowable(width="100%", thickness=0.5,
                            color=colors.HexColor("#e2e8f0"), spaceAfter=12))

    # Images
    orig_path    = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    heatmap_name = "heatmap_" + filename
    heatmap_path = os.path.join(app.config["HEATMAP_FOLDER"], heatmap_name)

    img_row = []
    if os.path.exists(orig_path):
        img_row.append(RLImage(orig_path, width=7*cm, height=7*cm))
    if os.path.exists(heatmap_path):
        img_row.append(RLImage(heatmap_path, width=7*cm, height=7*cm))

    if img_row:
        label_style = ParagraphStyle("lbl", fontSize=9,
            textColor=colors.HexColor("#64748b"), alignment=TA_CENTER)
        labels = [Paragraph("Original X-Ray", label_style)]
        if len(img_row) > 1:
            labels.append(Paragraph("Grad-CAM Heatmap", label_style))

        img_table = Table([img_row, labels],
                          colWidths=[8*cm]*len(img_row))
        img_table.setStyle(TableStyle([
            ("ALIGN",   (0,0), (-1,-1), "CENTER"),
            ("VALIGN",  (0,0), (-1,-1), "MIDDLE"),
            ("PADDING", (0,0), (-1,-1), 6),
        ]))
        story.append(img_table)

    story.append(Spacer(1, 0.5*cm))
    story.append(HRFlowable(width="100%", thickness=0.5,
                            color=colors.HexColor("#e2e8f0"), spaceAfter=8))

    # Disclaimer
    disc_style = ParagraphStyle("disc", fontSize=8,
        textColor=colors.HexColor("#94a3b8"), alignment=TA_CENTER)
    story.append(Paragraph(
        "⚕️ This report is generated by an AI model for educational purposes only. "
        "It does not constitute medical advice. Always consult a licensed physician.",
        disc_style
    ))

    doc.build(story)
    buffer.seek(0)
    return buffer


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return render_template("index.html", error="No file part in the request.")

    file = request.files["file"]
    if file.filename == "":
        return render_template("index.html", error="No file selected.")
    if not allowed_file(file.filename):
        return render_template("index.html", error="Allowed formats: PNG, JPG, JPEG.")

    patient_name = request.form.get("patient_name", "").strip()
    patient_id   = request.form.get("patient_id",   "").strip()

    filename  = secure_filename(file.filename)
    save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(save_path)
    shutil.copy(save_path, os.path.join(app.config["UPLOAD_FOLDER"], "test.jpg"))

    try:
        clf   = get_model()
        img   = preprocess_image(save_path)

        # Run prediction first (this also "calls" the model, needed for Grad-CAM)
        score = float(clf.predict(img, verbose=0)[0][0])

        result     = "PNEUMONIA DETECTED" if score > THRESHOLD else "NORMAL"
        result_cls = "danger" if score > THRESHOLD else "success"

        # Grad-CAM
        heatmap_filename = "heatmap_" + filename
        heatmap_path     = generate_gradcam(save_path, clf, heatmap_filename)

        # Save to DB
        record_id = save_prediction(patient_name, patient_id, filename, result, score)

        return render_template(
            "result.html",
            result=result,
            result_cls=result_cls,
            score=round(score * 100, 2),
            image_path=f"uploads/{filename}",
            heatmap_path=heatmap_path,
            patient_name=patient_name or "Unknown",
            patient_id=patient_id or "N/A",
            timestamp=datetime.now().strftime("%d %b %Y, %H:%M"),
            record_id=record_id,
        )

    except Exception as e:
        return render_template("index.html", error=f"Prediction error: {str(e)}")


@app.route("/history")
def history():
    rows  = get_history(50)
    stats = get_stats()
    return render_template("history.html", rows=rows, stats=stats)


@app.route("/download_pdf/<int:record_id>")
def download_pdf(record_id):
    buffer = generate_pdf(record_id)
    if buffer is None:
        return "Record not found", 404
    return send_file(
        buffer,
        as_attachment=True,
        download_name=f"PneumoScan_Report_{record_id:04d}.pdf",
        mimetype="application/pdf"
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
