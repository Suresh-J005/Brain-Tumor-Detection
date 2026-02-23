from flask import Flask, render_template, render_template_string, request, redirect, url_for, session, send_file

import sqlite3, os
import numpy as np
from datetime import datetime

from keras.models import load_model
from keras.preprocessing import image

from reportlab.platypus import SimpleDocTemplate, Paragraph
from reportlab.lib.styles import getSampleStyleSheet

# -------------------------------
# Flask App Config
# -------------------------------
app = Flask(__name__)
app.secret_key = "brain_tumor_secret"

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# -------------------------------
# Load Model
# -------------------------------
model = load_model("model.h5")
class_names = ['Glioma', 'Meningioma', 'No Tumor', 'Pituitary']

# Add this here
risk_info = {
    "Glioma": {
        "risk": "High",
        "precautions": "Regular MRI scans, consult neuro-oncologist, maintain healthy lifestyle."
    },
    "Meningioma": {
        "risk": "Moderate",
        "precautions": "Regular checkups, monitor for neurological symptoms, avoid smoking."
    },
    "Pituitary": {
        "risk": "Low",
        "precautions": "Endocrinologist consultation, hormonal tests, maintain healthy diet."
    },
    "No Tumor": {
        "risk": "None",
        "precautions": "Routine health checkups, healthy lifestyle."
    }
}


# -------------------------------
# Database Initialization
# -------------------------------
def init_db():
    conn = sqlite3.connect("users.db")
    c = conn.cursor()

    c.execute("""
    CREATE TABLE IF NOT EXISTS users(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT,
        password TEXT
    )
    """)

    c.execute("""
    CREATE TABLE IF NOT EXISTS history(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT,
        tumor_type TEXT,
        accuracy REAL,
        date TEXT
    )
    """)
    conn.commit()
    conn.close()

init_db()

# -------------------------------
# Image Preprocessing
# -------------------------------
def preprocess(img_path):
    img = image.load_img(img_path, target_size=(150,150))
    img = image.img_to_array(img)
    img = np.expand_dims(img, axis=0) / 255.0
    return img

# -------------------------------
# Login Page (First Page)
# -------------------------------
@app.route("/", methods=["GET","POST"])
def login():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        conn = sqlite3.connect("users.db")
        c = conn.cursor()
        c.execute("INSERT INTO users(username,password) VALUES (?,?)",
                  (username,password))
        conn.commit()
        conn.close()

        session["username"] = username
        return redirect("/upload")

    return render_template("login.html")

# -------------------------------
# Upload Page
# -------------------------------
@app.route("/upload", methods=["GET","POST"])
def upload():
    if request.method == "POST":
        file = request.files["file"]
        filepath = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(filepath)

        img = preprocess(filepath)
        pred = model.predict(img)
        result = class_names[np.argmax(pred)]
        accuracy = round(float(np.max(pred)) * 100, 2)

        # Get risk and precautions from risk_info
        risk_level = risk_info[result]["risk"]
        precautions = risk_info[result]["precautions"]

        # Save history in DB
        conn = sqlite3.connect("users.db")
        c = conn.cursor()
        c.execute(
            "INSERT INTO history(username,tumor_type,accuracy,date) VALUES (?,?,?,?)",
            (session["username"], result, accuracy, datetime.now())
        )
        conn.commit()
        conn.close()

        # Render result page
        return render_template(
            "result.html",
            prediction=result,
            accuracy=accuracy,
            risk=risk_level,
            precautions=precautions,
            img_path=filepath
        )

    return render_template("upload.html")
# -------------------------------
# History Page
# -------------------------------
@app.route("/history")
def history():
    conn = sqlite3.connect("users.db")
    c = conn.cursor()
    c.execute(
        "SELECT username,tumor_type,accuracy,date FROM history ORDER BY date DESC"
    )
    records = c.fetchall()
    conn.close()
    return render_template("history.html", records=records)

# -------------------------------
# Download Medical Report (PDF)
# -------------------------------
@app.route("/download-report")
def download_report():
    file_name = "Brain_Tumor_Medical_Report.pdf"
    doc = SimpleDocTemplate(file_name)
    styles = getSampleStyleSheet()

    content = [
        Paragraph("Brain Tumor Medical Report", styles["Title"]),
        Paragraph("This report is AI-generated.", styles["Normal"]),
        Paragraph("Final diagnosis must be done by a certified doctor.", styles["Normal"]),
        Paragraph("Consult a neurologist immediately.", styles["Italic"]),
    ]

    doc.build(content)
    return send_file(file_name, as_attachment=True)

# -------------------------------
# Logout
# -------------------------------
@app.route("/logout")
def logout():
    session.clear()
    return redirect("/")

# -------------------------------
# Run App
# -------------------------------
if __name__ == "__main__":
    app.run(debug=True)
