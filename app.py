from flask import Flask, render_template, request, session, send_file
import joblib
import numpy as np
import io
from datetime import datetime

# PDF
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

app = Flask(__name__)
app.secret_key = "sleep123"

# ================= LOAD MODEL & FILES =================
model = joblib.load("best_model.pkl")
scaler = joblib.load("scaler.pkl")

encoders = {
    "Gender": joblib.load("Gender_encoder.pkl"),
    "Occupation": joblib.load("Occupation_encoder.pkl"),
    "BMI Category": joblib.load("BMI Category_encoder.pkl"),
    "Sleep Disorder": joblib.load("Sleep Disorder_encoder.pkl")
}

# ================= HOME =================
@app.route("/")
def home():
    return render_template("index.html")

# ================= PREDICTION =================
@app.route("/result", methods=["POST"])
def result():
    gender = request.form["Gender"]
    age = int(request.form["Age"])
    occupation = request.form["Occupation"]
    sleep_duration = float(request.form["Sleep Duration"])
    physical_activity = int(request.form["Physical Activity Level"])
    stress = int(request.form["Stress Level"])
    bmi_cat = request.form["BMI Category"]
    heart_rate = int(request.form["Heart Rate"])
    sys_bp = int(request.form["Systolic BP"])
    dia_bp = int(request.form["Diastolic BP"])

    # 🔹 Default value (dataset consistency)
    daily_steps = 6000

    # Encode categorical data
    gender_enc = encoders["Gender"].transform([gender])[0]
    occ_enc = encoders["Occupation"].transform([occupation])[0]
    bmi_enc = encoders["BMI Category"].transform([bmi_cat])[0]

    # 🔹 EXACT FEATURE ORDER (MATCH model_new.py)
    features = np.array([[
        gender_enc,
        age,
        occ_enc,
        sleep_duration,
        physical_activity,
        stress,
        bmi_enc,
        heart_rate,
        sys_bp,
        dia_bp,
        daily_steps
    ]])

    features = scaler.transform(features)

    pred = model.predict(features)
    prediction = encoders["Sleep Disorder"].inverse_transform(pred)[0]

    # Save for PDF
    session["prediction"] = str(prediction)
    session["date"] = datetime.now().strftime("%d-%m-%Y %H:%M")

    return render_template("result.html", prediction=prediction)

# ================= PDF DOWNLOAD =================
@app.route("/download_pdf")
def download_pdf():
    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4

    prediction_text = str(session.get("prediction", "N/A"))
    date_text = str(session.get("date", ""))

    c.setFont("Helvetica-Bold", 18)
    c.drawCentredString(width / 2, height - 50,
                        "Sleep Disorder Analysis Report")

    c.setFont("Helvetica", 11)
    c.drawString(50, height - 100,
                 "Generated On: " + date_text)

    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, height - 150, "Prediction Result:")

    c.setFont("Helvetica", 13)
    c.drawString(50, height - 175, prediction_text)

    c.setFont("Helvetica", 11)
    c.drawString(50, height - 230,
        "This report is generated using a Machine Learning model")
    c.drawString(50, height - 245,
        "based on lifestyle and health parameters.")

    c.setFont("Helvetica-Oblique", 10)
    c.drawString(50, height - 300,
        "Disclaimer: This is not a medical diagnosis.")

    c.showPage()
    c.save()

    buffer.seek(0)

    return send_file(
        buffer,
        as_attachment=True,
        download_name="Sleep_Disorder_Report.pdf",
        mimetype="application/pdf"
    )

# ================= RUN =================
if __name__ == "__main__":
    app.run(debug=True)
