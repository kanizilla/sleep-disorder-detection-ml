# 💤 Sleep Disorder Detection Using Machine Learning

A web-based machine learning application to predict common sleep disorders such as **Insomnia** and **Sleep Apnea** using health and lifestyle data.

---

## 📌 Project Overview
Sleep disorders affect physical and mental health. This project aims to assist users by predicting possible sleep disorders based on personal health inputs and providing awareness tips for better sleep.

---

## 🎯 Objectives
- To analyze sleep health and lifestyle data
- To predict sleep disorders using machine learning
- To provide basic sleep improvement tips
- To build a user-friendly web application

---

## 🧠 Machine Learning Details
- **Algorithm Used:** Random Forest Classifier
- **Evaluation Metrics:** Accuracy, Precision, Recall
- **Accuracy Achieved:** ~88%

---

## 📊 Dataset
- **Name:** Sleep Health and Lifestyle Dataset
- **Features:**
  - Age, Gender, Occupation
  - Sleep Duration
  - Physical Activity Level
  - Stress Level
  - BMI Category
  - Heart Rate
  - Blood Pressure
- **Target Variable:** Sleep Disorder (Normal / Insomnia / Sleep Apnea)

---

## 🛠️ Tech Stack
- Python
- Flask
- HTML, CSS, Bootstrap
- Scikit-learn
- Pandas, NumPy

---

## 🌐 Web Application Features
- Interactive and responsive UI
- Dropdown-based input to avoid data inconsistency
- BMI auto-calculation
- Personalized sleep health tips
- Clean and professional interface

---
## 📸 Screenshots

### Home Page
![Home Page](screenshots/home.png)

### Diagnosis Form
![Form Page](screenshots/form.png)

### Prediction Result
![Result Page](screenshots/result.png)

## ▶️ How to Run the Project

```bash
pip install -r requirements.txt
python Model_new.py
python app.py
