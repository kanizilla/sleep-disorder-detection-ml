import pandas as pd
import joblib

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

print("🔹 Loading dataset...")
df = pd.read_csv("Sleep_health_and_lifestyle_dataset.csv")

# 🔹 Split BP column if exists
if "Blood Pressure" in df.columns:
    df[['Systolic BP','Diastolic BP']] = df['Blood Pressure'].str.split('/', expand=True)
    df['Systolic BP'] = df['Systolic BP'].astype(int)
    df['Diastolic BP'] = df['Diastolic BP'].astype(int)

# 🔹 Drop unused columns
df = df.drop(columns=['Person ID','Blood Pressure'], errors='ignore')

# 🔹 Encode categorical columns
encoders = {}
for col in ['Gender','Occupation','BMI Category','Sleep Disorder']:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le
    joblib.dump(le, f"{col}_encoder.pkl")

# 🔹 Feature selection (FINAL – 12 features)
X = df[[
    'Gender',
    'Age',
    'Occupation',
    'Sleep Duration',
    'Physical Activity Level',
    'Stress Level',
    'BMI Category',
    'Heart Rate',
    'Systolic BP',
    'Diastolic BP',
    'Daily Steps',
    
]]

y = df['Sleep Disorder']

# 🔹 Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
joblib.dump(scaler, "scaler.pkl")

# 🔹 Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# 🔹 Model
model = RandomForestClassifier(n_estimators=150, random_state=42)
model.fit(X_train, y_train)

# 🔹 Accuracy
train_acc = accuracy_score(y_train, model.predict(X_train))
test_acc = accuracy_score(y_test, model.predict(X_test))

print("✅ Train Accuracy:", train_acc)
print("✅ Test Accuracy:", test_acc)

joblib.dump(model, "best_model.pkl")
print("💾 Model saved as best_model.pkl")
