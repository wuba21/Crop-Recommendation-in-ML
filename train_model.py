import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

# =========================
# 1. LOAD DATASET
# =========================
df = pd.read_csv("Crop_recommendation.csv")

print("Dataset Shape:", df.shape)
print(df.head())

# =========================
# 2. SPLIT FEATURES & TARGET
# =========================
X = df.drop("label", axis=1)
y = df["label"]

# =========================
# 3. TRAIN / TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =========================
# 4. FEATURE SCALING
# =========================
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =========================
# 5. MODEL TRAINING
# =========================
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train_scaled, y_train)

# =========================
# 6. PREDICTION & EVALUATION
# =========================
y_pred = model.predict(X_test_scaled)

accuracy = accuracy_score(y_test, y_pred)

print("\n=========================")
print("Model Accuracy:", accuracy)
print("=========================\n")

# =========================
# 7. SAVE MODEL & SCALER
# =========================
joblib.dump(model, "crop_model.pkl")
joblib.dump(scaler, "crop_scaler.pkl")

print("Model saved successfully!")
print("Files created:")
print("- crop_model.pkl")
print("- crop_scaler.pkl")