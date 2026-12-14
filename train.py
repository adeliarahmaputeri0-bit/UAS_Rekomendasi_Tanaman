"""Training model Rekomendasi Tanaman (Random Forest).

Jalankan: python train.py
Output : model.pkl, metrics.json, static/confusion_matrix.png, static/feature_importance.png
"""
import json
import os

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET = "label"
SEED = 42

os.makedirs("static", exist_ok=True)

df = pd.read_csv("Crop_recommendation.csv")
print("Bentuk data :", df.shape)
print("Missing     :", int(df.isna().sum().sum()))
print("Jumlah kelas:", df[TARGET].nunique())

X, y = df[FEATURES], df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y
)

# 1) Bandingkan beberapa algoritma dengan 5-fold cross-validation (data latih saja)
candidates = {
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=SEED),
    "Decision Tree": DecisionTreeClassifier(random_state=SEED),
    "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier()),
    "Logistic Regression": make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=2000)
    ),
}
comparison = {}
for name, est in candidates.items():
    scores = cross_val_score(est, X_train, y_train, cv=5)
    comparison[name] = {"cv_mean": round(scores.mean(), 4), "cv_std": round(scores.std(), 4)}
    print(f"{name:20s} CV acc = {scores.mean():.4f} (+/- {scores.std():.4f})")

# 2) Model akhir: Random Forest
model = RandomForestClassifier(n_estimators=200, random_state=SEED)
model.fit(X_train, y_train)
pred = model.predict(X_test)
acc = accuracy_score(y_test, pred)
print(f"\nAkurasi data uji: {acc:.4f}")
print(classification_report(y_test, pred))

# 3) Grafik evaluasi
fig, ax = plt.subplots(figsize=(11, 9))
ConfusionMatrixDisplay.from_predictions(
    y_test, pred, ax=ax, xticks_rotation=90, colorbar=False, cmap="Greens"
)
ax.set_title("Confusion Matrix (data uji)")
plt.tight_layout()
plt.savefig("static/confusion_matrix.png", dpi=120)
plt.close()

imp = pd.Series(model.feature_importances_, index=FEATURES).sort_values()
fig, ax = plt.subplots(figsize=(6, 4))
imp.plot.barh(ax=ax, color="#2f6b3a")
ax.set_title("Pentingnya Fitur (Random Forest)")
plt.tight_layout()
plt.savefig("static/feature_importance.png", dpi=120)
plt.close()

# 4) Simpan model + metadata (rentang input dipakai untuk validasi di Flask)
joblib.dump({"model": model, "features": FEATURES}, "model.pkl")
metrics = {
    "accuracy_test": round(acc, 4),
    "comparison": comparison,
    "n_rows": int(len(df)),
    "classes": sorted(df[TARGET].unique().tolist()),
    "ranges": {
        f: [float(df[f].min()), float(df[f].max())] for f in FEATURES
    },
}
with open("metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=2)
print("\nTersimpan: model.pkl, metrics.json, static/*.png")
