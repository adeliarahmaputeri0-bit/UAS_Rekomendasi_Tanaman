"""Analisis Data Eksploratif (EDA) - Crop Recommendation Dataset.

Jalankan: python eda.py
Output : ringkasan di terminal + grafik di folder eda_output/
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
LABEL = {
    "N": "Nitrogen (N)", "P": "Fosfor (P)", "K": "Kalium (K)", "temperature": "Suhu (C)",
    "humidity": "Kelembapan (%)", "ph": "pH tanah", "rainfall": "Curah hujan (mm)",
}
GREEN = "#2f6b3a"
OUT = "eda_output"
os.makedirs(OUT, exist_ok=True)

df = pd.read_csv("Crop_recommendation.csv")

# 1) Gambaran umum data
print("=== 1. Gambaran umum ===")
print("Bentuk data     :", df.shape)
print("Data kosong     :", int(df.isna().sum().sum()))
print("Data duplikat   :", int(df.duplicated().sum()))
print("Jumlah tanaman  :", df["label"].nunique())
print("Data per tanaman:", sorted(df["label"].value_counts().unique().tolist()))

# 2) Statistik deskriptif
print("\n=== 2. Statistik deskriptif ===")
print(df[FEATURES].describe().round(2).T[["mean", "std", "min", "50%", "max"]])
print("\nKemiringan (skewness):")
print(df[FEATURES].skew().round(2).to_string())

# 3) Outlier dengan aturan IQR
print("\n=== 3. Outlier (aturan 1,5 x IQR) ===")
for f in FEATURES:
    q1, q3 = df[f].quantile([0.25, 0.75])
    iqr = q3 - q1
    mask = (df[f] < q1 - 1.5 * iqr) | (df[f] > q3 + 1.5 * iqr)
    asal = df.loc[mask, "label"].value_counts().head(3).to_dict()
    print(f"{f:12s}: {int(mask.sum()):4d} data  | asal terbanyak: {asal}")

# 4) Korelasi
corr = df[FEATURES].corr()
print("\n=== 4. Korelasi antar fitur ===")
print(corr.round(2))

# 5) Rata-rata per tanaman
mean_crop = df.groupby("label")[FEATURES].mean()
print("\n=== 5. Tanaman dengan nilai rata-rata tertinggi / terendah ===")
for f in FEATURES:
    print(f"{f:12s}: tertinggi {mean_crop[f].idxmax()} ({mean_crop[f].max():.1f}) | "
          f"terendah {mean_crop[f].idxmin()} ({mean_crop[f].min():.1f})")

# ---- Grafik ----
fig, axes = plt.subplots(2, 4, figsize=(11, 5))
for ax, f in zip(axes.ravel(), FEATURES):
    ax.hist(df[f], bins=25, color=GREEN, edgecolor="white")
    ax.set_title(LABEL[f], fontsize=10)
    ax.tick_params(labelsize=8)
axes.ravel()[-1].axis("off")
fig.suptitle("Distribusi tiap fitur", fontsize=12)
plt.tight_layout()
plt.savefig(f"{OUT}/histogram.png", dpi=130)
plt.close()

fig, axes = plt.subplots(1, 7, figsize=(12, 3.6))
for ax, f in zip(axes, FEATURES):
    ax.boxplot(df[f], patch_artist=True, boxprops=dict(facecolor="#bcd3b0"),
               medianprops=dict(color="#5b4636"), flierprops=dict(markersize=3))
    ax.set_title(LABEL[f], fontsize=8)
    ax.set_xticks([])
    ax.tick_params(labelsize=7)
fig.suptitle("Boxplot tiap fitur (titik di luar kotak = outlier)", fontsize=11)
plt.tight_layout()
plt.savefig(f"{OUT}/boxplot.png", dpi=130)
plt.close()

fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(corr.values, cmap="Greens", vmin=-1, vmax=1)
ax.set_xticks(range(7))
ax.set_xticklabels(FEATURES, rotation=45, ha="right", fontsize=9)
ax.set_yticks(range(7))
ax.set_yticklabels(FEATURES, fontsize=9)
for i in range(7):
    for j in range(7):
        v = corr.values[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                color="white" if abs(v) > 0.6 else "black")
ax.set_title("Korelasi antar fitur", fontsize=11)
plt.colorbar(im, fraction=0.046)
plt.tight_layout()
plt.savefig(f"{OUT}/korelasi.png", dpi=130)
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(11, 5))
for ax, f, t in zip(axes, ["rainfall", "humidity"],
                    ["Curah hujan rata-rata (mm)", "Kelembapan rata-rata (%)"]):
    s = mean_crop[f].sort_values()
    ax.barh(s.index, s.values, color=GREEN)
    ax.set_title(t, fontsize=10)
    ax.tick_params(labelsize=8)
fig.suptitle("Rata-rata dua fitur terpenting per tanaman", fontsize=11)
plt.tight_layout()
plt.savefig(f"{OUT}/rata_rata_per_tanaman.png", dpi=130)
plt.close()

print(f"\nSelesai. Grafik tersimpan di folder {OUT}/")
