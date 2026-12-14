"""Aplikasi web Rekomendasi Tanaman (Flask + Random Forest).

Jalankan: python app.py  lalu buka http://127.0.0.1:5000
"""
import json
import math
import sqlite3
from datetime import datetime

import joblib
import pandas as pd
from flask import Flask, redirect, render_template, request, url_for

app = Flask(__name__)

bundle = joblib.load("model.pkl")
model = bundle["model"]
FEATURES = bundle["features"]
with open("metrics.json", encoding="utf-8") as f:
    METRICS = json.load(f)
# Rentang dibulatkan keluar (1 desimal) supaya pesan dan petunjuk di form rapi
RANGES = {
    k: [math.floor(lo * 10) / 10, math.ceil(hi * 10) / 10]
    for k, (lo, hi) in METRICS["ranges"].items()
}

# Label field di form: (judul, satuan, contoh nilai)
FIELDS = {
    "N": ("Nitrogen (N)", "kg/ha", 90),
    "P": ("Fosfor (P)", "kg/ha", 42),
    "K": ("Kalium (K)", "kg/ha", 43),
    "temperature": ("Suhu", "°C", 21),
    "humidity": ("Kelembapan udara", "%", 82),
    "ph": ("pH tanah", "", 6.5),
    "rainfall": ("Curah hujan", "mm", 200),
}

# Nama tanaman (label dataset) -> bahasa Indonesia
NAMA_ID = {
    "rice": "Padi", "maize": "Jagung", "chickpea": "Kacang arab",
    "kidneybeans": "Kacang merah", "pigeonpeas": "Kacang gude",
    "mothbeans": "Kacang ngengat", "mungbean": "Kacang hijau",
    "blackgram": "Kacang hitam", "lentil": "Lentil", "pomegranate": "Delima",
    "banana": "Pisang", "mango": "Mangga", "grapes": "Anggur",
    "watermelon": "Semangka", "muskmelon": "Melon", "apple": "Apel",
    "orange": "Jeruk", "papaya": "Pepaya", "coconut": "Kelapa",
    "cotton": "Kapas", "jute": "Rami", "coffee": "Kopi",
}

EMOJI = {
    "rice": "\U0001F33E", "maize": "\U0001F33D", "banana": "\U0001F34C", "mango": "\U0001F96D",
    "grapes": "\U0001F347", "watermelon": "\U0001F349", "muskmelon": "\U0001F348", "apple": "\U0001F34E",
    "orange": "\U0001F34A", "papaya": "\U0001F331", "coconut": "\U0001F965", "coffee": "\u2615",
    "pomegranate": "\U0001F331", "lentil": "\U0001FAD8", "chickpea": "\U0001FAD8",
    "kidneybeans": "\U0001FAD8", "pigeonpeas": "\U0001FAD8", "mothbeans": "\U0001FAD8",
    "mungbean": "\U0001FAD8", "blackgram": "\U0001FAD8", "cotton": "\u2601\uFE0F", "jute": "\U0001F33F",
}

PRESETS = {
    "Padi": {"N": 80, "P": 47, "K": 40, "temperature": 23.7, "humidity": 82.2, "ph": 6.4, "rainfall": 233.1},
    "Anggur": {"N": 24, "P": 133, "K": 201, "temperature": 23, "humidity": 81.7, "ph": 6, "rainfall": 69.5},
    "Kopi": {"N": 103, "P": 29, "K": 30, "temperature": 25.7, "humidity": 57.6, "ph": 6.8, "rainfall": 157.8},
}

DB = "riwayat.db"


def init_db():
    with sqlite3.connect(DB) as con:
        con.execute(
            """CREATE TABLE IF NOT EXISTS riwayat (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                waktu TEXT, input TEXT, hasil TEXT, keyakinan REAL)"""
        )


def simpan(values, hasil, keyakinan):
    with sqlite3.connect(DB) as con:
        con.execute(
            "INSERT INTO riwayat (waktu, input, hasil, keyakinan) VALUES (?,?,?,?)",
            (datetime.now().strftime("%d-%m-%Y %H:%M"), json.dumps(values), hasil, keyakinan),
        )


def validasi(form):
    """Kembalikan (values, errors). Menolak kosong, bukan angka, dan di luar rentang."""
    values, errors = {}, {}
    for key in FEATURES:
        title, unit, _ = FIELDS[key]
        raw = (form.get(key) or "").strip().replace(",", ".")
        if raw == "":
            errors[key] = f"{title} wajib diisi."
            continue
        try:
            num = float(raw)
        except ValueError:
            errors[key] = f"{title} harus berupa angka."
            continue
        lo, hi = RANGES[key]
        if not lo <= num <= hi:
            satuan = f" {unit}" if unit else ""
            errors[key] = f"{title} di luar rentang data latih ({lo:g}–{hi:g}{satuan})."
            continue
        values[key] = num
    return values, errors


@app.route("/", methods=["GET", "POST"])
def index():
    form_values = {k: "" for k in FEATURES}
    result, errors = None, {}
    if request.method == "POST":
        form_values = {k: request.form.get(k, "") for k in FEATURES}
        values, errors = validasi(request.form)
        if not errors:
            row = pd.DataFrame([values], columns=FEATURES)
            proba = model.predict_proba(row)[0]
            top = proba.argsort()[::-1][:3]
            top3 = [
                {
                    "nama": NAMA_ID.get(model.classes_[i], model.classes_[i]),
                    "persen": round(float(proba[i]) * 100, 1),
                    "emoji": EMOJI.get(model.classes_[i], "\U0001F331"),
                }
                for i in top
            ]
            result = {"utama": top3[0], "top3": top3}
            simpan(values, top3[0]["nama"], top3[0]["persen"])
    return render_template(
        "index.html", fields=FIELDS, form_values=form_values,
        errors=errors, result=result, metrics=METRICS, ranges=RANGES, presets=PRESETS,
    )


@app.route("/riwayat")
def riwayat():
    with sqlite3.connect(DB) as con:
        rows = con.execute(
            "SELECT waktu, input, hasil, keyakinan FROM riwayat ORDER BY id DESC LIMIT 50"
        ).fetchall()
    data = [
        {"waktu": w, "input": json.loads(i), "hasil": h, "keyakinan": k}
        for w, i, h, k in rows
    ]
    return render_template("riwayat.html", data=data, fields=FIELDS)


@app.route("/riwayat/hapus", methods=["POST"])
def hapus_riwayat():
    with sqlite3.connect(DB) as con:
        con.execute("DELETE FROM riwayat")
    return redirect(url_for("riwayat"))


@app.route("/evaluasi")
def evaluasi():
    return render_template("evaluasi.html", metrics=METRICS)


init_db()

if __name__ == "__main__":
    app.run(debug=True)
