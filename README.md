# Klasifikasi Rekomendasi Tanaman Menggunakan Random Forest Berbasis Website

Aplikasi web (Flask) yang merekomendasikan tanaman berdasarkan kondisi tanah dan cuaca.
Dataset: https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset

## Cara menjalankan
1. `pip install -r requirements.txt`
2. `python eda.py`     (opsional: analisis data eksploratif, grafik di folder eda_output/)
3. `python train.py`   (membuat model.pkl, metrics.json, dan grafik evaluasi)
4. `python app.py`     lalu buka http://127.0.0.1:5000

## Struktur
- `eda.py`        analisis data eksploratif (statistik, outlier, korelasi, grafik)
- `train.py`      training, perbandingan 4 algoritma (5-fold CV), evaluasi, simpan model
- `app.py`        Flask: validasi input, prediksi top-3, riwayat (SQLite)
- `templates/`    index (prediksi), riwayat, evaluasi
- `static/`       CSS dan grafik evaluasi
- `model.pkl`     model Random Forest terlatih

## Fitur
- 7 input: N, P, K, suhu, kelembapan, pH, curah hujan (validasi kosong, bukan angka, dan di luar rentang data latih)
- Tiga tanaman teratas beserta persentase keyakinan
- Riwayat prediksi tersimpan di SQLite (`riwayat.db`)
- Halaman evaluasi: perbandingan algoritma, feature importance, confusion matrix

## Deploy ke Render (opsional)
- Build Command : `pip install -r requirements.txt && python train.py`
- Start Command : `gunicorn app:app`
(`train.py` dijalankan saat build agar model.pkl cocok dengan versi scikit-learn di server.)
