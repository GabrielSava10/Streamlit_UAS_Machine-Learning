# Proyek UAS Pembelajaran Mesin — Kelompok Kelp01 (VARK)

Aplikasi Streamlit ini memuat dua model *machine learning* terlatih menggunakan framework **VARK** (64 indikator biner dari 16 skenario):
1. **Tab Klasifikasi**: Memprediksi kategori preferensi belajar (`Visual`, `Aural`, `Read/Write`, `Kinesthetic`, atau `Seri`) menggunakan `Model_klasifikasi.joblib` (Support Vector Machine).
2. **Tab Regresi**: Memprediksi nilai IPK numerik (`0.00 – 4.00`) menggunakan `Model_regresi.joblib` (Random Forest Regressor).

## Cara Menjalankan Secara Lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Berkas Utama
- `Notebook_A_Klasifikasi.ipynb` & `Dataset_klasifikasi.csv` & `Model_klasifikasi.joblib`
- `Notebook_B_Regresi_IPK.ipynb` & `Dataset_regresi.csv` & `Model_regresi.joblib`
- `app.py`, `requirements.txt`, `README.md`
- `Laporan_UAS.pdf` & `anggota_dan_tautan.txt`
