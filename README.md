# 🌾 GuardFarm AI — Klasifikasi Risiko Penyakit Tanaman Pertanian

**GuardFarm AI** adalah aplikasi web berbasis *Deep Learning* dan *Gradient Boosting* pada data tabular (**Feedforward Neural Network** & **XGBoost**) untuk mengklasifikasikan tingkat risiko penyakit tanaman pertanian—**Rendah**, **Sedang**, dan **Tinggi**—berdasarkan kondisi lingkungan lahan dan tingkat pemanfaatan teknologi pertanian.

🔗 **Live Demo:** [guardfarm-ai.streamlit.app](https://guardfarm-ai.streamlit.app/)  
📊 **Dataset Kaggle:** [abdulmaliklodhra/ai-powered-agriculture-the-future-crop-production](https://www.kaggle.com/datasets/abdulmaliklodhra/ai-powered-agriculture-the-future-crop-production)

---

## 📌 Latar Belakang

Perubahan tekanan iklim, kelembapan tanah, dan curah hujan berpengaruh besar terhadap potensi munculnya penyakit tanaman di lahan pertanian. Proyek ini membandingkan dua paradigma model berbeda—jaringan saraf tiruan (**Feedforward Neural Network / `MLPClassifier`**) dan *gradient boosting* berbasis pohon keputusan (**`XGBClassifier`**)—beserta skema gabungan **Ensemble Soft Voting (50% FNN + 50% XGBoost)** untuk membangun sistem prediksi risiko berbasis web yang interaktif dan transparan.

---

## 📊 Sumber & Pembagian Dataset

- **Dataset Utama:** [AI Powered Agriculture: The Future Crop Production (Kaggle)](https://www.kaggle.com/datasets/abdulmaliklodhra/ai-powered-agriculture-the-future-crop-production) oleh `abdulmaliklodhra` (`src/data/modern_agriculture_ai_crop_production_2020_2050 - Salin.csv`).
- **Karakteristik Data:** **75.000 baris**, **36 kolom**, **0 duplikat** (data **tabular sintetis/simulasi** cakupan global periode proyeksi 2020–2050).
- **Penanganan Missing Value:** **14.981** nilai kosong hanya terdapat pada kolom `ai_system_used` (lahan tanpa sistem AI) dan diimputasi menjadi kategori `"None"`, sehingga seluruh 75.000 baris tetap digunakan.
- **Target Klasifikasi (3 Kelas dari `disease_risk_score`):**
  - **Rendah** (`< 27`): **24.842** data (`33,12%`)
  - **Sedang** (`27–37`): **26.157** data (`34,88%`)
  - **Tinggi** (`> 37`): **24.001** data (`32,00%`)
- **Fitur Input (8 fitur bebas *data leakage*):**
  - **Numerik (7):** `climate_stress_index`, `ai_adoption_score`, `iot_sensor_density_per_ha`, `soil_moisture_percent`, `year`, `annual_rainfall_mm`, `avg_temperature_c`
  - **Kategorikal (1):** `ai_system_used` (`AI Disease Detection`, `AI Irrigation Agent`, `Autonomous Farm Agent`, `Basic Analytics`, `Computer Vision`, `None`, `Yield Prediction ML`)
- **Pencegahan *Data Leakage*:**
  - Kolom `record_id`, `disease_risk_score`, `risk_category`, `recommended_action`, `pest_risk_score`, serta seluruh variabel pasca-panen/finansial tidak digunakan sebagai fitur.
  - Pembagian data dilakukan **di awal sebelum preprocessing**; `ColumnTransformer` (`StandardScaler` untuk numerik + `OneHotEncoder(handle_unknown="ignore")` untuk kategorikal) di-*fit* **hanya pada `X_train`**.
- **Pembagian Data (*Stratified Split* 70% / 15% / 15%):**
  - **Data Latih (Train):** 52.500 data (`70%`)
  - **Data Validasi (Validation):** 11.250 data (`15%`)
  - **Data Uji (Test):** 11.250 data (`15%`)

---

## 🧠 Arsitektur Model & Hasil Evaluasi

1. **Feedforward Neural Network (`MLPClassifier`):** Jaringan saraf tiruan dengan aktivasi ReLU, optimizer Adam, regularisasi L2 (`alpha`), dan *early stopping*. Model *baseline* memakai 1 *hidden layer* `(64,)`, lalu di-*tuning* berdasarkan *Validation Macro F1* pada kandidat `(64, 32)`, `(128, 64, 32)`, dan `(128, 64)`.
2. **XGBoost (`XGBClassifier`):** *Gradient boosting* berbasis pohon keputusan berurutan (`tree_method="hist"`, `objective="multi:softprob"`, `eval_metric="mlogloss"`). Model *tuned* dipilih berdasarkan *Validation Macro F1* dari variasi `max_depth` (`4`–`6`), `learning_rate` (`0.03`–`0.05`), `subsample`, `colsample_bytree`, dan `reg_lambda` dengan `early_stopping_rounds=25`.
3. **Ensemble (Soft Voting 50/50):** Bukan file model ke-3 yang dilatih terpisah, melainkan rata-rata probabilitas 50% FNN + 50% XGBoost (`0.5 * P_FNN + 0.5 * P_XGBoost`) yang dihitung pada saat evaluasi data uji maupun inferensi langsung di dashboard.

### Perbandingan Metrik (Data Uji 15%: 11.250 Sampel)

| Model | Test Accuracy | Macro Precision | Macro Recall | Macro F1 | Waktu Latih (dtk) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **FNN (Baseline)** | 51,77% | — | — | — | — |
| **FNN (Tuned)** | 51,36% | **52,23%** | 51,52% | 51,80% | 61,53 |
| **XGBoost (Baseline)** | 51,58% | — | — | — | — |
| **XGBoost (Tuned) — Terbaik** | **51,81%** | 51,95% | **52,07%** | **52,00%** | **27,05** |
| **Ensemble (Soft Voting 50/50)** | 51,58% | 52,13% | 51,79% | 51,94% | 0,00 |

> **Analisis Singkat:** Pada klasifikasi 3 kelas yang relatif seimbang (`33,12%` / `34,88%` / `32,00%`), tebakan acak hanya bernilai sekitar **33,33%**, sehingga akurasi **XGBoost (Tuned)** sebesar **51,81%** unggul **+18,48 poin persentase** di atas *random baseline* dan realistis untuk dataset sintetis dengan tingkat *noise* buatan tinggi. **XGBoost** dipilih sebagai model terbaik karena mencatat *Test Accuracy* (`51,81%`), *Macro Recall* (`52,07%`), dan *Macro F1* (`52,00%`) tertinggi sekaligus waktu latih **2,27× lebih cepat** dari FNN (`27,05` vs `61,53` detik). *FNN (Tuned)* unggul pada *Macro Precision* (`52,23%`), sementara *Ensemble 50/50* (`Macro F1` `51,94%`) berada tepat di antara keduanya karena bobot yang sama besar ikut terpengaruh oleh skor FNN.

*(Catatan: Karena dataset bersifat sintetis/simulasi, hasil model ini ditujukan untuk keperluan pembelajaran dan prototipe, bukan keputusan operasional lahan nyata tanpa validasi data lapangan.)*

---

## ✨ Fitur Aplikasi

- **Hero Banner, 4 Kartu KPI & Tema Ganda:** Menampilkan ringkasan data bersih, model terbaik, efek tuning XGBoost, ukuran total model, sidebar status artefak, serta dukungan **Light / Dark Mode** bawaan Streamlit (`⋮ → Settings → Theme`).
- **Tab 1 — Simulasi Prediksi (`Prediction`):** Form input terkelompok untuk 7 parameter lingkungan/teknologi dan pilihan `ai_system_used`, hasil prediksi *side-by-side* untuk **XGBoost**, **FNN**, dan **Ensemble 50/50** lengkap dengan *progress bar*, grafik probabilitas interaktif Altair bernuansa biru, callout rekomendasi tindakan, tombol **Unduh CSV**, serta **Riwayat 10 Simulasi Terakhir** (unduh & hapus riwayat).
- **Tab 2 — Perbandingan Model (`Evaluation`):** Tabel perbandingan 5 baris (*Baseline*, *Tuned*, dan *Ensemble*), grafik *grouped bar* skala 0–100%, 4 kartu KPI ukuran file & konvergensi *early stopping*, expander *hyperparameter* terbaik, **Confusion Matrix 3×3** interaktif berdampingan, *Classification Report* per kelas, serta kurva pelatihan (*Train vs Validation Log Loss* XGBoost, *Training Loss* & *Validation Accuracy* FNN).
- **Tab 3 — Faktor Penentu & Info Data (`Insights`):** *Feature Importance* interaktif (`XGBoost` & *Permutation Importance* `FNN`), ringkasan dataset & pencegahan *data leakage*, distribusi kelas target & *stratified split* 70/15/15, checklist Poin 4 modul, statistik fitur numerik, 50 contoh baris data, serta info arsitektur dan versi library pelatihan.

---

## 📂 Struktur Repositori

```text
guardfarm-ai/
├── .streamlit/
│   └── config.toml                # Konfigurasi tema Light/Dark & palet warna biru
├── notebooks/
│   └── Train.ipynb                # Notebook Colab training FNN & XGBoost
├── src/
│   ├── data/
│   │   └── modern_agriculture_ai_crop_production_2020_2050 - Salin.csv  # Dataset CSV (~21,4 MiB)
│   ├── model/
│   │   ├── fnn_model.pkl          # Bobot model FNN / MLPClassifier (0,14 MB)
│   │   ├── meta.pkl               # Metadata, metrik evaluasi, kurva & 50 sampel data
│   │   ├── preprocessor.pkl       # ColumnTransformer (StandardScaler + OneHotEncoder)
│   │   └── xgb_model.json         # Bobot model XGBoost (4,91 MB)
│   ├── app.py                     # Aplikasi utama dashboard Streamlit
│   ├── test.py                    # Skrip verifikasi model, versi library & inferensi lokal
│   └── ui_config.py               # Konfigurasi warna, tata letak, label & teks UI
├── .gitignore                     # Daftar file/folder yang diabaikan Git
├── pdm.lock                       # Lockfile dependensi PDM
├── pyproject.toml                 # Konfigurasi proyek & dependensi PDM
├── README.md                      # Dokumentasi proyek
└── requirements.txt               # Dependensi terpin untuk Streamlit Community Cloud
```

*(Catatan: Total ukuran keempat artefak model sekitar **5,06 MB** sehingga tersimpan langsung di repositori tanpa hosting eksternal. Folder lingkungan lokal seperti `.venv/`, `__pycache__/`, dan `.pdm-python` diabaikan melalui `.gitignore`. Aplikasi `src/app.py` tetap dapat berjalan penuh meskipun file CSV di `src/data/` tidak ikut di-upload.)*

---

## 🚀 Cara Menjalankan Secara Lokal

1. **Clone repositori:**
   ```bash
   git clone [https://github.com/zulfikarsagaf-arch/guardfarm-ai.git](https://github.com/zulfikarsagaf-arch/guardfarm-ai.git)
   cd guardfarm-ai
   ```
2. **Install dependensi menggunakan PDM (Python 3.12+ / 3.13):**
   ```bash
   pdm install
   ```
   *(Alternatif tanpa PDM: buat virtual environment Python 3.12+ lalu jalankan `pip install -r requirements.txt`. Versi Python 3.12+ wajib karena `xgboost==3.4.1` tidak mendukung Python 3.11 ke bawah.)*
3. **Uji model & versi library di lokal (opsional):**
   ```bash
   pdm run python src/test.py
   ```
4. **Jalankan aplikasi Streamlit:**
   ```bash
   pdm run streamlit run src/app.py --server.headless false
   ```
   *(Jika memakai `pip`/venv tanpa PDM, jalankan `streamlit run src/app.py`.)*

---

## 👤 Pengembang

**Zulfikar Muhammad Asagaf** (NIM: `202510370110267`)  
Repositori: [github.com/zulfikarsagaf-arch/guardfarm-ai](https://github.com/zulfikarsagaf-arch/guardfarm-ai)