"""Konfigurasi visual, tata letak, dan teks untuk GuardFarm AI (2-Model: FNN + XGBoost)."""

# ---------------------------------------------------------
# 1. IDENTITAS APLIKASI & PENGEMBANG
# ---------------------------------------------------------
APP_TITLE = "GuardFarm AI"
APP_SUBTITLE = "Sistem Deteksi Dini Risiko Penyakit Tanaman Berbasis Deep Learning & Gradient Boosting"
PAGE_TITLE = "GuardFarm AI — Prediksi Risiko Penyakit Tanaman"
PAGE_ICON = ":material/shield:"

AUTHOR_NAME = "Zulfikar Muhammad Asagaf"
AUTHOR_NIM = "202510370110267"
DATASET_NAME = "Modern Agriculture AI Crop Production (2020–2050)"
DATASET_URL = "https://www.kaggle.com/datasets/abdulmaliklodhra/ai-powered-agriculture-the-future-crop-production"
GITHUB_URL = "https://github.com/zulfikarsagaf-arch/guardfarm-ai"

# ---------------------------------------------------------
# 2. HERO BANNER & AKSEN WARNA (SERBA BIRU)
# ---------------------------------------------------------
HERO_GRADIENT_START = "#0F172A"
HERO_GRADIENT_MID = "#1E3A8A"
HERO_GRADIENT_END = "#2563EB"
HERO_TEXT_COLOR = "#FFFFFF"
HERO_SUBTITLE_COLOR = "#DBEAFE"

# Tombol utama: Default Hitam -> Hover Biru
BTN_BG_DEFAULT = "#000000"
BTN_TEXT_DEFAULT = "#FFFFFF"
BTN_BG_HOVER = "#2563EB"
BTN_TEXT_HOVER = "#FFFFFF"
BTN_BG_ACTIVE = "#1D4ED8"

# Palet grafik serba biru (4 tingkat kontras)
BLUE_DARK = "#0F172A"
BLUE_DEEP = "#1E3A8A"
COLOR_PRIMARY = "#1D4ED8"
COLOR_SECONDARY = "#0EA5E9"
COLOR_TERTIARY = "#60A5FA"
COLOR_LIGHT = "#93C5FD"

# Warna aksen kartu prediksi side-by-side (nuansa biru seragam)
CARD_ACCENT_XGB = "#1E3A8A"
CARD_ACCENT_FNN = "#0284C7"
CARD_ACCENT_ENS = "#2563EB"

# ---------------------------------------------------------
# 3. TATA LETAK (UBAH DI SINI TANPA SENTUH app.py)
# ---------------------------------------------------------
FORM_COLUMN_ORDER = "num_left"  # "num_left" | "cat_left"
FORM_COLUMN_RATIO = (1.65, 1.0)
CHART_SIDE = "left"             # "left" | "right"
CHART_TABLE_RATIO = (1.35, 1.0)
BUTTON_ALIGN = "left"          # "left" | "center" | "right"
BUTTON_FULL_WIDTH = False
BUTTON_LABEL = "Prediksi Risiko Sekarang"
MAX_HISTORY = 10

# ---------------------------------------------------------
# 4. LABEL FITUR, PARAMETER & REKOMENDASI TINDAKAN
# ---------------------------------------------------------
FEATURE_LABELS = {
    "climate_stress_index": "Indeks Tekanan Iklim",
    "ai_adoption_score": "Skor Adopsi AI (0–100)",
    "iot_sensor_density_per_ha": "Kepadatan Sensor IoT (per ha)",
    "soil_moisture_percent": "Kelembapan Tanah (%)",
    "year": "Tahun Proyeksi",
    "annual_rainfall_mm": "Curah Hujan Tahunan (mm)",
    "avg_temperature_c": "Suhu Rata-Rata (°C)",
    "ai_system_used": "Sistem AI yang Digunakan",
}

PARAM_LABELS = {
    "hidden_layer_sizes": "Arsitektur Hidden Layer",
    "alpha": "Regularisasi L2 (alpha)",
    "learning_rate_init": "Learning Rate Awal",
    "activation": "Fungsi Aktivasi",
    "solver": "Optimizer",
    "max_depth": "Kedalaman Maksimal (max_depth)",
    "learning_rate": "Learning Rate (eta)",
    "subsample": "Subsample Baris Data",
    "colsample_bytree": "Subsample Fitur per Pohon",
    "reg_lambda": "Regularisasi L2 (reg_lambda)",
    "best_iteration": "Best Iteration (Early Stopping)",
    "strategy": "Strategi Ensemble",
}

CLASS_DESCRIPTIONS = {
    "Rendah": "Kondisi iklim dan lahan relatif stabil dengan potensi serangan penyakit tanaman rendah.",
    "Sedang": "Terdapat indikator tekanan iklim atau kelembapan yang mulai perlu dipantau rutin.",
    "Tinggi": "Kombinasi parameter lingkungan mengindikasikan kerentanan tinggi terhadap penyakit tanaman.",
}

CLASS_RECOMMENDATIONS = {
    "Rendah": (
        "Pertahankan jadwal pemantauan rutin mingguan dan kalibrasi sensor IoT secara berkala. "
        "Lanjutkan rotasi tanaman serta drainase standar untuk menjaga stabilitas ekosistem lahan."
    ),
    "Sedang": (
        "Tingkatkan frekuensi inspeksi visual pada blok lahan dengan fluktuasi kelembapan tinggi. "
        "Siapkan rencana pencegahan biologis atau fungisida preventif bila curah hujan maupun suhu meningkat."
    ),
    "Tinggi": (
        "Lakukan inspeksi lapangan segera dan isolasi area yang mulai menunjukkan gejala awal. "
        "Optimalkan sistem irigasi/drainase dan prioritaskan intervensi pengendalian penyakit terpadu."
    ),
}

MODEL_SUMMARY_NOTES = {
    "Feedforward Neural Network": (
        "Jaringan saraf tiruan (MLPClassifier) dengan aktivasi ReLU, optimizer Adam, "
        "regularisasi L2 (alpha), dan early stopping berbasis skor validasi."
    ),
    "XGBoost": (
        "Gradient boosting berbasis pohon keputusan berurutan (tree_method='hist') dengan "
        "multi-class log loss, subsample/colsample, regularisasi L2, dan early stopping."
    ),
    "Ensemble (FNN + XGBoost)": (
        "Soft Voting 50% probabilitas FNN + 50% probabilitas XGBoost yang skor evaluasinya "
        "juga telah dihitung secara langsung pada data uji 15%."
    ),
}