"""GuardFarm AI — Dashboard Prediksi Risiko Penyakit Tanaman (2-Model: FNN + XGBoost)."""

from datetime import datetime
from pathlib import Path
from typing import Callable

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from xgboost import XGBClassifier

import ui_config as ui

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"

FNN_NAME = "Feedforward Neural Network"
XGB_NAME = "XGBoost"
ENS_NAME = "Ensemble (FNN + XGBoost)"
REQUIRED_FILES = ["preprocessor.pkl", "fnn_model.pkl", "xgb_model.json", "meta.pkl"]

st.set_page_config(
    page_title=ui.PAGE_TITLE,
    page_icon=ui.PAGE_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_custom_css() -> None:
    """Injeksi gaya minimal yang aman untuk tema Terang & Gelap."""
    st.html(
        f"""
        <style>
        .gf-hero {{
            background: linear-gradient(
                135deg,
                {ui.HERO_GRADIENT_START} 0%,
                {ui.HERO_GRADIENT_MID} 55%,
                {ui.HERO_GRADIENT_END} 100%
            );
            color: {ui.HERO_TEXT_COLOR};
            padding: 1.5rem 1.85rem;
            border-radius: 0.9rem;
            margin-bottom: 1rem;
        }}
        .gf-hero h1 {{
            margin: 0 0 0.35rem 0;
            font-size: 1.85rem;
            font-weight: 700;
            color: {ui.HERO_TEXT_COLOR};
            letter-spacing: -0.02em;
        }}
        .gf-hero p {{
            margin: 0;
            font-size: 0.96rem;
            color: {ui.HERO_SUBTITLE_COLOR};
        }}
        .gf-badge {{
            display: inline-block;
            background: rgba(255, 255, 255, 0.16);
            color: #FFFFFF;
            font-size: 0.78rem;
            font-weight: 600;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            margin-bottom: 0.55rem;
            border: 1px solid rgba(255, 255, 255, 0.28);
        }}
        .gf-pred-card {{
            border-radius: 0.75rem;
            padding: 1rem 1.15rem;
            background: rgba(37, 99, 235, 0.06);
            border: 1px solid rgba(37, 99, 235, 0.24);
            margin-bottom: 0.45rem;
        }}
        .gf-pred-card-title {{
            font-size: 0.85rem;
            font-weight: 600;
            opacity: 0.82;
            margin-bottom: 0.35rem;
        }}
        .gf-pred-card-label {{
            font-size: 1.45rem;
            font-weight: 700;
            margin-bottom: 0.2rem;
            letter-spacing: -0.01em;
        }}
        .gf-pred-card-conf {{
            font-size: 0.9rem;
            opacity: 0.9;
        }}
        .gf-callout {{
            border-left: 4px solid {ui.COLOR_PRIMARY};
            background: rgba(29, 78, 216, 0.07);
            border-radius: 0 0.65rem 0.65rem 0;
            padding: 0.95rem 1.15rem;
            margin: 0.75rem 0 1rem 0;
            font-size: 0.94rem;
            line-height: 1.55;
        }}
        .stButton > button[kind="primary"],
        .stFormSubmitButton > button[kind="primary"] {{
            background-color: {ui.BTN_BG_DEFAULT} !important;
            color: {ui.BTN_TEXT_DEFAULT} !important;
            border: 1px solid {ui.BTN_BG_DEFAULT} !important;
            font-weight: 600 !important;
            transition: background-color 0.2s ease, border-color 0.2s ease;
        }}
        .stButton > button[kind="primary"]:hover,
        .stFormSubmitButton > button[kind="primary"]:hover {{
            background-color: {ui.BTN_BG_HOVER} !important;
            color: {ui.BTN_TEXT_HOVER} !important;
            border-color: {ui.BTN_BG_HOVER} !important;
        }}
        .stButton > button[kind="primary"]:active,
        .stFormSubmitButton > button[kind="primary"]:active {{
            background-color: {ui.BTN_BG_ACTIVE} !important;
            border-color: {ui.BTN_BG_ACTIVE} !important;
        }}
        </style>
        """
    )


def get_model_sizes_mb() -> dict[str, float]:
    """Hitung ukuran file artefak model secara dinamis dari disk."""
    sizes: dict[str, float] = {}
    for fname in REQUIRED_FILES:
        fp = MODEL_DIR / fname
        sizes[fname] = fp.stat().st_size / (1024 * 1024) if fp.exists() else 0.0
    return sizes


def short_model_label(name: str) -> str:
    if name == FNN_NAME:
        return "FNN"
    if name == ENS_NAME:
        return "Ensemble"
    return name


@st.cache_resource(show_spinner="Memuat model FNN & XGBoost...")
def load_artifacts():
    """Muat artefak model & metadata dari folder src/model/."""
    missing = [f for f in REQUIRED_FILES if not (MODEL_DIR / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"File model belum lengkap di `{MODEL_DIR}`: {', '.join(missing)}. "
            "Ekstrak `guardfarm_model_2models.zip` ke folder `src/model/`."
        )
    preprocessor = joblib.load(MODEL_DIR / "preprocessor.pkl")
    fnn_model = joblib.load(MODEL_DIR / "fnn_model.pkl")
    xgb_model = XGBClassifier()
    xgb_model.load_model(str(MODEL_DIR / "xgb_model.json"))
    meta = joblib.load(MODEL_DIR / "meta.pkl")
    return preprocessor, fnn_model, xgb_model, meta


def render_chart_and_table(
    chart_fn: Callable[[], None],
    table_fn: Callable[[], None],
) -> None:
    """Tampilkan grafik dan tabel berdampingan sesuai konfigurasi ui_config."""
    left_r, right_r = ui.CHART_TABLE_RATIO
    if ui.CHART_SIDE == "left":
        col_chart, col_table = st.columns([left_r, right_r], gap="medium")
    else:
        col_table, col_chart = st.columns([right_r, left_r], gap="medium")
    with col_chart:
        chart_fn()
    with col_table:
        table_fn()


def predict_all_models(
    raw_input: dict,
    preprocessor,
    fnn_model,
    xgb_model,
    all_features: list[str],
) -> dict[str, np.ndarray]:
    """Hitung probabilitas 3 kelas sekaligus untuk XGBoost, FNN, dan Ensemble."""
    row_df = pd.DataFrame([raw_input])[all_features]
    X_proc = preprocessor.transform(row_df).astype(np.float32)
    fnn_prob = fnn_model.predict_proba(X_proc)[0]
    xgb_prob = xgb_model.predict_proba(X_proc)[0]
    ens_prob = 0.5 * fnn_prob + 0.5 * xgb_prob
    return {
        XGB_NAME: xgb_prob,
        FNN_NAME: fnn_prob,
        ENS_NAME: ens_prob,
    }


def make_cm_chart(cm_list: list[list[int]], class_names: list[str], title: str) -> alt.Chart:
    """Buat heatmap Confusion Matrix interaktif bernuansa biru dengan Altair."""
    arr = np.array(cm_list, dtype=int)
    row_sums = np.where(arr.sum(axis=1, keepdims=True) == 0, 1, arr.sum(axis=1, keepdims=True))
    rows = []
    for i, actual in enumerate(class_names):
        for j, pred in enumerate(class_names):
            cnt = int(arr[i, j])
            pct = float(arr[i, j] / row_sums[i, 0] * 100.0)
            rows.append(
                {
                    "Aktual": actual,
                    "Prediksi": pred,
                    "Jumlah": cnt,
                    "Persen": round(pct, 2),
                    "LabelText": f"{cnt:,} ({pct:.1f}%)",
                }
            )
    cm_df = pd.DataFrame(rows)
    max_val = max(int(arr.max()), 1)

    base = alt.Chart(cm_df).encode(
        x=alt.X("Prediksi:N", sort=class_names, title="Prediksi", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Aktual:N", sort=class_names, title="Aktual"),
    )
    heatmap = base.mark_rect(cornerRadius=4).encode(
        color=alt.Color(
            "Jumlah:Q",
            scale=alt.Scale(range=["#EFF6FF", "#93C5FD", "#2563EB", "#1E3A8A"], domain=[0, max_val]),
            legend=None,
        ),
        tooltip=[
            alt.Tooltip("Aktual:N", title="Kelas Aktual"),
            alt.Tooltip("Prediksi:N", title="Kelas Prediksi"),
            alt.Tooltip("Jumlah:Q", title="Jumlah Sampel", format=","),
            alt.Tooltip("Persen:Q", title="Persen per Baris (%)", format=".2f"),
        ],
    )
    text = base.mark_text(fontSize=12, fontWeight="bold").encode(
        text="LabelText:N",
        color=alt.condition(
            alt.datum.Jumlah > max_val * 0.52,
            alt.value("#FFFFFF"),
            alt.value("#0F172A"),
        ),
    )
    return (heatmap + text).properties(title=title, height=270)


def render_sidebar(meta: dict, sizes: dict[str, float]) -> None:
    best_name = meta["best_model_name"]
    total_model_mb = sizes["xgb_model.json"] + sizes["fnn_model.pkl"]
    with st.sidebar:
        st.markdown(f"### :material/shield: {ui.APP_TITLE}")
        st.caption("Klasifikasi 3 kelas risiko penyakit tanaman berbasis FNN & XGBoost.")
        st.divider()

        st.markdown("**Status Artefak Model**")
        st.caption(
            f"- **XGBoost:** `{sizes['xgb_model.json']:.2f} MB` (`.json`)\n"
            f"- **FNN (MLP):** `{sizes['fnn_model.pkl']:.2f} MB` (`.pkl`)\n"
            f"- **Total Bobot:** `{total_model_mb:.2f} MB`\n"
            f"- **Model Terbaik:** {short_model_label(best_name)}"
        )
        st.divider()

        st.markdown("**Pengaturan Tema (Light / Dark)**")
        st.info(
            "Klik menu **`⋮`** di pojok kanan atas → **Settings** → pilih **Light** atau **Dark** "
            "agar seluruh tampilan, tabel, dan grafik Altair otomatis menyesuaikan.",
            icon=":material/contrast:",
        )
        st.divider()

        st.markdown("**Pengembang & Tautan**")
        st.caption(
            f"**{ui.AUTHOR_NAME}** (`{ui.AUTHOR_NIM}`)\n\n"
            f"[Dataset Kaggle]({ui.DATASET_URL}) • [GitHub Repo]({ui.GITHUB_URL})"
        )


def render_hero_and_kpis(meta: dict, sizes: dict[str, float]) -> None:
    best_name = meta["best_model_name"]
    best_short = short_model_label(best_name)
    best_f1 = meta["models"][best_name]["test_metrics"]["f1_macro"] * 100.0
    n_rows = meta["dataset_info"]["total_rows"]
    n_feat = len(meta["all_features"])

    xgb_rec = meta["models"][XGB_NAME]
    xgb_f1_tuned = xgb_rec["test_metrics"]["f1_macro"] * 100.0
    xgb_f1_base = xgb_rec["baseline_metrics"]["f1_macro"] * 100.0
    tuning_delta = xgb_f1_tuned - xgb_f1_base

    xgb_mb = sizes["xgb_model.json"]
    fnn_mb = sizes["fnn_model.pkl"]
    total_mb = xgb_mb + fnn_mb

    st.html(
        f"""
        <div class="gf-hero">
            <span class="gf-badge">2-Model AI: FNN &amp; XGBoost &bull; Ensemble Teruji &bull; {n_rows:,} Baris</span>
            <h1>{ui.APP_TITLE}</h1>
            <p>{ui.APP_SUBTITLE} — Model terbaik saat ini: <strong>{best_name}</strong> (Macro F1 {best_f1:.2f}%).</p>
        </div>
        """
    )

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        st.metric(
            label="DATA BERSIH",
            value=f"{n_rows:,}",
            delta=f"{n_feat} fitur input aktif",
            delta_color="off",
            border=True,
        )
    with k2:
        st.metric(
            label="MODEL TERBAIK",
            value=best_short,
            delta=f"Macro F1 {best_f1:.2f}%",
            delta_color="off",
            border=True,
        )
    with k3:
        st.metric(
            label="EFEK TUNING XGB",
            value=f"{tuning_delta:+.2f}%",
            delta="Selisih Macro F1 Tuned vs Baseline",
            delta_color="off",
            border=True,
        )
    with k4:
        st.metric(
            label="UKURAN MODEL",
            value=f"{total_mb:.2f} MB",
            delta=f"XGB {xgb_mb:.2f} MB + FNN {fnn_mb:.2f} MB",
            delta_color="off",
            border=True,
        )


def render_prediction_card(title: str, pred_label: str, confidence: float, accent: str) -> None:
    st.html(
        f"""
        <div class="gf-pred-card" style="border-top: 4px solid {accent};">
            <div class="gf-pred-card-title">{title}</div>
            <div class="gf-pred-card-label">{pred_label}</div>
            <div class="gf-pred-card-conf">Confidence: <strong>{confidence:.2f}%</strong></div>
        </div>
        """
    )
    st.progress(
        min(max(confidence / 100.0, 0.0), 1.0),
        text=f"Keyakinan Kelas {pred_label}: {confidence:.1f}%",
    )


def render_tab_prediction(preprocessor, fnn_model, xgb_model, meta: dict) -> None:
    num_cols: list[str] = meta["num_cols"]
    num_stats: dict = meta["num_stats"]
    cat_classes: list[str] = meta["cat_classes"]
    class_names: list[str] = meta["class_names"]
    all_features: list[str] = meta["all_features"]
    thresholds: dict = meta["thresholds"]

    st.session_state.setdefault("pred_history", [])

    st.subheader("Simulasi Prediksi Risiko Penyakit Tanaman", anchor=False)
    st.caption(
        "Masukkan kondisi iklim, kepadatan sensor IoT, dan sistem AI lahan pertanian. "
        "Nilai awal otomatis terisi menggunakan median dataset."
    )

    with st.form("prediction_form", border=True):
        ratio = ui.FORM_COLUMN_RATIO
        if ui.FORM_COLUMN_ORDER == "num_left":
            col_num, col_opt = st.columns(list(ratio), gap="large")
        else:
            col_opt, col_num = st.columns([ratio[1], ratio[0]], gap="large")

        user_values: dict = {}
        with col_num:
            st.markdown("**Parameter Lingkungan & Sensor**")
            sub_l, sub_r = st.columns(2, gap="medium")
            for idx, col in enumerate(num_cols):
                stats = num_stats[col]
                min_v, max_v, med_v = float(stats["min"]), float(stats["max"]), float(stats["median"])
                label = ui.FEATURE_LABELS.get(col, col)
                target_col = sub_l if idx % 2 == 0 else sub_r
                with target_col:
                    if col == "year":
                        user_values[col] = int(
                            st.number_input(
                                label,
                                min_value=int(min_v),
                                max_value=int(max_v),
                                value=int(round(med_v)),
                                step=1,
                            )
                        )
                    else:
                        step_v = 0.1 if (max_v - min_v) <= 200 else 1.0
                        user_values[col] = float(
                            st.number_input(
                                label,
                                min_value=round(min_v, 2),
                                max_value=round(max_v, 2),
                                value=round(med_v, 2),
                                step=step_v,
                                format="%.2f",
                            )
                        )

        with col_opt:
            st.markdown("**Konfigurasi AI & Informasi Simulasi**")
            user_values["ai_system_used"] = st.selectbox(
                ui.FEATURE_LABELS["ai_system_used"],
                options=cat_classes,
                index=0,
            )
            st.caption(
                "Saat tombol ditekan, sistem menjalankan **XGBoost (Tuned)**, "
                "**Feedforward NN (FNN)**, dan **Ensemble Soft Voting 50/50** secara "
                "berdampingan (*side-by-side*)."
            )
            st.caption(
                f"Ambang skor risiko: Rendah (< {thresholds['low_max']:.0f}), "
                f"Sedang ({thresholds['low_max']:.0f}–{thresholds['mid_max']:.0f}), "
                f"Tinggi (> {thresholds['mid_max']:.0f})."
            )

        btn_width = "stretch" if ui.BUTTON_FULL_WIDTH else "content"
        with st.container(horizontal=True, horizontal_alignment=ui.BUTTON_ALIGN):
            submitted = st.form_submit_button(
                ui.BUTTON_LABEL,
                type="primary",
                icon=":material/rocket_launch:",
                width=btn_width,
            )

    if submitted:
        probs_map = predict_all_models(user_values, preprocessor, fnn_model, xgb_model, all_features)
        results_map = {}
        for m_name, p_vec in probs_map.items():
            idx_max = int(np.argmax(p_vec))
            results_map[m_name] = {
                "label": class_names[idx_max],
                "confidence": float(p_vec[idx_max] * 100.0),
                "probs": [float(v * 100.0) for v in p_vec],
            }

        now_str = datetime.now().strftime("%H:%M:%S")
        st.session_state["last_pred"] = {
            "timestamp": now_str,
            "inputs": dict(user_values),
            "results": results_map,
        }

        hist_entry = {
            "Waktu": now_str,
            "Sistem AI": user_values["ai_system_used"],
            "Iklim": round(user_values["climate_stress_index"], 2),
            "Kelembapan (%)": round(user_values["soil_moisture_percent"], 2),
            "Hujan (mm)": round(user_values["annual_rainfall_mm"], 1),
            "Suhu (°C)": round(user_values["avg_temperature_c"], 2),
            "XGBoost": f"{results_map[XGB_NAME]['label']} ({results_map[XGB_NAME]['confidence']:.1f}%)",
            "FNN": f"{results_map[FNN_NAME]['label']} ({results_map[FNN_NAME]['confidence']:.1f}%)",
            "Ensemble": f"{results_map[ENS_NAME]['label']} ({results_map[ENS_NAME]['confidence']:.1f}%)",
        }
        st.session_state["pred_history"].insert(0, hist_entry)
        st.session_state["pred_history"] = st.session_state["pred_history"][: ui.MAX_HISTORY]

    last = st.session_state.get("last_pred")
    if last:
        st.subheader("Hasil Prediksi Berdampingan (Side-by-Side)", anchor=False)
        c_xgb, c_fnn, c_ens = st.columns(3, gap="medium")
        with c_xgb:
            r = last["results"][XGB_NAME]
            render_prediction_card("XGBoost (Tuned) — Terbaik", r["label"], r["confidence"], ui.CARD_ACCENT_XGB)
        with c_fnn:
            r = last["results"][FNN_NAME]
            render_prediction_card("Feedforward NN (FNN)", r["label"], r["confidence"], ui.CARD_ACCENT_FNN)
        with c_ens:
            r = last["results"][ENS_NAME]
            render_prediction_card("Ensemble (Soft Voting 50/50)", r["label"], r["confidence"], ui.CARD_ACCENT_ENS)

        ens_tm = meta["models"][ENS_NAME]["test_metrics"]
        st.caption(
            f"Catatan: Skor evaluasi **Ensemble (Soft Voting 50/50)** telah dihitung pada data uji 15% "
            f"(Accuracy **{ens_tm['accuracy']*100:.2f}%**, Macro F1 **{ens_tm['f1_macro']*100:.2f}%**)."
        )

        prob_long_rows = []
        prob_wide_rows = []
        for m_name in [XGB_NAME, FNN_NAME, ENS_NAME]:
            p_vals = last["results"][m_name]["probs"]
            s_name = short_model_label(m_name)
            row_w = {"Model": s_name}
            for cls, val in zip(class_names, p_vals):
                prob_long_rows.append({"Model": s_name, "Kelas": cls, "Probabilitas": round(val, 2)})
                row_w[f"{cls} (%)"] = round(val, 2)
            prob_wide_rows.append(row_w)

        prob_long_df = pd.DataFrame(prob_long_rows)
        prob_wide_df = pd.DataFrame(prob_wide_rows)

        def _draw_prob_chart() -> None:
            st.markdown("**Distribusi Probabilitas per Model (%)**")
            chart = (
                alt.Chart(prob_long_df)
                .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                .encode(
                    x=alt.X("Model:N", sort=["XGBoost", "FNN", "Ensemble"], axis=alt.Axis(labelAngle=0), title=None),
                    xOffset=alt.XOffset("Kelas:N", sort=class_names),
                    y=alt.Y("Probabilitas:Q", scale=alt.Scale(domain=[0, 100]), title="Probabilitas (%)"),
                    color=alt.Color(
                        "Kelas:N",
                        sort=class_names,
                        scale=alt.Scale(
                            domain=class_names,
                            range=[ui.COLOR_LIGHT, ui.COLOR_SECONDARY, ui.BLUE_DEEP],
                        ),
                        legend=alt.Legend(orient="bottom", title="Kelas Risiko"),
                    ),
                    tooltip=[
                        alt.Tooltip("Model:N"),
                        alt.Tooltip("Kelas:N"),
                        alt.Tooltip("Probabilitas:Q", title="Probabilitas (%)", format=".2f"),
                    ],
                )
                .properties(height=275)
            )
            st.altair_chart(chart, width="stretch", theme="streamlit")

        def _draw_prob_table() -> None:
            st.markdown("**Tabel Persentase Probabilitas**")
            col_cfg = {f"{cls} (%)": st.column_config.NumberColumn(format="%.2f%%") for cls in class_names}
            st.dataframe(prob_wide_df, hide_index=True, width="stretch", column_config=col_cfg)
            primary_cls = last["results"][XGB_NAME]["label"]
            st.caption(f"Interpretasi (**XGBoost → {primary_cls}**): {ui.CLASS_DESCRIPTIONS.get(primary_cls, '')}")

        render_chart_and_table(_draw_prob_chart, _draw_prob_table)

        rec_cls = last["results"][XGB_NAME]["label"]
        st.html(
            f"""
            <div class="gf-callout">
                <strong>Rekomendasi Awal (Risiko {rec_cls}):</strong> {ui.CLASS_RECOMMENDATIONS.get(rec_cls, '')}
            </div>
            """
        )

        export_row = {"timestamp": last["timestamp"], **last["inputs"]}
        for m_short, m_full in [("xgb", XGB_NAME), ("fnn", FNN_NAME), ("ensemble", ENS_NAME)]:
            r = last["results"][m_full]
            export_row[f"{m_short}_pred"] = r["label"]
            export_row[f"{m_short}_confidence_pct"] = round(r["confidence"], 2)
            for cls, val in zip(class_names, r["probs"]):
                export_row[f"{m_short}_prob_{cls.lower()}_pct"] = round(val, 2)
        csv_bytes = pd.DataFrame([export_row]).to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Unduh Hasil Prediksi Terakhir (CSV)",
            data=csv_bytes,
            file_name=f"guardfarm_prediksi_{last['timestamp'].replace(':', '')}.csv",
            mime="text/csv",
            icon=":material/download:",
        )
    else:
        st.info(
            "Klik tombol **Prediksi Risiko Sekarang** untuk menampilkan perbandingan "
            "**XGBoost**, **FNN**, dan **Ensemble** secara berdampingan beserta grafik probabilitas.",
            icon=":material/info:",
        )

    st.divider()
    hist_list = st.session_state.get("pred_history", [])
    h_head, h_btn1, h_btn2 = st.columns([3.2, 1.0, 1.0], vertical_alignment="center")
    with h_head:
        st.subheader(f"Riwayat Simulasi Terakhir (Maks. {ui.MAX_HISTORY} Percobaan)", anchor=False)
    with h_btn1:
        if hist_list:
            hist_csv = pd.DataFrame(hist_list).to_csv(index=False).encode("utf-8")
            st.download_button(
                "Unduh Riwayat",
                data=hist_csv,
                file_name="guardfarm_riwayat_simulasi.csv",
                mime="text/csv",
                icon=":material/download:",
                width="stretch",
            )
    with h_btn2:
        if hist_list and st.button("Hapus Riwayat", icon=":material/delete:", width="stretch"):
            st.session_state["pred_history"] = []
            st.rerun()

    if hist_list:
        st.dataframe(pd.DataFrame(hist_list), hide_index=True, width="stretch")
    else:
        st.caption("Belum ada riwayat simulasi pada sesi ini.")


def render_tab_evaluation(meta: dict, sizes: dict[str, float]) -> None:
    models_meta: dict = meta["models"]
    class_names: list[str] = meta["class_names"]

    st.subheader("Evaluasi & Perbandingan Model (Data Uji 15%)", anchor=False)

    eval_rows = []
    chart_long_rows = []
    model_order = [
        "FNN (Baseline)",
        "FNN (Tuned)",
        "XGBoost (Baseline)",
        "XGBoost (Tuned)",
        "Ensemble (Soft Voting)",
    ]
    entries = [
        ("FNN (Baseline)", models_meta[FNN_NAME]["baseline_metrics"], None),
        ("FNN (Tuned)", models_meta[FNN_NAME]["test_metrics"], models_meta[FNN_NAME]["train_seconds"]),
        ("XGBoost (Baseline)", models_meta[XGB_NAME]["baseline_metrics"], None),
        ("XGBoost (Tuned)", models_meta[XGB_NAME]["test_metrics"], models_meta[XGB_NAME]["train_seconds"]),
        ("Ensemble (Soft Voting)", models_meta[ENS_NAME]["test_metrics"], 0.0),
    ]
    for label, metrics, secs in entries:
        if not metrics:
            continue
        acc = metrics["accuracy"] * 100.0
        prec = metrics["precision_macro"] * 100.0
        rec = metrics["recall_macro"] * 100.0
        f1 = metrics["f1_macro"] * 100.0
        eval_rows.append(
            {
                "Model": label,
                "Accuracy (%)": round(acc, 2),
                "Macro Precision (%)": round(prec, 2),
                "Macro Recall (%)": round(rec, 2),
                "Macro F1 (%)": round(f1, 2),
                "Waktu Latih (dtk)": round(float(secs), 2) if secs is not None else None,
            }
        )
        for met_name, met_val in [
            ("Accuracy", acc),
            ("Macro Precision", prec),
            ("Macro Recall", rec),
            ("Macro F1", f1),
        ]:
            chart_long_rows.append({"Model": label, "Metrik": met_name, "Skor": round(met_val, 2)})

    comp_df = pd.DataFrame(eval_rows)
    st.dataframe(
        comp_df,
        hide_index=True,
        width="stretch",
        column_config={
            "Accuracy (%)": st.column_config.NumberColumn(format="%.2f%%"),
            "Macro Precision (%)": st.column_config.NumberColumn(format="%.2f%%"),
            "Macro Recall (%)": st.column_config.NumberColumn(format="%.2f%%"),
            "Macro F1 (%)": st.column_config.NumberColumn(format="%.2f%%"),
            "Waktu Latih (dtk)": st.column_config.NumberColumn(format="%.2f"),
        },
    )

    st.markdown("**Grafik Interaktif Perbandingan Metrik (Skala 0–100%, Grouped)**")
    chart_df = pd.DataFrame(chart_long_rows)
    metric_chart = (
        alt.Chart(chart_df)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("Model:N", sort=model_order, axis=alt.Axis(labelAngle=0), title=None),
            xOffset=alt.XOffset(
                "Metrik:N",
                sort=["Accuracy", "Macro Precision", "Macro Recall", "Macro F1"],
            ),
            y=alt.Y("Skor:Q", scale=alt.Scale(domain=[0, 100]), title="Skor (%)"),
            color=alt.Color(
                "Metrik:N",
                sort=["Accuracy", "Macro Precision", "Macro Recall", "Macro F1"],
                scale=alt.Scale(range=[ui.BLUE_DARK, ui.COLOR_PRIMARY, ui.COLOR_SECONDARY, ui.COLOR_LIGHT]),
                legend=alt.Legend(orient="bottom", title=None),
            ),
            tooltip=[
                alt.Tooltip("Model:N"),
                alt.Tooltip("Metrik:N"),
                alt.Tooltip("Skor:Q", title="Skor (%)", format=".2f"),
            ],
        )
        .properties(height=310)
    )
    st.altair_chart(metric_chart, width="stretch", theme="streamlit")

    xgb_tm = models_meta[XGB_NAME]["test_metrics"]
    xgb_sec = float(models_meta[XGB_NAME]["train_seconds"] or 1.0)
    fnn_sec = float(models_meta[FNN_NAME]["train_seconds"] or 1.0)
    speedup = fnn_sec / xgb_sec if xgb_sec > 0 else 1.0
    st.caption(
        f"Untuk klasifikasi **3 kelas**, tebakan acak hanya bernilai **33,33%**. "
        f"XGBoost (Tuned) unggul pada Accuracy (**{xgb_tm['accuracy']*100:.2f}%**) dan "
        f"Macro F1 (**{xgb_tm['f1_macro']*100:.2f}%**) dengan waktu latih **{speedup:.2f}× lebih cepat** dari FNN."
    )

    st.divider()
    fnn_curve = models_meta[FNN_NAME].get("curve") or {}
    xgb_curve = models_meta[XGB_NAME].get("curve") or {}
    fnn_iters = len(fnn_curve.get("train_loss", []))
    xgb_best_round = models_meta[XGB_NAME]["tuned_params"].get(
        "best_iteration", len(xgb_curve.get("val_loss", []))
    )

    a1, a2, a3, a4 = st.columns(4, gap="medium")
    a1.metric("UKURAN XGBOOST", f"{sizes['xgb_model.json']:.2f} MB", delta="Format .json", delta_color="off", border=True)
    a2.metric("UKURAN FNN (MLP)", f"{sizes['fnn_model.pkl']:.2f} MB", delta="Terkompresi joblib", delta_color="off", border=True)
    a3.metric("ITERASI BERJALAN (FNN)", f"{fnn_iters} iterasi", delta="EarlyStopping aktif", delta_color="off", border=True)
    a4.metric("BEST ROUND (XGBOOST)", f"{xgb_best_round} round", delta="EarlyStopping aktif", delta_color="off", border=True)

    p_col1, p_col2 = st.columns(2, gap="medium")
    with p_col1:
        with st.expander("Hyperparameter Terbaik — XGBoost", expanded=False):
            x_rows = [
                {"Parameter": ui.PARAM_LABELS.get(k, k), "Nilai Terbaik": str(v)}
                for k, v in models_meta[XGB_NAME]["tuned_params"].items()
            ]
            st.dataframe(pd.DataFrame(x_rows), hide_index=True, width="stretch")
    with p_col2:
        with st.expander("Hyperparameter Terbaik — Feedforward NN (FNN)", expanded=False):
            f_rows = [
                {"Parameter": ui.PARAM_LABELS.get(k, k), "Nilai Terbaik": str(v)}
                for k, v in models_meta[FNN_NAME]["tuned_params"].items()
            ]
            st.dataframe(pd.DataFrame(f_rows), hide_index=True, width="stretch")

    st.subheader("Confusion Matrix 3×3 pada Data Uji (Test Set)", anchor=False)
    cm1, cm2 = st.columns(2, gap="medium")
    with cm1:
        st.altair_chart(
            make_cm_chart(models_meta[XGB_NAME]["cm"], class_names, "XGBoost (Tuned)"),
            width="stretch",
            theme="streamlit",
        )
    with cm2:
        st.altair_chart(
            make_cm_chart(models_meta[FNN_NAME]["cm"], class_names, "Feedforward Neural Network (Tuned)"),
            width="stretch",
            theme="streamlit",
        )
    st.caption(
        "Diagonal utama (kiri-atas ke kanan-bawah) menunjukkan prediksi benar untuk kelas "
        "**Rendah**, **Sedang**, dan **Tinggi**. Arahkan kursor ke tiap sel untuk melihat persentase per baris."
    )

    with st.expander("Confusion Matrix Ensemble & Classification Report per Kelas", expanded=False):
        st.altair_chart(
            make_cm_chart(models_meta[ENS_NAME]["cm"], class_names, "Ensemble (Soft Voting 50/50)"),
            width="stretch",
            theme="streamlit",
        )
        sel_rep = st.segmented_control(
            "Pilih model untuk melihat Classification Report",
            options=[XGB_NAME, FNN_NAME, ENS_NAME],
            default=XGB_NAME,
            selection_mode="single",
        ) or XGB_NAME
        rep_rows = []
        for cls in class_names:
            cr = models_meta[sel_rep]["report"].get(cls, {})
            rep_rows.append(
                {
                    "Kelas": cls,
                    "Precision (%)": round(float(cr.get("precision", 0.0)) * 100.0, 2),
                    "Recall (%)": round(float(cr.get("recall", 0.0)) * 100.0, 2),
                    "F1-Score (%)": round(float(cr.get("f1-score", 0.0)) * 100.0, 2),
                    "Support": int(cr.get("support", 0)),
                }
            )
        st.dataframe(
            pd.DataFrame(rep_rows),
            hide_index=True,
            width="stretch",
            column_config={
                "Precision (%)": st.column_config.NumberColumn(format="%.2f%%"),
                "Recall (%)": st.column_config.NumberColumn(format="%.2f%%"),
                "F1-Score (%)": st.column_config.NumberColumn(format="%.2f%%"),
            },
        )

    st.subheader("Kurva Pelatihan (Train vs Validation)", anchor=False)
    kc1, kc2 = st.columns(2, gap="medium")
    with kc1:
        if xgb_curve.get("train_loss") and xgb_curve.get("val_loss"):
            n_r = len(xgb_curve["train_loss"])
            x_df = pd.DataFrame(
                {
                    "Round": list(range(1, n_r + 1)) * 2,
                    "LogLoss": xgb_curve["train_loss"] + xgb_curve["val_loss"],
                    "Subset": ["Train Log Loss"] * n_r + ["Validation Log Loss"] * n_r,
                }
            )
            xgb_line = (
                alt.Chart(x_df)
                .mark_line(strokeWidth=2.2)
                .encode(
                    x=alt.X("Round:Q", title="Boosting Round"),
                    y=alt.Y("LogLoss:Q", scale=alt.Scale(zero=False), title="Multi-Class Log Loss"),
                    color=alt.Color(
                        "Subset:N",
                        scale=alt.Scale(range=[ui.BLUE_DEEP, ui.COLOR_SECONDARY]),
                        legend=alt.Legend(orient="bottom", title=None),
                    ),
                    tooltip=["Round:Q", "Subset:N", alt.Tooltip("LogLoss:Q", title="Log Loss", format=".4f")],
                )
                .properties(title="XGBoost — Train vs Validation Log Loss", height=270)
            )
            st.altair_chart(xgb_line, width="stretch", theme="streamlit")
    with kc2:
        if fnn_curve.get("train_loss"):
            f_loss = fnn_curve["train_loss"]
            f_df = pd.DataFrame({"Iterasi": range(1, len(f_loss) + 1), "TrainLoss": f_loss})
            fnn_line = (
                alt.Chart(f_df)
                .mark_line(strokeWidth=2.2, color=ui.COLOR_PRIMARY)
                .encode(
                    x=alt.X("Iterasi:Q", title="Iterasi"),
                    y=alt.Y("TrainLoss:Q", scale=alt.Scale(zero=False), title="Loss"),
                    tooltip=["Iterasi:Q", alt.Tooltip("TrainLoss:Q", title="Train Loss", format=".4f")],
                )
                .properties(title="FNN — Training Loss per Iterasi", height=270)
            )
            st.altair_chart(fnn_line, width="stretch", theme="streamlit")

    if fnn_curve.get("val_acc"):
        with st.expander("Lihat Kurva Validation Accuracy FNN per Iterasi", expanded=False):
            va_scores = [v * 100.0 for v in fnn_curve["val_acc"]]
            va_df = pd.DataFrame({"Iterasi": range(1, len(va_scores) + 1), "ValidationAcc": va_scores})
            va_line = (
                alt.Chart(va_df)
                .mark_line(strokeWidth=2.2, color=ui.COLOR_SECONDARY)
                .encode(
                    x=alt.X("Iterasi:Q", title="Iterasi"),
                    y=alt.Y("ValidationAcc:Q", scale=alt.Scale(zero=False), title="Validation Accuracy (%)"),
                    tooltip=["Iterasi:Q", alt.Tooltip("ValidationAcc:Q", title="Val Accuracy (%)", format=".2f")],
                )
                .properties(height=230)
            )
            st.altair_chart(va_line, width="stretch", theme="streamlit")

    st.caption(
        "Jika kurva **Train** dan **Validation** pada XGBoost bergerak berdekatan dan berhenti otomatis lewat "
        "*early stopping*, berarti model konvergen stabil tanpa *overfitting* parah."
    )


def render_tab_insights(meta: dict) -> None:
    models_meta: dict = meta["models"]
    ds_info = meta["dataset_info"]
    split = meta["split_sizes"]
    class_counts: dict = meta["class_counts"]
    thresholds = meta["thresholds"]

    st.subheader("Faktor Paling Berpengaruh (Feature Importance)", anchor=False)
    fi_model = st.segmented_control(
        "Pilih sumber Feature Importance",
        options=[XGB_NAME, FNN_NAME],
        default=XGB_NAME,
        selection_mode="single",
    ) or XGB_NAME

    fi_raw = models_meta[fi_model].get("feature_importances") or {}
    total_fi = sum(max(float(v), 0.0) for v in fi_raw.values()) or 1.0
    fi_df = (
        pd.DataFrame(
            [
                {
                    "Fitur": ui.FEATURE_LABELS.get(k, k),
                    "KolomAsli": k,
                    "Kontribusi": round((max(float(v), 0.0) / total_fi) * 100.0, 2),
                }
                for k, v in fi_raw.items()
            ]
        )
        .sort_values("Kontribusi", ascending=False)
        .reset_index(drop=True)
    )

    def _draw_fi_chart() -> None:
        title = "Kontribusi Fitur (XGBoost)" if fi_model == XGB_NAME else "Permutation Importance (FNN)"
        chart = (
            alt.Chart(fi_df)
            .mark_bar(color=ui.COLOR_PRIMARY, cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
            .encode(
                y=alt.Y("Fitur:N", sort="-x", title=None),
                x=alt.X("Kontribusi:Q", title="Kontribusi Relatif (%)"),
                tooltip=[
                    alt.Tooltip("Fitur:N"),
                    alt.Tooltip("KolomAsli:N", title="Kolom CSV"),
                    alt.Tooltip("Kontribusi:Q", title="Kontribusi (%)", format=".2f"),
                ],
            )
            .properties(title=title, height=280)
        )
        st.altair_chart(chart, width="stretch", theme="streamlit")

    def _draw_fi_table() -> None:
        show_df = fi_df[["Fitur", "Kontribusi"]].rename(columns={"Kontribusi": "Kontribusi (%)"})
        st.dataframe(
            show_df,
            hide_index=True,
            width="stretch",
            column_config={
                "Kontribusi (%)": st.column_config.NumberColumn(format="%.2f%%"),
            },
        )
        st.caption(
            "Metode XGBoost mengukur kontribusi pemisahan fitur pada pohon keputusan; "
            "metode FNN menggunakan *permutation importance* pada sampel validasi."
        )

    render_chart_and_table(_draw_fi_chart, _draw_fi_table)

    st.divider()
    st.subheader("Ringkasan Dataset & Pencegahan Data Leakage", anchor=False)
    d1, d2, d3, d4 = st.columns(4, gap="medium")
    d1.metric("BARIS BERSIH", f"{ds_info['total_rows']:,}", delta="Syarat min. 20.000", delta_color="off", border=True)
    d2.metric("KOLOM AWAL", f"{ds_info['total_cols']}", delta=f"Duplikat: {ds_info['duplicates']}", delta_color="off", border=True)
    d3.metric("FITUR INPUT", f"{len(meta['all_features'])}", delta="7 numerik + 1 kategorikal", delta_color="off", border=True)
    d4.metric(
        "TRAIN SPLIT",
        f"{split['train']:,}",
        delta=f"Val: {split['val']:,} | Test: {split['test']:,}",
        delta_color="off",
        border=True,
    )

    cls_summary = " | ".join(f"{k} = {v:,}" for k, v in class_counts.items())
    missing_info = ds_info.get("missing_before") or "Tidak ada"
    st.markdown(
        f"- **Sumber Dataset:** [{ui.DATASET_NAME}]({ui.DATASET_URL})\n"
        f"- **Target (`disease_risk_score`):** Dikelompokkan menjadi 3 kelas: "
        f"`Rendah` (< {thresholds['low_max']:.0f}), "
        f"`Sedang` ({thresholds['low_max']:.0f}–{thresholds['mid_max']:.0f}), "
        f"`Tinggi` (> {thresholds['mid_max']:.0f}).\n"
        f"- **Distribusi Kelas Keseluruhan:** {cls_summary}\n"
        f"- **Missing Value Sebelum Imputasi:** `{missing_info}` (nilai kosong pada fitur kategorikal diimputasi dengan `'None'`).\n"
        f"- **Pencegahan Data Leakage:** Stratified split 70/15/15 dilakukan **di awal sebelum preprocessing**; "
        f"`StandardScaler` & `OneHotEncoder` di-*fit* **hanya pada data latih (`X_train`)**, dan hanya 8 fitur terpilih yang masuk ke model.\n"
        f"- **Strategi Peningkatan Akurasi:** *Hyperparameter tuning* untuk FNN & XGBoost berbasis *Validation Macro F1*, "
        f"*early stopping*, regularisasi L2, dan *Soft Voting Ensemble* 50/50 yang dievaluasi pada data uji."
    )

    total_cls = sum(class_counts.values()) or 1
    cls_df = pd.DataFrame(
        [
            {"Kelas": k, "Jumlah": int(v), "Persentase": round(v / total_cls * 100.0, 2)}
            for k, v in class_counts.items()
        ]
    )

    def _draw_cls_chart() -> None:
        c_chart = (
            alt.Chart(cls_df)
            .mark_bar(color=ui.COLOR_SECONDARY, cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("Kelas:N", sort=list(class_counts.keys()), axis=alt.Axis(labelAngle=0), title=None),
                y=alt.Y("Persentase:Q", scale=alt.Scale(domain=[0, 100]), title="Persentase (%)"),
                tooltip=[
                    "Kelas:N",
                    alt.Tooltip("Jumlah:Q", format=","),
                    alt.Tooltip("Persentase:Q", title="Persentase (%)", format=".2f"),
                ],
            )
            .properties(title="Distribusi Kelas Target (%)", height=230)
        )
        st.altair_chart(c_chart, width="stretch", theme="streamlit")

    def _draw_cls_table() -> None:
        st.dataframe(
            cls_df.rename(columns={"Kelas": "Kelas Risiko", "Persentase": "Persentase (%)"}),
            hide_index=True,
            width="stretch",
            column_config={"Persentase (%)": st.column_config.NumberColumn(format="%.2f%%")},
        )
        split_total = split["total"] or 1
        split_df = pd.DataFrame(
            [
                {"Subset": "Train", "Jumlah": split["train"], "Porsi (%)": round(split["train"] / split_total * 100, 2)},
                {"Subset": "Validation", "Jumlah": split["val"], "Porsi (%)": round(split["val"] / split_total * 100, 2)},
                {"Subset": "Test", "Jumlah": split["test"], "Porsi (%)": round(split["test"] / split_total * 100, 2)},
            ]
        )
        st.dataframe(
            split_df,
            hide_index=True,
            width="stretch",
            column_config={"Porsi (%)": st.column_config.NumberColumn(format="%.2f%%")},
        )

    render_chart_and_table(_draw_cls_chart, _draw_cls_table)

    ens_f1 = models_meta[ENS_NAME]["test_metrics"]["f1_macro"] * 100.0
    xgb_f1 = models_meta[XGB_NAME]["test_metrics"]["f1_macro"] * 100.0
    with st.expander("Checklist Poin 4 Modul (Pengembangan AI Web Kreatif)", expanded=True):
        st.markdown(
            "- **4a. Desain UI/UX Menarik & Responsif:** Tema **Light / Dark Mode** bawaan Streamlit (`⋮ → Settings → Theme`), "
            "sidebar ringkas, hero banner gradien biru, 4 kartu KPI utama, form input terkelompok, 3 kartu prediksi berdampingan, "
            "grafik interaktif Altair serba biru, kotak rekomendasi tindakan, tombol **Unduh CSV**, dan tabel **Riwayat 10 Simulasi**.\n"
            f"- **4b. Peningkatan Akurasi & Validasi:** *Hyperparameter tuning* pada FNN dan XGBoost, *early stopping*, "
            f"preprocessing anti-*data leakage* (`StandardScaler` + `OneHotEncoder` *fit* hanya di `X_train`), "
            f"serta **Ensemble Soft Voting (FNN + XGBoost)** yang skor ujinya dihitung penuh "
            f"(Macro F1 **{ens_f1:.2f}%**, XGBoost **{xgb_f1:.2f}%**)."
        )

    with st.expander("Statistik Fitur Numerik", expanded=False):
        stats_rows = [
            {
                "Fitur": ui.FEATURE_LABELS.get(col, col),
                "Min": round(v["min"], 2),
                "Median": round(v["median"], 2),
                "Mean": round(v["mean"], 2),
                "Std": round(v["std"], 2),
                "Max": round(v["max"], 2),
            }
            for col, v in meta["num_stats"].items()
        ]
        st.dataframe(pd.DataFrame(stats_rows), hide_index=True, width="stretch")

    with st.expander("Contoh 50 Baris Data", expanded=False):
        st.dataframe(pd.DataFrame(meta["sample_rows"]), hide_index=True, width="stretch")

    st.divider()
    st.subheader("Info Model, Pengembang & Versi Library", anchor=False)
    i1, i2 = st.columns(2, gap="medium")
    with i1:
        with st.container(border=True):
            st.markdown("**Arsitektur & Identitas Pengembang**")
            for m_name in [XGB_NAME, FNN_NAME, ENS_NAME]:
                st.caption(f"**{m_name}:** {ui.MODEL_SUMMARY_NOTES.get(m_name, '')}")
            st.markdown(
                f"- **Nama:** {ui.AUTHOR_NAME}\n"
                f"- **NIM:** {ui.AUTHOR_NIM}\n"
                f"- **GitHub:** [{ui.GITHUB_URL}]({ui.GITHUB_URL})"
            )
    with i2:
        with st.container(border=True):
            st.markdown("**Versi Library Pelatihan (Colab)**")
            vers = meta.get("library_versions", {})
            if vers:
                st.dataframe(
                    pd.DataFrame([{"Library": k, "Versi": v} for k, v in vers.items()]),
                    hide_index=True,
                    width="stretch",
                )


def main() -> None:
    inject_custom_css()
    try:
        preprocessor, fnn_model, xgb_model, meta = load_artifacts()
    except Exception as exc:
        st.error(f"Gagal memuat artefak model: {exc}", icon=":material/error:")
        st.stop()

    sizes = get_model_sizes_mb()
    render_sidebar(meta, sizes)
    render_hero_and_kpis(meta, sizes)

    tab_pred, tab_eval, tab_insights = st.tabs(
        [
            ":material/bolt: Simulasi Prediksi (Prediction)",
            ":material/leaderboard: Perbandingan Model (Evaluation)",
            ":material/travel_explore: Faktor Penentu & Info Data (Insights)",
        ]
    )
    with tab_pred:
        render_tab_prediction(preprocessor, fnn_model, xgb_model, meta)
    with tab_eval:
        render_tab_evaluation(meta, sizes)
    with tab_insights:
        render_tab_insights(meta)


if __name__ == "__main__":
    main()