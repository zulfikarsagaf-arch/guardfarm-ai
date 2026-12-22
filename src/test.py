"""Pengujian cepat artefak model & pipeline inferensi GuardFarm AI (FNN + XGBoost)."""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from xgboost import XGBClassifier

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src" if (ROOT_DIR / "src").exists() else ROOT_DIR
MODEL_DIR = SRC_DIR / "model"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def check_library_versions(expected: dict[str, str]) -> None:
    print("=== 1. Cek Versi Library ===")
    current = {
        "scikit-learn": sklearn.__version__,
        "xgboost": xgb.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "joblib": joblib.__version__,
    }
    for lib, cur_ver in current.items():
        exp_ver = expected.get(lib, "-")
        status = "OK" if cur_ver == exp_ver else "BEDA"
        print(f"  [{status:4s}] {lib:14s}: lokal={cur_ver} | colab={exp_ver}")


def load_artifacts():
    print("\n=== 2. Cek & Muat File Model ===")
    required = ["preprocessor.pkl", "fnn_model.pkl", "xgb_model.json", "meta.pkl"]
    missing = [name for name in required if not (MODEL_DIR / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"File belum lengkap di {MODEL_DIR}: {', '.join(missing)}"
        )

    for name in required:
        size_mb = (MODEL_DIR / name).stat().st_size / (1024 * 1024)
        print(f"  [OK  ] {name:18s} ({size_mb:.2f} MB)")

    preprocessor = joblib.load(MODEL_DIR / "preprocessor.pkl")
    fnn_model = joblib.load(MODEL_DIR / "fnn_model.pkl")
    xgb_model = XGBClassifier()
    xgb_model.load_model(str(MODEL_DIR / "xgb_model.json"))
    meta = joblib.load(MODEL_DIR / "meta.pkl")
    return preprocessor, fnn_model, xgb_model, meta


def test_predictions(preprocessor, fnn_model, xgb_model, meta: dict) -> None:
    print("\n=== 3. Uji Inferensi (Median & Batch Sampel) ===")
    all_features = meta["all_features"]
    class_names = meta["class_names"]
    num_stats = meta["num_stats"]
    cat_classes = meta["cat_classes"]

    # Uji 1 input berbasis nilai median dataset
    median_input = {
        col: float(num_stats[col]["median"]) for col in meta["num_cols"]
    }
    median_input["ai_system_used"] = cat_classes[0]
    df_med = pd.DataFrame([median_input])[all_features]
    X_med = preprocessor.transform(df_med).astype(np.float32)

    fnn_p = fnn_model.predict_proba(X_med)[0]
    xgb_p = xgb_model.predict_proba(X_med)[0]
    ens_p = 0.5 * fnn_p + 0.5 * xgb_p

    for label, probs in [
        ("FNN", fnn_p),
        ("XGBoost", xgb_p),
        ("Ensemble 50/50", ens_p),
    ]:
        assert probs.shape == (len(class_names),), f"Shape {label} salah: {probs.shape}"
        assert np.isfinite(probs).all(), f"Ada nilai NaN/Inf pada output {label}"
        assert np.isclose(probs.sum(), 1.0, atol=1e-4), f"Total probabilitas {label} != 1"
        pred_cls = class_names[int(np.argmax(probs))]
        conf = float(np.max(probs) * 100.0)
        print(
            f"  [OK  ] {label:15s} -> {pred_cls:6s} ({conf:5.2f}%) "
            f"| probs={np.round(probs * 100, 2).tolist()}"
        )

    # Uji batch 50 baris sampel dari meta.pkl
    sample_rows = meta.get("sample_rows", [])
    if sample_rows:
        df_batch = pd.DataFrame(sample_rows)[all_features]
        X_batch = preprocessor.transform(df_batch).astype(np.float32)
        b_fnn = fnn_model.predict_proba(X_batch)
        b_xgb = xgb_model.predict_proba(X_batch)
        assert b_fnn.shape == (len(df_batch), len(class_names))
        assert b_xgb.shape == (len(df_batch), len(class_names))
        assert np.isfinite(b_fnn).all() and np.isfinite(b_xgb).all()
        print(f"  [OK  ] Uji batch {len(df_batch)} sampel dari meta.pkl berhasil.")


def test_metadata_and_ui_config(meta: dict) -> None:
    print("\n=== 4. Ringkasan Metrik meta.pkl ===")
    for name, rec in meta["models"].items():
        tm = rec["test_metrics"]
        print(
            f"  - {name:26s} | Acc: {tm['accuracy']*100:.2f}% | "
            f"Macro F1: {tm['f1_macro']*100:.2f}%"
        )
    print(f"  Model terbaik: {meta['best_model_name']}")

    print("\n=== 5. Cek Import ui_config.py ===")
    import ui_config as ui  # noqa: F401
    print(
        f"  [OK  ] ui_config.py termuat "
        f"(APP_TITLE={ui.APP_TITLE!r}, DEFAULT_PRED_MODEL={ui.DEFAULT_PRED_MODEL!r})"
    )


def main() -> None:
    preprocessor, fnn_model, xgb_model, meta = load_artifacts()
    check_library_versions(meta.get("library_versions", {}))
    test_predictions(preprocessor, fnn_model, xgb_model, meta)
    test_metadata_and_ui_config(meta)
    print("\nSEMUA PENGUJIAN SELESAI TANPA ERROR.")


if __name__ == "__main__":
    main()