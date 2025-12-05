# master_agent.py
"""
Master AI Pipeline (Dataset → Column Selector → Synthetic Data → Model)
Stable version with model argument fix + dataset normalization.
"""

import os
import json
from pathlib import Path
from typing import Dict, Any
import pandas as pd

# ===== AGENTS =====
from agents.data_agent import DataAgent
from agents.column_selector_agent import analyze_file
from agents.synthetic_data_agent import generate_from_metadata
from agents.model_trainer_core import train_model_on_dataframe


# ---------------------------------------------------------
# Utility: find first CSV
# ---------------------------------------------------------
def find_first_csv(folder: Path) -> Path:
    csvs = list(folder.glob("*.csv"))
    if not csvs:
        raise FileNotFoundError(f"No CSV files found in: {folder}")
    return csvs[0]


# ---------------------------------------------------------
# MAIN PIPELINE
# ---------------------------------------------------------
def run_master_pipeline(
    topic: str,
    n_rows: int = 5000,
    workdir: str = "master_run",
    progress_callback=None
) -> Dict[str, Any]:

    # Safe logger
    def log(msg: str):
        if progress_callback:
            progress_callback(msg)
        else:
            print(msg)

    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)

    log(f"📌 Starting pipeline for: {topic}")

    # ---------------------------------------------------------
    # 1) DATASET AGENT
    # ---------------------------------------------------------
    log("📂 [1/5] Dataset Agent → Searching Kaggle datasets...")

    data_agent = DataAgent()
    datasets = data_agent.search(topic, limit=5)

    if not datasets:
        raise RuntimeError("❌ No dataset found on Kaggle for this topic.")

    chosen = datasets[0]

    log(f"📥 Downloading dataset {chosen.get('ref', chosen.get('title', 'unknown'))}")

    download_root = workdir / "downloads"
    download_root.mkdir(parents=True, exist_ok=True)

    dl_info = data_agent.download_dataset(chosen, str(download_root))

    # ---- FIX: normalize return type ----
    if isinstance(dl_info, dict):
        download_path = dl_info.get("download_path")
    else:
        download_path = dl_info

    if not download_path:
        raise RuntimeError("❌ Dataset Agent returned an invalid download path")

    download_path = Path(download_path)
    csv_path = find_first_csv(download_path)

    log(f"✅ Dataset downloaded: {csv_path.name}")

    # ---------------------------------------------------------
    # 2) COLUMN SELECTOR AGENT
    # ---------------------------------------------------------
    log("🧠 [2/5] Column Selector → Analyzing dataset...")

    selected, rejected, metadata, report_text, target_col = analyze_file(
        str(csv_path),
        keep_fraction=0.60
    )

    col_dir = workdir / "column_selector_output"
    col_dir.mkdir(parents=True, exist_ok=True)
    (col_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))

    log(f"✅ Column Selector → {len(selected)} selected columns (target: {target_col})")

    # ---------------------------------------------------------
    # 3) SYNTHETIC DATA AGENT
    # ---------------------------------------------------------
    log("🧪 [3/5] Synthetic Data Agent → Generating synthetic data...")

    safe_cap = 20000
    if n_rows > safe_cap:
        log(f"⚠️ Synthetic row request {n_rows:,} capped to {safe_cap:,}")
        n_rows = safe_cap

    synth_dir = workdir / "synthetic_data"
    synth_dir.mkdir(parents=True, exist_ok=True)
    synth_csv = synth_dir / "synthetic.csv"

    synthetic_df = generate_from_metadata(
        metadata_path=str(col_dir / "metadata.json"),
        n_rows=n_rows,
        output_csv=str(synth_csv)
    )

    log(f"✅ Synthetic Data Agent → {len(synthetic_df)} rows generated")

    # ---------------------------------------------------------
    # 4) MODEL TRAINER AGENT  (FIXED!)
    # ---------------------------------------------------------
    log("🤖 [4/5] Model Trainer → Training model...")

    train_result = train_model_on_dataframe(
        df=synthetic_df,
        target_column=target_col,
        model="random_forest",      # ⭐ REQUIRED FIX
        save_dir=str(workdir / "models")
    )

    metrics = train_result.get("metrics", {})
    if "accuracy" in metrics:
        log(f"✅ Model Trainer → Accuracy: {metrics['accuracy']:.3f}")
    elif "r2" in metrics:
        log(f"✅ Model Trainer → R² Score: {metrics['r2']:.3f}")
    else:
        log("✅ Model training complete")

    # ---------------------------------------------------------
    # 5) FINAL SUMMARY
    # ---------------------------------------------------------
    summary = {
        "topic": topic,
        "dataset": {
            "csv_path": str(csv_path),
            "raw_dir": str(download_path)
        },
        "column_selector": {
            "target_column": target_col,
            "selected_columns": selected,
            "rejected_columns": rejected
        },
        "synthetic_data": {
            "rows": len(synthetic_df),
            "csv": str(synth_csv)
        },
        "model_training": train_result
    }

    (workdir / "master_summary.json").write_text(json.dumps(summary, indent=2))
    log("🎉 PIPELINE COMPLETE")

    return summary
