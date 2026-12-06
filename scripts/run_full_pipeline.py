"""
scripts/run_full_pipeline.py -- Full End-to-End Orchestrator for SRAM Fault Diagnosis.

Executes the complete pipeline:
  Step 1: 45-Corner Dataset Generation (3 Process x 15 V-T = 45 corners, 1,350 rows)
  Step 2: Machine Learning Evaluation (Standard Split + LOCO across 45 corners)
  Step 3: Cross-PVT / Process Statistical Analysis & Development Figures
  Step 4: SHAP Explainability Analysis
Writes the generated dataset, models, and plots under reports/experiments/full_pipeline.
"""

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "reports" / "experiments" / "full_pipeline"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import pandas as pd
from generate_dataset import generate_sram_dataset
from src import ml_pipeline
from src import cross_pvt_analysis
import run_shap_analysis


def main():
    t_start = time.time()
    print("=====================================================================")
    print("SRAM FAULT DIAGNOSIS - FULL 45-CORNER PVT & PROCESS PIPELINE")
    print("=====================================================================")

    # -----------------------------------------------------------------------
    # Step 1: Generate Expanded Dataset
    # -----------------------------------------------------------------------
    print("\n>>> STEP 1: GENERATING 45-CORNER DATASET (1,350 SAMPLES)...")
    dataset_path = OUTPUT_DIR / "sram_fault_dataset.csv"
    df = generate_sram_dataset(output_csv=str(dataset_path), max_workers=8, prune_raw=True)
    print(f"Dataset generation completed: {len(df)} rows generated.")

    # -----------------------------------------------------------------------
    # Step 2: Run Machine Learning Pipeline
    # -----------------------------------------------------------------------
    print("\n>>> STEP 2: RUNNING ML EVALUATION (STANDARD SPLIT & LOCO)...")
    feature_sets = {
        "raw": ml_pipeline.RAW_FEATURES,
        "invariant": ml_pipeline.INVARIANT_FEATURES,
    }

    model_dir = OUTPUT_DIR / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    std_results, std_models = ml_pipeline.run_standard_split_protocol(df, feature_sets)
    loco_results, loco_models = ml_pipeline.run_leave_one_corner_out_protocol(df, feature_sets)

    all_results = std_results + loco_results
    df_res = pd.DataFrame(all_results)
    out_table = OUTPUT_DIR / "comparison_table.csv"
    df_res.to_csv(out_table, index=False)
    print(f"Saved comparison table to {out_table} ({len(df_res)} records)")

    import joblib
    for name, model in {**std_models, **loco_models}.items():
        pkl_path = model_dir / f"{name}.pkl"
        joblib.dump(model, pkl_path)

    # -----------------------------------------------------------------------
    # Step 3: Run Cross-PVT Analysis & Figures
    # -----------------------------------------------------------------------
    print("\n>>> STEP 3: COMPUTING CROSS-PVT & PROCESS STATS AND FIGURES...")
    cross_pvt_analysis.analyze_feature_spread(df, OUTPUT_DIR / "cross_pvt")
    cross_pvt_analysis.plot_loco_comparison(out_table, OUTPUT_DIR / "cross_pvt")

    # -----------------------------------------------------------------------
    # Step 4: Run SHAP Analysis
    # -----------------------------------------------------------------------
    print("\n>>> STEP 4: RUNNING SHAP EXPLAINABILITY ANALYSIS...")
    run_shap_analysis.main(dataset_path=dataset_path, out_dir=OUTPUT_DIR / "shap")

    elapsed = time.time() - t_start
    print(f"\n=====================================================================")
    print(f"PIPELINE COMPLETE IN {elapsed/60:.2f} MINUTES!")
    print(f"=====================================================================")


if __name__ == "__main__":
    main()
