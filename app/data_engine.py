"""Cached data, model training/inference, LOCO evaluation, and Tree SHAP helpers."""

from __future__ import annotations

import json
import os
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning, InconsistentVersionWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "sram_fault_dataset.csv"
REPORTS_DIR = PROJECT_ROOT / "reports" / "final_results"
MODELS_DIR = PROJECT_ROOT / "models"
CIRCUITS_DIR = PROJECT_ROOT / "circuits"

BASE_FEATURE_PAIRS = [
    ("i_ddq_uA", "iddq_norm"),
    ("t_write_ps", "t_write_norm"),
    ("dv_bl_strobe_mV", "dv_bl_norm"),
    ("snm_hold_v", "snm_hold_norm"),
    ("snm_read_v", "snm_read_norm"),
]

FLAGS = ["hold_pass", "write_pass", "read_stable_pass", "is_bistable"]
RAW_INPUTS = [r for r, _ in BASE_FEATURE_PAIRS] + ["i_write_peak_mA", "t_sense_ps", "v_bump_mV"] + FLAGS
RAW_FEATURES_DEV = [
    "i_ddq_uA",
    "t_write_ps",
    "i_write_peak_mA",
    "dv_bl_strobe_mV",
    "t_sense_ps",
    "v_bump_mV",
    "hold_pass",
    "write_pass",
    "read_stable_pass",
    "snm_hold_v",
    "snm_read_v",
    "snm_asym_hold_v",
    "snm_asym_read_v",
    "snm_drop_v",
    "is_bistable",
]
RATIO_INPUTS = [n for _, n in BASE_FEATURE_PAIRS] + [
    "read_write_delay_ratio",
    "snm_ratio",
    "dv_bl_vdd_ratio",
] + FLAGS

PAPER_MODELS = [
    "Random Forest",
    "HistGradientBoosting",
    "Decision Tree",
    "Logistic Regression",
]


def _make_paper_classifier(model_name: str):
    if model_name == "Random Forest":
        return RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=1)
    if model_name == "HistGradientBoosting":
        return HistGradientBoostingClassifier(max_iter=100, max_depth=6, random_state=42)
    if model_name == "Decision Tree":
        return DecisionTreeClassifier(max_depth=8, random_state=42)
    if model_name == "Logistic Regression":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))
    raise ValueError(f"Unknown model: {model_name}")


@st.cache_data(show_spinner=False)
def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    return df


@st.cache_data(show_spinner=False)
def load_reports() -> dict[str, Any]:
    reports: dict[str, Any] = {}
    csv_files = {
        "loco_benchmark": "indiacom_table3_loco_benchmark.csv",
        "ablation": "table3_ablation.csv",
        "loso": "table4_loso_generalization.csv",
        "shap": "table5_shap_importance.csv",
        "shap_detailed": "shap_feature_importance.csv",
        "mismatch": "reference_mismatch_sensitivity.csv",
        "joint_holdout": "joint_holdout_experiment_c.csv",
        "spread": "fault_feature_spread.csv",
    }
    for key, fname in csv_files.items():
        path = REPORTS_DIR / fname
        if path.exists():
            reports[key] = pd.read_csv(path)

    timing_path = REPORTS_DIR / "ltspice_timing_pilot.json"
    if timing_path.exists():
        reports["timing"] = json.loads(timing_path.read_text(encoding="utf-8"))
    return reports


@st.cache_data(show_spinner=False)
def get_corner_references() -> dict[str, dict[str, float]]:
    """Recover healthy reference denominators for each of the 45 PVT corners."""
    df = load_dataset()
    refs: dict[str, dict[str, float]] = {}
    for corner_id, grp in df.groupby("corner_id"):
        healthy = grp[grp["fault_class"] == 0].iloc[0]
        corner_ref: dict[str, float] = {
            "vdd_v": float(healthy["vdd_v"]),
            "temperature_c": float(healthy["temperature_c"]),
            "process_corner": str(healthy["process_corner"]),
        }
        for raw_col, norm_col in BASE_FEATURE_PAIRS:
            val = float(healthy[raw_col])
            if val > 0:
                corner_ref[raw_col] = val
            else:
                pos = grp[grp[norm_col] > 0]
                if len(pos) > 0:
                    corner_ref[raw_col] = float((pos[raw_col] / pos[norm_col]).median())
                else:
                    corner_ref[raw_col] = 1e-4
        refs[str(corner_id)] = corner_ref
    return refs


def compute_normalized_from_raw(raw_row: dict[str, float], corner_ref: dict[str, float]) -> dict[str, float]:
    """Compute the 12 reference-normalized and ratio features from raw measurements."""
    vdd_mv = max(float(corner_ref["vdd_v"]) * 1000.0, 1.0)
    t_write = float(raw_row["t_write_ps"])
    t_sense = float(raw_row["t_sense_ps"])
    snm_hold = float(raw_row["snm_hold_v"])
    snm_read = float(raw_row["snm_read_v"])
    dv_bl = float(raw_row["dv_bl_strobe_mV"])

    return {
        "iddq_norm": float(raw_row["i_ddq_uA"]) / max(corner_ref["i_ddq_uA"], 1e-12),
        "t_write_norm": t_write / max(corner_ref["t_write_ps"], 1e-12),
        "dv_bl_norm": dv_bl / max(corner_ref["dv_bl_strobe_mV"], 1e-12),
        "snm_hold_norm": snm_hold / max(corner_ref["snm_hold_v"], 1e-12),
        "snm_read_norm": snm_read / max(corner_ref["snm_read_v"], 1e-12),
        "read_write_delay_ratio": t_sense / max(t_write, 1.0),
        "snm_ratio": snm_read / max(snm_hold, 1e-4),
        "dv_bl_vdd_ratio": dv_bl / vdd_mv,
        "hold_pass": int(raw_row["hold_pass"]),
        "write_pass": int(raw_row["write_pass"]),
        "read_stable_pass": int(raw_row["read_stable_pass"]),
        "is_bistable": int(raw_row["is_bistable"]),
    }


@st.cache_resource(show_spinner=False)
def get_full_model(model_name: str, feature_mode: str):
    """Fit a paper classifier across all 45 corners for new-sample inference."""
    df = load_dataset()
    cols = RATIO_INPUTS if feature_mode == "invariant" else RAW_INPUTS
    clf = _make_paper_classifier(model_name)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        clf.fit(df[cols].to_numpy(), df["fault_class"].to_numpy())
    return clf


@st.cache_resource(show_spinner=False)
def get_heldout_corner_model(model_name: str, feature_mode: str, heldout_corner: str):
    """Fit a zero-leakage LOCO model on the 44 corners excluding `heldout_corner`."""
    df = load_dataset()
    cols = RATIO_INPUTS if feature_mode == "invariant" else RAW_INPUTS
    train_df = df[df["corner_id"] != heldout_corner]
    clf = _make_paper_classifier(model_name)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        clf.fit(train_df[cols].to_numpy(), train_df["fault_class"].to_numpy())
    return clf


@st.cache_resource(show_spinner=False)
def get_saved_dev_model(stem: str) -> Any | None:
    """Lazy-load a single pre-trained joblib artifact from models/."""
    path = MODELS_DIR / f"{stem}.pkl"
    if not path.exists():
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InconsistentVersionWarning)
        return joblib.load(path)


@st.cache_data(show_spinner=False)
def run_loco_matrix(model_name: str) -> dict[str, Any]:
    """Compute exact 45-fold LOCO predictions for both raw and normalized feature sets."""
    df = load_dataset()
    corners = df["corner_id"].to_numpy()
    unique_corners = np.unique(corners)
    actual = df["fault_class"].to_numpy()

    def _run_fold(X: np.ndarray, corner: str):
        mask = corners == corner
        clf = _make_paper_classifier(model_name)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            clf.fit(X[~mask], actual[~mask])
        p = clf.predict(X[mask])
        pr = clf.predict_proba(X[mask]) if hasattr(clf, "predict_proba") else np.eye(5)[p]
        return mask, p, pr

    results: dict[str, Any] = {}
    max_workers = min(4, os.cpu_count() or 1)
    for mode, cols in [("raw", RAW_INPUTS), ("invariant", RATIO_INPUTS)]:
        X = df[cols].to_numpy()
        preds = np.empty_like(actual)
        probs = np.zeros((len(df), 5), dtype=float)
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            for mask, p, pr in pool.map(lambda c: _run_fold(X, c), unique_corners):
                preds[mask] = p
                probs[mask] = pr

        out_df = df[
            [
                "sample_id",
                "corner_id",
                "process_corner",
                "vdd_v",
                "temperature_c",
                "fault_class",
                "fault_name",
                "fault_target",
                "severity_value",
            ]
        ].copy()
        out_df["predicted"] = preds
        out_df["correct"] = (preds == actual).astype(int)
        out_df["confidence"] = probs.max(axis=1)

        corner_acc = (
            out_df.groupby(["corner_id", "process_corner", "vdd_v", "temperature_c"], as_index=False)["correct"]
            .mean()
            .rename(columns={"correct": "accuracy"})
        )

        results[mode] = {
            "predictions": out_df,
            "corner_accuracy": corner_acc,
            "accuracy": float(accuracy_score(actual, preds)),
            "balanced_accuracy": float(balanced_accuracy_score(actual, preds)),
            "macro_f1": float(f1_score(actual, preds, average="macro")),
            "worst_corner_acc": float(corner_acc["accuracy"].min()),
            "perfect_corners": int((corner_acc["accuracy"] == 1.0).sum()),
            "confusion_matrix": confusion_matrix(actual, preds, labels=[0, 1, 2, 3, 4]),
        }
    return results


@st.cache_resource(show_spinner=False)
def get_tree_explainer(model_name: str, feature_mode: str, heldout_corner: str | None = None):
    """Cache TreeExplainer per model configuration so interactive clicks stay sub-10ms."""
    clf = (
        get_heldout_corner_model(model_name, feature_mode, heldout_corner)
        if heldout_corner
        else get_full_model(model_name, feature_mode)
    )
    return shap.TreeExplainer(clf)


@st.cache_data(show_spinner=False)
def find_tricky_corner_sample() -> str:
    """Quickly find a real OOD sample where Raw LOCO RF fails and Normalized LOCO RF succeeds."""
    df = load_dataset()
    # Check extreme corners first so we typically succeed in 1-2 folds instead of 45
    priority = [c for c in sorted(df["corner_id"].unique()) if "125C_0P9V" in c or "C_-40C_0P9V" in c]
    candidates = priority + [c for c in sorted(df["corner_id"].unique()) if c not in priority]
    for corner in candidates:
        train = df[df["corner_id"] != corner]
        test = df[df["corner_id"] == corner]
        y_tr = train["fault_class"].to_numpy()
        y_te = test["fault_class"].to_numpy()

        clf_raw = _make_paper_classifier("Random Forest").fit(train[RAW_INPUTS].to_numpy(), y_tr)
        clf_inv = _make_paper_classifier("Random Forest").fit(train[RATIO_INPUTS].to_numpy(), y_tr)
        p_raw = clf_raw.predict(test[RAW_INPUTS].to_numpy())
        p_inv = clf_inv.predict(test[RATIO_INPUTS].to_numpy())

        hits = test[(p_raw != y_te) & (p_inv == y_te)]
        if len(hits) > 0:
            return str(hits.iloc[0]["sample_id"])
    return str(df.iloc[0]["sample_id"])


def compute_sample_shap(
    model_name: str,
    feature_mode: str,
    sample_row: np.ndarray,
    predicted_class: int,
    heldout_corner: str | None = None,
) -> tuple[list[str], np.ndarray] | None:
    """Compute per-feature Tree SHAP contributions for tree-based paper classifiers."""
    if model_name not in {"Random Forest", "HistGradientBoosting", "Decision Tree"}:
        return None

    cols = RATIO_INPUTS if feature_mode == "invariant" else RAW_INPUTS
    explainer = get_tree_explainer(model_name, feature_mode, heldout_corner)
    sv = explainer.shap_values(sample_row.reshape(1, -1))
    arr = np.asarray(sv)

    # Handle SHAP output shapes: (1, F, C), list of C x (1, F), or (C, 1, F)
    if isinstance(sv, list):
        contrib = np.asarray(sv[predicted_class])[0]
    elif arr.ndim == 3 and arr.shape[0] == 1:
        contrib = arr[0, :, predicted_class]
    elif arr.ndim == 3 and arr.shape[2] == len(cols):
        contrib = arr[predicted_class, 0, :]
    else:
        contrib = arr.reshape(-1)[: len(cols)]

    return cols, np.asarray(contrib, dtype=float)
