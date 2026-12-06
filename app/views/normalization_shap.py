"""Reference normalization, feature ablation, SHAP explainability, and mismatch robustness."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from app.data_engine import BASE_FEATURE_PAIRS, load_dataset, load_reports
from app.theme import FAULT_COLORS, FAULT_SHORT, render_kpi_row, render_page_header, style_plotly


def _cv_pct(s: pd.Series) -> float:
    m = s.mean()
    return float(100.0 * s.std(ddof=1) / m) if m != 0 and len(s) > 1 else float("nan")


def render() -> None:
    render_page_header(
        eyebrow="Physics Invariance · Feature Attribution · Stress Testing",
        title="Reference Normalization, SHAP & Mismatch Robustness",
        subtitle=(
            "Quantify how matched-corner normalization collapses PVT-induced feature dispersion, inspect "
            "Tree SHAP attributions, and test accuracy under shared reference-cell mismatch."
        ),
    )

    df = load_dataset()
    reports = load_reports()

    tab_disp, tab_ablation, tab_shap, tab_noise = st.tabs(
        [
            "PVT Dispersion Collapse",
            "Feature Ablation (Table III)",
            "Tree SHAP Explainability",
            "Reference-Mismatch Stress Test",
        ]
    )

    with tab_disp:
        c1, c2 = st.columns([1.0, 1.0])
        with c1:
            feat_idx = st.selectbox(
                "Base Electrical Measurement",
                options=list(range(len(BASE_FEATURE_PAIRS))),
                format_func=lambda i: f"{BASE_FEATURE_PAIRS[i][0]}  →  {BASE_FEATURE_PAIRS[i][1]}",
                index=1,
            )
        with c2:
            subset_choice = st.selectbox(
                "Cell Configuration Group (Across 45 PVT Corners)",
                options=[
                    "5 kOhm Open on M5 (Converged)",
                    "5 kOhm Open on M6 (Converged)",
                    "Healthy Baseline (All 45 Corners)",
                ],
                index=0,
            )

        raw_col, norm_col = BASE_FEATURE_PAIRS[feat_idx]
        if subset_choice.startswith("5 kOhm Open on M5"):
            grp = df[(df["converged"] == 1) & (df["fault_class"] == 1) & (df["severity_value"] == 5000) & (df["fault_target"] == "M5")].copy()
        elif subset_choice.startswith("5 kOhm Open on M6"):
            grp = df[(df["converged"] == 1) & (df["fault_class"] == 1) & (df["severity_value"] == 5000) & (df["fault_target"] == "M6")].copy()
        else:
            grp = df[df["fault_class"] == 0].copy()

        exclude_flagged = False
        if raw_col == "snm_read_v":
            exclude_flagged = st.checkbox(
                "Exclude flagged corner TT_C_0C_0P9V (near-zero healthy read SNM denominator)",
                value=True,
            )
            if exclude_flagged:
                grp = grp[grp["corner_id"] != "TT_C_0C_0P9V"]

        raw_cv = _cv_pct(grp[raw_col])
        norm_cv = _cv_pct(grp[norm_col])
        ratio_drop = raw_cv / norm_cv if norm_cv > 0 else float("nan")

        render_kpi_row(
            [
                {"label": "Sampled Corners", "value": f"{len(grp)}", "delta": subset_choice, "tone": "info"},
                {"label": f"Raw CV ({raw_col})", "value": f"{raw_cv:.2f}%", "delta": "Across PVT envelope", "tone": "warn"},
                {"label": f"Normalized CV ({norm_col})", "value": f"{norm_cv:.2f}%", "delta": f"{ratio_drop:.1f}x dispersion reduction", "tone": "good"},
                {"label": "Normalized Mean", "value": f"{grp[norm_col].mean():.3f}x", "delta": f"Std: {grp[norm_col].std(ddof=1):.3f}", "tone": "info"},
            ]
        )

        # Side-by-side distribution across Process corners
        fig = make_subplots(rows=1, cols=2, subplot_titles=[f"Raw: {raw_col} (CV = {raw_cv:.2f}%)", f"Normalized: {norm_col} (CV = {norm_cv:.2f}%)"])
        proc_colors = {"TT": "#38BDF8", "FF": "#10B981", "SS": "#F59E0B"}

        for proc in ["TT", "FF", "SS"]:
            sub = grp[grp["process_corner"] == proc]
            fig.add_trace(
                go.Box(
                    y=sub[raw_col],
                    name=proc,
                    marker_color=proc_colors[proc],
                    boxpoints="all",
                    jitter=0.35,
                    pointpos=0,
                    legendgroup=proc,
                ),
                row=1,
                col=1,
            )
            fig.add_trace(
                go.Box(
                    y=sub[norm_col],
                    name=proc,
                    marker_color=proc_colors[proc],
                    boxpoints="all",
                    jitter=0.35,
                    pointpos=0,
                    legendgroup=proc,
                    showlegend=False,
                ),
                row=1,
                col=2,
            )

        style_plotly(fig, height=400, title=f"PVT Dispersion Collapse · {subset_choice}")
        st.plotly_chart(fig, width="stretch")

        if raw_col == "snm_read_v":
            st.info(
                "Note: As documented in INDIACom Sections II-D & III, corner `TT_C_0C_0P9V` exhibits near-zero "
                "healthy read SNM (`snm_read_v ≈ 0`) under the fixed 0.9 V cold-temperature DC sweep, creating a "
                "known outlier spike when unclipped."
            )

    with tab_ablation:
        if "ablation" in reports:
            abl = reports["ablation"].copy()
            abl_sorted = abl.sort_values("LOCO_Acc", ascending=True)
            fig_abl = go.Figure()
            fig_abl.add_trace(
                go.Bar(
                    name="LOCO Accuracy (%)",
                    y=abl_sorted["Config"],
                    x=abl_sorted["LOCO_Acc"] * 100,
                    orientation="h",
                    marker_color="#38BDF8",
                    text=[f"{v*100:.2f}%" for v in abl_sorted["LOCO_Acc"]],
                    textposition="outside",
                )
            )
            fig_abl.add_trace(
                go.Bar(
                    name="Worst-Corner Floor (%)",
                    y=abl_sorted["Config"],
                    x=abl_sorted["Worst_Corner"] * 100,
                    orientation="h",
                    marker_color="#10B981",
                    text=[f"{v*100:.1f}%" for v in abl_sorted["Worst_Corner"]],
                    textposition="outside",
                )
            )
            fig_abl.update_layout(barmode="group", xaxis_range=[0, 114], xaxis_title="Accuracy (%)")
            style_plotly(fig_abl, height=420, title="Feature Set & Normalization Ablation (Random Forest LOCO)")
            st.plotly_chart(fig_abl, width="stretch")

            disp_abl = abl.copy()
            for col in ["LOCO_Acc", "Bal_Acc", "Macro_F1", "Worst_Corner"]:
                disp_abl[col] = (disp_abl[col] * 100).round(2)
            st.dataframe(disp_abl, hide_index=True, width="stretch")

    with tab_shap:
        c_sh1, c_sh2 = st.columns(2, gap="large")
        with c_sh1:
            if "shap" in reports:
                sh = reports["shap"].sort_values("Mean_Abs_SHAP", ascending=True)
                fig_g = go.Figure(
                    go.Bar(
                        x=sh["Mean_Abs_SHAP"],
                        y=sh["Feature"],
                        orientation="h",
                        marker_color="#38BDF8",
                        text=[f"{v:.4f}" for v in sh["Mean_Abs_SHAP"]],
                        textposition="outside",
                    )
                )
                fig_g.update_layout(xaxis_title="Mean |SHAP| (probability units)", xaxis_range=[0, sh["Mean_Abs_SHAP"].max() * 1.22])
                style_plotly(fig_g, height=430, title="Global Tree SHAP Feature Ranking")
                st.plotly_chart(fig_g, width="stretch")

        with c_sh2:
            if "shap_detailed" in reports:
                sd = reports["shap_detailed"].copy()
                class_cols = [f"class_{i}_importance" for i in range(5) if f"class_{i}_importance" in sd.columns]
                if class_cols:
                    sd_sorted = sd.sort_values("global_importance", ascending=True) if "global_importance" in sd.columns else sd
                    fig_st = go.Figure()
                    for idx, col_name in enumerate(class_cols):
                        fig_st.add_trace(
                            go.Bar(
                                name=FAULT_SHORT[idx],
                                y=sd_sorted["feature"],
                                x=sd_sorted[col_name],
                                orientation="h",
                                marker_color=FAULT_COLORS[idx],
                            )
                        )
                    fig_st.update_layout(
                        barmode="stack",
                        xaxis_title="Per-Class Mean |SHAP|",
                    )
                    style_plotly(fig_st, height=450, title="Class-Conditioned SHAP Contributions")
                    st.plotly_chart(fig_st, width="stretch")

    with tab_noise:
        if "mismatch" in reports:
            mm = reports["mismatch"].copy()
            sigma_sel = st.select_slider(
                "Simulated Shared Reference Mismatch Noise (σ)",
                options=mm["Noise_Sigma"].tolist(),
                value=0.05 if 0.05 in mm["Noise_Sigma"].tolist() else mm["Noise_Sigma"].iloc[0],
                format_func=lambda s: f"σ = {s*100:.0f}%",
            )
            sel_row = mm[mm["Noise_Sigma"] == sigma_sel].iloc[0]

            render_kpi_row(
                [
                    {"label": "Selected Mismatch σ", "value": f"{sigma_sel*100:.0f}%", "delta": "Shared perturbation on 8 ratios", "tone": "info"},
                    {"label": "LOCO Accuracy", "value": f"{sel_row['Accuracy']*100:.2f}%", "delta": "Across 1,350 observations", "tone": "good" if sel_row["Accuracy"] > 0.92 else "warn"},
                    {"label": "Balanced Accuracy", "value": f"{sel_row['Balanced_Acc']*100:.2f}%", "delta": "Class-balanced", "tone": "info"},
                    {"label": "Worst-Corner Floor", "value": f"{sel_row['Worst_Corner']*100:.2f}%", "delta": "Minimum across 45 corners", "tone": "warn"},
                ]
            )

            fig_mm = go.Figure()
            fig_mm.add_trace(
                go.Scatter(
                    x=mm["Noise_Sigma"] * 100,
                    y=mm["Accuracy"] * 100,
                    mode="lines+markers",
                    name="Overall Accuracy",
                    line=dict(color="#38BDF8", width=2.5),
                    marker=dict(size=8),
                )
            )
            fig_mm.add_trace(
                go.Scatter(
                    x=mm["Noise_Sigma"] * 100,
                    y=mm["Balanced_Acc"] * 100,
                    mode="lines+markers",
                    name="Balanced Accuracy",
                    line=dict(color="#10B981", width=2.2),
                    marker=dict(size=7),
                )
            )
            fig_mm.add_trace(
                go.Scatter(
                    x=mm["Noise_Sigma"] * 100,
                    y=mm["Worst_Corner"] * 100,
                    mode="lines+markers",
                    name="Worst-Corner Floor",
                    line=dict(color="#F59E0B", width=2.0, dash="dash"),
                    marker=dict(size=7),
                )
            )
            fig_mm.add_vline(x=sigma_sel * 100, line_dash="dot", line_color="#F43F5E")
            fig_mm.update_layout(
                xaxis_title="Reference Mismatch Perturbation σ (%)",
                yaxis_title="Accuracy (%)",
                yaxis_range=[45, 103],
            )
            style_plotly(fig_mm, height=400, title="Sensitivity to Reference-Cell Mismatch (Random Forest)")
            st.plotly_chart(fig_mm, width="stretch")
