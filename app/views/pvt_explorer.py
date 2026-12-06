"""45-Corner PVT & Leave-One-Corner-Out (LOCO) Explorer."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from app.data_engine import PAPER_MODELS, load_reports, run_loco_matrix
from app.theme import FAULT_SHORT, render_kpi_row, render_page_header, style_plotly


def _build_3process_heatmap(corner_df: pd.DataFrame, title: str, process_filter: str = "ALL") -> go.Figure:
    processes = ["TT", "FF", "SS"] if process_filter == "ALL" else [process_filter]
    vdds = sorted(corner_df["vdd_v"].unique())
    temps = sorted(corner_df["temperature_c"].unique())

    fig = make_subplots(
        rows=1,
        cols=len(processes),
        subplot_titles=[f"Process: {p}" for p in processes],
        shared_yaxes=True,
        horizontal_spacing=0.045,
    )

    for idx, proc in enumerate(processes, start=1):
        sub = corner_df[corner_df["process_corner"] == proc]
        piv = sub.pivot(index="temperature_c", columns="vdd_v", values="accuracy").reindex(index=temps, columns=vdds)
        z = piv.to_numpy() * 100.0
        text = [[f"{val:.0f}%" if abs(val - round(val)) < 0.05 else f"{val:.1f}%" for val in row] for row in z]
        fig.add_trace(
            go.Heatmap(
                z=z,
                x=[f"{v:.1f}V" for v in vdds],
                y=[f"{int(t)}°C" for t in temps],
                text=text,
                texttemplate="%{text}",
                textfont=dict(size=9.5 if len(processes) == 3 else 11.5, color="#F8FAFC", family="IBM Plex Mono, monospace"),
                zmin=35,
                zmax=100,
                xgap=2,
                ygap=2,
                colorscale=[
                    [0.0, "#7F1D1D"],
                    [0.45, "#B45309"],
                    [0.78, "#0369A1"],
                    [1.0, "#047857"],
                ],
                showscale=(idx == len(processes)),
                colorbar=dict(title="Acc %", ticksuffix="%") if idx == len(processes) else None,
                hovertemplate=f"<b>{proc}</b><br>VDD: %{{x}}<br>Temp: %{{y}}<br>Accuracy: %{{z:.2f}}%<extra></extra>",
            ),
            row=1,
            col=idx,
        )

    style_plotly(fig, height=365, title=title, bottom_legend=False)
    fig.update_yaxes(title_text="Temperature", row=1, col=1)
    return fig


def render() -> None:
    render_page_header(
        eyebrow="Leave-One-Corner-Out · 45 PVT Operating Points",
        title="45-Corner PVT & LOCO Generalization Explorer",
        subtitle=(
            "Inspect corner-by-corner generalization when training on 44 PVT corners and testing on an unseen "
            "corner across Process (TT, FF, SS), VDD (0.9–1.1 V), and Temperature (−40 to 125 °C)."
        ),
    )

    reports = load_reports()
    model_name = st.selectbox("Select Benchmark Classifier", options=PAPER_MODELS, index=0)

    with st.spinner(f"Running 45-fold LOCO evaluation for {model_name}..."):
        loco = run_loco_matrix(model_name)

    raw_res = loco["raw"]
    inv_res = loco["invariant"]

    gain_pts = (inv_res["accuracy"] - raw_res["accuracy"]) * 100
    render_kpi_row(
        [
            {
                "label": "Normalized LOCO Accuracy",
                "value": f"{inv_res['accuracy']*100:.2f}%",
                "delta": f"+{gain_pts:.2f}% vs. Raw ({raw_res['accuracy']*100:.2f}%)",
                "tone": "good",
            },
            {
                "label": "Balanced Accuracy / Macro F1",
                "value": f"{inv_res['balanced_accuracy']*100:.2f}%",
                "delta": f"Macro F1: {inv_res['macro_f1']*100:.2f}%",
                "tone": "info",
            },
            {
                "label": "Perfect Corners (100% Acc)",
                "value": f"{inv_res['perfect_corners']} / 45",
                "delta": f"Raw: {raw_res['perfect_corners']} / 45",
                "tone": "good",
            },
            {
                "label": "Worst-Corner Accuracy Floor",
                "value": f"{inv_res['worst_corner_acc']*100:.2f}%",
                "delta": f"Raw floor: {raw_res['worst_corner_acc']*100:.2f}%",
                "tone": "warn" if inv_res["worst_corner_acc"] < 0.85 else "good",
            },
        ]
    )

    tab_heat, tab_corner, tab_tables = st.tabs(
        ["45-Corner Heatmaps", "Corner Drill-Down", "Paper Benchmarks"]
    )

    with tab_heat:
        proc_view = st.segmented_control(
            "Heatmap Scope",
            options=["ALL", "TT", "FF", "SS"],
            format_func=lambda x: "All 3 Processes (45 Corners)" if x == "ALL" else f"Focus: {x} (15 Corners)",
            default="ALL",
        ) or "ALL"
        st.plotly_chart(
            _build_3process_heatmap(inv_res["corner_accuracy"], f"{model_name} · Reference-Normalized LOCO Accuracy (%)", proc_view),
            width="stretch",
        )
        st.plotly_chart(
            _build_3process_heatmap(raw_res["corner_accuracy"], f"{model_name} · Raw Features LOCO Accuracy (%)", proc_view),
            width="stretch",
        )

    with tab_corner:
        inv_c = inv_res["corner_accuracy"].sort_values(["accuracy", "corner_id"])
        raw_c = raw_res["corner_accuracy"].rename(columns={"accuracy": "raw_accuracy"})
        merged_c = inv_c.merge(raw_c[["corner_id", "raw_accuracy"]], on="corner_id")

        c1, c2 = st.columns([1.15, 1.0], gap="large")
        with c1:
            selected_corner = st.selectbox(
                "Inspect Specific Held-Out Corner (Sorted Lowest Normalized Accuracy First)",
                options=merged_c["corner_id"].tolist(),
                format_func=lambda cid: (
                    f"{cid} · Norm {merged_c.loc[merged_c['corner_id']==cid, 'accuracy'].iloc[0]*100:.1f}% "
                    f"| Raw {merged_c.loc[merged_c['corner_id']==cid, 'raw_accuracy'].iloc[0]*100:.1f}%"
                ),
            )

            preds_df = inv_res["predictions"]
            c_rows = preds_df[preds_df["corner_id"] == selected_corner].copy()
            c_rows["predicted_fault"] = c_rows["predicted"].map(FAULT_SHORT)
            c_rows["true_fault"] = c_rows["fault_class"].map(FAULT_SHORT)
            misses = c_rows[c_rows["correct"] == 0]

            if len(misses) == 0:
                st.success(f"Corner {selected_corner}: 30 / 30 samples classified accurately (100.0%).")
            else:
                st.warning(f"Corner {selected_corner}: {len(misses)} misclassified sample(s) out of {len(c_rows)}.")
                st.dataframe(
                    misses[["sample_id", "true_fault", "predicted_fault", "fault_target", "severity_value", "confidence"]],
                    hide_index=True,
                    width="stretch",
                )

            with st.expander(f"All 30 Held-Out Predictions at {selected_corner}"):
                st.dataframe(
                    c_rows[["sample_id", "true_fault", "predicted_fault", "fault_target", "severity_value", "confidence", "correct"]],
                    hide_index=True,
                    width="stretch",
                )

        with c2:
            cm_mode = st.radio("Confusion Matrix Feature Set", ["Reference-Normalized", "Raw"], horizontal=True)
            cm = inv_res["confusion_matrix"] if cm_mode == "Reference-Normalized" else raw_res["confusion_matrix"]
            labels = [FAULT_SHORT[i] for i in range(5)]
            fig_cm = go.Figure(
                go.Heatmap(
                    z=cm,
                    x=labels,
                    y=labels,
                    text=cm,
                    texttemplate="%{text}",
                    colorscale="Blues",
                    showscale=False,
                    hovertemplate="True: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>",
                )
            )
            fig_cm.update_layout(xaxis_title="Predicted Class", yaxis_title="True Fault Class")
            fig_cm.update_yaxes(autorange="reversed")
            style_plotly(fig_cm, height=380, title=f"Aggregate 45-Corner Confusion Matrix ({cm_mode})")
            st.plotly_chart(fig_cm, width="stretch")

    with tab_tables:
        if "loco_benchmark" in reports:
            st.markdown("#### Table III · Cross-PVT LOCO Classifier Benchmark (45 Corners, 1,350 Samples)")
            b_df = reports["loco_benchmark"].copy()
            for col in ["Raw_Acc", "Raw_Min", "Inv_Acc", "Inv_Min", "Inv_BalAcc", "Inv_MacroF1"]:
                b_df[col] = (b_df[col] * 100).round(2)
            b_df["Gain_Pct"] = b_df["Gain_Pct"].round(2)
            st.dataframe(b_df, hide_index=True, width="stretch")

        col_j, col_l = st.columns(2, gap="large")
        with col_j:
            if "joint_holdout" in reports:
                st.markdown("#### Experiment C · Joint Corner & Parameter Holdout")
                j_df = reports["joint_holdout"].copy()
                for col in ["Accuracy", "Balanced_Acc", "Macro_F1", "Mean_Corner_Acc", "Worst_Corner_Floor", "Best_Corner"]:
                    j_df[col] = (j_df[col] * 100).round(2)
                st.dataframe(j_df, hide_index=True, width="stretch")

        with col_l:
            if "loso" in reports:
                st.markdown("#### Table IV · Leave-One-Severity-Out (LOSO) Generalization")
                l_df = reports["loso"].copy()
                for col in ["Fault_Acc", "Overall_Acc", "Balanced_Acc"]:
                    l_df[col] = (l_df[col] * 100).round(2)
                st.dataframe(l_df, hide_index=True, width="stretch")
