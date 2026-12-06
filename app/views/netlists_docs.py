"""SPICE Netlist Inspector, LTspice Timing Benchmark, and Figures Gallery."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.data_engine import CIRCUITS_DIR, PROJECT_ROOT, load_reports
from app.theme import render_html, render_kpi_row, render_page_header, style_plotly


def render() -> None:
    render_page_header(
        eyebrow="Decoupled Circuit Templates · LTspice 24.1.9 · Artifacts",
        title="SPICE Netlists, Simulation Timing & Figures",
        subtitle=(
            "Inspect the exact 180nm 6T core template, operational stimulus testbenches, LTspice worker-scaling "
            "pilot benchmark, and publication diagrams."
        ),
    )

    reports = load_reports()
    section = st.segmented_control(
        "Section",
        options=["Decoupled SPICE Netlists", "LTspice Timing Pilot (Table VI)", "Architecture & Paper Figures"],
        default="Decoupled SPICE Netlists",
        label_visibility="collapsed",
    ) or "Decoupled SPICE Netlists"

    if section == "Decoupled SPICE Netlists":
        net_files = sorted(CIRCUITS_DIR.rglob("*.net")) if CIRCUITS_DIR.exists() else []
        if not net_files:
            st.warning("No .net files found under circuits/.")
        else:
            rel_paths = [p.relative_to(CIRCUITS_DIR).as_posix() for p in net_files]
            chosen = st.selectbox("Select Netlist File", options=rel_paths, index=0)
            target_path = CIRCUITS_DIR / chosen
            col_code, col_info = st.columns([1.45, 1.0], gap="large")
            with col_code:
                st.code(target_path.read_text(encoding="utf-8", errors="replace"), language="text")
            with col_info:
                render_html(
                    """
                    <div class="tech-panel">
                        <h4>Decoupled Netlist Design</h4>
                        <p>
                            The 6T cell topology (<code>circuits/core/cell_core_healthy.net</code>) is separated
                            from operation testbenches (<code>circuits/testbenches/</code>):
                        </p>
                        <ul>
                            <li><b>hold</b> — Standby retention &amp; quiescent I_DDQ</li>
                            <li><b>write / write_0</b> — Differential Write-1 &amp; Write-0 delay</li>
                            <li><b>read / read_0</b> — Bitline strobe swing &amp; read disturb bump</li>
                            <li><b>snm_hold / snm_read</b> — DC butterfly curve &amp; inscribed-square SNM</li>
                        </ul>
                        <p style="margin-bottom:0;">
                            Every cell evaluation pairs 7 target decks with 7 healthy reference decks at the exact
                            same PVT corner (9,765 total SPICE analyses for the 45-corner sweep).
                        </p>
                    </div>
                    """
                )

    elif section == "LTspice Timing Pilot (Table VI)":
        timing = reports.get("timing")
        if timing:
            batches = pd.DataFrame(timing["batches"])
            summary = (
                batches.groupby("workers", as_index=False)["wall_seconds"]
                .agg(["median", "min", "max", "count"])
                .reset_index()
            )

            w1_med = float(summary.loc[summary["workers"] == 1, "median"].iloc[0])
            w8_med = float(summary.loc[summary["workers"] == 8, "median"].iloc[0])

            render_kpi_row(
                [
                    {"label": "Simulator", "value": "LTspice 24.1.9", "delta": timing["machine"]["os"], "tone": "info"},
                    {"label": "Batch Scope", "value": "35 decks", "delta": "5 cases × 7 operations (TT, 1.0V, 27°C)", "tone": "info"},
                    {"label": "1-Worker Median", "value": f"{w1_med:.2f} s", "delta": "Lowest contention overhead", "tone": "good"},
                    {"label": "8-Worker Median", "value": f"{w8_med:.2f} s", "delta": "CPU/IO contention slows batch", "tone": "warn"},
                ]
            )

            fig_t = go.Figure()
            for trial, tgrp in batches.groupby("trial"):
                tgrp = tgrp.sort_values("workers")
                fig_t.add_trace(
                    go.Scatter(
                        x=tgrp["workers"],
                        y=tgrp["wall_seconds"],
                        mode="lines+markers",
                        name=f"Trial {trial}",
                    )
                )
            fig_t.add_trace(
                go.Scatter(
                    x=summary["workers"],
                    y=summary["median"],
                    mode="lines+markers",
                    name="Median",
                    line=dict(color="#38BDF8", width=3, dash="dash"),
                    marker=dict(size=9),
                )
            )
            fig_t.update_layout(
                xaxis_title="Concurrent LTspice Worker Processes",
                yaxis_title="Wall Time (seconds)",
                xaxis=dict(tickvals=[1, 2, 4, 8]),
            )
            style_plotly(fig_t, height=380, title="35-Deck Nominal-Corner Wall Time vs. Worker Count")
            st.plotly_chart(fig_t, width="stretch")
            st.dataframe(summary.round(3), hide_index=True, width="stretch")

    else:
        candidates = [
            ("methodology_flowchart.png", "End-to-End Methodology Flowchart"),
            ("snm_butterfly_diagram.png", "Static Noise Margin (SNM) Butterfly Curve"),
            ("6T_SRAM_LTSPICE.jpg", "LTspice 6T SRAM Schematic Reference"),
            ("sram_architecture_faults.png", "6T SRAM Fault Injection Topology"),
            ("fig1_feature_dispersion_comparison.png", "PVT Feature Dispersion Comparison"),
            ("fig2_cross_pvt_loco_accuracy.png", "Cross-PVT LOCO Classifier Accuracy"),
            ("fig3_rf_pvt_corner_heatmap.png", "Random Forest 45-Corner Accuracy Heatmap"),
            ("fig5_confusion_matrix.png", "5-Class LOCO Confusion Matrix"),
        ]
        available = [(PROJECT_ROOT / fname, caption) for fname, caption in candidates if (PROJECT_ROOT / fname).exists()]
        cols = st.columns(2, gap="large")
        for idx, (img_path, caption) in enumerate(available):
            with cols[idx % 2]:
                st.image(str(img_path), caption=caption, width="stretch")
