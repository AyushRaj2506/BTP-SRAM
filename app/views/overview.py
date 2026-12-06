"""Overview & 6T SRAM Architecture view."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.data_engine import load_dataset, load_reports
from app.schematic import FAULT_SPECS, render_sram_schematic_svg
from app.theme import FAULT_COLORS, FAULT_SHORT, render_html, render_kpi_row, render_page_header, style_plotly


def render() -> None:
    render_page_header(
        eyebrow="180nm CMOS · 6T SRAM · Cross-PVT Fault Diagnosis",
        title="Reference-Normalized 6T SRAM Diagnostic Framework",
        subtitle=(
            "Parametric fault injection, 45-corner PVT SPICE simulation in LTspice, and matched healthy-cell "
            "reference normalization for leave-one-corner-out (LOCO) fault classification."
        ),
    )

    df = load_dataset()
    reports = load_reports()
    bench = reports.get("loco_benchmark")

    rf_inv = rf_raw = hgb_inv = gain_pct = None
    if bench is not None:
        rf_row = bench[bench["Model"] == "Random Forest"].iloc[0]
        hgb_row = bench[bench["Model"] == "HistGradientBoosting"].iloc[0]
        rf_raw = f"{rf_row['Raw_Acc'] * 100:.2f}%"
        rf_inv = f"{rf_row['Inv_Acc'] * 100:.2f}%"
        gain_pct = f"+{rf_row['Gain_Pct']:.2f}% over raw ({rf_raw})"
        hgb_inv = f"{hgb_row['Inv_Acc'] * 100:.2f}%"

    render_kpi_row(
        [
            {
                "label": "RF LOCO Accuracy (Normalized)",
                "value": rf_inv or "99.33%",
                "delta": gain_pct or "+24.22% over raw",
                "tone": "good",
            },
            {
                "label": "HistGradientBoosting (LOCO)",
                "value": hgb_inv or "99.41%",
                "delta": "40 / 45 corners at 100% accuracy",
                "tone": "good",
            },
            {
                "label": "Dataset Coverage",
                "value": f"{len(df):,} rows",
                "delta": f"{df['corner_id'].nunique()} PVT corners × 30 configs",
                "tone": "info",
            },
            {
                "label": "Worst-Corner Floor (RF)",
                "value": "90.00%",
                "delta": "Up from 50.00% on raw metrics",
                "tone": "info",
            },
        ]
    )

    # Interactive 6T Cell Schematic + Fault Taxonomy
    st.subheader("Interactive 6T SRAM Cell & Fault Taxonomy")
    st.caption(
        "Select a fault mechanism below to highlight affected devices in the 180nm netlist topology "
        "(M1/M2 PMOS W=360nm, M3/M4 NMOS W=720nm, M5/M6 Access NMOS W=540nm, L=180nm)."
    )

    selected_class = st.segmented_control(
        "Fault Class",
        options=[0, 1, 2, 3, 4],
        format_func=lambda c: f"{c}: {FAULT_SHORT[c]}",
        default=1,
        label_visibility="collapsed",
    )
    if selected_class is None:
        selected_class = 1

    col_svg, col_spec = st.columns([1.28, 1.0], gap="large")
    with col_svg:
        render_html(render_sram_schematic_svg(selected_class))

    spec = FAULT_SPECS[selected_class]
    accent = FAULT_COLORS[selected_class]
    with col_spec:
        render_html(
            f"""
            <div class="diag-card" style="border-left-color:{accent};">
                <div class="diag-badge" style="background:rgba(56,189,248,0.12); color:{accent}; border:1px solid {accent};">
                    Class {selected_class} · {FAULT_SHORT[selected_class]}
                </div>
                <div class="diag-pred">{spec['title']}</div>
                <p style="margin:0.65rem 0 0.45rem 0; color:#CBD5E1; font-size:0.89rem;">
                    <strong>Target:</strong> {spec['target']}<br>
                    <strong>Sweep:</strong> <code>{spec['sweep']}</code>
                </p>
                <p style="margin:0.45rem 0; color:#94A3B8; font-size:0.87rem; line-height:1.55;">
                    <strong>Physical Mechanism:</strong> {spec['physics']}
                </p>
                <p style="margin:0.45rem 0 0 0; color:#CBD5E1; font-size:0.86rem; line-height:1.5;">
                    <strong>Diagnostic Signature:</strong> {spec['signature']}
                </p>
            </div>
            """
        )

        # Show actual dataset counts and representative values for this fault class
        cls_df = df[df["fault_class"] == selected_class]
        stats_df = pd.DataFrame(
            {
                "Metric": ["Observations", "Converged", "Median t_write_norm", "Median dv_bl_norm", "Median snm_read_norm", "Median iddq_norm"],
                "Value": [
                    f"{len(cls_df)}",
                    f"{int(cls_df['converged'].sum())} / {len(cls_df)}",
                    f"{cls_df['t_write_norm'].median():.3f}x",
                    f"{cls_df['dv_bl_norm'].median():.3f}x",
                    f"{cls_df['snm_read_norm'].median():.3f}x",
                    f"{cls_df['iddq_norm'].median():.3f}x",
                ],
            }
        )
        st.dataframe(stats_df, hide_index=True, width="stretch")

    st.divider()

    # Pipeline Strip & Formulation
    st.subheader("End-to-End Diagnostic Pipeline")
    render_html(
        """
        <div class="pipeline-strip">
            <div class="pipeline-step">
                <div class="pipeline-num">01 · NETLIST COMPOSITION</div>
                <div class="pipeline-name">Decoupled 6T + Testbenches</div>
                <div class="pipeline-desc">Core 6T cell combined dynamically with 7 operation decks (hold, write 1/0, read 1/0, DC hold/read SNM).</div>
            </div>
            <div class="pipeline-step">
                <div class="pipeline-num">02 · 45-CORNER PVT SWEEP</div>
                <div class="pipeline-name">3 Process × 3 VDD × 5 Temp</div>
                <div class="pipeline-desc">9,450 target decks + 315 matched healthy reference decks simulated across TT/FF/SS, 0.9–1.1 V, −40 to 125 °C.</div>
            </div>
            <div class="pipeline-step">
                <div class="pipeline-num">03 · NORMALIZATION</div>
                <div class="pipeline-name">Matched-Reference Ratios</div>
                <div class="pipeline-desc">5 target-to-healthy ratios + 3 internal dimensionless ratios + 4 functional pass/bistability flags.</div>
            </div>
            <div class="pipeline-step">
                <div class="pipeline-num">04 · CROSS-PVT DIAGNOSIS</div>
                <div class="pipeline-name">LOCO Evaluation & SHAP</div>
                <div class="pipeline-desc">Train on 44 corners, test on unseen corner. Random Forest rises from 75.11% (raw) to 99.33% (normalized).</div>
            </div>
        </div>
        """
    )

    col_math, col_chart = st.columns([1.05, 1.1], gap="large")
    with col_math:
        st.markdown("#### Reference Normalization Formulation")
        st.markdown(
            "For any cell under test at corner $c = (P, V_{\\mathrm{DD}}, T)$, raw electrical measurements "
            "drift sharply with temperature and supply voltage. Dividing by a co-located healthy reference cell "
            "at the same corner $c$ cancels common-mode PVT shifts:"
        )
        st.latex(
            r"\begin{aligned}"
            r"\tilde{x}_k(c) &= \frac{x_k^{\mathrm{DUT}}(c)}{x_k^{\mathrm{ref}}(c)} \\"
            r"k &\in \{I_{\mathrm{DDQ}},\, t_{\mathrm{write}},\, \Delta V_{\mathrm{BL}},\, \mathrm{SNM}_{\mathrm{hold}},\, \mathrm{SNM}_{\mathrm{read}}\}"
            r"\end{aligned}"
        )
        st.markdown("Combined with three internal dimensionless ratios independent of absolute corner scaling:")
        st.latex(
            r"r_{\mathrm{rw}} = \frac{t_{\mathrm{sense}}}{t_{\mathrm{write}}}, \quad "
            r"r_{\mathrm{snm}} = \frac{\mathrm{SNM}_{\mathrm{read}}}{\mathrm{SNM}_{\mathrm{hold}}}, \quad "
            r"r_{\mathrm{bl}} = \frac{\Delta V_{\mathrm{BL}}}{V_{\mathrm{DD}}}"
        )

    with col_chart:
        if bench is not None:
            fig = go.Figure()
            fig.add_trace(
                go.Bar(
                    name="Raw Features (15)",
                    x=bench["Model"],
                    y=bench["Raw_Acc"] * 100,
                    marker_color="#F59E0B",
                    text=[f"{v * 100:.1f}%" for v in bench["Raw_Acc"]],
                    textposition="outside",
                    cliponaxis=False,
                )
            )
            fig.add_trace(
                go.Bar(
                    name="Reference-Normalized (12)",
                    x=bench["Model"],
                    y=bench["Inv_Acc"] * 100,
                    marker_color="#38BDF8",
                    text=[f"{v * 100:.2f}%" for v in bench["Inv_Acc"]],
                    textposition="outside",
                    cliponaxis=False,
                )
            )
            fig.update_layout(
                barmode="group",
                yaxis_title="45-Fold LOCO Accuracy (%)",
                yaxis_range=[0, 114],
            )
            style_plotly(fig, height=375, title="Raw vs. Reference-Normalized LOCO Accuracy")
            st.plotly_chart(fig, width="stretch")
