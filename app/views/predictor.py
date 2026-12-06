"""Live Fault Diagnosis Workbench: Interactive predictor, SHAP explainability, and batch CSV."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.data_engine import (
    PAPER_MODELS,
    RATIO_INPUTS,
    RAW_INPUTS,
    compute_normalized_from_raw,
    compute_sample_shap,
    get_corner_references,
    get_full_model,
    get_heldout_corner_model,
    get_saved_dev_models,
    load_dataset,
    run_loco_matrix,
)
from app.schematic import render_sram_schematic_svg
from app.theme import FAULT_COLORS, FAULT_LABELS, FAULT_SHORT, render_html, render_page_header, style_plotly


def _format_preset(row: pd.Series) -> str:
    cls_id = int(row["fault_class"])
    name = FAULT_SHORT[cls_id]
    if cls_id == 0:
        return f"Healthy · baseline ({row['sample_id']})"
    target = row["fault_target"]
    sev = row["severity_value"]
    unit = "Ω" if cls_id in (1, 2) else "% ΔVth"
    sev_str = f"{int(sev)} {unit}" if float(sev).is_integer() else f"{sev} {unit}"
    return f"Class {cls_id}: {name} · {target} · {sev_str}"


def _load_preset_into_state(row: pd.Series) -> None:
    for col in RAW_INPUTS:
        st.session_state[f"pred_raw_{col}"] = float(row[col]) if col not in {"hold_pass", "write_pass", "read_stable_pass", "is_bistable"} else bool(int(row[col]))
    st.session_state["pred_preset_sample_id"] = str(row["sample_id"])
    st.session_state["pred_preset_truth"] = int(row["fault_class"])


def render() -> None:
    render_page_header(
        eyebrow="Interactive Inference · Raw vs. Reference-Normalized",
        title="Live Fault Diagnosis Workbench",
        subtitle=(
            "Test individual PVT corner configurations, perturb electrical parameters in real time, "
            "compare Raw vs. Reference-Normalized classifiers side by side, and inspect per-prediction Tree SHAP attributions."
        ),
    )

    df = load_dataset()
    refs = get_corner_references()

    # Top configuration bar
    cfg1, cfg2, cfg3 = st.columns([1.15, 1.15, 1.0])
    with cfg1:
        model_source = st.radio(
            "Model Source",
            options=["Paper Benchmark Classifiers", "Saved Dev Pickles (models/*.pkl)"],
            horizontal=True,
        )
    with cfg2:
        if model_source == "Paper Benchmark Classifiers":
            model_name = st.selectbox("Classifier", options=PAPER_MODELS, index=0)
        else:
            dev_models = get_saved_dev_models()
            dev_family = st.selectbox(
                "Saved Model Family",
                options=["randomforest", "histgradientboosting", "logisticregression", "linearsvm"],
                index=0,
            )
            model_name = dev_family
    with cfg3:
        eval_mode = st.selectbox(
            "Evaluation Weights",
            options=["Zero-Leakage LOCO (44-Corner Fit)", "Full 45-Corner Production Fit"],
            index=0,
            help="Zero-Leakage LOCO holds out the selected PVT corner completely during training.",
        )

    tab_single, tab_batch = st.tabs(["Single-Cell & What-If Workbench", "Batch CSV Diagnosis"])

    with tab_single:
        corners = sorted(df["corner_id"].unique())
        default_corner_idx = corners.index("SS_C_125C_0P9V") if "SS_C_125C_0P9V" in corners else 0

        # Quick demo button: find a sample where raw LOCO fails but normalized LOCO succeeds
        btn_col1, btn_col2 = st.columns([1.2, 2.8])
        with btn_col1:
            if st.button("Load Tricky Corner Case (Raw Fails, Norm Succeeds)", width="stretch"):
                loco_res = run_loco_matrix("Random Forest")
                raw_pred = loco_res["raw"]["predictions"]
                inv_pred = loco_res["invariant"]["predictions"]
                interesting = raw_pred[(raw_pred["correct"] == 0) & (inv_pred["correct"] == 1)]
                if len(interesting) > 0:
                    pick = interesting.iloc[0]
                    full_row = df[df["sample_id"] == pick["sample_id"]].iloc[0]
                    st.session_state["pred_selected_corner"] = str(full_row["corner_id"])
                    st.session_state["pred_selected_sample_id"] = str(full_row["sample_id"])
                    _load_preset_into_state(full_row)
                    st.rerun()
        with btn_col2:
            st.caption(
                "Select any of the 45 PVT corners and 30 fault configurations below to pre-load exact SPICE "
                "measurements, then adjust inputs to observe model sensitivity."
            )

        c_sel1, c_sel2 = st.columns([1.0, 1.5])
        with c_sel1:
            if "pred_selected_corner" not in st.session_state:
                st.session_state["pred_selected_corner"] = corners[default_corner_idx]
            selected_corner = st.selectbox("PVT Corner", options=corners, key="pred_selected_corner")

        corner_rows = df[df["corner_id"] == selected_corner].sort_values(["fault_class", "fault_target", "severity_value"])
        sample_ids = corner_rows["sample_id"].tolist()
        id_to_label = {r["sample_id"]: _format_preset(r) for _, r in corner_rows.iterrows()}

        with c_sel2:
            if st.session_state.get("pred_selected_sample_id") not in sample_ids:
                # Default to a resistive open or bridging sample for visual interest
                non_healthy = corner_rows[corner_rows["fault_class"] == 1]
                st.session_state["pred_selected_sample_id"] = (
                    str(non_healthy.iloc[min(3, len(non_healthy) - 1)]["sample_id"])
                    if len(non_healthy) > 0
                    else sample_ids[0]
                )
            selected_sample_id = st.selectbox(
                "Preset Configuration (Auto-loads SPICE Measurements)",
                options=sample_ids,
                format_func=lambda sid: id_to_label[sid],
                key="pred_selected_sample_id",
            )

        preset_row = corner_rows[corner_rows["sample_id"] == selected_sample_id].iloc[0]
        if st.session_state.get("pred_loaded_for") != selected_sample_id:
            _load_preset_into_state(preset_row)
            st.session_state["pred_loaded_for"] = selected_sample_id

        corner_ref = refs[selected_corner]

        with st.expander(f"Matched Healthy Reference at {selected_corner} (Denominator Values)", expanded=False):
            ref_cols = st.columns(6)
            ref_cols[0].metric("Process", corner_ref["process_corner"])
            ref_cols[1].metric("VDD", f"{corner_ref['vdd_v']:.1f} V")
            ref_cols[2].metric("Temp", f"{corner_ref['temperature_c']:.0f} °C")
            ref_cols[3].metric("I_DDQ ref", f"{corner_ref['i_ddq_uA']:.4f} µA")
            ref_cols[4].metric("t_write ref", f"{corner_ref['t_write_ps']:.1f} ps")
            ref_cols[5].metric("ΔV_BL ref", f"{corner_ref['dv_bl_strobe_mV']:.1f} mV")

        # Input controls
        st.markdown("#### Electrical Measurements Under Test")
        col_in1, col_in2, col_in3 = st.columns(3)
        with col_in1:
            i_ddq_uA = st.number_input("Quiescent I_DDQ (µA)", min_value=0.0, max_value=200.0, step=0.05, format="%.4f", key="pred_raw_i_ddq_uA")
            t_write_ps = st.number_input("Write Delay t_write (ps)", min_value=1.0, max_value=25000.0, step=5.0, format="%.2f", key="pred_raw_t_write_ps")
            t_sense_ps = st.number_input("Read Sense Time t_sense (ps)", min_value=1.0, max_value=25000.0, step=5.0, format="%.2f", key="pred_raw_t_sense_ps")
            i_write_peak_mA = st.number_input("Peak Write Current (mA)", min_value=0.0, max_value=10.0, step=0.01, format="%.4f", key="pred_raw_i_write_peak_mA")

        with col_in2:
            dv_bl_strobe_mV = st.number_input("Bitline Swing ΔV_BL (mV)", min_value=0.0, max_value=600.0, step=5.0, format="%.2f", key="pred_raw_dv_bl_strobe_mV")
            v_bump_mV = st.number_input("Read Bump V_bump (mV)", min_value=0.0, max_value=1000.0, step=5.0, format="%.2f", key="pred_raw_v_bump_mV")
            snm_hold_v = st.number_input("Hold SNM (V)", min_value=0.0, max_value=1.0, step=0.01, format="%.4f", key="pred_raw_snm_hold_v")
            snm_read_v = st.number_input("Read SNM (V)", min_value=0.0, max_value=1.0, step=0.01, format="%.4f", key="pred_raw_snm_read_v")

        with col_in3:
            st.markdown("**Static & Operational Pass Flags**")
            hold_pass = int(st.checkbox("Hold Pass", key="pred_raw_hold_pass"))
            write_pass = int(st.checkbox("Write Pass", key="pred_raw_write_pass"))
            read_stable_pass = int(st.checkbox("Read Stable Pass", key="pred_raw_read_stable_pass"))
            is_bistable = int(st.checkbox("DC Bistable", key="pred_raw_is_bistable"))

            snm_asym_hold_v = float(preset_row["snm_asym_hold_v"])
            snm_asym_read_v = float(preset_row["snm_asym_read_v"])
            snm_drop_v = max(snm_hold_v - snm_read_v, 0.0)

        raw_dict = {
            "i_ddq_uA": i_ddq_uA,
            "t_write_ps": t_write_ps,
            "dv_bl_strobe_mV": dv_bl_strobe_mV,
            "snm_hold_v": snm_hold_v,
            "snm_read_v": snm_read_v,
            "i_write_peak_mA": i_write_peak_mA,
            "t_sense_ps": t_sense_ps,
            "v_bump_mV": v_bump_mV,
            "hold_pass": hold_pass,
            "write_pass": write_pass,
            "read_stable_pass": read_stable_pass,
            "snm_asym_hold_v": snm_asym_hold_v,
            "snm_asym_read_v": snm_asym_read_v,
            "snm_drop_v": snm_drop_v,
            "is_bistable": is_bistable,
        }

        norm_dict = compute_normalized_from_raw(raw_dict, corner_ref)
        raw_vec = np.array([raw_dict[c] for c in RAW_INPUTS], dtype=float)
        inv_vec = np.array([norm_dict[c] for c in RATIO_INPUTS], dtype=float)

        # Predict with Raw and Reference-Normalized models
        if model_source == "Paper Benchmark Classifiers":
            heldout = selected_corner if eval_mode.startswith("Zero-Leakage") else None
            clf_raw = get_heldout_corner_model(model_name, "raw", heldout) if heldout else get_full_model(model_name, "raw")
            clf_inv = get_heldout_corner_model(model_name, "invariant", heldout) if heldout else get_full_model(model_name, "invariant")
            model_caption = f"{model_name} · {'LOCO (44-corner fit)' if heldout else 'Full 45-corner fit'}"
        else:
            dev_models = get_saved_dev_models()
            proto_suffix = "leaveonecorner" if eval_mode.startswith("Zero-Leakage") else "standard"
            clf_raw = dev_models.get(f"{model_name}_raw_{proto_suffix}")
            clf_inv = dev_models.get(f"{model_name}_invariant_{proto_suffix}")
            if clf_raw is None or clf_inv is None:
                st.error("Matching pickle not found in models/.")
                return
            model_caption = f"Saved pickle: {model_name}_*_{proto_suffix}.pkl"

        pred_raw = int(clf_raw.predict(raw_vec.reshape(1, -1))[0])
        pred_inv = int(clf_inv.predict(inv_vec.reshape(1, -1))[0])
        prob_raw = clf_raw.predict_proba(raw_vec.reshape(1, -1))[0] if hasattr(clf_raw, "predict_proba") else np.eye(5)[pred_raw]
        prob_inv = clf_inv.predict_proba(inv_vec.reshape(1, -1))[0] if hasattr(clf_inv, "predict_proba") else np.eye(5)[pred_inv]

        truth_cls = int(preset_row["fault_class"])
        truth_note = f"Preset Ground Truth: {FAULT_LABELS[truth_cls]}"

        st.divider()
        st.markdown(f"#### Diagnostic Output  ·  `{model_caption}`")
        st.caption(truth_note)

        res_c1, res_c2 = st.columns(2, gap="large")
        with res_c1:
            c_raw = FAULT_COLORS[pred_raw]
            match_raw = "MATCHES PRESET" if pred_raw == truth_cls else f"MISMATCH (True: Class {truth_cls})"
            render_html(
                f"""
                <div class="diag-card" style="border-left-color:{c_raw};">
                    <div class="diag-badge" style="background:rgba(245,158,11,0.12); color:#F59E0B; border:1px solid #F59E0B;">
                        Raw Feature Model (15 Inputs)
                    </div>
                    <div class="diag-pred">{FAULT_LABELS[pred_raw]}</div>
                    <div class="diag-meta">Confidence: {prob_raw[pred_raw]*100:.1f}% · {match_raw}</div>
                </div>
                """
            )
        with res_c2:
            c_inv = FAULT_COLORS[pred_inv]
            match_inv = "MATCHES PRESET" if pred_inv == truth_cls else f"MISMATCH (True: Class {truth_cls})"
            render_html(
                f"""
                <div class="diag-card" style="border-left-color:{c_inv};">
                    <div class="diag-badge" style="background:rgba(56,189,248,0.12); color:#38BDF8; border:1px solid #38BDF8;">
                        Reference-Normalized Model (12 Inputs)
                    </div>
                    <div class="diag-pred">{FAULT_LABELS[pred_inv]}</div>
                    <div class="diag-meta">Confidence: {prob_inv[pred_inv]*100:.1f}% · {match_inv}</div>
                </div>
                """
            )

        # Computed normalized vector table + probability comparison
        viz_c1, viz_c2 = st.columns([1.05, 1.1], gap="large")
        with viz_c1:
            fig_prob = go.Figure()
            cls_names = [FAULT_SHORT[i] for i in range(5)]
            fig_prob.add_trace(
                go.Bar(name="Raw Model", x=cls_names, y=prob_raw * 100, marker_color="#F59E0B")
            )
            fig_prob.add_trace(
                go.Bar(name="Normalized Model", x=cls_names, y=prob_inv * 100, marker_color="#38BDF8")
            )
            fig_prob.update_layout(
                barmode="group",
                yaxis_title="Probability (%)",
                yaxis_range=[0, 108],
            )
            style_plotly(fig_prob, height=345, title="Class Probability Comparison")
            st.plotly_chart(fig_prob, width="stretch")

        with viz_c2:
            if model_source == "Paper Benchmark Classifiers":
                heldout = selected_corner if eval_mode.startswith("Zero-Leakage") else None
                shap_res = compute_sample_shap(model_name, "invariant", inv_vec, pred_inv, heldout_corner=heldout)
                if shap_res is not None:
                    feat_names, contribs = shap_res
                    shap_df = pd.DataFrame({"Feature": feat_names, "SHAP": contribs})
                    shap_df["Abs"] = shap_df["SHAP"].abs()
                    shap_df = shap_df.sort_values("Abs", ascending=True).tail(8)
                    colors = ["#38BDF8" if v >= 0 else "#F43F5E" for v in shap_df["SHAP"]]
                    min_x = min(float(shap_df["SHAP"].min()), 0.0)
                    max_x = max(float(shap_df["SHAP"].max()), 0.0)
                    span = max(max_x - min_x, 0.05)
                    fig_shap = go.Figure(
                        go.Bar(
                            x=shap_df["SHAP"],
                            y=shap_df["Feature"],
                            orientation="h",
                            marker_color=colors,
                            text=[f"{v:+.3f}" for v in shap_df["SHAP"]],
                            textposition="outside",
                            cliponaxis=False,
                        )
                    )
                    fig_shap.update_layout(
                        xaxis_title=f"SHAP impact on Class {pred_inv} ({FAULT_SHORT[pred_inv]})",
                        xaxis_range=[min_x - 0.22 * span, max_x + 0.28 * span],
                    )
                    style_plotly(fig_shap, height=345, title="Per-Sample Tree SHAP Attribution")
                    fig_shap.update_layout(margin=dict(l=145, r=48, t=54, b=52))
                    st.plotly_chart(fig_shap, width="stretch")
                else:
                    st.info("Per-sample Tree SHAP is available for Random Forest, HistGradientBoosting, and Decision Tree.")
            else:
                st.info("Switch to Paper Benchmark Classifiers for live per-sample Tree SHAP attributions.")

        # Normalized feature strip + live schematic for diagnosed class
        norm_col, svg_col = st.columns([0.95, 1.2], gap="large")
        with norm_col:
            st.markdown("#### Computed Reference-Normalized Feature Vector")
            norm_view = pd.DataFrame(
                {
                    "Feature": RATIO_INPUTS,
                    "Value": [round(float(norm_dict[k]), 4) for k in RATIO_INPUTS],
                }
            )
            st.dataframe(norm_view, hide_index=True, width="stretch", height=320)
        with svg_col:
            st.markdown(f"#### Diagnosed Fault Schematic: {FAULT_SHORT[pred_inv]}")
            render_html(render_sram_schematic_svg(pred_inv))

    with tab_batch:
        st.markdown(
            "Upload a CSV containing either the **12 reference-normalized features** (`"
            + "`, `".join(RATIO_INPUTS)
            + "`) or the **15 raw measurements** (`"
            + "`, `".join(RAW_INPUTS)
            + "`)."
        )

        sample_batch = df[df["pvt_type"] == "ood"].sample(15, random_state=42)[
            ["sample_id", "corner_id"] + RATIO_INPUTS
        ]
        st.download_button(
            "Download Sample Normalized Batch CSV (15 OOD rows)",
            data=sample_batch.to_csv(index=False).encode("utf-8"),
            file_name="sample_sram_normalized_batch.csv",
            mime="text/csv",
        )

        uploaded = st.file_uploader("Upload CSV for Batch Fault Diagnosis", type=["csv"])
        if uploaded is not None:
            batch_df = pd.read_csv(uploaded)
            has_norm = all(c in batch_df.columns for c in RATIO_INPUTS)
            has_raw = all(c in batch_df.columns for c in RAW_INPUTS)

            if not has_norm and not has_raw:
                st.error("CSV is missing required feature columns. Download the sample CSV above to verify the schema.")
            else:
                active_model = model_name if model_source == "Paper Benchmark Classifiers" else "Random Forest"
                mode_to_use = "invariant" if has_norm else "raw"
                cols_to_use = RATIO_INPUTS if has_norm else RAW_INPUTS
                clf = get_full_model(active_model, mode_to_use)
                X_batch = batch_df[cols_to_use].to_numpy()
                preds = clf.predict(X_batch)
                out = batch_df.copy()
                out["predicted_class"] = preds
                out["predicted_fault"] = [FAULT_SHORT[int(p)] for p in preds]
                if hasattr(clf, "predict_proba"):
                    probs = clf.predict_proba(X_batch)
                    out["confidence"] = np.round(probs.max(axis=1), 4)

                st.success(f"Diagnosed {len(out)} rows using {active_model} ({mode_to_use} features).")
                st.dataframe(out, width="stretch")
                st.download_button(
                    "Download Predictions CSV",
                    data=out.to_csv(index=False).encode("utf-8"),
                    file_name="sram_fault_predictions.csv",
                    mime="text/csv",
                )
