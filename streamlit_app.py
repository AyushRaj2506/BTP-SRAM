"""Main Streamlit entry point for the 6T SRAM Cross-PVT Fault Diagnosis Workbench."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.theme import inject_css, render_html
from app.views import netlists_docs, normalization_shap, overview, predictor, pvt_explorer

st.set_page_config(
    page_title="6T SRAM Cross-PVT Fault Diagnosis",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_css()

pages = [
    st.Page(overview.render, title="Overview & 6T Cell", icon=":material/memory:", url_path="overview", default=True),
    st.Page(predictor.render, title="Live Fault Predictor", icon=":material/biotech:", url_path="predictor"),
    st.Page(pvt_explorer.render, title="45-Corner PVT & LOCO", icon=":material/grid_on:", url_path="pvt-explorer"),
    st.Page(normalization_shap.render, title="Invariance & SHAP", icon=":material/analytics:", url_path="invariance-shap"),
    st.Page(netlists_docs.render, title="Netlists & Artifacts", icon=":material/code:", url_path="netlists-artifacts"),
]

nav = st.navigation(pages)

with st.sidebar:
    render_html(
        """
        <div style="padding: 0.25rem 0 0.6rem 0;">
            <div style="font-family:'IBM Plex Mono', monospace; font-size:0.72rem; color:#38BDF8; letter-spacing:0.1em; text-transform:uppercase;">
                BTP · 180nm CMOS
            </div>
            <div style="font-size:1.1rem; font-weight:700; color:#E6EDF3; margin-top:0.15rem;">
                6T SRAM Diagnostics
            </div>
        </div>
        <div class="sidebar-spec">
            <strong>Benchmark Envelope</strong><br>
            Process: <code>TT / FF / SS</code><br>
            Supply: <code>0.9 V / 1.0 V / 1.1 V</code><br>
            Temp: <code>-40 °C .. 125 °C</code><br>
            Corners: <code>45</code> · Samples: <code>1,350</code><br>
            Classes: <code>5 (Healthy + 4 Faults)</code>
        </div>
        """
    )

nav.run()
