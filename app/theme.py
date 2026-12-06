"""Visual design tokens, CSS micro-animations, and Plotly layout helpers."""

import html
import streamlit as st

PALETTE = {
    "bg": "#0B0F17",
    "surface": "#121824",
    "surface_alt": "#172030",
    "border": "#243044",
    "text": "#E6EDF3",
    "muted": "#8B9AB2",
    "cyan": "#38BDF8",
    "emerald": "#10B981",
    "amber": "#F59E0B",
    "rose": "#F43F5E",
    "indigo": "#818CF8",
    "slate": "#64748B",
}

FAULT_COLORS = {
    0: "#10B981",  # Healthy
    1: "#F59E0B",  # Resistive Open
    2: "#F43F5E",  # Bridging
    3: "#38BDF8",  # Vth Drift Storage
    4: "#A78BFA",  # Vth Drift Access
}

FAULT_LABELS = {
    0: "Class 0 · Healthy Cell",
    1: "Class 1 · Resistive Open (M5/M6)",
    2: "Class 2 · Bridging Fault (Q–Qb)",
    3: "Class 3 · Vth Drift Storage (M1–M4)",
    4: "Class 4 · Vth Drift Access (M5/M6)",
}

FAULT_SHORT = {
    0: "Healthy",
    1: "Resistive Open",
    2: "Bridging",
    3: "Vth Drift (Storage)",
    4: "Vth Drift (Access)",
}


def inject_css() -> None:
    """Inject restrained engineering typography, surface styling, and micro-animations."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        }

        code, pre, .mono {
            font-family: 'IBM Plex Mono', ui-monospace, SFMono-Regular, Menlo, monospace !important;
        }

        /* Subtle entrance animation for cards and sections */
        @keyframes fadeSlideUp {
            from {
                opacity: 0;
                transform: translateY(8px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }

        @keyframes pulseRing {
            0% { transform: scale(0.95); opacity: 0.8; }
            50% { transform: scale(1.06); opacity: 0.35; }
            100% { transform: scale(0.95); opacity: 0.8; }
        }

        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 3rem;
            padding-left: 2rem;
            padding-right: 2rem;
            max-width: 100%;
        }

        /* Top section header */
        .lab-header {
            border-bottom: 1px solid #243044;
            padding-bottom: 1rem;
            margin-bottom: 1.5rem;
            animation: fadeSlideUp 0.35s ease-out both;
        }

        .lab-eyebrow {
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.72rem;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: #38BDF8;
            margin-bottom: 0.35rem;
        }

        .lab-title {
            font-size: clamp(1.35rem, 2.2vw, 1.85rem);
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #E6EDF3;
            margin: 0 0 0.35rem 0;
            line-height: 1.2;
        }

        .lab-subtitle {
            font-size: 0.96rem;
            color: #94A3B8;
            margin: 0;
            max-width: 880px;
            line-height: 1.55;
        }

        /* Prevent KaTeX equations from clipping on narrow screens */
        .katex-display {
            overflow-x: auto;
            overflow-y: hidden;
            padding-bottom: 4px;
        }

        /* KPI cards */
        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.85rem;
            margin-bottom: 1.4rem;
        }

        .kpi-card {
            background: #121824;
            border: 1px solid #243044;
            border-radius: 8px;
            padding: 1rem 1.1rem;
            transition: border-color 0.2s ease, transform 0.2s ease;
            animation: fadeSlideUp 0.4s ease-out both;
        }

        .kpi-card:hover {
            border-color: #38BDF8;
            transform: translateY(-2px);
        }

        .kpi-label {
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #8B9AB2;
            margin-bottom: 0.35rem;
        }

        .kpi-value {
            font-family: 'IBM Plex Mono', monospace;
            font-size: 1.55rem;
            font-weight: 600;
            color: #E6EDF3;
            line-height: 1.15;
        }

        .kpi-delta {
            font-size: 0.78rem;
            margin-top: 0.35rem;
            color: #94A3B8;
        }

        .kpi-delta.good { color: #10B981; }
        .kpi-delta.warn { color: #F59E0B; }
        .kpi-delta.info { color: #38BDF8; }

        /* Technical panel */
        .tech-panel {
            background: #121824;
            border: 1px solid #243044;
            border-radius: 8px;
            padding: 1.1rem 1.25rem;
            margin-bottom: 1rem;
            animation: fadeSlideUp 0.35s ease-out both;
        }

        .tech-panel h4 {
            margin: 0 0 0.5rem 0;
            font-size: 0.98rem;
            font-weight: 600;
            color: #E6EDF3;
        }

        .tech-panel p, .tech-panel li {
            color: #B0BDD0;
            font-size: 0.89rem;
            line-height: 1.55;
        }

        /* Diagnosis result card */
        .diag-card {
            background: #121824;
            border: 1px solid #243044;
            border-left-width: 4px;
            border-radius: 8px;
            padding: 1.05rem 1.2rem;
            margin-bottom: 0.85rem;
            animation: fadeSlideUp 0.3s ease-out both;
        }

        .diag-badge {
            display: inline-block;
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.72rem;
            font-weight: 600;
            padding: 0.18rem 0.5rem;
            border-radius: 4px;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            margin-bottom: 0.45rem;
        }

        .diag-pred {
            font-size: 1.18rem;
            font-weight: 700;
            color: #E6EDF3;
            margin: 0.15rem 0;
        }

        .diag-meta {
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.8rem;
            color: #94A3B8;
        }

        /* Clean pipeline step strip */
        .pipeline-strip {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.75rem;
            margin: 0.75rem 0 1.25rem 0;
        }

        @media (max-width: 1120px) {
            .kpi-grid, .pipeline-strip {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
            [data-testid="stHorizontalBlock"] {
                flex-wrap: wrap !important;
                gap: 1rem !important;
            }
            [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
                min-width: min(100%, 340px) !important;
                flex: 1 1 340px !important;
            }
            .block-container {
                padding-left: 1.1rem;
                padding-right: 1.1rem;
            }
        }

        @media (max-width: 640px) {
            .kpi-grid, .pipeline-strip {
                grid-template-columns: 1fr;
            }
            .block-container {
                padding-left: 0.75rem;
                padding-right: 0.75rem;
            }
        }

        .pipeline-step {
            background: #121824;
            border: 1px solid #243044;
            border-radius: 8px;
            padding: 0.85rem 1rem;
            position: relative;
        }

        .pipeline-num {
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.72rem;
            color: #38BDF8;
            font-weight: 600;
            margin-bottom: 0.25rem;
        }

        .pipeline-name {
            font-size: 0.92rem;
            font-weight: 600;
            color: #E6EDF3;
            margin-bottom: 0.25rem;
        }

        .pipeline-desc {
            font-size: 0.8rem;
            color: #8B9AB2;
            line-height: 1.45;
        }

        /* Sidebar polish */
        [data-testid="stSidebar"] {
            background-color: #0E131D;
            border-right: 1px solid #1E293B;
        }

        .sidebar-spec {
            background: #121824;
            border: 1px solid #243044;
            border-radius: 6px;
            padding: 0.75rem 0.85rem;
            font-size: 0.78rem;
            color: #94A3B8;
            line-height: 1.5;
            margin-top: 0.75rem;
        }

        .sidebar-spec code {
            color: #38BDF8;
            background: transparent;
            padding: 0;
        }

        /* Subtle dataframe border */
        [data-testid="stDataFrame"] {
            border: 1px solid #243044;
            border-radius: 8px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_html(markup: str) -> None:
    """Render HTML without leading 4-space lines that CommonMark treats as code blocks."""
    cleaned = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def render_page_header(eyebrow: str, title: str, subtitle: str) -> None:
    """Render a crisp technical page header."""
    render_html(
        f"""
        <div class="lab-header">
            <div class="lab-eyebrow">{html.escape(eyebrow)}</div>
            <h1 class="lab-title">{html.escape(title)}</h1>
            <p class="lab-subtitle">{html.escape(subtitle)}</p>
        </div>
        """
    )


def render_kpi_row(items: list[dict]) -> None:
    """Render a responsive row of KPI cards."""
    cards = []
    for idx, item in enumerate(items):
        tone = item.get("tone", "info")
        delay = f"animation-delay: {idx * 0.05:.2f}s;"
        cards.append(
            f'<div class="kpi-card" style="{delay}">'
            f'<div class="kpi-label">{html.escape(str(item["label"]))}</div>'
            f'<div class="kpi-value">{html.escape(str(item["value"]))}</div>'
            f'<div class="kpi-delta {html.escape(tone)}">{html.escape(str(item.get("delta", "")))}</div>'
            f"</div>"
        )
    render_html(f'<div class="kpi-grid">{"".join(cards)}</div>')


def style_plotly(fig, height: int = 380, title: str | None = None, bottom_legend: bool = True):
    """Apply consistent engineering chart theme to Plotly figures."""
    has_legend = any(getattr(tr, "showlegend", True) is not False and getattr(tr, "name", None) for tr in fig.data)
    layout_kwargs = dict(
        template="plotly_dark",
        paper_bgcolor="rgba(18, 24, 36, 0.0)",
        plot_bgcolor="rgba(11, 15, 23, 0.65)",
        font=dict(family="IBM Plex Sans, sans-serif", color="#CBD5E1", size=12),
        height=height,
        margin=dict(l=52, r=28, t=54 if title else 24, b=68 if (bottom_legend and has_legend) else 46),
        hoverlabel=dict(bgcolor="#121824", bordercolor="#38BDF8", font_color="#E6EDF3"),
    )
    if title:
        layout_kwargs["title"] = dict(text=title, font=dict(size=14, color="#E6EDF3"), x=0.01, y=0.96, yanchor="top")
    if bottom_legend and has_legend:
        layout_kwargs["legend"] = dict(
            orientation="h",
            yanchor="top",
            y=-0.20,
            xanchor="center",
            x=0.5,
            font=dict(size=11),
        )
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(gridcolor="#1E293B", zerolinecolor="#243044", automargin=True)
    fig.update_yaxes(gridcolor="#1E293B", zerolinecolor="#243044", automargin=True)
    return fig
