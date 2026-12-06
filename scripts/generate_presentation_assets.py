"""Generate accurate architecture and methodology diagrams for BTP presentations.

All technology, taxonomy, corner, and benchmark labels match the implemented
180 nm Level-1 6T SRAM benchmark in `circuits/core/cell_core_healthy.net` and
`INDIACom-2027/INDIACom-2027.tex`. Writes under `reports/experiments/btp_presentation/`.
"""

import shutil
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "reports" / "experiments" / "btp_presentation"
PAPER_FIG_DIR = ROOT / "INDIACom-2027" / "figures"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 13,
    "axes.labelsize": 14,
    "axes.titlesize": 16,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "figure.titlesize": 18,
})


def generate_flowchart(out_dir: Path = FIG_DIR) -> Path:
    """Generate methodology workflow diagram matching the 45-corner benchmark."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(15.5, 7.2), dpi=300)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    box_props = dict(boxstyle="round,pad=0.55,rounding_size=0.04", facecolor="#F8FAFC", edgecolor="#2563EB", linewidth=2)
    accent_box = dict(boxstyle="round,pad=0.55,rounding_size=0.04", facecolor="#EFF6FF", edgecolor="#1D4ED8", linewidth=2.5)
    result_box = dict(boxstyle="round,pad=0.55,rounding_size=0.04", facecolor="#ECFDF5", edgecolor="#059669", linewidth=2.5)

    ax.text(
        0.16, 0.74,
        "STAGE 1: NETLIST & FAULT INJECTION\n"
        "• 180 nm Level-1 6T core (1 fF caps)\n"
        "• Healthy (C0) + Access Open M5/M6 (C1)\n"
        "• Bridge Q-Qb (C2) + Vth Drift (C3, C4)",
        ha="center", va="center", bbox=box_props, fontsize=9.5, fontweight="bold", color="#0F172A",
    )

    ax.text(
        0.50, 0.74,
        "STAGE 2: 45-CORNER SPICE HARNESS\n"
        "• TT, FF, SS (global VTO & KP scaling)\n"
        "• 0.9–1.1 V, −40°C–125°C (15 V-T)\n"
        "• 9,450 Target + 315 Ref = 9,765 Runs\n"
        "• Log & DC monotonicity checks",
        ha="center", va="center", bbox=box_props, fontsize=9.5, fontweight="bold", color="#0F172A",
    )

    ax.text(
        0.84, 0.74,
        "STAGE 3: FEATURE EXTRACTION\n"
        "• Transient: IDDQ, t_write, dV_BL,\n"
        "  t_sense, V_bump\n"
        "• Butterfly DC: Inscribed-Square SNM\n"
        "• 4 Status Flags; 1,350 x 34 CSV",
        ha="center", va="center", bbox=box_props, fontsize=9.5, fontweight="bold", color="#0F172A",
    )

    ax.text(
        0.27, 0.25,
        "STAGE 4: REFERENCE NORMALIZATION\n"
        "• Ratio: x_meas / max(h_ref, delta)\n"
        "• 3 Internal Ratios (Delay, SNM, Swing/VDD)\n"
        "• M5 5 kOhm t_write CV: 15.05% -> 3.66%\n"
        "• M5 5 kOhm dV_BL CV: 36.38% -> 2.28%",
        ha="center", va="center", bbox=accent_box, fontsize=9.5, fontweight="bold", color="#1E3A8A",
    )

    ax.text(
        0.73, 0.25,
        "STAGE 5: CROSS-PVT LOCO & ATTRIBUTION\n"
        "• 4 Classifiers: RF, HistGB, DT, LogReg\n"
        "• LOCO: HistGB 99.41% | RF 99.33% (90.00% floor)\n"
        "• Joint Holdout: 99.11% (446/450)\n"
        "• Tree SHAP attribution across 5 classes",
        ha="center", va="center", bbox=result_box, fontsize=9.5, fontweight="bold", color="#064E3B",
    )

    arrow_props = dict(arrowstyle="->,head_width=0.35,head_length=0.55", color="#475569", lw=2.3)
    ax.annotate("", xy=(0.355, 0.74), xytext=(0.315, 0.74), arrowprops=arrow_props)
    ax.annotate("", xy=(0.695, 0.74), xytext=(0.645, 0.74), arrowprops=arrow_props)
    ax.annotate(
        "", xy=(0.27, 0.42), xytext=(0.84, 0.56),
        arrowprops=dict(arrowstyle="->,head_width=0.35,head_length=0.55", color="#2563EB", lw=2.3, connectionstyle="angle,angleA=-90,angleB=0,rad=8"),
    )
    ax.annotate("", xy=(0.545, 0.25), xytext=(0.455, 0.25), arrowprops=arrow_props)

    plt.title("End-to-End Methodology: Reference-Normalized 6T SRAM Fault Diagnosis", fontsize=15.5, fontweight="bold", pad=16, color="#0F172A")
    plt.tight_layout()
    out_path = out_dir / "methodology_flowchart.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved: {out_path}")
    return out_path


def generate_sram_circuit_diagram(out_dir: Path = FIG_DIR) -> Path:
    """Generate 180nm 6T SRAM architecture diagram with the four injected fault classes."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 6.5), dpi=300)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    rect = plt.Rectangle((0.02, 0.02), 0.96, 0.96, facecolor="#F8FAFC", edgecolor="#94A3B8", linewidth=1.5, transform=ax.transAxes, zorder=0)
    ax.add_patch(rect)

    inv1 = plt.Rectangle((0.26, 0.35), 0.16, 0.30, facecolor="#EFF6FF", edgecolor="#2563EB", linewidth=2.5, transform=ax.transAxes)
    inv2 = plt.Rectangle((0.58, 0.35), 0.16, 0.30, facecolor="#EFF6FF", edgecolor="#2563EB", linewidth=2.5, transform=ax.transAxes)
    ax.add_patch(inv1)
    ax.add_patch(inv2)

    # Consistent with circuits/core/cell_core_healthy.net: M2/M3 drive Q, M1/M4 drive Qb
    ax.text(0.34, 0.50, "INV 1 (Q)\nM2 (PMOS)\nM3 (NMOS)", ha="center", va="center", fontsize=12.5, fontweight="bold", color="#1E3A8A")
    ax.text(0.66, 0.50, "INV 2 (Qb)\nM1 (PMOS)\nM4 (NMOS)", ha="center", va="center", fontsize=12.5, fontweight="bold", color="#1E3A8A")

    ax.plot([0.10, 0.26], [0.50, 0.50], "k-", lw=2.5)
    ax.plot([0.74, 0.90], [0.50, 0.50], "k-", lw=2.5)
    ax.plot([0.42, 0.50, 0.50, 0.58], [0.55, 0.55, 0.45, 0.45], color="#0F172A", lw=2.5)
    ax.plot([0.58, 0.50, 0.50, 0.42], [0.55, 0.55, 0.45, 0.45], color="#0F172A", lw=2.5, ls="--")

    ax.plot([0.18, 0.18], [0.50, 0.85], color="#DC2626", lw=3)
    ax.plot([0.82, 0.82], [0.50, 0.85], color="#DC2626", lw=3)
    ax.plot([0.18, 0.82], [0.85, 0.85], color="#DC2626", lw=3)
    ax.text(0.50, 0.89, "Wordline (WL) -> Access NMOS M5 (left) / M6 (right)", ha="center", va="center", fontsize=12, fontweight="bold", color="#DC2626")

    ax.plot([0.10, 0.10], [0.15, 0.85], color="#059669", lw=3)
    ax.plot([0.90, 0.90], [0.15, 0.85], color="#059669", lw=3)
    ax.text(0.10, 0.90, "BL", ha="center", va="center", fontsize=14, fontweight="bold", color="#059669")
    ax.text(0.90, 0.90, "BLB", ha="center", va="center", fontsize=14, fontweight="bold", color="#059669")

    ax.text(0.225, 0.545, "Q (1 fF)", ha="center", va="bottom", fontsize=11, fontweight="bold", color="#0F172A")
    ax.text(0.775, 0.545, "Qb (1 fF)", ha="center", va="bottom", fontsize=11, fontweight="bold", color="#0F172A")

    f_box = dict(boxstyle="round,pad=0.3", facecolor="#FEF3C7", edgecolor="#D97706", lw=1.5)
    ax.text(0.50, 0.70, "Class 2: Resistive Bridge Q–Qb\n(0.5, 1, 2, 5, 10 kOhm)", ha="center", va="center", bbox=f_box, fontsize=10.5, fontweight="bold", color="#92400E")
    ax.text(0.18, 0.36, "Class 1: Access Open\n(M5 or M6 bitline side,\n0.2–10 kOhm)", ha="center", va="center", bbox=f_box, fontsize=10.5, fontweight="bold", color="#92400E")
    ax.text(0.34, 0.19, "Class 3: Storage Vth Drift\n(M1–M4 |VTO| +5% to +30%)", ha="center", va="center", bbox=f_box, fontsize=10.5, fontweight="bold", color="#92400E")
    ax.text(0.68, 0.19, "Class 4: Access Vth Drift\n(M5–M6 |VTO| +5% to +30%)", ha="center", va="center", bbox=f_box, fontsize=10.5, fontweight="bold", color="#92400E")

    plt.title("180 nm Level-1 6T SRAM Core & Four Injected Fault Classes", fontsize=15.5, fontweight="bold", pad=15, color="#0F172A")
    plt.tight_layout()
    out_path = out_dir / "sram_architecture_faults.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved: {out_path}")
    return out_path


def copy_verified_butterfly(out_dir: Path = FIG_DIR) -> Path:
    """Copy the LTspice-derived nominal hold butterfly plot rather than synthesizing fake curves."""
    out_dir.mkdir(parents=True, exist_ok=True)
    src = PAPER_FIG_DIR / "snm_butterfly_diagram.png"
    dst = out_dir / "snm_butterfly_diagram.png"
    if src.exists():
        shutil.copy2(src, dst)
        print(f"Copied verified butterfly figure: {dst}")
    return dst


if __name__ == "__main__":
    generate_flowchart()
    generate_sram_circuit_diagram()
    copy_verified_butterfly()
    print("All presentation visual assets generated cleanly!")
