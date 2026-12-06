"""Plot development Random Forest LOCO accuracy for one process group.

Run from the repo root:  python scripts/redraw_fig3_grid.py
Reads:  reports/final_results/comparison_table.csv
Writes under reports/experiments/development_rf_grid/.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
TABLE = ROOT / "reports" / "final_results" / "comparison_table.csv"
DATASET = ROOT / "data" / "sram_fault_dataset.csv"
FIG_DIR = ROOT / "reports" / "experiments" / "development_rf_grid"

TEMPS = [-40, 0, 27, 75, 125]
VDDS = [0.9, 1.0, 1.1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--process", choices=("TT", "FF", "SS"), default="TT")
    args = parser.parse_args()
    corners = pd.read_csv(DATASET, usecols=["corner_id", "process_corner", "temperature_c", "vdd_v"]).drop_duplicates()
    t = pd.read_csv(TABLE)
    t = t[(t["model"] == "RandomForest") & (t["protocol"] == "leave_one_corner_out")].copy()
    t = t.merge(corners, left_on="corner", right_on="corner_id", how="left", validate="many_to_one")
    if t["corner_id"].isna().any():
        raise ValueError("A saved development fold has no matching dataset corner.")
    t = t.loc[t["process_corner"].eq(args.process)]

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    output = FIG_DIR / f"rf_grid_{args.process}.png"
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, fs in zip(axes, ["raw", "invariant"]):
        s = t[t["feature_set"] == fs]
        grid = np.full((len(VDDS), len(TEMPS)), np.nan)
        for _, r in s.iterrows():
            grid[VDDS.index(r["vdd_v"]), TEMPS.index(r["temperature_c"])] = r["accuracy"]
        im = ax.imshow(grid, vmin=0.5, vmax=1.0, cmap="YlGnBu", aspect="auto")
        ax.set_xticks(range(len(TEMPS)))
        ax.set_xticklabels([f"{x}" for x in TEMPS])
        ax.set_yticks(range(len(VDDS)))
        ax.set_yticklabels([f"{v:.1f}" for v in VDDS])
        ax.set_xlabel("Held-out temperature (°C)")
        ax.set_title(f"{fs.capitalize()} features")
        for i in range(len(VDDS)):
            for j in range(len(TEMPS)):
                v = grid[i, j]
                if not np.isnan(v):
                    ax.text(j, i, f"{v:.3f}", ha="center", va="center",
                            color="white" if v > 0.85 else "black", fontsize=9)
    axes[0].set_ylabel("Held-out VDD (V)")
    fig.colorbar(im, ax=axes, label="LOCO accuracy")
    fig.suptitle(f"Development Random Forest LOCO accuracy ({args.process})")
    fig.savefig(output, dpi=300, bbox_inches="tight")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
