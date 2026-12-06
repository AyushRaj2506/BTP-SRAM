"""Recompute the joint corner and fault-parameter holdout."""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.reproduce_manuscript_checks import DATASET, FLAGS, RATIO_INPUTS, joint_holdout_predictions

DEFAULT_OUTPUT = ROOT / "reports" / "final_results" / "joint_holdout_experiment_c.csv"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write-report",
        action="store_true",
        help="Write the recomputed summary to reports/final_results/joint_holdout_experiment_c.csv",
    )
    args = parser.parse_args()

    data = pd.read_csv(DATASET)
    feature_sets = {
        "Full Invariant (12 Features)": RATIO_INPUTS,
        "Parametric Ratios Only (8 Features, No Flags)": RATIO_INPUTS[:-len(FLAGS)],
        "Matched Analog Ratios Only (5 Features)": RATIO_INPUTS[:5],
        "Functional Flags Only (4 Features)": FLAGS,
    }
    results = []
    for name, columns in feature_sets.items():
        actual, predicted, corners = joint_holdout_predictions(data, columns)
        labels = np.unique(actual)
        correct = actual == predicted
        scores = pd.Series(correct).groupby(corners).mean()
        row = {
            "Feature_Set": name,
            "Accuracy": correct.mean(),
            "Balanced_Acc": recall_score(actual, predicted, labels=labels, average="macro", zero_division=0),
            "Macro_F1": f1_score(actual, predicted, labels=labels, average="macro", zero_division=0),
            "Mean_Corner_Acc": scores.mean(),
            "Worst_Corner_Floor": scores.min(),
            "Best_Corner": scores.max(),
        }
        results.append(row)
        print(f"{name}: {correct.sum()}/{len(actual)}, accuracy {row['Accuracy']:.2%}, "
              f"balanced accuracy {row['Balanced_Acc']:.2%}, faulty-class macro-F1 {row['Macro_F1']:.2%}", flush=True)

    if args.write_report:
        pd.DataFrame(results).to_csv(DEFAULT_OUTPUT, index=False)
        print(f"Saved {DEFAULT_OUTPUT}")


if __name__ == "__main__":
    main()
