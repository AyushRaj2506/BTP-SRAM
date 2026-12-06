"""Reproduce the six faulty-only leave-one-severity-out folds in Table V."""

from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.reproduce_manuscript_checks import DATASET, severity_holdout


def main():
    data = pd.read_csv(DATASET)
    for rank, test, predicted in severity_holdout(data):
        correct = predicted == test["fault_class"]
        print(f"S{rank}: {correct.sum()}/{len(test)} correct ({correct.mean():.2%})")
        if rank == 1:
            opens = test["fault_class"].eq(1)
            print(f"Weakest access-path opens: {correct[opens].sum()}/{opens.sum()} correct ({correct[opens].mean():.2%})")


if __name__ == "__main__":
    main()
