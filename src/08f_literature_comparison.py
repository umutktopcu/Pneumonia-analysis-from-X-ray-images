"""Why papers on this dataset report ~99%: the same models scored under three evaluation set-ups.

  val_acc_05          : patient-disjoint validation split of the training folder, threshold 0.5
                        (same distribution as training = what an 80/10/10 re-split of the train folder measures)
  test_acc_05         : official test set, threshold 0.5
  test_acc_val_sens95 : official test set, threshold chosen on validation (our protocol, rule D13)
  test_acc_oracle     : official test set, accuracy-maximising threshold chosen ON THE TEST SET (optimistic, not valid)

Usage (from project root): python src/08f_literature_comparison.py
Output: outputs/08_review/literature_comparison.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

from metrics import roc_auc
from runs import RUNS, load_predictions

OUT = Path("outputs/08_review/literature_comparison.csv")


def accuracy(y, s, t) -> float:
    return float(((s >= t) == y).mean())


def best_accuracy(y, s) -> float:
    return max(accuracy(y, s, t) for t in np.unique(s))


def main():
    thr = pd.read_csv("outputs/06_evaluation/thresholds.csv").query("rule == 'val_sens95'").set_index("model")
    rows = []
    for run_dir in sorted(p for p in RUNS.iterdir() if (p / "predictions.csv").exists()):
        pr = load_predictions(run_dir)
        v, t = pr[pr["split"] == "val"], pr[pr["split"] == "test"]
        yv, sv, yt, st = v["label"].to_numpy(), v["score"].to_numpy(), t["label"].to_numpy(), t["score"].to_numpy()
        rows.append({"run": run_dir.name, "val_auc": roc_auc(yv, sv), "val_acc_05": accuracy(yv, sv, 0.5),
                     "test_auc": roc_auc(yt, st), "test_acc_05": accuracy(yt, st, 0.5),
                     "test_acc_val_sens95": (accuracy(yt, st, thr.loc[run_dir.name, "threshold"])
                                             if run_dir.name in thr.index else np.nan),
                     "test_acc_oracle": best_accuracy(yt, st)})
    table = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT, index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
