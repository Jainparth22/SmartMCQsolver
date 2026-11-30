"""
Five-fold evaluation under both kinds of split.

    python -m smartmcq.evaluate            # baselines, writes results/baselines.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .baselines import BASELINES
from .data import answers, folds, load, question_groups
from .metrics import CHANCE, accuracy, map_at_3

RESULTS = Path(__file__).resolve().parent.parent / "results"


def cross_validate(rows, model, kind):
    scores, hits = [], []
    for train, val in folds(rows, kind):
        predicted = model(rows, train, val)
        truth = answers([rows[i] for i in val])
        scores.append(map_at_3(predicted, truth))
        hits.append(accuracy(predicted, truth))
    return {"map3_mean": round(float(np.mean(scores)), 4), "map3_std": round(float(np.std(scores)), 4),
            "accuracy_mean": round(float(np.mean(hits)), 4)}


def run(models, rows):
    groups = question_groups(rows)
    report = {"rows": len(rows), "question_groups": int(len(set(groups))), "chance_map3": round(CHANCE, 4),
              "models": {}}
    for name, model in models.items():
        report["models"][name] = {kind: cross_validate(rows, model, kind) for kind in ("random", "grouped")}
        r = report["models"][name]
        print(f"{name:36} random {r['random']['map3_mean']:.3f}   grouped {r['grouped']['map3_mean']:.3f}"
              f" ± {r['grouped']['map3_std']:.3f}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--out", default=str(RESULTS / "baselines.json"))
    args = parser.parse_args()
    report = run(BASELINES, load("train"))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
