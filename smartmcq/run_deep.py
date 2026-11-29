"""
Five-fold results for the neural models under both splits.

    python -m smartmcq.run_deep

Results are saved after every model, so a stopped run can be continued.
"""
import json
import time

import numpy as np

from .data import load
from .deep import DEVICE, make_models
from .evaluate import RESULTS, cross_validate


def main():
    rows = load("train")
    path = RESULTS / "deep.json"
    report = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"device": DEVICE, "models": {}}
    for name in make_models("grouped"):
        for kind in ("grouped", "random"):
            if kind in report["models"].get(name, {}):
                continue
            np.random.seed(42)
            started = time.time()
            result = cross_validate(rows, make_models(kind)[name], kind)
            result["minutes"] = round((time.time() - started) / 60, 1)
            report["models"].setdefault(name, {})[kind] = result
            RESULTS.mkdir(exist_ok=True)
            path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(f"{name:46} {kind:8} MAP@3 {result['map3_mean']:.3f} ± {result['map3_std']:.3f}"
                  f"  ({result['minutes']} min)", flush=True)


if __name__ == "__main__":
    main()
