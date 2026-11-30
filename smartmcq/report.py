"""
One table from the saved result files, used by the demo and the README.

    python -m smartmcq.report      # prints it as Markdown
"""
import json

from .evaluate import RESULTS

FILES = ("baselines", "deep", "stacking", "llm", "finetune")
PREFIX = {"finetune": "RoBERTa-base multiple choice, "}


def results_table(folder=RESULTS):
    rows = []
    for name in FILES:
        path = folder / f"{name}.json"
        if not path.exists():
            continue
        report = json.loads(path.read_text(encoding="utf-8"))
        for model, result in report.get("models", report).items():
            grouped = result.get("grouped", result)  # some experiments are grouped-only
            random = result.get("random")
            rows.append({"Model": PREFIX.get(name, "") + model,
                         "Grouped": f"{grouped['map3_mean']:.3f} ± {grouped['map3_std']:.3f}",
                         "Random": f"{random['map3_mean']:.3f}" if random else "not run"})
    return rows


def markdown(rows):
    lines = ["| Model | Grouped | Random |", "|---|---|---|"]
    lines += [f"| {r['Model']} | {r['Grouped']} | {r['Random']} |" for r in rows]
    return "\n".join(lines)


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    print(markdown(results_table()))
