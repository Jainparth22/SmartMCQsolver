"""The results table reads both result layouts."""
import json

from smartmcq.report import markdown, results_table


def test_table_reads_split_comparisons_and_grouped_only_experiments(tmp_path):
    score = {"map3_mean": 0.5, "map3_std": 0.01, "accuracy_mean": 0.3}
    (tmp_path / "deep.json").write_text(json.dumps({"models": {"m": {"grouped": score, "random": score}}}))
    (tmp_path / "finetune.json").write_text(json.dumps({"frozen": score}))
    rows = results_table(tmp_path)
    assert [r["Random"] for r in rows] == ["0.500", "not run"]
    assert rows[1]["Model"].startswith("RoBERTa-base")
    assert markdown(rows).count("\n") == 3
