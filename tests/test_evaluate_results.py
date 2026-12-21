import json

import pytest

from evaluate_results import read_results


@pytest.mark.parametrize(
    "smoke,checkpoint", [(True, "best.ckpt"), (False, ""), (None, "best.ckpt")]
)
def test_report_excludes_smoke_and_unverified_results(tmp_path, smoke, checkpoint):
    (tmp_path / "results.json").write_text(
        json.dumps(
            {"smoke_test": smoke, "checkpoint": checkpoint, "metrics": {"test/f1_macro": 0.9}}
        )
    )
    with pytest.raises(ValueError, match="non-smoke"):
        read_results(tmp_path)


def test_report_preserves_test_metric_instead_of_validation_score(tmp_path):
    summary = {
        "smoke_test": False,
        "checkpoint": "/original/server/best.ckpt",
        "metrics": {"test/f1_macro": 0.9},
    }
    (tmp_path / "results.json").write_text(json.dumps(summary))
    assert read_results(tmp_path) == summary


def test_tree_preserves_jobs_and_continues_after_incomplete_run(tmp_path, monkeypatch):
    import csv

    import evaluate_results

    root = tmp_path / "runs"
    for job in ("274", "405"):
        run = root / job / "code/outputs/eurosat-ResNet18/version_0"
        run.mkdir(parents=True)
        (run / "hparams.yaml").write_text("{}")
    destinations = []

    def evaluate(run, output):
        if "274" in run.parts:
            raise FileNotFoundError("results.json missing")
        destinations.append(output)

    monkeypatch.setattr(evaluate_results, "evaluate", evaluate)
    output = tmp_path / "report"
    evaluate_results.evaluate_tree(root, output)
    rows = list(csv.DictReader((output / "evaluation_status.csv").open()))
    assert [row["status"] for row in rows] == ["needs_review", "evaluated"]
    assert destinations == [output / "405/code/outputs/eurosat-ResNet18/version_0"]
