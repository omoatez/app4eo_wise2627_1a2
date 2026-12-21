import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def read_results(run):
    summary = json.loads((run / "results.json").read_text())
    if summary.get("smoke_test") is not False or not summary.get("checkpoint"):
        raise ValueError("Report evaluation requires a non-smoke result with a checkpoint.")
    metrics = summary["metrics"]
    if not metrics or any(not math.isfinite(value) for value in metrics.values()):
        raise ValueError("Missing or non-finite test metrics")
    return summary


def evaluate(run, output):
    summary = read_results(run)
    with (run / "metrics.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    primary = (
        "accuracy_macro"
        if "test/accuracy_macro" in summary["metrics"]
        else "average_precision_macro"
    )
    validation = [row for row in rows if row.get(f"val/{primary}")]
    if not validation:
        raise ValueError("No validation history for the monitored metric")
    best = max(validation, key=lambda row: float(row[f"val/{primary}"]))
    output.mkdir(parents=True, exist_ok=True)
    for filename, per_class in (("test_summary.csv", False), ("test_per_class.csv", True)):
        with (output / filename).open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["metric", "class", "value"])
            for key, value in sorted(summary["metrics"].items()):
                parts = key.split("/", 2)
                if (len(parts) == 3) == per_class:
                    writer.writerow([parts[1], parts[2] if per_class else "", value])
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for axis, metric in zip(axes, ("loss", primary), strict=True):
        for phase in ("train", "val"):
            key = f"{phase}/{metric}"
            values = [row for row in rows if row.get(key)]
            axis.plot(
                [int(float(row["epoch"])) + 1 for row in values],
                [float(row[key]) for row in values],
                label=phase,
            )
        axis.axvline(int(float(best["epoch"])) + 1, color="gray", linestyle=":")
        axis.set(xlabel="Epoch (one-based)", ylabel=metric.replace("_", " "))
        axis.legend()
    figure.tight_layout()
    figure.savefig(output / "learning_curves.png", dpi=200)
    plt.close(figure)
    (output / "provenance.json").write_text(
        json.dumps(
            {
                "source_run": str(run.resolve()),
                "recorded_checkpoint": summary["checkpoint"],
                "validation_metric": primary,
                "best_validation_epoch_one_based": int(float(best["epoch"])) + 1,
                "best_validation_value": float(best[f"val/{primary}"]),
                "hparams_yaml": (run / "hparams.yaml").read_text(),
                "metric_units": "Fractions, except loss; multiply scores by 100 for percent.",
            },
            indent=2,
        )
        + "\n"
    )


def evaluate_tree(root, output):
    if not root.is_dir():
        raise ValueError("Input must be an extracted run directory")
    candidates = sorted(
        {
            path.parent
            for name in ("results.json", "hparams.yaml", "metrics.csv")
            for path in root.rglob(name)
        }
    )
    if not candidates:
        raise ValueError("No run metadata found; extract the downloaded archive first")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "evaluation_status.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["run", "status", "detail"])
        for run in candidates:
            relative = run.relative_to(root)
            try:
                evaluate(run, output / relative)
            except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
                writer.writerow([str(relative), "needs_review", str(error)])
            else:
                writer.writerow([str(relative), "evaluated", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evaluate_tree(args.run, args.output)
    print(args.output)
