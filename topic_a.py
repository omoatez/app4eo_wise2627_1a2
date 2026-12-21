import argparse
import csv
from pathlib import Path

from experiments import parser, run

GRID = [(1.25, 1.05, 1.205), (1.25, 1.10, 1.15), (1.50, 1.05, 1.10), (1.50, 1.10, 1.05)]

JOBS = (
    ["baseline"]
    + [f"grid-{i}" for i in range(4)]
    + [f"compound-{i}" for i in (2, 3)]
    + [f"{axis}-{i}" for axis in ("depth", "width", "resolution") for i in (1, 2, 3)]
    + [f"efficientnet-b{i}-{weights}" for i in range(3) for weights in ("scratch", "pretrained")]
)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--accelerator", default="gpu")
    cli.add_argument("--output-dir", type=Path, default=Path("outputs/topic-a"))
    cli.add_argument("--dataset-path", type=Path)
    cli.add_argument("--dry-run", action="store_true")
    cli.add_argument("--job", choices=JOBS, required=True)
    cli.add_argument("--winner", type=int, choices=range(len(GRID)))
    options = cli.parse_args(argv)
    if options.job.startswith("compound-") and options.winner is None:
        cli.error("Compound jobs require --winner: the best validation grid index (0–3)")
    results = []

    def experiment(name, arch="ResNet-6-scaled", coefficients=(1, 1, 1), phi=0, pretrained=False):
        argv = [
            "--arch-name",
            arch,
            "--no-early-stopping",
            "--profile",
            "--accelerator",
            options.accelerator,
            "--output-dir",
            str(options.output_dir / name),
            "--phi",
            str(phi),
        ]
        for key, value in zip(("alpha", "beta", "gamma"), coefficients, strict=False):
            argv += ["--" + key, str(value)]
        if pretrained:
            argv += ["--pretrained"]
        if options.dataset_path:
            argv += ["--dataset-path", str(options.dataset_path)]
        print(name, " ".join(argv), flush=True)
        if options.dry_run:
            return None
        result = run(parser().parse_args(argv))
        results.append(
            {
                "experiment": name,
                "validation_best": result["validation_best"],
                **result["complexity"],
                **result["metrics"],
            }
        )
        keys = list(dict.fromkeys(key for row in results for key in row))
        with (options.output_dir / "comparison.csv").open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=keys)
            writer.writeheader()
            writer.writerows(results)
        return result["validation_best"]

    job = options.job
    if job == "baseline":
        experiment(job)
    elif job.startswith("grid-"):
        experiment(job, coefficients=GRID[int(job[-1])], phi=1)
    elif job.startswith("compound-"):
        experiment(job, coefficients=GRID[options.winner], phi=int(job[-1]))
    elif job.startswith(("depth-", "width-", "resolution-")):
        axis, level = job.split("-")
        coefficients = {"depth": (2, 1, 1), "width": (1, 2**0.5, 1), "resolution": (1, 1, 2**0.5)}[
            axis
        ]
        experiment(job, coefficients=coefficients, phi=int(level))
    else:
        _, variant, weights = job.split("-")
        experiment(job, arch=f"EfficientNet-{variant.upper()}", pretrained=weights == "pretrained")


if __name__ == "__main__":
    main()
