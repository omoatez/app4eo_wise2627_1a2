# APP4EO

Train and compare image classifiers on EuroSAT, tinyBEN, and Caltech101. Topic A explores how depth, width, and image resolution affect classification.

## Run locally

Use Python 3.11 and place the extracted datasets in `untracked-files/` (`EuroSAT/`, `tinyBEN/`, or `caltech101/`).

```sh
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev,analysis]'
python experiments.py --dataset eurosat --arch-name ResNet-6
```

Use `--dataset-path PATH` for another data location and `--help` for options. Results and checkpoints go to `outputs/`. Run tests with `pytest -q`.

## Topic A and GPU runs

Preview with `python topic_a.py --job baseline --dry-run`; train with `python topic_a.py --job baseline --accelerator gpu`. See [TOPIC_A.md](TOPIC_A.md) for the benchmark protocol.

For the GPU portal, set `JOB` in `run_gpu.py` (currently `grid-1`) and use it as the entry point. The runner expects datasets under `$DATA_DIR/untracked-files`. Set `WINNER` to the best completed grid run's validation index before running `compound-2` or `compound-3`.

## Files

| File | What it does |
| --- | --- |
| `experiments.py` | Runs training and evaluation. |
| `run_gpu.py`, `topic_a.py` | Select and run Topic A experiments. |
| `models.py`, `base.py` | Define networks and shared training steps. |
| `data/` | Load datasets, create splits, and preprocess images. |
| `features.py`, `analysis.py` | Save features and plot images or embeddings. |
| `evaluate_results.py` | Export result tables and learning curves. |
| `tests/` | Check data handling and training behavior. |
| `pyproject.toml` | Lists dependencies and project settings. |

Export results with `python evaluate_results.py PATH_TO_RUN --output report/results`.

## Report

`report/latex/app4eo-report.tex` contains the report, with tables and UMAP figures alongside it. Compile it from that folder with `pdflatex` twice, or select it as the main document in Overleaf. Missing experiments are marked in the report; a compiled PDF is still needed for the final hand-in.
