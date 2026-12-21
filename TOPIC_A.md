Topic A
=======

Install profiling support with pip install -e '.[analysis]'.
Preview: python topic_a.py --job baseline --dry-run
Train on the GPU machine: python topic_a.py --job baseline --accelerator gpu

Select one job per submission in run_gpu.py (see README.md). The suite includes a fresh baseline, four phi=1 candidates, the validation winner
at phi=2/3, nine single-axis controls, and six EfficientNet comparisons.
All use EuroSAT, seed 42, flip augmentation, AdamW, 30 epochs and no early stopping.
Existing General Task runs are retained, but are not reused as controlled baselines.
Results and comparison.csv are written under outputs/topic-a.

Depth rounds upward, channels to multiples of eight, resolution to pixels.
The four grid candidates all produce two blocks per stage at phi=1: this coarse
depth discretization limits what the grid establishes about alpha.
Single-axis budgets are theoretical 2**phi; compare measured FLOPs, not assumed
equality. fvcore counts one multiply-add as one FLOP; unsupported operations are
recorded. EfficientNet uses 224/240/260 pixel inputs and timm's spectral weight
adaptation, with the same training-set normalization as the other models.

Plot test accuracy against parameters and FLOPs from comparison.csv after training.
Do not claim compound scaling wins before observing the results. Discuss fixed
ground sample distance, interpolation versus new information, and ImageNet NAS
transfer to multispectral data. The theoretical overview and final interpretation
still belong in the report; this implementation does not fabricate results.
