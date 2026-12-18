# Fourier regularization of the backward heat conduction problem with interactive fuzzy data

Python code and numerical results for the manuscript

> Y. Alipour, R. Pourgholi, M. Moallem,
> *An interaction threshold for Fourier regularization of the backward heat conduction problem with fuzzy data*
> (submitted for publication).

The code computes exact level sets of the Fourier-regularized temperature for fuzzy error fields with an
interaction length, guaranteed enclosures of the earlier temperature, and all tables and figures of the manuscript.
All test records are synthetic and are generated from fixed random seeds.

## Requirements

Python 3.10 or later with NumPy, SciPy and Matplotlib (see `requirements.txt`). The results in this repository
were produced with Python 3.10.11, NumPy 2.2.6, SciPy 1.15.3 and Matplotlib 3.10.9.

```
pip install -r requirements.txt
```

## Usage

```
cd code
python run_experiments.py            # all experiments; finished ones are skipped
python run_experiments.py --force    # recompute everything
python run_experiments.py peak sine  # selected experiments
python benchmark_methods.py          # comparison with classical regularization methods
python make_figures.py               # figures from the stored results, written to figures/
```

Each experiment is checkpointed in `results/<name>.json` (arrays in `results/<name>.npz`), so an interrupted
run can be restarted. The stored results are included, and `make_figures.py` works without recomputation.
A full recomputation takes a few minutes on a desktop computer.

## Files

| File | Content |
|---|---|
| `code/fbhcp.py` | Tapered Fourier filter, kernels, amplification factors, bias and window terms, peak bounds |
| `code/run_experiments.py` | All experiments, with checkpoints |
| `code/benchmark_methods.py` | Hard cut-off, Tikhonov and quasi-boundary value regularization with the discrepancy principle |
| `code/make_figures.py` | Figures from the stored results |
| `results/` | Stored numerical results |

## Experiments and where they are used

| Experiment | Used for |
|---|---|
| `amplification`, `rates`, `vartaper` | Amplification factor, convergence rates, fixed and variable taper (Figure 1) |
| `interaction` | Same pointwise membership, different interaction (Table 1, Figure 2) |
| `peak` | Fuzzy peak temperature (Table 2) |
| `gauss_T1_eps6e2`, `gauss_T1_eps6e4`, `gauss_T10_eps6e2` | Gaussian profile (Table 3) |
| `benchmark_methods.py` | Comparison with classical methods (Table 4) |
| `gauss_fig` | Gaussian profile, curves and surfaces (Figures 3 and 4) |
| `surf_T10`, `surf_T100`, `T100_early` | Long final times (Figures 5 and 6) |
| `sine` | Sinusoidal profile (Table 5, Figure 7) |
| `timing` | Computing times |

## License

MIT License, see `LICENSE`.
