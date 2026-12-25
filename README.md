# Exponential–Nemytskii Neural Operators

Code and results for

> Jingye Li and Jinglai Li, *Exponential–Nemytskii Neural Operators: Learning Field Evolution Across Step Sizes*.

ENNO advances a field by one exponential Euler step of any size `s`:

    v = exp(s A) u,     u(t + s) ≈ v + s f(v, ∂v, ...)

`A` is a learned differential operator with constant coefficients (a polynomial Fourier symbol), `f` a pointwise neural
network acting on `v` and its derivatives. One trained model predicts across step sizes, also sizes not used in training.

The repository contains the model, all baselines but one, the training and evaluation scripts of every experiment in the
paper and its supplement, and the stored results from which the tables and figures are made. Not included is the ConvLSTM
baseline of the SEVIR example:

> X. Shi, Z. Chen, H. Wang, D.-Y. Yeung, W.-k. Wong and W.-c. Woo, *Convolutional LSTM Network: A Machine Learning Approach
> for Precipitation Nowcasting*, Advances in Neural Information Processing Systems 28, 802–810, 2015.

We used the ConvLSTM cell of <https://github.com/TUM-LMF/MTLCC-pytorch>; the settings are given in the supplement.

## Contents

| Folder | Content |
|---|---|
| `enno/` | the model in one (`model.py`) and two (`model_nd.py`) space dimensions, coupled latent fields (`coupled_nd.py`), error measures of the APEBench data (`scoring.py`) |
| `train_enno.py`, `run_apebench_net.py` | training of ENNO and of the APEBench networks on APEBench scenarios (1D and 2D) |
| `kdv/` | KdV: data, ENNO, OSG-FNO, KNO, TI-DeepONet, NOMAD, E-WSINDy, evaluation, ablations |
| `swift_hohenberg/` | Swift–Hohenberg: the same for ENNO, FNO, OSG-FNO, KNO, E-WSINDy |
| `flume/` | solitary waves in a wave flume |
| `sevir/` | SEVIR satellite imagery (6.9 µm water vapour, IR069) |
| `apebench_1d/` | five one-dimensional APEBench scenarios; step-size rule |
| `resolution/` | evaluation of the trained models on other grids |
| `analysis/` | step sweeps, stability bounds, recovered right-hand sides, figures |
| `cost/` | training and inference time, FLOPs, memory |
| `baselines/` | one-dimensional OSG-FNO; weak-form SINDy in one and two dimensions |
| `third_party/` | reduced copies of KoopmanLab and DUE (own licences, see `THIRD_PARTY.md`) |
| `data/` | empty; `data/README.md` describes every data file and how to obtain it |
| `results/` | stored results of the paper; `results/README.md` describes the files |
| `environment/` | package versions |

## Installation

Linux, Python 3.10, an NVIDIA GPU. ENNO and the APEBench networks use JAX, all other baselines PyTorch; the two are kept in
separate environments:

```bash
python3.10 -m venv .venv-jax   && .venv-jax/bin/pip install -r environment/requirements-jax.txt
python3.10 -m venv .venv-torch && .venv-torch/bin/pip install -r environment/requirements-torch.txt
```

The run scripts activate them through `env_jax.sh` and `env_torch.sh`; to use other environments, set `ENNO_JAX_VENV` and
`ENNO_TORCH_VENV` to their folders. All commands are run from this folder.

## Tables and figures from the stored results

No GPU and no data are needed (the APEBench summary needs the JAX environment, the figures need Matplotlib):

```bash
python kdv/ablation_table.py                              # KdV: ENNO row of the main table, ablations
python kdv/summarize.py METHOD [METHOD ...]               # KdV: t_1/2, t_1, t_5, t_10 of any runs in results/kdv
python swift_hohenberg/summarize_sh2d.py [--dir sh2d_ablation | sh2d_degree]
python flume/summarize_mw.py
python sevir/table_ir069f.py
python resolution/table.py
python cost/make_table.py
python apebench_1d/summarize_bench1d.py phy_kdv           # and phy_burgers_sc, phy_ks, phy_ks_cons, phy_fisher
python apebench_1d/plot_bench1d.py
python analysis/plot_long_rollouts.py . all.pdf kdv.pdf sh5.pdf sh20.pdf
python analysis/plot_prediction_step_sweeps.py step_sweeps.pdf
python flume/plot_soliton_fig.py results/flume/mw_d4_s0/test_predictions.npz soliton.pdf
python sevir/plot_ir069.py
```

## Reproducing the experiments

First obtain the data (`data/README.md`). Each script holds the exact commands and settings of the reported runs (five
seeds, 0 to 4, unless noted).

| Part of the paper | Command | Results |
|---|---|---|
| KdV: main table | `bash kdv/run_kdv.sh PART`, `PART` = `enno`, `osgfno`, `tideeponet`, `nomad`, `kno`, `ewsindy`, `persistence` | `results/kdv` |
| KdV: symbol degree, ablations | `PART` = `degree`, `steps`, `latent`, `clean` | `results/kdv` |
| KdV: recovered coefficients | `PART` = `tables` | `results/kdv/effective_coefs_*.json`, `transport_check.json` |
| Swift–Hohenberg: main table | `python swift_hohenberg/sh2d_main.py` | `results/sh2d_main` |
| Swift–Hohenberg: ablations, symbol degree | `bash swift_hohenberg/sh2d_ablation.sh`, `sh2d_degree.sh` (arguments in the files) | `results/sh2d_ablation`, `sh2d_degree` |
| Swift–Hohenberg: recovered coefficients | `python swift_hohenberg/effective_coefs.py` | `results/sh2d_main/effective_coefs.json` |
| Prediction across step sizes | `python analysis/step_sweep_kdv.py`, `step_sweep_sh.py` | `results/analysis` |
| Wave flume | `bash flume/run_flume.sh PART` | `results/flume` |
| SEVIR | `bash sevir/run_sevir.sh PART` | `results/sevir` |
| Supplement: hypotheses and constants of the stability bounds | `python analysis/export_weights.py`, then `stability_states.py kdv`, `stability_states.py sh`, `stability_constants.py` | `results/analysis` |
| Not reported in the paper: recovered right-hand sides | `python analysis/reconstruction_kdv.py`, `reconstruction_sh.py` | `results/analysis` |
| Supplement: computational cost | `bash cost/train_all.sh GPU`, `cost/infer_all.sh GPU`, `cost/ewsindy_cpu.sh` | `results/cost` |
| Supplement: other grids | `python resolution/make_ref.py --case kdv` and `--case sh`, then `bash resolution/run_all.sh GPU jax`, `... torch` | `results/resolution` |
| Supplement: APEBench | `bash apebench_1d/bench1d_all.sh` (three seeds) | `results/enno/bench1d`, `results/apebench/bench1d` |

Training one ENNO model takes about 2 minutes on KdV and 40 minutes on Swift–Hohenberg (one V100) and 2.5 hours on SEVIR
(one A100, ten input frames).

Training again overwrites the stored results of the same name; copy `results/` first to keep them. Repeated GPU runs with the
same seed can differ slightly because some GPU operations are not deterministic.

`kdv/train_kno.py` is a shortened version of the script with which the stored KNO models on KdV were trained; with seed 0 it
reproduces the weights of the stored model exactly.

## Licence

Our code is released under the MIT licence (`LICENSE`), except the folder `third_party/`, whose parts keep their own
licences (`THIRD_PARTY.md`).
