# Stored results

One folder per run, `<name>_s<seed>`. `t_k` is the k-th observation interval after the common start frame 9 of the test
trajectories. Models: `.eqx` (Equinox, JAX) and `.pt` (PyTorch).

## `kdv/`

| Run name | Method |
|---|---|
| `enno_roll10_t12_nt50_w32d3_silu` | ENNO (main model, `d = 3`, step sizes {1, 2} intervals) |
| `..._deg1`, `_deg2`, `_deg4` | symbol degree 1, 2, 4 |
| `enno_roll10_t1_...`, `_t15_...`, `_t125_...` | training step sizes {1}, {1, 5}, {1, 2, 5} |
| `..._deg1_lat4`, `_deg3_lat4` | encoder and decoder with four latent fields |
| `..._clean` | training without noise |
| `osgfno_A_w22m24_b512_sg1` | OSG-FNO, prediction by repeated one-interval steps; `..._direct`: one step to each target time |
| `kno_o40m32_nt50`, `nomad_n64w93_cos200k_nt50_A` | KNO, NOMAD (`_B`: other evaluation variant, see `kdv/train_nomad.py`) |
| `tideeponet100k_b2048cos200k_nt50_rk4`, `_abam` | TI-DeepONet with the Runge–Kutta and the multistep integrator |
| `ewsindy_nt50_traj2030_nodealias`, `ewsindy_nt50_traj2030` | E-WSINDy, identified equation integrated without (reported) and with de-aliasing |

- `summary.json`: `rel_l2_percent_mean_se` = relative L2 error in % (mean, standard error over the 200 test trajectories) at
  t_1/2, t_1, t_5, t_10; `rel_l2_percent_steps` = the same mean for t_1 ... t_10; `params`; settings in `config`. ENNO:
  `learned_c` = symbol coefficients c_0 ... c_d. E-WSINDy: `identified` = coefficients of the library terms.
- `t32_<name>.json`: error in % at t_3/2, one value per seed (`step`: composed steps, `direct`: one step).
- `long_<name>.npz`: `err` (seed, step), error in % along rollouts of 200 steps.
- `effective_coefs_*.json`, `transport_check.json`: recovered coefficients (`kdv/effective_coefs.py`,
  `kdv/transport_check.py`).

`kdv_models/` holds the checkpoints of KNO, TI-DeepONet and NOMAD.

## `sh2d_main/`, `sh2d_ablation/`, `sh2d_degree/`

Runs `<method>_noise<5|20>_s<seed>`; `enno_t1`: training step size {1}, `enno_noise0`: training without noise,
`enno_deg3`, `enno_deg5`: symbol degree.

- `summary.json`: relative L2 errors as fractions: `nRMSE_steps` at single steps after frame 9, `half_step_rel_l2` (t_1/2),
  `t32_rel_l2` (t_3/2); `config.json` or `info.json`: settings.
- `metrics.npz`: `mean_nRMSE`, error along the 191-step rollout.
- `long_osgfno_sg_noise<p>_rollout.npz`: OSG-FNO rollouts in steps of one interval, `err` in % (seed, step).
- `effective_coefs.json`: recovered coefficients of ENNO and E-WSINDy (`swift_hohenberg/effective_coefs.py`).

## `flume/`

Runs `mw_<method>_s<seed>`; ENNO: `mw_d<degree>`, `mw_d4_t2`, `_t2_10`, `_t2_4_10` (training step sizes in frames),
`mw_enc_d4` (encoder and decoder, ten input frames). `mw_translation`: the initial frame translated at the speed of a
solitary wave (`flume/translation.py`).

- `summary.json`, entry `main_wave`: for steps of one (`_step1`) and two (`_step2`) frames, the lead times `lead_s` (s),
  `E_mw` (fraction of the wave amplitude), the errors of the crest position `crest_pos_cm` (cm) and of the crest height
  `crest_height` (fraction of the amplitude).
- `mw_d4_s0/test_predictions.npz`: for every test start i, `s<i>_truth`, `s<i>_p1`, `s<i>_p2` = measured elevation and
  prediction with steps of one and two frames (frame, x), in cm; `x` in cm.
- `wave_speed.json`: crest speed (cm/s) in the seven test runs, measured and predicted (`flume/wave_speed.py`).

## `sevir/`

Runs `ir069f_<method>_s<seed>`: `encrec_couple` ENNO with ten input frames and coupled latent fields (main model),
`enc_couple` the same without the reconstruction term, `enc1rec_couple` with one input frame; with
independent latent fields: `encrec` ten input frames, `enc` the same without the reconstruction term, `enc1rec` and
`enc1` one input frame with and without that term (`enc`, `enc1rec` and `enc1` are not in the paper); `noenc` no encoder, `noencw74` the same with a wider network `f`; `osg10` (OSG-FNO), `osg10w4m7` (OSG-FNO, smaller version), `kno`,
`nomad` ten input frames; `kno1`, `osgfno`, `tideeponet` one; `pysteps` two; `ewsindy_sel` E-WSINDy with the
selected threshold, `ewsindy` with the fixed one (every rollout diverges).

- `test_best.json`, `test_final.json` (model with the lowest validation error, final model): for each prediction step,
  `lead_min` (min) and `mse`, the mean squared error in units of the variance of the training data, `mean_all` = its mean over
  the twelve lead times.
- `figures/`: predictions for the test event shown in the paper (`pred` at the twelve lead times, `truth` at frames 18 to 48, in °C).

## Other folders

- `enno/bench1d/`, `apebench/bench1d/`: APEBench runs of ENNO and of the other networks, `mean_nRMSE` along the rollout;
  `bench1d/`: summaries.
- `resolution/`: errors in % at t_1, t_10, t_100 on every grid, per seed (`resolution/table.py`).
- `cost/`: time (s), FLOPs and peak memory (bytes) of one training update (`train_*`) and of predicting the whole test set
  up to t_100 (`infer_*`).
- `analysis/`: `step_sweep_{kdv,sh}.npz`: `error_percent` (direct or composed steps; trained on {τ} or {τ, 2τ}; seed; horizon;
  trajectory) at the horizons `ratio` x τ; `stability_states_{kdv,sh}.json`: terms of the stability bounds
  (`analysis/stability_states.py`); `reconstruction_{kdv,sh}.json`: recovered right-hand sides.
