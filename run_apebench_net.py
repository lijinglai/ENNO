"""Train an APEBench built-in network on the same scenario data as train_enno.py and score it identically.

    source env_jax.sh && python run_apebench_net.py --name res --network "Res;32;8;relu" --dt 0.01 --ic-warmup 5000 \
        --train-horizon 500 --test-horizon 2000

Training uses APEBench's own pipeline (scene(...), train_config 'one' = one-step supervised, step dt).
Evaluation is the same as for ENNO: autoregressive rollout from the test initial states, then
scene.perform_tests_on_rollout. Output: results/apebench/<name>/ with the same summary keys as ENNO.
"""
import argparse
import json
import os
import time

import apebench
import equinox as eqx
import exponax as ex
import jax
import jax.numpy as jnp
import numpy as np

from enno.plotting import plot_rollout

p = argparse.ArgumentParser()
p.add_argument("--name", required=True)
p.add_argument("--network", required=True, help="APEBench network config, e.g. 'Res;32;8;relu'")
p.add_argument("--scenario", default="phy_ks_cons")
p.add_argument("--dims", type=int, default=None, help="num_spatial_dims; default: scenario default")
p.add_argument("--apebench-optim", action="store_true",
               help="use the scenario's default optim_config and batch_size (APEBench protocol)")
p.add_argument("--train-samples", type=int, default=None)
p.add_argument("--train-horizon", type=int, default=None)
p.add_argument("--test-samples", type=int, default=None)
p.add_argument("--test-horizon", type=int, default=None)
p.add_argument("--dt", type=float, default=None)
p.add_argument("--ic-warmup", type=int, default=None)
p.add_argument("--train-config", default="one")
p.add_argument("--steps", type=int, default=20000)
p.add_argument("--batch", type=int, default=64)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--warmup", type=int, default=2000)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out-root", default="results/apebench")
p.add_argument("--eval-start", type=int, default=None,
               help="common protocol (enno/scoring.py): roll out from this test frame instead of frame 0")
p.add_argument("--noise", type=float, default=0.0,
               help="relative noise on the training trajectories, as train_enno.py --noise; test data stay clean")
args = p.parse_args()

out = os.path.join(args.out_root, args.name)
os.makedirs(out, exist_ok=True)
json.dump(vars(args), open(os.path.join(out, "config.json"), "w"), indent=1)
print("devices:", jax.devices(), flush=True)

overrides = {k: v for k, v in dict(num_spatial_dims=args.dims, num_train_samples=args.train_samples,
                                   train_temporal_horizon=args.train_horizon, num_test_samples=args.test_samples,
                                   test_temporal_horizon=args.test_horizon, dt=args.dt,
                                   num_warmup_steps=args.ic_warmup).items() if v is not None}
overrides.update(record_loss_every=1000)
if not args.apebench_optim:
    overrides.update(optim_config=f"adam;{args.steps};warmup_cosine;0.0;{args.lr};{args.warmup}",
                     batch_size=args.batch)
scene_cls = apebench.scenarios.scenario_dict[args.scenario]
if args.noise > 0:
    # APEBench's trainer reads scene.get_train_data(); wrap it so the network trains on the same noisy trajectories
    # as train_enno.py --noise and run_ewsindy_sh2d.py --noise (default_rng(1234), noise * each trajectory's std)
    _clean_train_data = scene_cls.get_train_data

    def _noisy_train_data(self):
        train = np.array(_clean_train_data(self))
        rng_noise = np.random.default_rng(1234)
        for i in range(train.shape[0]):
            train[i] += (rng_noise.standard_normal(train[i].shape) * args.noise * train[i].std()).astype(train.dtype)
        print(f"training data: {args.noise:g} relative Gaussian noise added (seed 1234)", flush=True)
        return jnp.asarray(train)

    scene_cls.get_train_data = _noisy_train_data
scene = scene_cls(**overrides)
L, N, dt = float(scene.domain_extent), int(scene.num_points), float(scene.dt)
test = np.asarray(scene.get_test_data())
print(f"{args.scenario}: L={L} N={N} dt={dt}; test {test.shape}; test checksum {float(np.abs(test).sum()):.6e}",
      flush=True)

t0 = time.time()
df, net = scene(network_config=args.network, train_config=args.train_config, start_seed=args.seed)
train_time = time.time() - t0
n_params = sum(x.size for x in jax.tree_util.tree_leaves(eqx.filter(net, eqx.is_array)))
print(f"{args.network}: {n_params} params, optim '{scene.optim_config}', batch {scene.batch_size}, "
      f"training: {train_time:.1f} s", flush=True)
eqx.tree_serialise_leaves(os.path.join(out, "model.eqx"), net)

if args.eval_start is not None:   # common protocol, scored by enno/scoring.py (fixed-step net: no half step)
    import sys

    from enno.scoring import score_rollout

    s0 = args.eval_start
    Hs = test.shape[1] - 1 - s0
    roll = eqx.filter_jit(jax.vmap(ex.rollout(net, Hs, include_init=False)))
    pred = np.concatenate([np.asarray(roll(jnp.asarray(test[i:i + 5, s0]))) for i in range(0, len(test), 5)])
    loss_cols = [c for c in df.columns if c.startswith("train_loss")]
    extra = dict(method=args.network.split(";")[0].lower(), name=args.name, network=args.network, seed=args.seed,
                 params=int(n_params), train_time_s=round(train_time, 1), optim=scene.optim_config,
                 batch=int(scene.batch_size),
                 final_loss=float(df[loss_cols].iloc[0].to_numpy()[-1]) if loss_cols else None)
    s = score_rollout(scene, pred, test, s0, dt, out, extra=extra)
    print(json.dumps(s, indent=1), flush=True)
    sys.exit(0)

H = test.shape[1] - 1
rollout = eqx.filter_jit(jax.vmap(ex.rollout(net, H, include_init=False)))
pred = np.concatenate([np.asarray(rollout(jnp.asarray(test[i:i + 10, 0]))) for i in range(0, len(test), 10)])
metrics = {k: np.asarray(v)[0] for k, v in scene.perform_tests_on_rollout(pred, test[:, 1:]).items()}
np.savez(os.path.join(out, "metrics.npz"), **metrics)

loss_cols = [c for c in df.columns if c.startswith("train_loss")]
summary = dict(name=args.name, network=args.network, scenario=args.scenario, dims=int(scene.num_spatial_dims),
               optim=scene.optim_config, batch=int(scene.batch_size), params=int(n_params),
               train_time_s=round(train_time, 1), dt=dt, finite_rollout=bool(np.isfinite(pred).all()),
               final_loss=float(df[loss_cols].iloc[0].to_numpy()[-1]) if loss_cols else None)
report_t = sorted({dt, 0.01, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 20.0})
for name, v in metrics.items():
    summary[name] = {f"t={t:g}": float(v[int(round(t / dt)) - 1]) for t in report_t if int(round(t / dt)) <= v.size}
    summary[name + "_mean"] = float(np.nanmean(v))
if "mean_correlation" in metrics:
    below = np.nonzero(~(metrics["mean_correlation"] >= 0.8))[0]
    summary["steps_corr_ge_0.8"] = int(below[0]) if below.size else int(H)
    summary["time_corr_ge_0.8"] = round(summary["steps_corr_ge_0.8"] * dt, 4)
json.dump(dict(summary=summary), open(os.path.join(out, "summary.json"), "w"), indent=1)
print(json.dumps(summary, indent=1), flush=True)

plot_rollout(test, pred, metrics, dt, L, args.network, os.path.join(out, "rollout.png"))
print("saved", out, flush=True)
