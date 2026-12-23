"""Inference cost of the JAX models: the prediction of u(t_100) from test frame 9 for the whole test set in one batch
(KdV 200 trajectories, SH 30), with the inference used for the reported tables (autoregressive steps of dt).
Weights: the seed-0 models of the reported runs (KdV ENNO), or a fresh initialisation where the cost does not depend
on the weights (SH ENNO rebuilt as in training, APEBench FNO).
Measured after 2 warm-up rollouts (compilation): median wall-clock of 5 rollouts, FLOPs of one rollout
(cost/flops.py on its jaxpr), peak device memory of the process (one method per process).

    source env_jax.sh && python cost/infer_jax.py --method kdv_enno
Output: results/cost/infer_<method>.json
"""
import argparse
import json
import os
import sys
import time

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flops import jaxpr_flops  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--method", choices=["kdv_enno", "sh_enno", "sh_fno"], required=True)
p.add_argument("--steps", type=int, default=100)
p.add_argument("--reps", type=int, default=5)
a = p.parse_args()
S0 = 9


def kdv_enno():
    from enno import ENNO, spectral_features
    from kdv.common import RESULTS, load
    meta, train, _, test, _ = load()
    L, N, dt = meta["L"], meta["N"], meta["out_dt"]["train"]
    d = os.path.join(RESULTS, "enno_roll10_t12_nt50_w32d3_silu_s0")
    c = json.load(open(os.path.join(d, "summary.json")))["config"]
    snaps = train[:, ::50].reshape(-1, N)                                 # as eval_enno_long.py
    snaps = snaps[np.random.default_rng(0).permutation(len(snaps))[:256]]
    feat_scale = spectral_features(snaps, L, c["rho"], c["K"]).std(axis=(0, 2))
    out_scale = float(((train[:, 10:] - train[:, :-10]) / (10 * dt)).std())
    sk = ENNO(L=L, N=N, d=c["d"], M=c["M"], rho=c["rho"], K=c["K"], width=c["width"], depth=c["depth"],
              activation=c["act"], phi1=c["phi1"], feat_scale=feat_scale, out_scale=out_scale, zero_out=True,
              even_param=c["even_param"], theta0=c["theta0"], freeze_theta=c["freeze_theta"],
              fixed={int(x.split("=")[0]): float(x.split("=")[1]) for x in c["fix"].split(",") if x},
              key=jax.random.PRNGKey(0))
    model = eqx.tree_deserialise_leaves(os.path.join(d, "model.eqx"), sk)
    step = lambda m, u: jax.vmap(m, in_axes=(0, None))(u[:, None], dt)[:, 0]
    return model, step, jnp.asarray(test[:, S0])


def sh_enno():
    from enno import ENNOnd
    from enno.model_nd import spectral_features_nd
    meta = json.load(open(os.path.join(ROOT, "data", "sh2d", "meta.json")))
    L, N, dt = meta["domain_extent"], meta["num_points"], meta["dt"]
    train = np.load(os.path.join(ROOT, "data", "sh2d", "train.npy"))
    test = np.load(os.path.join(ROOT, "data", "sh2d", "test.npy"), mmap_mode="r")
    rng = np.random.default_rng(1234)                                     # 5% noise, as train_enno.py
    for i in range(train.shape[0]):
        train[i] += (rng.standard_normal(train[i].shape) * 0.05 * train[i].std()).astype(train.dtype)
    snaps = train.reshape(-1, N, N)
    snaps = snaps[np.random.default_rng(0).permutation(len(snaps))[:256]]
    feat_scale = spectral_features_nd(snaps, L, 2, None).std(axis=(0, 2, 3))
    out_scale = float(((train[:, 1:] - train[:, :-1]) / dt).std())
    model = ENNOnd(L=L, N=N, n_dims=2, d=4, M=2, rho=2, K=None, width=29, depth=3, activation="silu", phi1=True,
                   sos=True, feat_scale=feat_scale, out_scale=out_scale, zero_out=False, key=jax.random.PRNGKey(0))
    model = eqx.tree_deserialise_leaves(os.path.join(ROOT, "results", "sh2d_main", "enno_noise5_s0", "model.eqx"),
                                        model)
    step = lambda m, u: jax.vmap(lambda v: m(v, dt))(u)
    return model, step, jnp.asarray(np.asarray(test[:, S0])[:, None])


def sh_fno():
    import apebench
    scene = apebench.scenarios.scenario_dict["phy_sh"](num_spatial_dims=2)
    net = scene.get_neural_stepper(task_config="predict", network_config="FNO;10;6;4;gelu", key=jax.random.PRNGKey(0))
    test = np.load(os.path.join(ROOT, "data", "sh2d", "test.npy"), mmap_mode="r")
    step = lambda m, u: jax.vmap(m)(u)
    return net, step, jnp.asarray(np.asarray(test[:, S0])[:, None])


model, step, u0 = dict(kdv_enno=kdv_enno, sh_enno=sh_enno, sh_fno=sh_fno)[a.method]()
n_params = sum(x.size for x in jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_array)))


def to_t100(m, u):
    return jax.lax.scan(lambda v, _: (step(m, v), None), u, None, length=a.steps)[0]


run = eqx.filter_jit(to_t100)
for _ in range(2):
    jax.block_until_ready(run(model, u0))
times = []
for _ in range(a.reps):
    t = time.perf_counter()
    jax.block_until_ready(run(model, u0))
    times.append(time.perf_counter() - t)
by, warn = {}, []
fl = jaxpr_flops(eqx.filter_make_jaxpr(to_t100)(model, u0)[0], by, warn)
dev = jax.devices()[0]
res = dict(method=a.method, framework="jax", params=int(n_params), batch=int(u0.shape[0]), steps=a.steps,
           model_calls=a.steps, rollout_s=float(np.median(times)), rollout_spread=float((max(times) - min(times)) /
                                                                                     np.median(times)),
           flops=fl, flops_by=by, flops_notes=sorted(set(warn)),
           peak_mem_bytes=int(dev.memory_stats().get("peak_bytes_in_use", -1)), device=dev.device_kind)
os.makedirs(os.path.join(ROOT, "results", "cost"), exist_ok=True)
json.dump(res, open(os.path.join(ROOT, "results", "cost", f"infer_{a.method}.json"), "w"), indent=1)
print(f"[infer] {a.method}: {res['rollout_s'] * 1e3:.2f} ms to t_{a.steps} (batch {res['batch']}), "
      f"{fl / 1e9:.3f} GFLOP, peak {res['peak_mem_bytes'] / 2**20:.1f} MiB, params {n_params}", flush=True)
