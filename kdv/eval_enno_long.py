"""Long-horizon scoring of saved ENNO runs (results/kdv/<method>_s<seed>/model.eqx, kdv/train_enno_kdv.py):
from test frame 9, steps of dt up to --steps, relative L2 error (%) per step, mean over the 200 test trajectories.
The model skeleton is rebuilt exactly as the training script builds it (same feature / output scales), then the
saved leaves are loaded. Output: results/kdv/long_<method>.npz (err: seeds x steps) and a printed mean curve.

    source env_jax.sh && python kdv/eval_enno_long.py --method enno_roll10_t12_nt50_w32d3_silu --steps 200
"""
import argparse
import json
import os
import sys

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from enno import ENNO, spectral_features  # noqa: E402
from kdv import latent  # noqa: E402
from kdv.common import RESULTS, S0, load, load_clean, rel_l2  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--method", required=True)
p.add_argument("--seeds", default="0,1,2,3,4")
p.add_argument("--steps", type=int, default=100)
a = p.parse_args()

meta, train, _, test, _ = load()
L, N = meta["L"], meta["N"]
dt = meta["out_dt"]["train"]
ref = test[:, S0 + 1:S0 + 1 + a.steps]
errs = []
for s in [int(x) for x in a.seeds.split(",")]:
    d = os.path.join(RESULTS, f"{a.method}_s{s}")
    c = json.load(open(os.path.join(d, "summary.json")))["config"]
    tr_s = load_clean()[0] if c.get("clean") else train            # scales as in training
    snaps = tr_s[:, ::50].reshape(-1, N)
    snaps = snaps[np.random.default_rng(0).permutation(len(snaps))[:256]]
    feat_scale = spectral_features(snaps, L, c["rho"], c["K"]).std(axis=(0, 2))
    out_scale = float(((tr_s[:, 10:] - tr_s[:, :-10]) / (10 * dt)).std())
    sk = ENNO(L=L, N=N, d=c["d"], M=c["M"], rho=c["rho"], K=c["K"], width=c["width"], depth=c["depth"],
              activation=c["act"], phi1=c["phi1"], feat_scale=feat_scale, out_scale=out_scale, zero_out=True,
              even_param=c["even_param"], theta0=c["theta0"], freeze_theta=c["freeze_theta"],
              fixed={int(x.split("=")[0]): float(x.split("=")[1]) for x in c["fix"].split(",") if x},
              key=jax.random.PRNGKey(0))
    model = eqx.tree_deserialise_leaves(os.path.join(d, "model.eqx"), latent.wrap(sk, c))

    @eqx.filter_jit
    def roll(m, u0):
        return latent.rollout(m, u0, dt, a.steps)              # latent runs stay in w, decoded every step

    pred = np.asarray(roll(model, jnp.asarray(test[:, S0])))
    e = rel_l2(pred, ref).mean(0) * 100
    print(f"seed {s}: t1 {e[0]:.3f} t10 {e[9]:.3f} t50 {e[49]:.3f} t100 {e[-1]:.3f}", flush=True)
    errs.append(e)
errs = np.array(errs)
np.savez(os.path.join(RESULTS, f"long_{a.method}.npz"), err=errs)
print("MEAN", a.method, " ".join(f"{x:.3f}" for x in errs.mean(0)))
