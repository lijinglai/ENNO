"""Spatial-resolution test of the JAX models (no training): the reported checkpoints evaluated on several grids.
  kdv_enno; sh_enno and sh_fno at 5% and 20% training noise.   One step of dt at a time, as in the paper.
ENNO keeps its cutoff K (64 on KdV, 53 on SH); on a grid with Nyquist index below K all resolved modes are kept.

    source env_jax.sh && python resolution/eval_jax.py --method kdv_enno
Output: results/resolution/<method>[_noise<level>].json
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
from enno import ENNO, ENNOnd  # noqa: E402
from resolution.grids import CASES, OUT, ROOT, S0, TARGETS, evaluate  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--method", choices=["kdv_enno", "sh_enno", "sh_fno"], required=True)
p.add_argument("--noise", default="5", help="SH only")
p.add_argument("--seeds", default="0,1,2,3,4")
a = p.parse_args()
case = a.method.split("_")[0]
nd = CASES[case]["nd"]
key = jax.random.PRNGKey(0)
if case == "kdv":
    dt, stored = 1e-3, np.load(os.path.join(ROOT, "data", "kdv", "test_dt5e-4.npy"), mmap_mode="r")[:, ::2]
else:
    dt, stored = 0.1, np.load(os.path.join(ROOT, "data", "sh2d", "test.npy"), mmap_mode="r")
stored = np.asarray(stored[:, :S0 + TARGETS[-1] + 1])
if a.method == "sh_fno":
    import apebench
    scene = apebench.scenarios.scenario_dict["phy_sh"](num_spatial_dims=2)


def build(seed, n):
    """model of this seed on the grid n; every array (weights, scales) is read from the checkpoint."""
    if a.method == "kdv_enno":
        d = os.path.join(ROOT, "results", "kdv", f"enno_roll10_t12_nt50_w32d3_silu_s{seed}")
        c = json.load(open(os.path.join(d, "summary.json")))["config"]
        assert not c["fix"] and not c["freeze_theta"], c
        sk = ENNO(L=10.0, N=n, d=c["d"], M=c["M"], rho=c["rho"], K=c["K"], width=c["width"], depth=c["depth"],
                  activation=c["act"], phi1=c["phi1"], feat_scale=np.ones(c["rho"] + 1, np.float32), out_scale=1.0,
                  zero_out=True, even_param=c["even_param"], theta0=c["theta0"], key=key)
    else:
        d = os.path.join(ROOT, "results", "sh2d_main", f"{a.method[3:]}_noise{a.noise}_s{seed}")
        if a.method == "sh_fno":
            sk = scene.get_neural_stepper(task_config="predict", network_config="FNO;10;6;4;gelu", key=key)
        else:
            c = json.load(open(os.path.join(d, "config.json")))
            assert c["K"] is None and not c["scale_symbol"] and not c["no_sos"], c
            sk = ENNOnd(L=10 * np.pi, N=n, n_dims=2, d=c["d"], M=c["M"], rho=c["rho"], K=160 // 3, width=c["width"],
                        depth=c["depth"], activation=c["act"], phi1=c["phi1"], sos=True,
                        feat_scale=np.ones(6, np.float32), out_scale=1.0, zero_out=c["zero_out"], key=key)
    return eqx.tree_deserialise_leaves(os.path.join(d, "model.eqx"), sk)


@eqx.filter_jit
def run(model, u0):
    step = (lambda u: model(u)) if a.method == "sh_fno" else (lambda u: model(u, dt))
    out, u, done = [], u0, 0
    for t in TARGETS:
        u = jax.lax.scan(lambda v, _: (jax.vmap(step)(v), None), u, None, length=t - done)[0]
        done = t
        out.append(u[:, 0])
    return jnp.stack(out, 1)


res = {}
for s in [int(x) for x in a.seeds.split(",")]:
    models = {}

    def roll(ctx, n):
        if n not in models:
            models[n] = build(s, n)
        u0 = ctx[:, -1][:, None]
        b = 200 if nd == 1 else 6
        return np.concatenate([np.asarray(run(models[n], jnp.asarray(u0[i:i + b]))) for i in range(0, len(u0), b)])

    res[s] = evaluate(case, roll, stored)
    print("seed", s, json.dumps(res[s]), flush=True)
os.makedirs(OUT, exist_ok=True)
name = a.method + ("" if case == "kdv" else f"_noise{a.noise}")
json.dump(res, open(os.path.join(OUT, name + ".json"), "w"), indent=1)
print("saved", name, flush=True)
