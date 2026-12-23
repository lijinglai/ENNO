"""Is the learned KdV model correct despite the split of transport between u_x and u u_x?  Two checks on the clean
test states u (frames 9, 19, ..., 109 of the 200 test trajectories), for ENNO (5 seeds) and E-WSINDy (5 seeds).

1. Centred transport.  With a u_x + b u u_x = (a + b u*) u_x + b (u - u*) u_x and u* = <u u_x^2> / <u_x^2>
   (u_x and (u - u*) u_x are then orthogonal in the data L2 sense), report alpha = a + b u* (truth -6 u*)
   and beta = b (truth -6).  ENNO: a = effective c_1 (g plus the v_x part of f), b = the v v_x coefficient of f,
   both from kdv/effective_coefs.py.  E-WSINDy: a = coef of D_x(u), b = 2 x coef of D_x(u^2).
2. Whole right-hand side.  Relative L2 error, per state then averaged, of the model's vector field against the
   truth -6 u u_x - u_xxx:  ENNO  N(u) = F^-1[g F u] + f(Phi[u])  (d/dtau of the one-step map at tau = 0);
   E-WSINDy  N(u) = sum of its identified terms.  Also the transport part alone: (a + b u) u_x vs -6 u u_x.

    source env_jax.sh && python kdv/transport_check.py
"""
import json
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.argv = sys.argv[:1] + ["--seeds", "0"]              # effective_coefs.py parses its own args at import
from kdv.common import RESULTS, S0, load  # noqa: E402

ENNO_M = "enno_roll10_t12_nt50_w32d3_silu"
EWS_M = "ewsindy_nt50_traj2030_nodealias"
SEEDS = [0, 1, 2, 3, 4]

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from enno import spectral_features  # noqa: E402

meta, train, _, test, _ = load()
L, N = meta["L"], meta["N"]
U = test[:, S0:S0 + 101:10].reshape(-1, N).astype(np.float64)
k = 2 * np.pi * np.fft.rfftfreq(N, d=L / N)
D = lambda w, q: np.fft.irfft((1j * k) ** q * np.fft.rfft(w, axis=-1), n=N, axis=-1)
ux, uxxx = D(U, 1), D(U, 3)
N_true = -6 * U * ux - uxxx
T_true = -6 * U * ux
ustar = float((U * ux**2).sum() / (ux**2).sum())
rel = lambda a, b: float(np.mean(np.linalg.norm(a - b, axis=-1) / np.linalg.norm(b, axis=-1)))
print(f"u* = <u u_x^2>/<u_x^2> = {ustar:.4f};  truth alpha = -6 u* = {-6 * ustar:.4f}, beta = -6", flush=True)
print(f"relative size of the terms in the true RHS: |6 u u_x| / |RHS| = "
      f"{float(np.mean(np.linalg.norm(T_true, axis=-1) / np.linalg.norm(N_true, axis=-1))):.3f}, "
      f"|u_xxx| / |RHS| = {float(np.mean(np.linalg.norm(uxxx, axis=-1) / np.linalg.norm(N_true, axis=-1))):.3f}",
      flush=True)

# ---- ENNO ----
sys.argv = sys.argv[:1] + ["--seeds", ",".join(map(str, SEEDS))]
eff = json.load(open(os.path.join(RESULTS, f"effective_coefs_{ENNO_M}.json")))["rows"]
from kdv import effective_coefs as ec  # noqa: E402  (reuses its model builder; it reruns its fit, harmless)

res = {"enno": [], "ewsindy": []}
for r in eff:
    s = r["seed"]
    model = ec.build(s)
    kk, mask = model.wavenumbers()
    g = np.asarray(model.symbol(kk))
    lin = np.fft.irfft(g * np.fft.rfft(U, axis=-1) * np.asarray(mask), n=N, axis=-1)
    fval = np.asarray(jax.vmap(model.nonlinear)(jnp.asarray(U, jnp.float32)[:, None])).reshape(U.shape)
    fval = fval.astype(np.float64)
    a, b = r["eff"][1], r["fit"]["v v_x"]
    res["enno"].append(dict(seed=s, a=a, b=b, alpha=a + b * ustar, beta=b, rhs=rel(lin + fval, N_true),
                            transport=rel((a + b * U) * ux, T_true)))

# ---- E-WSINDy ----
for s in SEEDS:
    ident = json.load(open(os.path.join(RESULTS, f"{EWS_M}_s{s}", "summary.json")))["identified"]
    rhs = np.zeros_like(U)
    for name, c in ident.items():
        if name == "1":
            rhs += c
            continue
        m = re.fullmatch(r"(?:D_x(?:\^(\d+))?\()?u(?:\^(\d+))?\)?", name)
        q = 0 if not name.startswith("D_x") else int(m.group(1) or 1)
        pw = int(m.group(2) or 1)
        rhs += c * D(U**pw, q)
    a, b = ident.get("D_x(u)", 0.0), 2 * ident.get("D_x(u^2)", 0.0)
    res["ewsindy"].append(dict(seed=s, a=a, b=b, alpha=a + b * ustar, beta=b, rhs=rel(rhs, N_true),
                               transport=rel((a + b * U) * ux, T_true)))


def ms(x):
    x = np.asarray(x, float)
    return f"{x.mean():+.4f} +- {x.std(ddof=1):.4f}"


for meth, rows in res.items():
    print(f"\n{meth}")
    for r in rows:
        print(f"  seed {r['seed']}: a {r['a']:+.4f} b {r['b']:+.4f} alpha {r['alpha']:+.4f} beta {r['beta']:+.4f}  "
              f"RHS rel err {100 * r['rhs']:.3f}%  transport rel err {100 * r['transport']:.3f}%")
    print(f"  MEAN alpha {ms([r['alpha'] for r in rows])} (truth {-6 * ustar:+.4f})  beta {ms([r['beta'] for r in rows])} "
          f"(truth -6)  RHS rel err % {ms([100 * r['rhs'] for r in rows])}  transport rel err % "
          f"{ms([100 * r['transport'] for r in rows])}")
json.dump(dict(ustar=ustar, **res), open(os.path.join(RESULTS, "transport_check.json"), "w"), indent=1)
