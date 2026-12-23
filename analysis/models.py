"""Load trained ENNO models from their result folders (used by the scripts in analysis/)."""
import json
import os
import sys

import equinox as eqx
import jax
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from enno import ENNO, ENNOnd  # noqa: E402

OUT = os.path.join(ROOT, "results", "analysis")
KDV_RUN = os.path.join(ROOT, "results", "kdv", "enno_roll10_{steps}_nt50_w32d3_silu_s{seed}")


def load_kdv(run):
    """-> model, summary. The feature and output scales are stored in model.eqx."""
    s = json.load(open(os.path.join(run, "summary.json")))
    c = s["config"]
    fixed = {int(x.split("=")[0]): float(x.split("=")[1]) for x in c.get("fix", "").split(",") if x}
    skeleton = ENNO(L=10.0, N=128, d=c["d"], M=c["M"], rho=c["rho"], K=c["K"], width=c["width"], depth=c["depth"],
                    activation=c["act"], phi1=c["phi1"], feat_scale=np.ones(c["rho"] + 1), out_scale=1.0,
                    zero_out=True, even_param=c.get("even_param", "exp"), theta0=c.get("theta0", np.log(1e-3)),
                    freeze_theta=c.get("freeze_theta", False), fixed=fixed, t_scale=c.get("t_scale", 1.0),
                    k_scale=c.get("k_scale", 1.0), key=jax.random.PRNGKey(0))
    model = eqx.tree_deserialise_leaves(os.path.join(run, "model.eqx"), skeleton)
    np.testing.assert_allclose(np.asarray(model.coefficients()), s["learned_c"], rtol=1e-6, atol=1e-7)
    return model, s


def load_sh(run, L, N):
    """-> model, config."""
    c = json.load(open(os.path.join(run, "config.json")))
    skeleton = ENNOnd(L=L, N=N, n_dims=2, d=c["d"], M=c["M"], rho=c["rho"], K=c["K"], width=c["width"],
                      depth=c["depth"], activation=c["act"], phi1=c["phi1"], sos=not c["no_sos"],
                      zero_out=c["zero_out"], key=jax.random.PRNGKey(0))
    return eqx.tree_deserialise_leaves(os.path.join(run, "model.eqx"), skeleton), c
