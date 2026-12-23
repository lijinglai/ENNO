"""E-WSINDy on SEVIR IR069: selection of the STRidge threshold and of the maximal derivative order of the library (2 or 1)
on the 500 validation events (rollout from observed frame 18 = frame 36, scored at 10, 20, ..., 60 min; the test set is not
used), then test of the selected setting with bootstrap seeds 0-4 exactly as in ewsindy_ir069.py. With the setting of
ewsindy_ir069.py (threshold 0.5, order 2) every rollout blows up.
Uses the weak-form library built by ewsindy_ir069.py (results/sevir/ir069f_ewsindy_lib). Resumable (--time-budget).

    python sevir/ewsindy_sweep_ir069.py --name ir069f_ewsindy
"""
import argparse, glob, json, os, time

import numpy as np
import torch

import ewsindy_ir069 as E

q = argparse.ArgumentParser()
q.add_argument("--lams", default="0.5,1,2,5,10,20,50,100,200,500,1000,2000,5000")
q.add_argument("--maxqs", default="2,1")
q.add_argument("--n-val", type=int, default=500)
q.add_argument("--sweep-seed", type=int, default=0)
q.add_argument("--test-seeds", default="0,1,2,3,4")
q.add_argument("--sweep-name", default="ir069f_ewsindy_sweep")
q.add_argument("--sel-name", default="ir069f_ewsindy_sel")
a, _ = q.parse_known_args()

NAMES = E.term_names()
ORDERS = [0] + [qt for pw in range(1, E.POLY_ORDER + 1) for qt in range(E.MAX_Q + 1) for _ in range(qt + 1)]
assert len(ORDERS) == len(NAMES)
SWEEP = os.path.join(E.args.out_root, a.sweep_name)
os.makedirs(SWEEP, exist_ok=True)
VAL_JSON = os.path.join(SWEEP, "val.json")
VAL_ORIGIN, VAL_LEADS = E.ORIGIN // E.SO, E.HORIZON // E.SO     # observed index 18, 6 observed leads (10..60 min)


def fit_setting(A, b, lam, maxq, seed):
    cols = np.array([j for j, o in enumerate(ORDERS) if o <= maxq])
    E.LAM = lam
    c, incl = E.fit(A[:, cols], b, seed)
    coef = np.zeros(len(NAMES)); inc = np.zeros(len(NAMES))
    coef[cols] = c; inc[cols] = incl
    return coef, inc


def rollout_val(coef, V):
    """V (n, frames, N, N) observed frames (10 min apart). MSE (n, VAL_LEADS) from observed frame VAL_ORIGIN."""
    N = V.shape[-1]
    c0, Ms = E.multipliers(coef, N)
    sub = E.SO * E.args.substeps                          # RK4 sub-steps per observed frame (same h as the test)
    h = 1.0 / sub

    def rhs(u):
        return c0 + torch.fft.irfft2(Ms[0] * torch.fft.rfft2(u) + Ms[1] * torch.fft.rfft2(u * u), s=(N, N))

    out = []
    for i in range(0, len(V), E.args.eval_batch):
        x = torch.from_numpy(np.asarray(V[i:i + E.args.eval_batch, VAL_ORIGIN:VAL_ORIGIN + VAL_LEADS + 1],
                                        dtype=np.float64)).to(E.dev)
        x = (x - E.OFFSET) / E.SCALE
        u = x[:, 0]
        e = []
        for L in range(1, VAL_LEADS + 1):
            if not torch.isfinite(u).any():
                e.append(torch.full((len(x),), float("nan"), dtype=x.dtype, device=x.device)); continue
            for _ in range(sub):
                k1 = rhs(u); k2 = rhs(u + 0.5 * h * k1); k3 = rhs(u + 0.5 * h * k2); k4 = rhs(u + h * k3)
                u = u + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            e.append(((u - x[:, L]) ** 2).mean(dim=(1, 2)))
        out.append(torch.stack(e, 1).cpu().numpy())
    return np.concatenate(out)


def load_library():
    parts = [np.load(f) for f in sorted(glob.glob(os.path.join(E.LIB, "block*.npz")))]
    A = np.concatenate([p_["A"] for p_ in parts]); b = np.concatenate([p_["b"] for p_ in parts])
    print(f"library: {A.shape[0]:,} rows x {A.shape[1]} terms ({time.time() - E.T_START:.0f} s)", flush=True)
    return A, b


def paused():
    print("PAUSED (time budget)", flush=True)
    raise SystemExit(0)


if __name__ == "__main__":
    print("device:", E.dev, flush=True)
    assert len(glob.glob(os.path.join(E.LIB, "block*.npz"))) == (E.args.n_train + E.args.block - 1) // E.args.block
    res = json.load(open(VAL_JSON)) if os.path.exists(VAL_JSON) else {}
    tv = np.load(os.path.join(E.args.data, f"train_val_{E.args.tag}.npy"), mmap_mode="r")
    V = tv[E.args.n_train:E.args.n_train + a.n_val]
    if "persistence" not in res:
        x = (np.asarray(V[:, VAL_ORIGIN:VAL_ORIGIN + VAL_LEADS + 1], dtype=np.float64) - E.OFFSET) / E.SCALE
        res["persistence"] = dict(mse=((x[:, 1:] - x[:, :1]) ** 2).mean(axis=(0, 2, 3)).tolist())
        res["persistence"]["mean"] = float(np.mean(res["persistence"]["mse"]))
        json.dump(res, open(VAL_JSON, "w"), indent=1)
    print(f"val persistence: mean {res['persistence']['mean']:.4f}, per lead "
          f"{np.round(res['persistence']['mse'], 4).tolist()}", flush=True)
    A = b = None
    seen = {}                                             # identical coefficient vectors -> reuse the rollout
    for k, v in res.items():
        if k != "persistence":
            seen[tuple(np.round(v["coef"], 10))] = v
    for maxq in [int(s) for s in a.maxqs.split(",")]:
        for lam in [float(s) for s in a.lams.split(",")]:
            key = f"q{maxq}_lam{lam:g}"
            if key in res:
                continue
            if E.out_of_time():
                paused()
            if A is None:
                A, b = load_library()
            t0 = time.time()
            coef, incl = fit_setting(A, b, lam, maxq, a.sweep_seed)
            ck = tuple(np.round(coef, 10))
            if ck in seen:
                prev = seen[ck]
                mse, nfin = np.array(prev["mse_all"]), prev["n_finite_events"]
                ev = None
            else:
                ev = rollout_val(coef, V)
                fin = np.all(np.isfinite(ev), axis=1); nfin = int(fin.sum())
                mse = ev.mean(0)
            entry = dict(maxq=maxq, lam=lam, coef=coef.tolist(), inclusion=incl.tolist(),
                         terms={n: float(c) for c, n in zip(coef, NAMES) if c != 0},
                         mse_all=[float(z) for z in mse], n_finite_events=nfin, n_events=len(V),
                         mean_all=float(np.mean(mse)) if np.all(np.isfinite(mse)) else float("inf"))
            if ev is not None:
                fin = np.all(np.isfinite(ev), axis=1)
                entry["mean_finite_events"] = float(ev[fin].mean()) if fin.any() else float("nan")
            else:
                entry["mean_finite_events"] = prev.get("mean_finite_events")
            res[key] = entry; seen[ck] = entry
            json.dump(res, open(VAL_JSON, "w"), indent=1)
            print(f"{key}: val mean {entry['mean_all']:.4g} (finite events {nfin}/{len(V)}), PDE u_t = " +
                  " ".join(f"{c:+.4g}*{n}" for n, c in entry["terms"].items()) + f" ({time.time() - t0:.0f} s)",
                  flush=True)

    cands = {k: v for k, v in res.items() if k != "persistence"}
    best = min(cands, key=lambda k: (cands[k]["mean_all"], -cands[k]["lam"]))
    sel = cands[best]
    print(f"selected {best}: val mean {sel['mean_all']:.4g} (persistence {res['persistence']['mean']:.4g})", flush=True)
    json.dump(dict(selected=best, maxq=sel["maxq"], lam=sel["lam"], val_mean=sel["mean_all"],
                   val_persistence=res["persistence"]["mean"]), open(os.path.join(SWEEP, "selected.json"), "w"),
              indent=1)
    if not np.isfinite(sel["mean_all"]):
        print("no setting gives finite validation rollouts for all events; no test run", flush=True)
        raise SystemExit(0)

    X = np.load(os.path.join(E.args.data, f"test_{E.args.test_tag}.npy"), mmap_mode="r")
    for seed in [int(s) for s in a.test_seeds.split(",")]:
        out = os.path.join(E.args.out_root, f"{a.sel_name}_s{seed}")
        if os.path.exists(os.path.join(out, "summary.json")):
            continue
        if E.out_of_time():
            paused()
        if A is None:
            A, b = load_library()
        os.makedirs(out, exist_ok=True)
        t0 = time.time()
        coef, incl = fit_setting(A, b, sel["lam"], sel["maxq"], seed)
        print(f"test seed {seed}: PDE u_t = " + " ".join(f"{c:+.4g}*{n}" for c, n in zip(coef, NAMES) if c != 0),
              flush=True)
        ev, ae = E.rollout_test(coef, X)
        entry = E.summarize(ev, ae)
        json.dump({"origin": E.ORIGIN, "obs_stride": E.SO, "selected": best, "anylead": {"ewsindy": entry}},
                  open(os.path.join(out, "test_best.json"), "w"), indent=1)
        json.dump(dict(name=f"{a.sel_name}_s{seed}", seed=seed, selected=best, lam=sel["lam"], maxq=sel["maxq"],
                       params=int((coef != 0).sum()), terms={n: float(c) for c, n in zip(coef, NAMES)},
                       inclusion={n: float(z) for z, n in zip(incl, NAMES)},
                       best={"ewsindy": {k: entry[k] for k in ("mse", "mean_all", "mean_all_finite_events",
                                                                "n_finite_events", "n_events")}},
                       time_min=round((time.time() - t0) / 60, 2)),
                  open(os.path.join(out, "summary.json"), "w"), indent=1)
        print(f"test seed {seed}: finite events {entry['n_finite_events']}/{entry['n_events']}, mean "
              f"{entry['mean_all']:.4g}, per lead {np.round(entry['mse'], 4).tolist()}", flush=True)
    print("done", flush=True)
