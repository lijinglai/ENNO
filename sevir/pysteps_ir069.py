"""pysteps (Lucas-Kanade optical flow and semi-Lagrangian extrapolation) on SEVIR IR069, with the protocol of
sevir/train_sevir.py: dense_lucaskanade on the last two observed frames (t = -10 and 0 min; zero motion if it fails); half
of this displacement per 5 min, 12 extrapolation steps, i.e. every lead 5, 10, ..., 60 min. Pixels advected in from
outside the domain are filled with the mean of the last input frame. Deterministic; CPU.

    python sevir/pysteps_ir069.py --workers 8 --name ir069f_pysteps
"""
import argparse, json, os, time
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
p = argparse.ArgumentParser()
p.add_argument("--data", default=os.path.join(ROOT, "data", "sevir"))
p.add_argument("--test-tag", default="192_ir069_full")
p.add_argument("--norm", default="ir069_full_norm.json")
p.add_argument("--n-test", type=int, default=2439)
p.add_argument("--obs-stride", type=int, default=2)
p.add_argument("--workers", type=int, default=8)
p.add_argument("--out-root", default=os.path.join(ROOT, "results", "sevir"))
p.add_argument("--name", default="ir069f_pysteps")
args = p.parse_args()

ORIGIN, HORIZON, SO = 36, 12, args.obs_stride
norm = json.load(open(os.path.join(args.data, args.norm)))
OFFSET, SCALE = float(norm["mean"]), float(norm["std"])
TEST = os.path.join(args.data, f"test_{args.test_tag}.npy")


def one(i):
    from pysteps.motion.lucaskanade import dense_lucaskanade
    from pysteps.nowcasts.extrapolation import forecast
    X = np.load(TEST, mmap_mode="r")
    seq = (np.asarray(X[i, ORIGIN - SO:ORIGIN + HORIZON + 1], dtype=np.float64) - OFFSET) / SCALE
    inp, last, tgt = seq[[0, SO]], seq[SO], seq[SO + 1:]
    fb = 0
    try:
        V = dense_lucaskanade(inp)
    except Exception:
        V, fb = np.zeros((2,) + last.shape), 1
    V = V / SO                                        # displacement per 5 min
    try:
        fc = forecast(last, V, HORIZON, extrap_kwargs={"outval": float(last.mean())})
    except Exception:
        fc, fb = np.repeat(last[None], HORIZON, axis=0), 2
    d = fc - tgt
    pers = ((last[None] - tgt) ** 2).mean(axis=(1, 2))
    speed = float(np.sqrt((V ** 2).sum(0)).mean())    # mean displacement per 5 min (pixels)
    return (d ** 2).mean(axis=(1, 2)), np.abs(d).mean(axis=(1, 2)), fb, pers, speed


if __name__ == "__main__":
    out = os.path.join(args.out_root, args.name)
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    with Pool(args.workers) as pool:
        res = []
        for k, r in enumerate(pool.imap(one, range(args.n_test), chunksize=8)):
            res.append(r)
            if (k + 1) % 250 == 0:
                print(f"{k + 1}/{args.n_test} events ({time.time() - t0:.0f} s)", flush=True)
    ev = np.stack([r[0] for r in res])                 # (n_test, HORIZON) per-event MSE
    ae = np.stack([r[1] for r in res])
    fb = np.array([r[2] for r in res])
    pers = np.stack([r[3] for r in res]).mean(0)
    speed = np.array([r[4] for r in res])
    print("persistence on the same events:", np.round(pers, 4), "mean", round(float(pers.mean()), 4),
          "| mean |V| per 5 min (px): median", round(float(np.median(speed)), 3), "max", round(float(speed.max()), 3),
          flush=True)
    mse = ev.mean(0)
    obs = (np.arange(1, HORIZON + 1) % SO) == 0
    entry = dict(lead_min=(5.0 * np.arange(1, HORIZON + 1)).tolist(), mse=mse.tolist(), mae=ae.mean(0).tolist(),
                 mse_event_mean=mse.tolist(), mse_event_se=(ev.std(0, ddof=1) / np.sqrt(len(ev))).tolist(),
                 mean_all=float(mse.mean()), mean_observed_leads=float(mse[obs].mean()),
                 mean_intermediate_leads=float(mse[~obs].mean()))
    res_json = {"origin": ORIGIN, "obs_stride": SO, "anylead": {"pysteps": entry}}
    json.dump(res_json, open(os.path.join(out, "test_best.json"), "w"), indent=1)
    summ = dict(name=args.name, params=0, n_test=int(len(ev)), fallback_motion=int((fb == 1).sum()),
                fallback_extrap=int((fb == 2).sum()), time_min=round((time.time() - t0) / 60, 2),
                best={"pysteps": dict(mse=[round(v, 6) for v in mse], mean_all=entry["mean_all"],
                                      mean_observed_leads=entry["mean_observed_leads"],
                                      mean_intermediate_leads=entry["mean_intermediate_leads"])})
    json.dump(summ, open(os.path.join(out, "summary.json"), "w"), indent=1)
    print("MSE per lead:", np.round(mse, 4), "mean", round(float(mse.mean()), 4),
          "fallbacks", summ["fallback_motion"], summ["fallback_extrap"], flush=True)
