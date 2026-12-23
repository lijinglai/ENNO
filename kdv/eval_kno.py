"""Score one KNO run (kdv/train_kno.py) at the common targets: 10-frame context = test frames 0..9, autoregressive,
targets frames 10..19 (t_1, t_5, t_10); KNO has no t_{1/2}.
Writes results/kdv/<method>_s<seed>/summary.json (+ pred.npz) like common.score, without t_{1/2}.

    source env_torch.sh && python kdv/eval_kno.py --seed 0
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "third_party"))
sys.path.insert(0, ROOT)
import koopmanlab as kp  # noqa: E402

from kdv.common import H, MODELS, RESULTS, S0, load, rel_l2  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--seed", type=int, required=True)
p.add_argument("--variant", default="kno_o40m32_nt50", help="run name of train_kno.py")
p.add_argument("--method-name", default="kno_o40m32_nt50")
p.add_argument("--ckpt", default=None, help="score this checkpoint instead (check only)")
p.add_argument("--o", type=int, default=40, help="operator size (koopmanlab default 16)")
p.add_argument("--m", type=int, default=32, help="Fourier modes (koopmanlab default 16)")
a = p.parse_args()

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ckpt = a.ckpt or os.path.join(MODELS, f"{a.variant}_s{a.seed}", "best.pt")
c = torch.load(ckpt, map_location=dev, weights_only=False)
_, _, _, test, _ = load()
test = test.astype(np.float32)
km = kp.model.koopman(backbone="KNO1d", autoencoder="MLP", device=dev, t_in=10, o=a.o, m=a.m)
km.compile()
km.kernel.load_state_dict(c["model_params"]); km.kernel.eval()
n_params = int(sum(q.numel() * (2 if q.is_complex() else 1) for q in km.kernel.parameters()))
xx = torch.from_numpy(test[:, S0 - 9:S0 + 1].transpose(0, 2, 1).copy()).to(dev)
preds = []
with torch.no_grad():
    for _ in range(H):
        im, _ = km.kernel(xx)
        pr = im[:, :, -1]
        preds.append(pr.cpu().numpy())
        xx = torch.cat([xx[:, :, 1:], pr.unsqueeze(-1)], -1)
pred = np.stack(preds, 1)
err = rel_l2(pred, test[:, S0 + 1:S0 + 1 + H]) * 100
se = lambda e: float(e.std(ddof=1) / np.sqrt(len(e)))
summ = {f"t_{k}": [float(err[:, k - 1].mean()), se(err[:, k - 1])] for k in (1, 5, 10)}
d = os.path.join(RESULTS, f"{a.method_name}_s{a.seed}")
os.makedirs(d, exist_ok=True)
np.savez(os.path.join(d, "pred.npz"), pred=pred.astype(np.float32))
json.dump(dict(method=a.method_name, seed=a.seed, rel_l2_percent_mean_se=summ,
               rel_l2_percent_steps=[float(v) for v in err.mean(0)], params=n_params, best_epoch=c.get("epoch"),
               best_val=c.get("best_val"), ckpt=os.path.relpath(ckpt, ROOT)), open(os.path.join(d, "summary.json"), "w"), indent=1)
print(a.method_name, "seed", a.seed, f"({n_params} params, best epoch {c.get('epoch')})",
      " ".join(f"{k} {v[0]:.3f}+-{v[1]:.3f}%" for k, v in summ.items()), flush=True)
