"""Shared rollout plots for ENNO and APEBench networks (1D: space-time; 2D: snapshots)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_rollout(test, pred, metrics, dt, L, title, path):
    """test: (S, H+1, 1, N[, N]) incl. initial state; pred: (S, H, 1, N[, N]); metrics: {name: (H,)}."""
    H = pred.shape[1]
    ref, pr = test[0, 1:, 0], pred[0, :, 0]
    vl = float(np.abs(ref).max())
    if ref.ndim == 2:  # 1D: space-time
        fig, ax = plt.subplots(1, 4, figsize=(16, 4))
        kw = dict(aspect="auto", origin="lower", cmap="RdBu_r", vmin=-vl, vmax=vl, extent=[0, L, dt, H * dt])
        ax[0].imshow(ref, **kw); ax[0].set_title("reference")
        ax[1].imshow(pr, **kw); ax[1].set_title(title)
        ax[2].imshow(pr - ref, **kw); ax[2].set_title("prediction - reference")
        for a_ in ax[:3]:
            a_.set_xlabel("x"); a_.set_ylabel("time")
        mx = ax[3]
    else:  # 2D: snapshots at four times, rows = reference / prediction / difference
        steps = sorted({max(1, int(round(f * H))) for f in (0.05, 0.25, 0.5, 1.0)})
        fig, ax = plt.subplots(3, len(steps) + 1, figsize=(3.2 * (len(steps) + 1), 9.3))
        kw = dict(origin="lower", cmap="RdBu_r", vmin=-vl, vmax=vl, extent=[0, L, 0, L])
        for j, s in enumerate(steps):
            ax[0, j].imshow(ref[s - 1].T, **kw); ax[0, j].set_title(f"reference t={s * dt:g}")
            ax[1, j].imshow(pr[s - 1].T, **kw); ax[1, j].set_title(f"{title}")
            ax[2, j].imshow((pr[s - 1] - ref[s - 1]).T, **kw); ax[2, j].set_title("difference")
            for i in range(3):
                ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
        for i in (1, 2):
            ax[i, -1].axis("off")
        mx = ax[0, -1]
    for name, v in metrics.items():
        mx.plot(np.arange(1, v.size + 1) * dt, v, label=name)
    mx.axhline(0.8, color="gray", lw=0.8, ls="--"); mx.set_ylim(0, 1.5); mx.legend(fontsize=8)
    mx.set_xlabel("time"); mx.set_title(f"test mean ({test.shape[0]} ICs), dt={dt:g}")
    fig.tight_layout(); fig.savefig(path, dpi=100); plt.close(fig)
