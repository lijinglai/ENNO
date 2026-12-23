"""Ensemble weak-form SINDy in one space dimension: test functions, library names, STRidge and bootstrap ensemble."""
import numpy as np


def bump_kernel_and_derivs(half_width, Pbump, max_deriv):
    """1D test-function kernel phi(s) = (1-s^2)^Pbump on s in [-1, 1],
    sampled at (2*half_width+1) grid points, plus derivatives 0..max_deriv
    with respect to the *index* variable s (chain-rule scaling by the grid
    spacing is applied by the caller)."""
    base = np.poly1d([-1.0, 0.0, 1.0])  # represents (1 - s^2)
    phi = base ** Pbump
    s = np.linspace(-1.0, 1.0, 2 * half_width + 1)
    kernels = []
    for q in range(max_deriv + 1):
        d = phi.deriv(q) if q <= phi.order else np.poly1d([0.0])
        kernels.append(np.polyval(d, s))
    return kernels  # kernels[q] has shape (2*half_width+1,)


def library_term_names(poly_order, max_q):
    names = ["1"]
    for p in range(1, poly_order + 1):
        base = "u" if p == 1 else f"u^{p}"
        for q in range(0, max_q + 1):
            if q == 0:
                names.append(base)
            elif q == 1:
                names.append(f"D_x({base})")
            else:
                names.append(f"D_x^{q}({base})")
    return names


def strridge(Theta, Ut, lam_threshold=1.0, ridge_lambda=1e-5, max_iter=25, normalize=True):
    """Sequential thresholded ridge regression (Rudy et al. 2017 / Fasel et al. 2022)."""
    n, d = Theta.shape
    if normalize:
        norms = np.linalg.norm(Theta, axis=0)
        norms[norms == 0] = 1.0
        Tn = Theta / norms
    else:
        Tn, norms = Theta, np.ones(d)

    Xi = np.linalg.solve(Tn.T @ Tn + ridge_lambda * np.eye(d), Tn.T @ Ut)
    for _ in range(max_iter):
        small = np.abs(Xi) < lam_threshold
        Xi[small] = 0.0
        big = ~small
        if not big.any():
            break
        A = Tn[:, big]
        Xi[big] = np.linalg.solve(A.T @ A + ridge_lambda * np.eye(big.sum()), A.T @ Ut)
    if normalize:
        Xi = Xi / norms
    return Xi


def ensemble_sindy(Theta, Ut, n_models=100, lam_threshold=1.0, ridge_lambda=1e-5,
                    bootstrap_frac=1.0, inclusion_tol=0.6, agg="median", seed=0):
    """b(r)agging Ensemble-SINDy (Algorithm 2 of Fasel et al. 2022).

    agg="mean"   -> bagging  (aggregate by mean of ensemble coefficients)
    agg="median" -> bragging (aggregate by median; more robust to outliers,
                    recommended by the paper in the low-data limit)
    """
    rng = np.random.default_rng(seed)
    N, D = Theta.shape
    n_sub = max(1, int(round(N * bootstrap_frac)))
    coefs = np.zeros((n_models, D))
    for i in range(n_models):
        idx = rng.integers(0, N, size=n_sub)
        coefs[i] = strridge(Theta[idx], Ut[idx], lam_threshold, ridge_lambda)
    inclusion_prob = (np.abs(coefs) > 0).mean(axis=0)
    agg_coef = np.median(coefs, axis=0) if agg == "median" else np.mean(coefs, axis=0)
    final_coef = agg_coef * (inclusion_prob >= inclusion_tol)
    return final_coef, inclusion_prob, coefs
