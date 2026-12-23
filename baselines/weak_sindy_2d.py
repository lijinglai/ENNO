"""Ensemble weak-form SINDy in two space dimensions: test functions, weak-form library, STRidge and bootstrap ensemble."""
import numpy as np
import torch


def bump_kernel_and_derivs(half_width, Pbump, max_deriv):
    base = np.poly1d([-1.0, 0.0, 1.0])
    phi = base ** Pbump
    s = np.linspace(-1.0, 1.0, 2 * half_width + 1)
    kernels = []
    for q in range(max_deriv + 1):
        d = phi.deriv(q) if q <= phi.order else np.poly1d([0.0])
        kernels.append(np.polyval(d, s))
    return kernels


def circular_conv1d(arr, kernel, axis):
    """Sliding inner product (cross-correlation) along `axis` with periodic padding."""
    m = len(kernel)
    pad = m // 2
    arr_p = np.concatenate(
        [arr.take(range(-pad, 0), axis=axis), arr, arr.take(range(0, pad), axis=axis)],
        axis=axis,
    )
    arr_p = np.moveaxis(arr_p, axis, -1)
    out_shape = list(arr_p.shape)
    out_shape[-1] = arr.shape[axis]
    out = np.zeros(out_shape)
    for i in range(arr.shape[axis]):
        out[..., i] = arr_p[..., i:i + m] @ kernel
    return np.moveaxis(out, -1, axis)


def valid_conv1d(arr, kernel, axis):
    """Sliding inner product (cross-correlation) along `axis`, valid mode."""
    m = len(kernel)
    n = arr.shape[axis]
    out_len = n - m + 1
    if out_len < 1:
        raise ValueError(
            f"valid_conv1d: kernel length {m} exceeds axis length {n}. "
            f"Reduce the test-function window for this axis."
        )
    arr_m = np.moveaxis(arr, axis, -1)
    out_shape = list(arr_m.shape)
    out_shape[-1] = out_len
    out = np.zeros(out_shape)
    for i in range(out_len):
        out[..., i] = arr_m[..., i:i + m] @ kernel
    return np.moveaxis(out, -1, axis)


def library_term_names_2d(poly_order, max_q):
    names = ["1"]
    for p in range(1, poly_order + 1):
        base = "u" if p == 1 else f"u^{p}"
        for q_total in range(0, max_q + 1):
            for qx in range(q_total, -1, -1):
                qy = q_total - qx
                if qx == 0 and qy == 0:
                    names.append(base)
                else:
                    dx_str = f"D_x^{qx}" if qx > 1 else ("D_x" if qx == 1 else "")
                    dy_str = f"D_y^{qy}" if qy > 1 else ("D_y" if qy == 1 else "")
                    deriv_str = dx_str + dy_str
                    names.append(f"{deriv_str}({base})")
    return names


def build_weak_library_2d(u, dx, dy, dt, poly_order=3, max_q=2,
                          Mx=6, My=6, Mt=4, Pbump=6,
                          stride_x=2, stride_y=2, stride_t=1):
    """
    u: (B, Nt, Nx, Ny) array of snapshots.

    Returns
    -------
    A : (N, D) weak-form library matrix
    b : (N,)   weak-form right-hand side (replaces u_t)
    term_names : list[str] of length D
    """
    B, Nt, Nx, Ny = u.shape

    fx = bump_kernel_and_derivs(Mx, Pbump, max_q)
    fy = bump_kernel_and_derivs(My, Pbump, max_q)
    ft = bump_kernel_and_derivs(Mt, Pbump, 1)

    powers = [np.ones_like(u)]
    for p in range(1, poly_order + 1):
        powers.append(powers[-1] * u)

    kx0 = fx[0]
    ky0 = fy[0]

    const_col = circular_conv1d(np.ones_like(u), kx0, axis=2)
    const_col = circular_conv1d(const_col, ky0, axis=3)
    const_col = valid_conv1d(const_col, ft[0], axis=1)

    cols = [const_col]
    for p in range(1, poly_order + 1):
        for q_total in range(0, max_q + 1):
            for qx in range(q_total, -1, -1):
                qy = q_total - qx
                kx = fx[qx] * (1.0 / (Mx * dx)) ** qx
                ky = fy[qy] * (1.0 / (My * dy)) ** qy
                conv = circular_conv1d(powers[p], kx, axis=2)
                conv = circular_conv1d(conv, ky, axis=3)
                conv = valid_conv1d(conv, ft[0], axis=1)
                sign = (-1.0) ** (qx + qy)
                cols.append(sign * conv)

    kt1 = ft[1] * (1.0 / (Mt * dt))
    conv_b = circular_conv1d(u, kx0, axis=2)
    conv_b = circular_conv1d(conv_b, ky0, axis=3)
    conv_b = valid_conv1d(conv_b, kt1, axis=1)
    b_full = -conv_b

    A_full = np.stack(cols, axis=-1)

    A_full = A_full[:, ::stride_t, ::stride_x, ::stride_y, :]
    b_full = b_full[:, ::stride_t, ::stride_x, ::stride_y]

    A = A_full.reshape(-1, A_full.shape[-1])
    b = b_full.reshape(-1)
    term_names = library_term_names_2d(poly_order, max_q)
    return A, b, term_names


def strridge(Theta, Ut, lam_threshold=1.0, ridge_lambda=1e-5, max_iter=25, normalize=True):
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
