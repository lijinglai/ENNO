"""FLOP counting for the cost table, one convention for PyTorch and JAX:
  * matrix products and convolutions: 2 x (multiply-adds); x4 when the operands are complex;
  * FFTs, analytically: a transform of n = prod(lengths) points costs 5 n log2 n (complex) or 2.5 n log2 n (real input
    or real output), per batch entry;
  * element-wise operations (activations, pointwise spectral multiplications, optimiser updates) are not counted.
PyTorch: TorchCount, a dispatch mode (covers the backward pass as well).  JAX: jaxpr_flops on a (closed) jaxpr, with
scan bodies multiplied by their length.
"""
import math

import numpy as np


def _prod(xs):
    return int(np.prod([int(x) for x in xs])) if len(xs) else 1


def _fft_cost(n, real):
    return (2.5 if real else 5.0) * n * math.log2(n) if n > 1 else 0.0


# ------------------------------------------------------------------------------------------------ PyTorch
def torch_counter():
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils.flop_counter import flop_registry

    aten = torch.ops.aten
    mm_like = {aten.mm, aten.addmm, aten.bmm, aten.baddbmm, aten.convolution, aten._convolution,
               aten.convolution_backward}
    fft_ops = {aten._fft_r2c: "r2c", aten._fft_c2r: "c2r", aten._fft_c2c: "c2c"}

    def is_complex(args):
        return any(isinstance(x, torch.Tensor) and x.is_complex() for x in args)

    class TorchCount(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.flops, self.by = 0.0, {}

        def _add(self, key, f):
            self.flops += f
            self.by[key] = self.by.get(key, 0.0) + f

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            out = func(*args, **kwargs)
            pk = func._overloadpacket
            if pk in mm_like and pk in flop_registry:
                f = float(flop_registry[pk](*args, **kwargs, out_val=out))
                self._add(str(pk), f * (4 if is_complex(args) else 1))
            elif pk in fft_ops:
                x, dims = args[0], list(args[1])
                kind = fft_ops[pk]
                if kind == "c2r":
                    sizes = [x.shape[d] for d in dims[:-1]] + [int(args[3])]
                else:
                    sizes = [x.shape[d] for d in dims]
                n = _prod(sizes)
                batch = x.numel() // _prod([x.shape[d] for d in dims])
                self._add("fft", batch * _fft_cost(n, real=kind != "c2c"))
            return out

    return TorchCount()


# ------------------------------------------------------------------------------------------------ JAX
def _subjaxprs(params):
    for v in params.values():
        for x in (v if isinstance(v, (list, tuple)) else [v]):
            if hasattr(x, "jaxpr") and hasattr(x, "consts"):          # ClosedJaxpr
                yield x.jaxpr
            elif type(x).__name__ == "Jaxpr":
                yield x


def _is_complex(avals):
    return any(np.issubdtype(a.dtype, np.complexfloating) for a in avals)


def jaxpr_flops(jaxpr, by=None, warn=None):
    """FLOPs of a jaxpr (or ClosedJaxpr).  by: dict accumulating per-primitive totals; warn: list of notes."""
    if hasattr(jaxpr, "jaxpr") and hasattr(jaxpr, "consts"):
        jaxpr = jaxpr.jaxpr
    by = {} if by is None else by
    warn = [] if warn is None else warn
    total = 0.0
    for eq in jaxpr.eqns:
        name = eq.primitive.name
        ins = [v.aval for v in eq.invars if hasattr(v, "aval")]
        f = 0.0
        if name == "dot_general":
            (lc, _), _ = eq.params["dimension_numbers"]
            out = eq.outvars[0].aval
            f = 2.0 * _prod(out.shape) * _prod([ins[0].shape[i] for i in lc]) * (4 if _is_complex(ins) else 1)
        elif name == "conv_general_dilated":
            rhs, out = ins[1], eq.outvars[0].aval
            o_dim = eq.params["dimension_numbers"].rhs_spec[0]
            f = 2.0 * _prod(out.shape) * _prod(rhs.shape) / rhs.shape[o_dim] * (4 if _is_complex(ins) else 1)
        elif name == "fft":
            x, lengths = ins[0], tuple(eq.params["fft_lengths"])
            real = "RFFT" in str(eq.params["fft_type"]).upper()            # RFFT and IRFFT
            batch = _prod(x.shape[:x.ndim - len(lengths)])
            f = batch * _fft_cost(_prod(lengths), real)
        elif name in ("scan", "while", "cond"):
            if name == "scan":
                subs, mult = [eq.params["jaxpr"]], eq.params["length"]
            elif name == "while":
                subs, mult = [eq.params["body_jaxpr"]], 1
                warn.append("while loop body counted once")
            else:
                subs, mult = list(eq.params["branches"]), 1
            best, best_by = 0.0, {}
            for sj in subs:                                                 # cond: the most expensive branch
                sb = {}
                v = jaxpr_flops(sj, sb, warn)
                if v >= best:
                    best, best_by = v, sb
            for k, v in best_by.items():
                by[k] = by.get(k, 0.0) + mult * v
            total += mult * best
            continue
        else:
            for sj in _subjaxprs(eq.params):                                # pjit, remat, custom_jvp/vjp, ...
                total += jaxpr_flops(sj, by, warn)
            continue
        by[name] = by.get(name, 0.0) + f
        total += f
    return total
