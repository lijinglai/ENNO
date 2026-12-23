"""Training-cost hook, active only when BENCH_OUT is set (cost/run_train.sh puts this folder first on PYTHONPATH).

It times the training script's own update steps without changing the script:
  * PyTorch: a global optimizer step post-hook (every optimizer.step() is one update);
  * JAX: equinox.filter_jit is wrapped; calls of the jitted function whose name is in BENCH_JAX_FN (ENNO: update,
    APEBench/trainax: step_fn) are the updates.
After BENCH_WARM updates (compilation, cudnn autotuning, data caches), BENCH_NBLK blocks of BENCH_BLOCK updates are
timed, with a device synchronisation only at the block boundaries, so each block's time includes everything the
training loop does between updates (data indexing, logging, the occasional validation).  Then the FLOPs of one
update are counted (cost/flops.py), the peak device memory since the start of the process is read, the result is
written to BENCH_OUT as JSON, and the process exits.
"""
import json
import os
import sys
import time

_OUT = os.environ.get("BENCH_OUT")
if _OUT:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    WARM = int(os.environ.get("BENCH_WARM", "50"))
    BLOCK = int(os.environ.get("BENCH_BLOCK", "200"))
    NBLK = int(os.environ.get("BENCH_NBLK", "3"))
    END = WARM + BLOCK * NBLK
    _st = dict(n=0, marks=[], t_start=time.time())

    def _finish(framework, flops, flops_by, peak, extra=None):
        bl = [b - a for a, b in zip(_st["marks"][:-1], _st["marks"][1:])]
        per = sorted(x / BLOCK for x in bl)
        res = dict(framework=framework, warm=WARM, block=BLOCK, blocks_s=bl, per_update_s=per[len(per) // 2],
                   per_update_spread=(max(per) - min(per)) / per[len(per) // 2], flops_per_update=flops,
                   flops_by=flops_by, peak_mem_bytes=peak, argv=sys.argv, wall_s=time.time() - _st["t_start"],
                   **(extra or {}))
        os.makedirs(os.path.dirname(os.path.abspath(_OUT)), exist_ok=True)
        json.dump(res, open(_OUT, "w"), indent=1)
        print(f"[bench] {res['per_update_s'] * 1e3:.3f} ms/update (spread {100 * res['per_update_spread']:.1f}%), "
              f"{flops / 1e9:.4f} GFLOP/update, peak {peak / 2**20:.1f} MiB -> {_OUT}", flush=True)
        sys.stdout.flush()
        os._exit(0)

    # ---------------------------------------------------------------- PyTorch
    class _TorchFinder:
        """Install the optimizer hook as soon as torch.optim is imported."""
        def find_module(self, name, path=None):
            return None

        def find_spec(self, name, path, target=None):
            if name == "torch.optim.optimizer" and not getattr(self, "done", False):
                self.done = True
                sys.meta_path.remove(self)
                import importlib.util
                spec = importlib.util.find_spec(name)
                loader = spec.loader
                orig_exec = loader.exec_module

                def exec_module(module):
                    orig_exec(module)
                    module.register_optimizer_step_post_hook(_torch_hook)
                loader.exec_module = exec_module
                return spec
            return None

    _counter = {}

    def _torch_hook(opt, args, kwargs):
        import torch
        _st["n"] += 1
        n = _st["n"]
        if n == WARM or (n > WARM and (n - WARM) % BLOCK == 0 and n <= END):
            torch.cuda.synchronize()
            _st["marks"].append(time.perf_counter())
        if n == END:                                  # count the next full update (forward, backward, step)
            from flops import torch_counter
            _counter["c"] = torch_counter()
            _counter["c"].__enter__()
        elif n == END + 1:
            c = _counter["c"]
            c.__exit__(None, None, None)
            torch.cuda.synchronize()
            _finish("torch", c.flops, c.by, int(torch.cuda.max_memory_allocated()),
                    dict(reserved_bytes=int(torch.cuda.max_memory_reserved()),
                         device=torch.cuda.get_device_name()))

    sys.meta_path.insert(0, _TorchFinder())

    # ---------------------------------------------------------------- JAX / equinox
    _JAX_FN = set(os.environ.get("BENCH_JAX_FN", "update,step_fn").split(","))

    class _EqxFinder:
        def find_module(self, name, path=None):
            return None

        def find_spec(self, name, path, target=None):
            if name == "equinox" and not getattr(self, "done", False):
                self.done = True
                sys.meta_path.remove(self)
                import importlib.util
                spec = importlib.util.find_spec(name)
                orig_exec = spec.loader.exec_module

                def exec_module(module):
                    orig_exec(module)
                    _patch_eqx(module)
                spec.loader.exec_module = exec_module
                return spec
            return None

    def _patch_eqx(eqx):
        orig = eqx.filter_jit

        def filter_jit(fun=None, **kw):
            if fun is None:
                return lambda f: filter_jit(f, **kw)
            jitted = orig(fun, **kw)
            if getattr(fun, "__name__", "") not in _JAX_FN:
                return jitted

            def wrapper(*args, **kwargs):
                import jax
                out = jitted(*args, **kwargs)
                _st["n"] += 1
                n = _st["n"]
                if n == WARM or (n > WARM and (n - WARM) % BLOCK == 0 and n <= END):
                    jax.block_until_ready(out)
                    _st["marks"].append(time.perf_counter())
                if n == END:
                    from flops import jaxpr_flops
                    closed = eqx.filter_make_jaxpr(fun)(*args, **kwargs)[0]
                    by, warn = {}, []
                    fl = jaxpr_flops(closed, by, warn)
                    dev = jax.devices()[0]
                    peak = int(dev.memory_stats().get("peak_bytes_in_use", -1))
                    _finish("jax", fl, by, peak, dict(device=dev.device_kind, flops_notes=sorted(set(warn))))
                return out
            return wrapper

        eqx.filter_jit = filter_jit

    sys.meta_path.insert(0, _EqxFinder())
