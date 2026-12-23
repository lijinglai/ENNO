"""SH-2d main comparison (APEBench phy_sh, 2D): ENNO (2,000 params), E-WSINDy, FNO;10;6;4, OSG-FNO with
semigroup loss (jumps 1..10 dt), KNO (o=16, m=12, r=6), at 5% and 20% training noise, seeds 0-4, plus
persistence. Fixed noise realisation (seed 1234) for all seeds; final models; all scored by enno/scoring.py from
test frame 9 (half step and t_{3/2} where the method can produce them). Results: results/sh2d_main/.

    python3 swift_hohenberg/sh2d_main.py [--methods ...] [--noises 0.05,0.2] [--seeds 0,1,2,3,4] [--workers 8] [--dry]
    python3 swift_hohenberg/sh2d_main.py --smoke          # a few training steps per method into results/sh2d_smoke/
Runs with an existing summary.json are skipped (resume). E-WSINDy runs its seeds one after the other per noise
level (they share the cached weak-form library). Logs: results/sh2d_main_logs/<run>.log
"""
import argparse
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
p = argparse.ArgumentParser()
p.add_argument("--methods", default="kno,osgfno_sg,enno,fno,ewsindy,persistence")
p.add_argument("--noises", default="0.05,0.2")
p.add_argument("--seeds", default="0,1,2,3,4")
p.add_argument("--workers", type=int, default=8)
p.add_argument("--gpus", default="0,1")
p.add_argument("--smoke", action="store_true")
p.add_argument("--dry", action="store_true")
a = p.parse_args()

RES = "sh2d_smoke" if a.smoke else "sh2d_main"
ENV = f"export CASE2D=sh2d RESULTS2D={RES}; "
JAX = ENV + "source env_jax.sh && "
TORCH = ENV + "source env_torch.sh && "
SMOKE = a.smoke


def tag(noise):
    return f"noise{100 * noise:g}"


def score(run):
    return f" && deactivate && source env_jax.sh && python swift_hohenberg/score_external.py results/{RES}/{run}"


def cmd(method, noise, s):
    t = tag(noise)
    if method == "enno":
        # training scheme (chosen on held-out training trajectories 40-49):
        # 10-step rollout loss as for KdV, 32 start frames per update, warm-up / constant / cosine over the last 20%,
        # 10k steps as every baseline
        steps = "--steps 50 --log-every 10" if SMOKE else "--steps 10000"
        return (f"{JAX}python train_enno.py --scenario phy_sh --dims 2 --taus 1,2 --phi1 --width 29 --depth 3 "
                f"--act silu {steps} --batch 32 --rollout 10 --sched wsd --no-remat "
                f"--lr 1e-3 --lr-lin 1e-2 --warmup 1000 --noise {noise} --seed {s} "
                f"--eval-start 9 --half-ref data/sh2d/half_ref.npy --t32-ref data/sh2d/t32_ref.npy "
                f"--out-root results/{RES} --name enno_{t}_s{s}")
    if method == "fno":
        return (f"{JAX}python run_apebench_net.py --scenario phy_sh --dims 2 --apebench-optim "
                f"--network 'FNO;10;6;4;gelu' --seed {s} --noise {noise} --out-root results/{RES} "
                f"--name fno_{t}_s{s} --eval-start 9")
    if method == "osgfno_sg":
        steps = "--steps 20" if SMOKE else ""
        return (f"{TORCH}python swift_hohenberg/run_osgfno_sh2d.py --seed {s} --noise {noise} {steps} "
                f"--method-name osgfno_sg_{t}" + score(f"osgfno_sg_{t}_s{s}"))
    if method == "kno":
        steps = "--steps 5" if SMOKE else ""
        return (f"{TORCH}python swift_hohenberg/run_kno_sh2d.py --seed {s} --noise {noise} {steps} --method-name kno_{t}"
                + score(f"kno_{t}_s{s}"))
    if method == "ewsindy":                 # all seeds of one noise level in sequence (shared library cache)
        ntraj = "--n-traj 2" if SMOKE else "--n-traj 50"
        parts = [f"python swift_hohenberg/run_ewsindy_sh2d.py --seed {x} {ntraj} --mx 16 --mt 4 --noise {noise} "
                 f"--method-name ewsindy_{t}" + score(f"ewsindy_{t}_s{x}") + " && source env_torch.sh"
                 for x in s]
        return TORCH + " && ".join(parts)
    if method == "persistence":
        return f"{TORCH}python swift_hohenberg/run_persistence_sh2d.py" + score("persistence_s0")
    raise ValueError(method)


methods = a.methods.split(",")
noises = [float(x) for x in a.noises.split(",")]
seeds = [int(x) for x in a.seeds.split(",")]
if SMOKE:
    seeds = [0]
jobs = []                                    # (name, done-check runs, command)
for m in methods:
    if m == "persistence":
        jobs.append(("persistence_s0", ["persistence_s0"], cmd(m, 0, 0)))
        continue
    for nz in noises:
        if m == "ewsindy":
            todo = [s for s in seeds if not os.path.exists(os.path.join(
                ROOT, "results", RES, f"ewsindy_{tag(nz)}_s{s}", "summary.json"))]
            if todo:
                jobs.append((f"ewsindy_{tag(nz)}", [f"ewsindy_{tag(nz)}_s{s}" for s in todo], cmd(m, nz, todo)))
            continue
        for s in seeds:
            name = f"{m}_{tag(nz)}_s{s}"
            jobs.append((name, [name], cmd(m, nz, s)))

logs = os.path.join(ROOT, "results", RES + "_logs")
os.makedirs(logs, exist_ok=True)
gpus = a.gpus.split(",")


def run(item):
    i, (name, runs, c) = item
    if all(os.path.exists(os.path.join(ROOT, "results", RES, r, "summary.json")) for r in runs):
        print(f"{name}: exists, skipped", flush=True)
        return name, 0
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpus[i % len(gpus)], PYTHONUNBUFFERED="1")
    if a.dry:
        print(env["CUDA_VISIBLE_DEVICES"], name, c)
        return name, 0
    with open(os.path.join(logs, name + ".log"), "w") as fh:
        rc = subprocess.call(["bash", "-c", c], cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, env=env)
    print(f"{name}: exit {rc}", flush=True)
    return name, rc


if not os.path.exists(os.path.join(ROOT, "data", "sh2d", "t32_ref.npy")) and not a.dry:
    rc = subprocess.call(["bash", "-c", "source env_jax.sh && python swift_hohenberg/make_t32_ref.py --case sh2d"], cwd=ROOT,
                         env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpus[0]))
    if rc:
        raise SystemExit("make_t32_ref.py failed")
with ThreadPoolExecutor(a.workers) as ex:
    res = list(ex.map(run, enumerate(jobs)))
bad = [n for n, rc in res if rc]
print(f"{len(res) - len(bad)}/{len(res)} ok" + (f"; failed: {bad}" if bad else ""), flush=True)
