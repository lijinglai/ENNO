"""1D APEBench benchmark: ENNO (phi1 and paper formula) + the five APEBench main networks, 3 seeds each.

    source env_jax.sh && python apebench_1d/bench1d.py phy_kdv [--workers 6] [--seeds 0,1,2] [--dry]

Data: APEBench physical scenario with all defaults except the step size chosen by the rule in apebench_1d/oracle_1d.py
(physical times kept: warm-up, train and test horizons scaled with 1/r).
ENNO: d=4, 2M=4, rho=2, MLP 4x100 tanh (zero-initialised output), ~31k params; tau in {dt, 2dt};
      symbol coefficients trained in dimensionless form chat_n = c_n dt k_ref^n (k_ref = 2 pi K / L);
      10000 steps, batch 20 per tau, warmup-cosine lr 1e-3 (2000 warm-up), symbol lr 1e-2.
Networks: APEBench paper Table 5 1D configurations (~30k params), APEBench default training protocol
      (10000 steps, batch 20, warmup-cosine 1e-3, one-step 'one', task 'predict').
Runs are spread over the GPUs, `workers` at a time; per-run logs in results/bench1d_logs/<scenario>/.
"""
import argparse
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor

DATA = {
    "phy_burgers_sc": "--dt 0.01 --train-horizon 500 --test-horizon 2000",
    "phy_kdv": "--dt 0.01 --train-horizon 500 --test-horizon 2000",
    "phy_ks": "--dt 0.01 --ic-warmup 5000 --train-horizon 500 --test-horizon 2000",
    "phy_ks_cons": "--dt 0.01 --ic-warmup 5000 --train-horizon 500 --test-horizon 2000",
    "phy_fisher": "",
}
ENNO = ("--taus 1,2 --d 4 --M 2 --rho 2 --width 100 --depth 4 --act tanh --zero-out --scale-symbol "
        "--steps 10000 --batch 20 --lr 1e-3 --warmup 2000 --lr-lin 1e-2 --log-every 1000")
NETS = {"conv": "Conv;34;10;relu", "res": "Res;26;8;relu", "unet": "UNet;12;2;relu",
        "dil": "Dil;2;32;2;relu", "fno": "FNO;12;18;4;gelu"}

p = argparse.ArgumentParser()
p.add_argument("scenario", choices=list(DATA))
p.add_argument("--workers", type=int, default=6)
p.add_argument("--gpus", default="0,1")
p.add_argument("--seeds", default="0,1,2")
p.add_argument("--dry", action="store_true")
args = p.parse_args()

sc, data = args.scenario, DATA[args.scenario]
cmds = []
for s in args.seeds.split(","):
    base = f"bench1d/{sc}"
    cmds.append((f"enno_phi1_s{s}", f"python train_enno.py --scenario {sc} {data} {ENNO} --phi1 --seed {s} "
                                    f"--name {base}/enno_phi1_s{s}"))
    cmds.append((f"enno_s{s}", f"python train_enno.py --scenario {sc} {data} {ENNO} --seed {s} "
                               f"--name {base}/enno_s{s}"))
    for key, cfg in NETS.items():
        cmds.append((f"{key}_s{s}", f"python run_apebench_net.py --scenario {sc} {data} --apebench-optim "
                                    f"--network '{cfg}' --seed {s} --name {base}/{key}_s{s}"))

logdir = os.path.join("results", "bench1d_logs", sc)
os.makedirs(logdir, exist_ok=True)
gpus = args.gpus.split(",")


def run(item):
    i, (name, cmd) = item
    out = os.path.join("results", "enno" if name.startswith("enno") else "apebench", "bench1d", sc, name)
    if os.path.exists(os.path.join(out, "summary.json")):        # finished earlier: keep (resume)
        print(f"{name}: exists, skipped", flush=True)
        return name, 0
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpus[i % len(gpus)])
    if args.dry:
        print(env["CUDA_VISIBLE_DEVICES"], cmd)
        return name, 0
    with open(os.path.join(logdir, name + ".log"), "w") as fh:
        rc = subprocess.call(cmd, shell=True, stdout=fh, stderr=subprocess.STDOUT, env=env)
    print(f"{name}: exit {rc}", flush=True)
    return name, rc


with ThreadPoolExecutor(args.workers) as ex:
    results = list(ex.map(run, enumerate(cmds)))
failed = [n for n, rc in results if rc != 0]
print(f"{sc}: {len(results) - len(failed)}/{len(results)} runs ok" + (f", failed: {failed}" if failed else ""),
      flush=True)
