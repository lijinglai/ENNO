"""Cost table from results/cost: per method and task, parameters, training (updates of the reported runs x measured
time and FLOPs per update, peak device memory) and inference (prediction of u(t_100) for the whole test set).
E-WSINDy trains on the CPU (one thread): its time is the script's own fit time (library + regression), its memory
the peak resident set size (/usr/bin/time -v).

    python3 cost/make_table.py         -> printed table + results/cost/cost_table.json + LaTeX rows
"""
import glob
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results", "cost")

# updates of the reported runs (mean over the five seeds where training stopped early)
OSG_EPOCHS = [202, 256, 224, 155, 140]                 # results/kdv/osgfno_A_w22m24_b512_sg1_s*/summary.json
KNO_EPOCHS = [87, 82, 80, 105, 71]                     # epochs trained by the five KNO runs (patience 15)
ROWS = {
    "KdV": [("ENNO", "kdv_enno", 20000),
            ("TI-DeepONet", "kdv_tideeponet", 200000),
            ("E-WSINDy", "kdv_ewsindy", None),
            ("OSG-FNO", "kdv_osgfno", sum(OSG_EPOCHS) / 5 * 1586),        # 812,000 pairs / batch 512 per epoch
            ("KNO", "kdv_kno", sum(KNO_EPOCHS) / 5 * 100),                # 2,000 windows / batch 20 per epoch
            ("NOMAD", "kdv_nomad", 200000)],
    "SH": [("ENNO", "sh_enno", 10000),
           ("E-WSINDy", "sh_ewsindy", None),
           ("FNO", "sh_fno", 10000),
           ("OSG-FNO", "sh_osgfno", 10000),
           ("KNO", "sh_kno", 10000)],
}
EWS = {"kdv_ewsindy": ("ewsindy_kdv_time.txt", os.path.join(ROOT, "results", "kdv",
                                                            "bench_ewsindy_kdv*_s0", "summary.json")),
       "sh_ewsindy": ("ewsindy_sh_time.txt", os.path.join(ROOT, "results", "bench_sh2d", "bench_ewsindy_s0",
                                                         "info.json"))}


def load(name):
    f = os.path.join(R, name)
    return json.load(open(f)) if os.path.exists(f) else None


def gnu_time(f):
    txt = open(os.path.join(R, f)).read()
    if "Maximum resident set size" not in txt:                  # still running
        return None
    rss = int(re.search(r"Maximum resident set size \(kbytes\): (\d+)", txt).group(1)) * 1024
    m = re.search(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): ([\d:.]+)", txt).group(1).split(":")
    wall = sum(float(x) * 60 ** i for i, x in enumerate(reversed(m)))
    return wall, rss


out = {}
print(f"{'task':4s} {'method':12s} {'params':>8s} {'updates':>9s} {'ms/upd':>8s} {'train min':>9s} "
      f"{'train PFLOP':>11s} {'train GiB':>9s} | {'t100 ms':>8s} {'t100 GFLOP':>10s} {'inf MiB':>8s}")
for task, rows in ROWS.items():
    for label, key, n_upd in rows:
        tr, inf = load(f"train_{key}.json"), load(f"infer_{key}.json")
        r = dict(task=task, method=label)
        if inf:
            r.update(params=inf["params"], infer_ms=1e3 * inf["rollout_s"], infer_gflop=inf["flops"] / 1e9,
                     infer_mib=inf["peak_mem_bytes"] / 2**20, infer_calls=inf["model_calls"])
        if n_upd is not None and tr:
            r.update(updates=n_upd, ms_per_update=1e3 * tr["per_update_s"],
                     train_min=n_upd * tr["per_update_s"] / 60, gflop_per_update=tr["flops_per_update"] / 1e9,
                     train_pflop=n_upd * tr["flops_per_update"] / 1e15, train_gib=tr["peak_mem_bytes"] / 2**30)
        elif key in EWS and os.path.exists(os.path.join(R, EWS[key][0])) and gnu_time(EWS[key][0]):
            wall, rss = gnu_time(EWS[key][0])
            hits = glob.glob(EWS[key][1])
            txt = open(hits[0]).read() if hits else ""
            m = re.search(r'"train_time_s": ([\d.]+)', txt)
            fit = float(m.group(1)) if m else None
            r.update(train_min=(fit or wall) / 60, train_gib=rss / 2**30, cpu=True, script_wall_s=wall)
        out[f"{task}/{label}"] = r
        f = lambda k, fmt: format(r[k], fmt) if k in r and r[k] is not None else "-"
        print(f"{task:4s} {label:12s} {f('params', '>8d') if r.get('params') else '-':>8s} {f('updates', '>9.0f'):>9s} "
              f"{f('ms_per_update', '>8.2f'):>8s} {f('train_min', '>9.1f'):>9s} {f('train_pflop', '>11.3f'):>11s} "
              f"{f('train_gib', '>9.2f'):>9s} | {f('infer_ms', '>8.1f'):>8s} {f('infer_gflop', '>10.2f'):>10s} "
              f"{f('infer_mib', '>8.1f'):>8s}")
json.dump(out, open(os.path.join(R, "cost_table.json"), "w"), indent=1)
