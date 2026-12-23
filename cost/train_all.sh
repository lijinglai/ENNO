#!/bin/bash
# Training cost of every method in the KdV and Swift-Hohenberg tables, one after another on one GPU (nothing else on
# it), with the exact training commands of the reported runs (kdv/run_kdv.sh, swift_hohenberg/sh2d_main.py), but seed 99 and bench_* names.
#   bash cost/train_all.sh GPU [ONLY]        ONLY: run just the entries whose name contains this string
export CUDA_VISIBLE_DEVICES=$1
ONLY=${2:-}
R="bash cost/run_train.sh"
go() { if [ -z "$ONLY" ] || [[ "$1" == *"$ONLY"* ]]; then $R "$@"; fi; }

go kdv_enno env_jax.sh python kdv/train_enno_kdv.py --seed 99 --rollout 10 --clip 1 --taus 1,2 --nt-train 50 \
    --width 32 --depth 3 --act silu --method-name bench_enno
go kdv_osgfno env_torch.sh python kdv/train_osgfno.py --seed 99 --width 22 --modes 24 --batch 512 \
    --sg-lambda 1 --method-name bench_osgfno
go kdv_tideeponet env_torch.sh python kdv/train_tideeponet.py --seed 99 --name bench_tidon --p 128 \
    --branch-width 160 --branch-layers 2 --trunk-width 128 --trunk-layers 2 --batch 2048 --lr-schedule cosine \
    --steps 200000 --print-every 10000 --nt-train 50
go kdv_nomad env_torch.sh python kdv/train_nomad.py --seed 99 --name bench_nomad --n 64 --width 93 \
    --steps 200000 --lr-schedule cosine --frames 50 --nt-train 11 --window-stride 1 --val-frame 9 --print-every 10000
go kdv_kno env_torch.sh python kdv/train_kno.py --seed 99 --name bench_kno

export CASE2D=sh2d RESULTS2D=bench_sh2d
go sh_enno env_jax.sh python train_enno.py --scenario phy_sh --dims 2 --taus 1,2 --phi1 --width 29 --depth 3 --act silu \
    --steps 10000 --batch 32 --rollout 10 --sched wsd --no-remat --lr 1e-3 --lr-lin 1e-2 --warmup 1000 --noise 0.05 \
    --seed 99 --eval-start 9 --half-ref data/sh2d/half_ref.npy --t32-ref data/sh2d/t32_ref.npy \
    --out-root results/bench_sh2d --name bench_enno
go sh_fno env_jax.sh python run_apebench_net.py --scenario phy_sh --dims 2 --apebench-optim --network "FNO;10;6;4;gelu" \
    --seed 99 --noise 0.05 --out-root results/bench_sh2d --name bench_fno --eval-start 9
go sh_osgfno env_torch.sh python swift_hohenberg/run_osgfno_sh2d.py --seed 99 --noise 0.05 --method-name bench_osgfno
go sh_kno env_torch.sh python swift_hohenberg/run_kno_sh2d.py --seed 99 --noise 0.05 --method-name bench_kno
echo "===== all done"
