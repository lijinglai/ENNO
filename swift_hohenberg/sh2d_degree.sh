#!/bin/bash
# SH-2d symbol-degree ablation of the 2,000-parameter ENNO (10k steps, all 50 trajectories, final
# model): only the degree d changes, with the leading even order 2M <= d constrained:
#   d = 3: M = 1 (quadratic part constrained, no quartic term),  d = 5: M = 2 (as d = 4, plus a free fifth order).
# d = 4 is the main run (results/sh2d_main/enno_<tag>_s<seed>).  Seeds run one after another.
# Result: results/sh2d_degree/enno_deg<d>_<tag>_s<seed>.
#   bash swift_hohenberg/sh2d_degree.sh GPU DEGREE NOISE SEED [SEED ...]
set -u
GPU=$1; DEG=$2; NOISE=$3; shift 3
case $DEG in 3) MM=1 ;; 5) MM=2 ;; *) echo "degree must be 3 or 5"; exit 1 ;; esac
TAG=noise$(python3 -c "print(f'{100*$NOISE:g}')")
export CUDA_VISIBLE_DEVICES=$GPU PYTHONUNBUFFERED=1
source env_jax.sh
for SEED in "$@"; do
    echo "===== d $DEG (M $MM) $TAG seed $SEED (GPU $GPU) ====="
    python train_enno.py --scenario phy_sh --dims 2 --taus 1,2 --phi1 --width 29 --depth 3 --act silu \
        --d "$DEG" --M "$MM" \
        --steps 10000 --batch 32 --rollout 10 --sched wsd --no-remat --lr 1e-3 --lr-lin 1e-2 --warmup 1000 \
        --noise "$NOISE" --seed "$SEED" \
        --eval-start 9 --half-ref data/sh2d/half_ref.npy --t32-ref data/sh2d/t32_ref.npy \
        --out-root results/sh2d_degree --name "enno_deg${DEG}_${TAG}_s${SEED}" || exit 1
done
