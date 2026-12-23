#!/bin/bash
# SH-2d ablations of the 2,000-parameter ENNO (swift_hohenberg/sh2d_main.py: 10k steps, all 50 trajectories,
# final model, 5% noise), one change each:
#   t1      train with the single step size tau (--taus 1) instead of {tau, 2 tau}
#   noise0  train on the clean trajectories (no noise)
# Result: results/sh2d_ablation/enno_<VARIANT>_s<seed>. Seeds run one after another.
#   bash swift_hohenberg/sh2d_ablation.sh GPU VARIANT SEED [SEED ...]
set -u
GPU=$1; VAR=$2; shift 2
case $VAR in
    t1) TAUS=1; NOISE=0.05 ;;
    noise0) TAUS=1,2; NOISE=0 ;;
    *) echo "variant must be t1 or noise0"; exit 1 ;;
esac
export CUDA_VISIBLE_DEVICES=$GPU PYTHONUNBUFFERED=1
source env_jax.sh
for SEED in "$@"; do
    echo "===== $VAR seed $SEED (GPU $GPU) ====="
    python train_enno.py --scenario phy_sh --dims 2 --taus "$TAUS" --phi1 --width 29 --depth 3 --act silu \
        --steps 10000 --batch 32 --rollout 10 --sched wsd --no-remat --lr 1e-3 --lr-lin 1e-2 --warmup 1000 \
        --noise "$NOISE" --seed "$SEED" \
        --eval-start 9 --half-ref data/sh2d/half_ref.npy --t32-ref data/sh2d/t32_ref.npy \
        --out-root results/sh2d_ablation --name "enno_${VAR}_s${SEED}" || exit 1
done
