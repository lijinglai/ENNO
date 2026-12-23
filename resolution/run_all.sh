#!/bin/bash
# Spatial-resolution test: evaluate all reported checkpoints on several grids (inference only).
# bash resolution/run_all.sh GPU part        part = jax | torch
export CUDA_VISIBLE_DEVICES=$1 PYTHONUNBUFFERED=1
if [ "$2" = jax ]; then
  source env_jax.sh
  python resolution/eval_jax.py --method kdv_enno || exit 1
  for nz in 5 20; do
    python resolution/eval_jax.py --method sh_enno --noise $nz || exit 1
    python resolution/eval_jax.py --method sh_fno --noise $nz || exit 1
  done
else
  source env_torch.sh
  python resolution/eval_torch.py --method kdv_kno || exit 1
  python resolution/eval_torch.py --method kdv_osgfno || exit 1
  python resolution/eval_torch.py --method kdv_osgfno --norm-interp trig || exit 1
  for nz in 5 20; do
    python resolution/eval_torch.py --method sh_osgfno --noise $nz || exit 1
    python resolution/eval_torch.py --method sh_kno --noise $nz || exit 1
  done
fi
echo ALL DONE $2
