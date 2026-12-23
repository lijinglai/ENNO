#!/bin/bash
# Inference cost of every method in the KdV and SH tables, one process per method, one after another on one GPU.
#   bash cost/infer_all.sh GPU [ONLY]
export CUDA_VISIBLE_DEVICES=$1 XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1
ONLY=${2:-}
sel() { [ -z "$ONLY" ] || [[ "$1" == *"$ONLY"* ]]; }
source env_jax.sh
for m in kdv_enno sh_enno sh_fno; do sel $m && { python cost/infer_jax.py --method $m || echo "===== $m FAILED"; }; done
deactivate 2>/dev/null
source env_torch.sh
for m in kdv_osgfno kdv_kno kdv_tideeponet kdv_nomad kdv_ewsindy sh_osgfno sh_kno sh_ewsindy; do
    sel $m && { python cost/infer_torch.py --method $m || echo "===== $m FAILED"; }
done
echo "===== all done"
