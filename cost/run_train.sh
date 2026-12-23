#!/bin/bash
# Time the training updates of one method with its own training script (cost/hook/sitecustomize.py).
#   bash cost/run_train.sh NAME ENV CMD ARGS...        (ENV = env_jax.sh for JAX, env_torch.sh for PyTorch)
# Result: results/cost/train_NAME.json.  The run uses seed 99 and bench_* names, so no result folder is touched.
set -u
NAME=$1; ENVF=$2; shift 2
source "$ENVF"
export BENCH_OUT="$PWD/results/cost/train_$NAME.json" PYTHONPATH="$PWD/cost/hook${PYTHONPATH:+:$PYTHONPATH}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1
rm -f "$BENCH_OUT"
echo "===== train $NAME: $* ====="
"$@"
rc=$?
if [ -f "$BENCH_OUT" ]; then echo "===== $NAME ok"; else echo "===== $NAME FAILED (exit $rc)"; fi
deactivate 2>/dev/null
exit 0
