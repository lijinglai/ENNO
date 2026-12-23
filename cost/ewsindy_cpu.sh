#!/bin/bash
# E-WSINDy training cost on the CPU (one thread): weak-form library + ensemble regression, from
# scratch, with the settings of the reported runs (seed 0).  SH uses data/bench_sh2d (links to data/sh2d), so the
# library is rebuilt instead of read from the cache.  /usr/bin/time -v gives wall-clock, CPU time and peak RSS.
#   bash cost/ewsindy_cpu.sh [kdv|sh]
export CUDA_VISIBLE_DEVICES= PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source env_torch.sh
mkdir -p results/cost data/bench_sh2d
for f in meta.json train.npy test.npy; do ln -sf ../sh2d/$f data/bench_sh2d/$f; done
rm -f data/bench_sh2d/ewsindy_library_*
if [ -z "$1" ] || [ "$1" = sh ]; then
    echo "===== sh"
    CASE2D=bench_sh2d RESULTS2D=bench_sh2d /usr/bin/time -v -o results/cost/ewsindy_sh_time.txt \
        python swift_hohenberg/run_ewsindy_sh2d.py --seed 0 --n-traj 50 --mx 16 --mt 4 --noise 0.05 --method-name bench_ewsindy
fi
if [ -z "$1" ] || [ "$1" = kdv ]; then
    echo "===== kdv"
    /usr/bin/time -v -o results/cost/ewsindy_kdv_time.txt \
        python kdv/run_ewsindy_kdv.py --seed 0 --dealias nodealias --nt-train 50 --n-traj 2030 \
        --method-name bench_ewsindy_kdv
fi
echo "===== all done"
