#!/usr/bin/env bash
# Run the five 1D scenarios one after another (each: 21 runs on both GPUs) and summarise each when it is done.
# Run from the package folder.
set -u
source env_jax.sh
for sc in phy_burgers_sc phy_kdv phy_ks phy_ks_cons phy_fisher; do
  echo "=== $sc started $(date '+%F %T')"
  python apebench_1d/bench1d.py "$sc"
  python apebench_1d/summarize_bench1d.py "$sc"
  echo "=== $sc done $(date '+%F %T')"
done
