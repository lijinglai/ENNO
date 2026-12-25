#!/bin/bash
# Wave-flume experiments: commands of the reported runs. Run from the package folder; needs data/flume/Processed_mat.zip
# (data/README.md).
#   bash flume/run_flume.sh PART [SEED ...]          default seeds 0 1 2 3 4
# PART: enno, osgfno, kno, tideeponet, nomad, ewsindy    methods of the flume table
#       degree, steps, encoder                            ENNO ablations
#       reference                                         translation at the speed of a solitary wave; crest speeds (CPU)
#       figure                                            predictions of the main model (seed 0) and the figure
#       tables                                            mean and standard deviation over the seeds
set -e
PART=$1; shift || true
SEEDS=${*:-0 1 2 3 4}
export PYTHONUNBUFFERED=1

enno() {        # enno NAME FLAGS...
    local NAME=$1; shift
    for S in $SEEDS; do
        python flume/train_soliton.py --name ${NAME}_s$S --seed $S --rollout 20 --horizon 10 --K 100 "$@"
    done
}

case $PART in
enno)
    source env_jax.sh
    enno mw_d4 --d 4 --M 2 --taus 2,4 ;;
degree)
    source env_jax.sh
    enno mw_d1 --d 1 --M 0 --taus 2,4
    enno mw_d2 --d 2 --M 1 --taus 2,4
    enno mw_d3 --d 3 --M 1 --taus 2,4 ;;
steps)
    source env_jax.sh
    enno mw_d4_t2 --d 4 --M 2 --taus 2
    enno mw_d4_t2_10 --d 4 --M 2 --taus 2,10
    enno mw_d4_t2_4_10 --d 4 --M 2 --taus 2,4,10 ;;
encoder)
    source env_jax.sh
    enno mw_enc_d4 --d 4 --M 2 --taus 2,4 --tin 10 --hist-stride 2 --latent 4 --enc-width 32 --enc-depth 1 ;;
osgfno|kno|tideeponet|nomad)
    source env_torch.sh
    for S in $SEEDS; do
        python flume/train_baseline.py --method $PART --seed $S --name mw_${PART}_s$S
    done ;;
ewsindy)                                                  # CPU
    source env_torch.sh
    for S in $SEEDS; do python flume/run_ewsindy_mw.py --seed $S; done
    python flume/summarize_ewsindy_mw.py ;;
reference)
    source env_torch.sh
    python flume/translation.py
    python flume/wave_speed.py ;;
figure)
    source env_jax.sh
    python flume/train_soliton.py --name mw_d4_s0 --seed 0 --rollout 20 --horizon 10 --K 100 --d 4 --M 2 --taus 2,4 \
        --load results/flume/mw_d4_s0/model_best.eqx --dump
    python flume/plot_soliton_fig.py results/flume/mw_d4_s0/test_predictions.npz results/flume/soliton_pred.pdf ;;
tables)
    python flume/summarize_mw.py ;;
*)
    echo "unknown part: $PART"; exit 1 ;;
esac
