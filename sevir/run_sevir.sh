#!/bin/bash
# SEVIR IR069 experiments: commands of the reported runs. Run from the package folder; needs the arrays written by
# sevir/convert_ir069.py in data/sevir (data/README.md).
#   bash sevir/run_sevir.sh PART [SEED ...]          default seeds 0 1 2 3 4
# PART: enno, osgfno10, osgfno10_small, kno, convlstm, nomad        ten input frames (main table)
#       osgfno, enno_state, kno1, tideeponet, pysteps, ewsindy      one or two input frames
#       independent                                                 ENNO with independent instead of coupled latent fields
#       ablation                                                    ENNO without reconstruction term or with one input frame;
#                                                                   no encoder and a wider f (seed 0 in the paper)
#       ablation_independent                                        the first two with independent latent fields (not in the paper)
#       figures                                                     predictions for one test event and the figures
#       tables                                                      LaTeX rows from the stored results
# The training scripts accept --time-budget SECONDS: they stop with a checkpoint, and the same command resumes them.
set -e
PART=$1; shift || true
SEEDS=${*:-0 1 2 3 4}
export PYTHONUNBUFFERED=1

enno() {        # enno NAME FLAGS...
    local NAME=$1; shift
    for S in $SEEDS; do
        python sevir/train_sevir.py --name ir069f_${NAME}_s$S --seed $S --obs-stride 2 --taus 2,4 --rollout 12 --phi1 \
            --steps 50000 --val-every 1000 --eval-steps 1,2,3,4,6,12 "$@"
    done
}
torch_run() {   # torch_run NAME SCRIPT FLAGS...
    local NAME=$1 SCRIPT=$2; shift 2
    source env_torch.sh
    for S in $SEEDS; do
        python sevir/$SCRIPT --name ir069f_${NAME}_s$S --seed $S --steps 50000 --val-every 1000 "$@"
    done
}

case $PART in
enno)
    source env_jax.sh
    enno encrec_couple --tin 10 --latent 4 --recon 1 --couple ;;
independent)
    source env_jax.sh
    enno encrec --tin 10 --latent 4 --recon 1 ;;
enno_state)
    source env_jax.sh
    enno noenc ;;
ablation)
    source env_jax.sh
    enno enc_couple --tin 10 --latent 4 --couple
    enno enc1rec_couple --tin 1 --latent 4 --recon 1 --couple
    enno noencw74 --width 74 ;;
ablation_independent)
    source env_jax.sh
    enno enc --tin 10 --latent 4
    enno enc1rec --tin 1 --latent 4 --recon 1
    enno enc1 --tin 1 --latent 4 ;;
kno) torch_run kno train_kno_sevir.py --obs-stride 2 ;;
kno1) torch_run kno1 train_kno_sevir.py --obs-stride 2 --tin 1 ;;
osgfno10) torch_run osg10 train_osgfno_sevir.py --tin 10 --eval-steps 2,4,6,12 ;;
osgfno10_small) torch_run osg10w4m7 train_osgfno_sevir.py --tin 10 --eval-steps 2,4,6,12 --width 4 --modes 7 ;;
osgfno) torch_run osgfno train_osgfno_sevir.py ;;
convlstm) torch_run convlstm train_convlstm_ir069.py ;;
tideeponet) torch_run tideeponet train_dono_sevir.py --model tideeponet ;;
nomad) torch_run nomad train_dono_sevir.py --model nomad ;;
pysteps)                                                  # CPU, no random numbers
    source env_torch.sh
    python sevir/pysteps_ir069.py --workers 8 --name ir069f_pysteps ;;
ewsindy)
    source env_torch.sh
    python sevir/ewsindy_ir069.py --seeds ${SEEDS// /,} --name ir069f_ewsindy
    python sevir/ewsindy_sweep_ir069.py --name ir069f_ewsindy ;;
figures)
    source env_jax.sh
    python sevir/predict_ir069.py --model enno
    source env_torch.sh
    python sevir/predict_ir069.py --model kno
    python sevir/predict_ir069.py --model convlstm
    python sevir/plot_ir069.py ;;
tables)
    python sevir/table_ir069f.py ;;
*)
    echo "unknown part: $PART"; exit 1 ;;
esac
