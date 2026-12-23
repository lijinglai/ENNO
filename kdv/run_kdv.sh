#!/bin/bash
# KdV experiments: training and evaluation commands of the reported runs. Run from the package folder.
#   bash kdv/run_kdv.sh PART [SEED ...]          default seeds 0 1 2 3 4, one after another on the visible GPU
# PART: enno, osgfno, tideeponet, nomad, kno, ewsindy    methods of the KdV table (training and evaluation)
#       steps, degree, latent, clean                      ENNO ablations
#       persistence                                       persistence errors
#       tables                                            tables and coefficient analyses from the stored results
set -e
PART=$1; shift || true
SEEDS=${*:-0 1 2 3 4}
LIST=${SEEDS// /,}
export PYTHONUNBUFFERED=1
MAIN=enno_roll10_t12_nt50_w32d3_silu

enno() {        # enno METHOD_NAME FLAGS...
    local NAME=$1; shift
    for S in $SEEDS; do
        python kdv/train_enno_kdv.py --seed $S --rollout 10 --clip 1 --nt-train 50 --width 32 --depth 3 --act silu \
            --method-name $NAME "$@"
    done
    python kdv/eval_t32.py --kind enno --method $NAME --seeds $LIST
    python kdv/eval_enno_long.py --method $NAME --seeds $LIST --steps 200
}

case $PART in
enno)
    source env_jax.sh
    enno $MAIN --taus 1,2 ;;
steps)
    source env_jax.sh
    enno enno_roll10_t1_nt50_w32d3_silu --taus 1
    enno enno_roll10_t15_nt50_w32d3_silu --taus 1,5
    enno enno_roll10_t125_nt50_w32d3_silu --taus 1,2,5 ;;
degree)
    source env_jax.sh
    enno ${MAIN}_deg1 --taus 1,2 --d 1 --M 0
    enno ${MAIN}_deg2 --taus 1,2 --d 2 --M 1
    enno ${MAIN}_deg4 --taus 1,2 --d 4 --M 2 ;;
latent)
    source env_jax.sh
    enno ${MAIN}_deg1_lat4 --taus 1,2 --d 1 --M 0 --latent 4
    enno ${MAIN}_deg3_lat4 --taus 1,2 --d 3 --M 1 --latent 4 ;;
clean)
    source env_jax.sh
    enno ${MAIN}_clean --taus 1,2 --clean ;;
osgfno)
    source env_torch.sh
    M=osgfno_A_w22m24_b512_sg1
    for S in $SEEDS; do
        python kdv/train_osgfno.py --seed $S --width 22 --modes 24 --batch 512 --sg-lambda 1 --method-name $M
    done
    python kdv/eval_t32.py --kind osg --method $M --seeds $LIST
    python kdv/eval_osg_long.py --method $M --seeds $LIST --steps 200 ;;
tideeponet)
    source env_torch.sh
    M=tideeponet100k_b2048cos200k_nt50
    for S in $SEEDS; do
        python kdv/train_tideeponet.py --seed $S --name $M --p 128 --branch-width 160 --branch-layers 2 \
            --trunk-width 128 --trunk-layers 2 --batch 2048 --lr-schedule cosine --steps 200000 --print-every 10000 \
            --nt-train 50
    done
    python kdv/eval_t32.py --kind tidon --method $M --seeds $LIST
    python kdv/eval_long_baselines.py --kind tidon --method $M --seeds $LIST --steps 200 ;;
nomad)
    source env_torch.sh
    M=nomad_n64w93_cos200k_nt50
    for S in $SEEDS; do
        python kdv/train_nomad.py --seed $S --name $M --n 64 --width 93 --steps 200000 --lr-schedule cosine \
            --frames 50 --nt-train 11 --window-stride 1 --val-frame 9 --print-every 10000
    done
    python kdv/eval_t32.py --kind nomad --method $M --seeds $LIST
    python kdv/eval_long_baselines.py --kind nomad --method $M --seeds $LIST --steps 200 --nomad-k 1 ;;
kno)
    source env_torch.sh
    M=kno_o40m32_nt50
    for S in $SEEDS; do
        python kdv/train_kno.py --seed $S --name $M --o 40 --m 32
        python kdv/eval_kno.py --seed $S --variant $M --method-name $M --o 40 --m 32
    done
    python kdv/eval_long_baselines.py --kind kno --method $M --seeds $LIST --steps 200 ;;
ewsindy)                                                  # CPU
    source env_torch.sh
    for S in $SEEDS; do
        python kdv/run_ewsindy_kdv.py --seed $S --dealias both --nt-train 50 --n-traj 2030 \
            --method-name ewsindy_nt50_traj2030
    done
    python kdv/eval_t32.py --kind ewsindy --method ewsindy_nt50_traj2030_nodealias --seeds $LIST
    python kdv/eval_long_baselines.py --kind ewsindy --method ewsindy_nt50_traj2030_nodealias --seeds $LIST --steps 200 ;;
persistence)
    source env_torch.sh
    python kdv/persistence_half.py
    python kdv/eval_t32.py --kind persistence
    python kdv/eval_long_baselines.py --kind persistence --steps 200 ;;
tables)
    source env_jax.sh
    python kdv/summarize.py $MAIN osgfno_A_w22m24_b512_sg1 kno_o40m32_nt50 tideeponet100k_b2048cos200k_nt50_rk4 \
        nomad_n64w93_cos200k_nt50_A ewsindy_nt50_traj2030_nodealias
    python kdv/ablation_table.py
    python kdv/effective_coefs.py
    python kdv/transport_check.py ;;
*)
    echo "unknown part: $PART"; exit 1 ;;
esac
