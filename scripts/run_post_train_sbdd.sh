#!/usr/bin/env bash
# Vina-based PPO training (v1full port + 4 convergence accelerators).
#
# Single-GPU launcher. NO DrugCLIP server needed anymore — the reward is
# just AutoDock-Vina on generated molecules, run in parallel via
# multiprocessing pool on the same host.
#
# Usage:
#   bash run_post_train_sbdd.sh                  # full run, 100 pockets
#   POCKET_HI=1 N_STEPS=30 BATCH=32 bash …       # smoke-test one pocket
#
# Shard across 4 GPUs:
#   for i in 0 1 2 3; do
#     LO=$((i*25)); HI=$(((i+1)*25))
#     GENMOL_GPU=$i POCKET_LO=$LO POCKET_HI=$HI \
#       OUT_DIR=/mnt/sdb/liyanting/cagenmolv2/eval_100k_rl/sbdd_part$i \
#       bash run_post_train_sbdd.sh &
#   done
#   wait

set -euo pipefail

# ---- paths to edit on the server -------------------------------------------
REPO=${REPO:-/home/liyanting/cagenmolv2/CAGenMolv2}
CKPT=${CKPT:-/mnt/sdb/liyanting/cagenmolv2/ckpt/pretrain_v3_attn-0624/checkpoints/100000.ckpt}
PREP=${PREP:-/home/liyanting/cagenmolv2/sbdd_rl_pack/test_prep_attn.pkl}
OUT_DIR=${OUT_DIR:-/mnt/sdb/liyanting/cagenmolv2/eval_100k_rl/sbdd}

DATA_ROOT=${DATA_ROOT:-/mnt/sdb/liyanting/file_genmol/crossdocked_v1.1_rmsd1.0}
VINA_BINARY=${VINA_BINARY:-/home/liyanting/genmol/qvina02}

CONDA_SH=${CONDA_SH:-/home/liyanting/anaconda3/etc/profile.d/conda.sh}
GENMOL_ENV=${GENMOL_ENV:-cagenmol}
GENMOL_GPU=${GENMOL_GPU:-2}

# ---- RL hparams ------------------------------------------------------------
N_STEPS=${N_STEPS:-120}
BATCH=${BATCH:-32}
LR=${LR:-1e-5}
EXH=${EXH:-4}                     # vina exhaustiveness in-loop (fast)
FINAL_EXH=${FINAL_EXH:-8}         # vina exhaustiveness for final eval (accurate)
N_PROCS=${N_PROCS:-32}
FINAL_N=${FINAL_N:-100}
FREEZE_BERT_LAYERS=${FREEZE_BERT_LAYERS:-6}
POCKET_LO=${POCKET_LO:-0}
POCKET_HI=${POCKET_HI:--1}

mkdir -p "$OUT_DIR"
LOG_RL="$OUT_DIR/_trainer.log"

# ---- run trainer -----------------------------------------------------------
source "$CONDA_SH"

echo "==> starting v1full PPO trainer"
echo "    GPU=$GENMOL_GPU env=$GENMOL_ENV"
echo "    ckpt=$CKPT"
echo "    prep=$PREP"
echo "    out_dir=$OUT_DIR"
echo "    log -> $LOG_RL"

export CUDA_VISIBLE_DEVICES=$GENMOL_GPU
conda activate "$GENMOL_ENV"
python -u "$REPO/scripts/post_train_ppo_sbdd_v1full.py" \
    --prep         "$PREP" \
    --ckpt         "$CKPT" \
    --out_dir      "$OUT_DIR" \
    --data_root    "$DATA_ROOT" \
    --vina_binary  "$VINA_BINARY" \
    --n_steps      "$N_STEPS" \
    --batch_size   "$BATCH" \
    --lr           "$LR" \
    --exhaustiveness       "$EXH" \
    --final_exhaustiveness "$FINAL_EXH" \
    --n_procs      "$N_PROCS" \
    --final_n      "$FINAL_N" \
    --freeze_bert_layers   "$FREEZE_BERT_LAYERS" \
    --pocket_lo    "$POCKET_LO" \
    --pocket_hi    "$POCKET_HI" \
    --skip_existing \
    "$@" 2>&1 | tee "$LOG_RL"

echo "==> trainer exited"
