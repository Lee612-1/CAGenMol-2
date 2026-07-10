#!/usr/bin/env bash
# Sequentially run EFO vs baseline on all 100 CrossDocked test pockets.
#
# Each pocket takes ~8 min on one 4070 Ti (baseline gen + dock + 5 EFO iter
# + final Vina eval). 100 pockets ≈ 13 h. Resumable — `--skip_existing` in
# the underlying script would apply, but we do our own resume-by-file check
# here since eval_efo_vs_baseline doesn't take that flag.
#
# Usage:
#   bash run_efo_all_pockets.sh           # runs pockets 0..99
#   POCKET_LO=0 POCKET_HI=25 bash …       # runs a shard
set -euo pipefail

OUT_BASE=${OUT_BASE:-/home/lyt/cagenmolv2/CAGenMolv2/runs/eval_100k_efo/full100}
PREP=${PREP:-/home/lyt/cagenmolv2/CAGenMolv2/runs/sbdd_eval/test_prep_attn.pkl}
CKPT=${CKPT:-/home/lyt/cagenmolv2/cagenmol_upload_files/100000.ckpt}
VINA=${VINA:-/home/lyt/cagenmolv2/CAGenMol/qvina02}
GPU=${GPU:-0}
POCKET_LO=${POCKET_LO:-0}
POCKET_HI=${POCKET_HI:-100}

# EFO hparams (must match single-pocket run for comparability)
N_BASELINE=${N_BASELINE:-100}
N_ITER=${N_ITER:-5}
N_SEED=${N_SEED:-100}
TOP_K=${TOP_K:-32}
N_CHILDREN=${N_CHILDREN:-4}
MUTATE_BATCH=${MUTATE_BATCH:-32}
FINAL_N=${FINAL_N:-100}
EXH=${EXH:-4}
FINAL_EXH=${FINAL_EXH:-8}
N_PROCS=${N_PROCS:-16}
VINA_TIMEOUT=${VINA_TIMEOUT:-80}
# EFO score weights — Vina primary, moderate QED/SA guards so drug-likeness
# stays flat or slightly improves (tested w=0.7 on pocket 0: QED +0.025).
W_QED=${W_QED:-0.7}
W_SA=${W_SA:-0.7}

mkdir -p "$OUT_BASE"

source /home/lyt/miniconda3/etc/profile.d/conda.sh
conda activate genmol

# Network is intermittent — force TDC / HF Hub / transformers to skip
# any remote-fetch attempts (all needed tokenizer files are already
# cached under ~/.cache/huggingface). Without this each per-pocket
# subprocess spends 5-10 min in retry backoff loops.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

for i in $(seq "$POCKET_LO" $((POCKET_HI - 1))); do
    out_dir="$OUT_BASE/pocket${i}"
    mkdir -p "$out_dir"
    # resume: skip if the comparison.json already exists
    if compgen -G "$out_dir/*__comparison.json" > /dev/null; then
        echo "===== pocket $i already done, skip"
        continue
    fi
    echo "===== $(date +%H:%M) pocket $i / $POCKET_HI ====="
    CUDA_VISIBLE_DEVICES=$GPU python /home/lyt/cagenmolv2/CAGenMolv2/scripts/eval_efo_vs_baseline.py \
        --prep "$PREP" --ckpt "$CKPT" \
        --out_dir "$out_dir" --pocket_idx "$i" \
        --vina_binary "$VINA" \
        --n_baseline "$N_BASELINE" --n_iter "$N_ITER" --n_seed "$N_SEED" \
        --top_k "$TOP_K" --n_children_per_parent "$N_CHILDREN" \
        --mutate_batch "$MUTATE_BATCH" --final_n "$FINAL_N" \
        --exhaustiveness "$EXH" --final_exhaustiveness "$FINAL_EXH" \
        --n_procs "$N_PROCS" --vina_timeout_s "$VINA_TIMEOUT" \
        --w_qed "$W_QED" --w_sa "$W_SA" \
        > "$out_dir/log.txt" 2>&1 || echo "  ! pocket $i FAILED (see $out_dir/log.txt)"
done
echo "===== ALL POCKETS DONE at $(date +%H:%M) ====="
