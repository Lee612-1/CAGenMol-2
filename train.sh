#!/usr/bin/env bash
# Pretraining launcher for CAGenMol-2.
#
# IMPORTANT: launch with torchrun (never bare `python`) — bare python triggers
# a fork/segfault with the SAFE + bionemo import order. Adjust the paths below
# to your prepared corpora (see README "Data preparation").
set -euo pipefail

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}
export HYDRA_FULL_ERROR=1
export PYTHONFAULTHANDLER=1

# --- paths to prepared data (edit these) ---
MOL_DATA=/path/to/safe-gpt-prop-parquet            # molecule corpus (parquet)
POCKET_DATA=/path/to/pocket_mol_score              # pocket-molecule shards
POCKET_ATOMS=/path/to/pocket_atoms_mmap            # packed per-atom DrugCLIP feats
OUT_DIR=./ckpt/pretrain

torchrun --nproc_per_node=4 scripts/train.py \
  data="${MOL_DATA}" \
  +pocket_data="${POCKET_DATA}" \
  +pocket_atoms_data="${POCKET_ATOMS}" \
  pocket.adapter_type=attn \
  +mix_alpha=0.5 \
  wandb.name=cagenmol2_pretrain \
  hydra.run.dir="${OUT_DIR}"
