"""TDC ADMET Group eval — frozen CAGenMolv2 embedding + MLP head.

Protocol (TDC standard, same as every entry on the public leaderboard):
  For each of 22 benchmarks:
    For seed in [1, 2, 3, 4, 5]:
      train, valid = group.get_train_valid_split(seed=seed)
      test = benchmark['test']
      head = MLP(768 -> 256 -> 1).train()  # fresh head per (task, seed)
      test_pred = head(emb(test_smiles))
      preds[task][seed] = test_pred
    metrics[task] = group.evaluate_many(preds)

`group.evaluate_many` applies the task's own metric (MAE / AUROC /
AUPRC / Spearman) and returns mean ± std over the 5 seeds. We compare
against the curated top-3 entries from each task's public leaderboard.

Two embedding modes:
  --cond_mode none   — all 5 prop slots UNK (pure structural representation)
  --cond_mode rdkit5 — inject RDKit-computed logp/mw/qed/sa/mr as conds

Usage:
    python scripts/eval_admet_tdc.py \
        --ckpt /home/lyt/cagenmolv2/cagenmol_upload_files/60000.ckpt \
        --tdc_path /home/lyt/stack-admet/data/admet_group \
        --out_dir runs/eval_60k/admet_molnet/tdc_admet_none \
        --cond_mode none

    python scripts/eval_admet_tdc.py \
        --ckpt ... --tdc_path ... --cond_mode rdkit5 \
        --out_dir runs/eval_60k/admet_molnet/tdc_admet_rdkit5

Output:
    <out_dir>/results.json                 # per (task, metric) -> [mean, std]
    <out_dir>/results_table.md             # comparison with leaderboard top-3
    <out_dir>/per_task/<name>_preds.npz    # for ad-hoc digging
"""

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F


REGRESSION_TASKS = {
    "caco2_wang", "lipophilicity_astrazeneca", "solubility_aqsoldb",
    "ppbr_az", "vdss_lombardo", "half_life_obach",
    "clearance_microsome_az", "clearance_hepatocyte_az", "ld50_zhu",
}


class MLPHead(nn.Module):
    def __init__(self, d_in: int = 768, d_hidden: int = 256, n_out: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_hidden), nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_hidden, d_hidden), nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_hidden, n_out),
        )

    def forward(self, x):
        return self.net(x)


def train_head(
    Xtr: np.ndarray, ytr: np.ndarray,
    Xva: np.ndarray, yva: np.ndarray,
    Xte: np.ndarray, is_regression: bool,
    epochs: int = 200, patience: int = 20,
    lr: float = 1e-3, batch_size: int = 64,
    device: str = "cuda",
) -> np.ndarray:
    """Train an MLP head, return test predictions on the original scale."""
    if is_regression:
        mu, sd = ytr.mean(), ytr.std() + 1e-6
        ytr_n = (ytr - mu) / sd
        yva_n = (yva - mu) / sd
    else:
        ytr_n = ytr.astype(np.float32)
        yva_n = yva.astype(np.float32)

    Xtr_t = torch.from_numpy(Xtr).float().to(device)
    ytr_t = torch.from_numpy(ytr_n).float().to(device)
    Xva_t = torch.from_numpy(Xva).float().to(device)
    yva_t = torch.from_numpy(yva_n).float().to(device)
    Xte_t = torch.from_numpy(Xte).float().to(device)

    head = MLPHead(d_in=Xtr.shape[1]).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    N = Xtr_t.shape[0]
    best_val = float("inf")
    best_state = None
    bad = 0
    for ep in range(epochs):
        head.train()
        perm = torch.randperm(N, device=device)
        for i in range(0, N, batch_size):
            idx = perm[i:i+batch_size]
            p = head(Xtr_t[idx]).squeeze(-1)
            t = ytr_t[idx]
            if is_regression:
                loss = F.huber_loss(p, t, delta=1.0)
            else:
                loss = F.binary_cross_entropy_with_logits(p, t)
            opt.zero_grad(); loss.backward(); opt.step()
        head.eval()
        with torch.no_grad():
            pv = head(Xva_t).squeeze(-1)
            if is_regression:
                val = F.huber_loss(pv, yva_t, delta=1.0).item()
            else:
                val = F.binary_cross_entropy_with_logits(pv, yva_t).item()
        if val < best_val - 1e-5:
            best_val = val
            best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    if best_state is not None:
        head.load_state_dict(best_state)
    head.eval()
    with torch.no_grad():
        yp = head(Xte_t).squeeze(-1).cpu().numpy()
    if is_regression:
        yp = yp * sd + mu
    else:
        yp = 1.0 / (1.0 + np.exp(-yp))   # sigmoid -> probabilities
    return yp


def train_head_attn(
    seqs_tr, lens_tr, ytr,
    seqs_va, lens_va, yva,
    seqs_te, lens_te,
    is_regression: bool,
    epochs: int = 200, patience: int = 20,
    lr: float = 1e-3, batch_size: int = 64,
    device: str = "cuda",
) -> np.ndarray:
    """Attention-pool head trainer. Inputs are padded fp16 sequences +
    int lengths; we upcast to fp32 in tiny per-batch slices and trim
    each batch to its own `max(len)` to avoid moving 128-token tensors
    when most molecules are <50 tokens.
    """
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     "..", "tools"))
    from attn_pool_head import AttnPoolHead, make_key_padding_mask

    if is_regression:
        mu, sd = ytr.mean(), ytr.std() + 1e-6
        ytr_n = (ytr - mu) / sd
        yva_n = (yva - mu) / sd
    else:
        ytr_n = ytr.astype(np.float32)
        yva_n = yva.astype(np.float32)

    seqs_tr_t = torch.from_numpy(seqs_tr)             # fp16 [N, L, H]
    lens_tr_t = torch.from_numpy(lens_tr).long()      # [N]
    ytr_t = torch.from_numpy(ytr_n).float().to(device)
    seqs_va_t = torch.from_numpy(seqs_va)
    lens_va_t = torch.from_numpy(lens_va).long()
    yva_t = torch.from_numpy(yva_n).float().to(device)
    seqs_te_t = torch.from_numpy(seqs_te)
    lens_te_t = torch.from_numpy(lens_te).long()

    H = seqs_tr_t.shape[-1]
    head = AttnPoolHead(d_in=H, d_hidden=256, n_out=1).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)

    def _eval_loss(seqs, lens, y):
        head.eval()
        loss_tot = 0.0
        n_batches = 0
        with torch.no_grad():
            for i in range(0, len(seqs), batch_size):
                s_b = seqs[i:i+batch_size]
                l_b = lens[i:i+batch_size]
                L_b = int(max(int(l_b.max().item()), 1))
                s_b = s_b[:, :L_b].float().to(device)
                kp = make_key_padding_mask(l_b.to(device), L_b)
                p = head(s_b, kp).squeeze(-1)
                t = y[i:i+batch_size]
                if is_regression:
                    loss_tot += F.huber_loss(p, t, delta=1.0).item()
                else:
                    loss_tot += F.binary_cross_entropy_with_logits(p, t).item()
                n_batches += 1
        return loss_tot / max(n_batches, 1)

    N = seqs_tr_t.shape[0]
    best_val = float("inf"); best_state = None; bad = 0
    for ep in range(epochs):
        head.train()
        perm = torch.randperm(N)
        for i in range(0, N, batch_size):
            idx = perm[i:i+batch_size]
            s_b = seqs_tr_t[idx]
            l_b = lens_tr_t[idx]
            L_b = int(max(int(l_b.max().item()), 1))
            s_b = s_b[:, :L_b].float().to(device)
            kp = make_key_padding_mask(l_b.to(device), L_b)
            p = head(s_b, kp).squeeze(-1)
            t = ytr_t[idx]
            if is_regression:
                loss = F.huber_loss(p, t, delta=1.0)
            else:
                loss = F.binary_cross_entropy_with_logits(p, t)
            opt.zero_grad(); loss.backward(); opt.step()
        val = _eval_loss(seqs_va_t, lens_va_t, yva_t)
        if val < best_val - 1e-5:
            best_val = val
            best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    if best_state is not None:
        head.load_state_dict(best_state)
    head.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(seqs_te_t), batch_size):
            s_b = seqs_te_t[i:i+batch_size]
            l_b = lens_te_t[i:i+batch_size]
            L_b = int(max(int(l_b.max().item()), 1))
            s_b = s_b[:, :L_b].float().to(device)
            kp = make_key_padding_mask(l_b.to(device), L_b)
            preds.append(head(s_b, kp).squeeze(-1).cpu().numpy())
    yp = np.concatenate(preds, axis=0)
    if is_regression:
        yp = yp * sd + mu
    else:
        yp = 1.0 / (1.0 + np.exp(-yp))
    return yp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tdc_path", default="/home/lyt/stack-admet/data/admet_group")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--cond_mode", default="none", choices=["none", "rdkit5"])
    ap.add_argument("--pool", default="mean",
                    choices=["mean", "mean_all", "attn"],
                    help="frozen-embedding pooling strategy: "
                         "mean (safe-token region), mean_all (whole "
                         "attention_mask), attn (learnable query MHA "
                         "over the whole sequence).")
    ap.add_argument("--max_seq_len", type=int, default=128,
                    help="Only used when --pool attn. Padded sequence "
                         "length for the fp16 seq cache.")
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    ap.add_argument("--tasks", nargs="+", default=None,
                    help="optional subset of task names (default = all 22)")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--leaderboard_json",
                    default="scripts/baselines/tdc_admet_leaderboard.json")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "per_task"), exist_ok=True)

    # Embedding cache lives next to outputs.
    cache_path = os.path.join(args.out_dir, "emb_cache.npz")

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     "..", "tools"))
    from extract_cagenmol_embeddings import EmbedCache
    # Pick the cache mode that matches the requested pool: vector pools
    # share the `mean`-style cache shape; `attn` needs `seq`.
    cache_mode = "seq" if args.pool == "attn" else (
        "mean_all" if args.pool == "mean_all" else "mean"
    )
    if cache_mode == "seq":
        cache_path = os.path.join(args.out_dir, "seq_cache.npz")
    embed = EmbedCache(args.ckpt, cache_path=cache_path,
                        cond_mode=args.cond_mode,
                        mode=cache_mode,
                        max_seq_len=args.max_seq_len)

    from tdc.benchmark_group import admet_group
    group = admet_group(path=args.tdc_path)
    all_tasks = group.dataset_names
    tasks = args.tasks if args.tasks else all_tasks
    print(f"==> {len(tasks)} tasks  (cond_mode={args.cond_mode}, pool={args.pool})")

    # Pre-embed every SMILES that will appear across all selected tasks
    # & seeds — saves repeated cache lookups.
    all_smiles = set()
    for t in tasks:
        b = group.get(t)
        all_smiles.update(b["test"]["Drug"].tolist())
        all_smiles.update(b["train_val"]["Drug"].tolist())
    print(f"==> pre-embedding {len(all_smiles)} unique SMILES")
    _ = embed.get(list(all_smiles), batch_size=args.batch_size)

    preds_for_eval = []   # list of {task: pred} per seed-set
    per_task_summary = {}

    for ti, task in enumerate(tasks):
        print(f"\n==> [{ti+1}/{len(tasks)}] {task}")
        b = group.get(task)
        train_val_df = b["train_val"]
        test_df = b["test"]
        is_reg = task in REGRESSION_TASKS
        # Pull the task's split arrays once.
        te_out = embed.get(test_df["Drug"].tolist(), batch_size=args.batch_size)
        yte = test_df["Y"].to_numpy()
        seed_preds = []
        for seed in args.seeds:
            tr_df, va_df = group.get_train_valid_split(
                benchmark=task, split_type="default", seed=seed,
            )
            tr_out = embed.get(tr_df["Drug"].tolist(), batch_size=args.batch_size)
            va_out = embed.get(va_df["Drug"].tolist(), batch_size=args.batch_size)
            ytr = tr_df["Y"].to_numpy()
            yva = va_df["Y"].to_numpy()
            t0 = time.time()
            if args.pool == "attn":
                seqs_tr, lens_tr = tr_out
                seqs_va, lens_va = va_out
                seqs_te, lens_te = te_out
                yp = train_head_attn(
                    seqs_tr, lens_tr, ytr,
                    seqs_va, lens_va, yva,
                    seqs_te, lens_te, is_reg,
                    epochs=args.epochs, patience=args.patience,
                    batch_size=args.batch_size,
                )
            else:
                Xtr, Xva, Xte = tr_out, va_out, te_out
                yp = train_head(
                    Xtr, ytr, Xva, yva, Xte, is_reg,
                    epochs=args.epochs, patience=args.patience,
                    batch_size=args.batch_size,
                )
            seed_preds.append(yp)
            print(f"   seed={seed}  trained in {time.time()-t0:.1f}s")
        # Save per-task preds + truth
        np.savez(os.path.join(args.out_dir, "per_task", f"{task}_preds.npz"),
                  seeds=np.asarray(args.seeds),
                  preds=np.stack(seed_preds, axis=0),
                  truth=yte,
                  smiles=np.asarray(test_df["Drug"].tolist(), dtype=object))
        # Build TDC's expected predictions format: list of {task: pred_vector}
        # per seed.
        for s_i, yp in enumerate(seed_preds):
            if len(preds_for_eval) <= s_i:
                preds_for_eval.append({})
            preds_for_eval[s_i][task] = yp.tolist()
        per_task_summary[task] = {"is_regression": is_reg,
                                   "n_train_val": len(train_val_df),
                                   "n_test": len(test_df)}

    # Evaluate with TDC
    print(f"\n==> evaluating with TDC group.evaluate_many")
    eval_out = group.evaluate_many(preds_for_eval)
    # eval_out: {task: {metric: [mean, std]}}
    results = {}
    for task in tasks:
        if task in eval_out:
            results[task] = eval_out[task]
    with open(os.path.join(args.out_dir, "results.json"), "w") as f:
        json.dump({"cond_mode": args.cond_mode,
                   "pool": args.pool,
                   "n_seeds": len(args.seeds),
                   "task_summary": per_task_summary,
                   "metrics": results}, f, indent=2)
    print(f"==> wrote {args.out_dir}/results.json")

    # ---- Markdown table with leaderboard comparison ----
    leaderboard = {}
    if os.path.exists(args.leaderboard_json):
        with open(args.leaderboard_json) as f:
            leaderboard = json.load(f)

    md = []
    md.append(f"# TDC ADMET Group — frozen CAGenMolv2 "
              f"(cond_mode = {args.cond_mode}, pool = {args.pool})\n")
    md.append("Per-task metric is the TDC-defined one (MAE / AUROC / AUPRC / Spearman).")
    md.append("Compared against the curated **top-3 public leaderboard entries** as of")
    md.append("`scripts/baselines/tdc_admet_leaderboard.json` (each cited inline).")
    md.append("Direction column shows whether ↑ or ↓ is better.\n")
    md.append("| task | dir | ours mean ± std | LB #1 | LB #2 | LB #3 |")
    md.append("|---|---|---|---|---|---|")
    for task in tasks:
        if task not in results:
            continue
        ms = results[task]
        # TDC returns either {metric: [mean, std]} or just [mean, std].
        if isinstance(ms, dict):
            metric_name, val = next(iter(ms.items()))
            mean, std = val
        else:
            mean, std = ms[0], ms[1]
        lb = leaderboard.get(task, {})
        direction = lb.get("direction", "—")
        top = lb.get("top3", [{"name": "—", "value": "—"}] * 3)
        while len(top) < 3:
            top.append({"name": "—", "value": "—"})
        md.append(
            f"| {task} | {direction} | "
            f"{mean:.3f} ± {std:.3f} | "
            f"{top[0]['name']}: {top[0]['value']} | "
            f"{top[1]['name']}: {top[1]['value']} | "
            f"{top[2]['name']}: {top[2]['value']} |"
        )
    with open(os.path.join(args.out_dir, "results_table.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print(f"==> wrote {args.out_dir}/results_table.md")


if __name__ == "__main__":
    main()
