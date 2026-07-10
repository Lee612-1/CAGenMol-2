"""MoleculeNet eval — frozen CAGenMolv2 embedding + MLP head.

KA-GNN headline set (Nature Mach Intell 2025) = 7 classification + 3 regression:
  Classification (ROC-AUC, scaffold split): BACE BBBP ClinTox SIDER Tox21 HIV MUV
  Regression (RMSE, scaffold split):        ESOL FreeSolv Lipo

Protocol:
  - Bemis-Murcko scaffold split 80/10/10 via `tools/molnet_loader.py`
    (matches Chemprop / Yang 2019 / KA-GNN).
  - Per-dataset MLP head 768 -> 256 -> T. Multi-task tasks (Tox21, SIDER,
    ClinTox, MUV) use masked BCE so missing labels don't pollute the loss.
  - 3 seeds (different head init / shuffle) — same convention as KA-GNN.
  - Per-task evaluation uses each task's prescribed metric:
        cls  -> ROC-AUC, averaged over labels with ≥1 pos AND ≥1 neg in test
        reg  -> RMSE on the original (denormalized) target scale

Baselines: NOT trained here. We cite published numbers from
`scripts/baselines/molnet_published.json` (KA-GNN, D-MPNN, GROVER_base,
MolCLR, GEM, Uni-Mol — all from KA-GNN's published table).

Usage:
    python scripts/eval_molnet.py \
        --ckpt /home/lyt/cagenmolv2/cagenmol_upload_files/60000.ckpt \
        --out_dir runs/eval_60k/admet_molnet/molnet_none \
        --cond_mode none
"""

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


CLS_TASKS = ("bace", "bbbp", "clintox", "sider", "tox21", "hiv", "muv")
REG_TASKS = ("esol", "freesolv", "lipo")
ALL_TASKS = CLS_TASKS + REG_TASKS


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


def _attn_logits_batched(head, seqs_t, lens_t, batch_size, device):
    """Apply an AttnPoolHead to a possibly-large [N, L, H] tensor (fp16
    on CPU) in batches, returning [N, n_out] logits on CPU. Per-batch
    trim to the batch's `max(len)` keeps it from pushing pad zeros
    through the attention block.
    """
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     "..", "tools"))
    from attn_pool_head import make_key_padding_mask
    outs = []
    head.eval()
    with torch.no_grad():
        for i in range(0, len(seqs_t), batch_size):
            s_b = seqs_t[i:i+batch_size]
            l_b = lens_t[i:i+batch_size]
            L_b = int(max(int(l_b.max().item()), 1))
            s_b = s_b[:, :L_b].float().to(device)
            kp = make_key_padding_mask(l_b.to(device), L_b)
            outs.append(head(s_b, kp).cpu())
    return torch.cat(outs, dim=0)


def train_classification_attn(
    seqs_tr, lens_tr, ytr, mtr,
    seqs_va, lens_va, yva, mva,
    seqs_te, lens_te, yte, mte,
    epochs=200, patience=20, lr=1e-3, batch_size=64, device="cuda",
):
    """Multi-task masked-BCE with an AttnPoolHead. Drop-in replacement
    for `train_classification`."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     "..", "tools"))
    from attn_pool_head import AttnPoolHead, make_key_padding_mask
    from sklearn.metrics import roc_auc_score

    T = ytr.shape[1]
    seqs_tr_t = torch.from_numpy(seqs_tr)
    lens_tr_t = torch.from_numpy(lens_tr).long()
    ytr_t = torch.from_numpy(ytr).float().to(device)
    mtr_t = torch.from_numpy(mtr).float().to(device)
    seqs_va_t = torch.from_numpy(seqs_va)
    lens_va_t = torch.from_numpy(lens_va).long()
    seqs_te_t = torch.from_numpy(seqs_te)
    lens_te_t = torch.from_numpy(lens_te).long()

    head = AttnPoolHead(d_in=seqs_tr.shape[-1], d_hidden=256, n_out=T).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    best_val = -1e9; best_state = None; bad = 0
    N = seqs_tr_t.shape[0]
    for ep in range(epochs):
        head.train()
        perm = torch.randperm(N)
        for i in range(0, N, batch_size):
            idx = perm[i:i+batch_size]
            s_b = seqs_tr_t[idx]; l_b = lens_tr_t[idx]
            L_b = int(max(int(l_b.max().item()), 1))
            s_b = s_b[:, :L_b].float().to(device)
            kp = make_key_padding_mask(l_b.to(device), L_b)
            p = head(s_b, kp)
            t = ytr_t[idx]; m = mtr_t[idx]
            loss = F.binary_cross_entropy_with_logits(p, t, reduction="none") * m
            denom = m.sum().clamp(min=1.0)
            loss = loss.sum() / denom
            opt.zero_grad(); loss.backward(); opt.step()
        pv = _attn_logits_batched(head, seqs_va_t, lens_va_t, batch_size, device).numpy()
        prob_va = 1.0 / (1.0 + np.exp(-pv))
        per_task_auc = []
        for t_i in range(T):
            mask = mva[:, t_i] > 0
            if mask.sum() < 2: continue
            yvi = yva[mask, t_i]
            if yvi.sum() == 0 or yvi.sum() == mask.sum(): continue
            try:
                per_task_auc.append(roc_auc_score(yvi, prob_va[mask, t_i]))
            except Exception:
                pass
        val_auc = float(np.mean(per_task_auc)) if per_task_auc else 0.0
        if val_auc > best_val + 1e-5:
            best_val = val_auc
            best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience: break

    if best_state is not None:
        head.load_state_dict(best_state)
    pte = _attn_logits_batched(head, seqs_te_t, lens_te_t, batch_size, device).numpy()
    prob_te = 1.0 / (1.0 + np.exp(-pte))
    per_task_auc = []
    for t_i in range(T):
        mask = mte[:, t_i] > 0
        if mask.sum() < 2: continue
        yti = yte[mask, t_i]
        if yti.sum() == 0 or yti.sum() == mask.sum(): continue
        try:
            per_task_auc.append(roc_auc_score(yti, prob_te[mask, t_i]))
        except Exception:
            pass
    mean_auc = float(np.mean(per_task_auc)) if per_task_auc else float("nan")
    return mean_auc, prob_te


def train_regression_attn(
    seqs_tr, lens_tr, ytr,
    seqs_va, lens_va, yva,
    seqs_te, lens_te, yte,
    epochs=200, patience=20, lr=1e-3, batch_size=64, device="cuda",
):
    """Single-target attn regression — drop-in for `train_regression`."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     "..", "tools"))
    from attn_pool_head import AttnPoolHead, make_key_padding_mask

    y_flat = ytr.flatten()
    mu, sd = float(y_flat.mean()), float(y_flat.std() + 1e-6)
    ytr_n = (ytr - mu) / sd
    yva_n = (yva - mu) / sd
    seqs_tr_t = torch.from_numpy(seqs_tr); lens_tr_t = torch.from_numpy(lens_tr).long()
    ytr_t = torch.from_numpy(ytr_n).float().to(device)
    seqs_va_t = torch.from_numpy(seqs_va); lens_va_t = torch.from_numpy(lens_va).long()
    yva_t = torch.from_numpy(yva_n).float().to(device)
    seqs_te_t = torch.from_numpy(seqs_te); lens_te_t = torch.from_numpy(lens_te).long()

    head = AttnPoolHead(d_in=seqs_tr.shape[-1], d_hidden=256,
                         n_out=ytr.shape[1]).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    best_val = float("inf"); best_state = None; bad = 0
    N = seqs_tr_t.shape[0]
    for ep in range(epochs):
        head.train()
        perm = torch.randperm(N)
        for i in range(0, N, batch_size):
            idx = perm[i:i+batch_size]
            s_b = seqs_tr_t[idx]; l_b = lens_tr_t[idx]
            L_b = int(max(int(l_b.max().item()), 1))
            s_b = s_b[:, :L_b].float().to(device)
            kp = make_key_padding_mask(l_b.to(device), L_b)
            p = head(s_b, kp)
            loss = F.huber_loss(p, ytr_t[idx], delta=1.0)
            opt.zero_grad(); loss.backward(); opt.step()
        pv = _attn_logits_batched(head, seqs_va_t, lens_va_t, batch_size, device)
        val = F.mse_loss(pv.to(device), yva_t).item()
        if val < best_val - 1e-5:
            best_val = val
            best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience: break
    if best_state is not None:
        head.load_state_dict(best_state)
    pte = _attn_logits_batched(head, seqs_te_t, lens_te_t, batch_size, device).numpy()
    pte = pte * sd + mu
    err = pte - yte
    rmse = float(np.sqrt(np.mean(err ** 2)))
    return rmse, pte


def train_classification(
    Xtr, ytr, mtr, Xva, yva, mva, Xte, yte, mte,
    epochs=200, patience=20, lr=1e-3, batch_size=64, device="cuda",
) -> Tuple[float, np.ndarray]:
    """Multi-task masked-BCE training. Returns (mean ROC-AUC, test_probs)."""
    from sklearn.metrics import roc_auc_score
    T = ytr.shape[1]
    Xtr_t = torch.from_numpy(Xtr).float().to(device)
    ytr_t = torch.from_numpy(ytr).float().to(device)
    mtr_t = torch.from_numpy(mtr).float().to(device)
    Xva_t = torch.from_numpy(Xva).float().to(device)
    yva_t = torch.from_numpy(yva).float().to(device)
    mva_t = torch.from_numpy(mva).float().to(device)
    Xte_t = torch.from_numpy(Xte).float().to(device)

    head = MLPHead(d_in=Xtr.shape[1], n_out=T).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    best_val = -1e9
    best_state = None
    bad = 0
    N = Xtr_t.shape[0]
    for ep in range(epochs):
        head.train()
        perm = torch.randperm(N, device=device)
        for i in range(0, N, batch_size):
            idx = perm[i:i+batch_size]
            p = head(Xtr_t[idx])
            t = ytr_t[idx]; m = mtr_t[idx]
            loss = F.binary_cross_entropy_with_logits(p, t, reduction="none") * m
            denom = m.sum().clamp(min=1.0)
            loss = loss.sum() / denom
            opt.zero_grad(); loss.backward(); opt.step()
        head.eval()
        with torch.no_grad():
            pv = head(Xva_t).cpu().numpy()
        prob_va = 1.0 / (1.0 + np.exp(-pv))
        per_task_auc = []
        for t_i in range(T):
            mask = mva[:, t_i] > 0
            if mask.sum() < 2:
                continue
            yvi = yva[mask, t_i]
            if yvi.sum() == 0 or yvi.sum() == mask.sum():
                continue   # all-pos or all-neg labels can't define AUC
            try:
                per_task_auc.append(roc_auc_score(yvi, prob_va[mask, t_i]))
            except Exception:
                pass
        val_auc = float(np.mean(per_task_auc)) if per_task_auc else 0.0
        if val_auc > best_val + 1e-5:
            best_val = val_auc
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
        pte = head(Xte_t).cpu().numpy()
    prob_te = 1.0 / (1.0 + np.exp(-pte))
    per_task_auc = []
    for t_i in range(T):
        mask = mte[:, t_i] > 0
        if mask.sum() < 2:
            continue
        yti = yte[mask, t_i]
        if yti.sum() == 0 or yti.sum() == mask.sum():
            continue
        try:
            per_task_auc.append(roc_auc_score(yti, prob_te[mask, t_i]))
        except Exception:
            pass
    mean_auc = float(np.mean(per_task_auc)) if per_task_auc else float("nan")
    return mean_auc, prob_te


def train_regression(
    Xtr, ytr, Xva, yva, Xte, yte,
    epochs=200, patience=20, lr=1e-3, batch_size=64, device="cuda",
) -> Tuple[float, np.ndarray]:
    """Single-target regression, target z-normalized. Returns (RMSE, denorm preds)."""
    y_flat = ytr.flatten()
    mu, sd = float(y_flat.mean()), float(y_flat.std() + 1e-6)
    ytr_n = (ytr - mu) / sd
    yva_n = (yva - mu) / sd
    Xtr_t = torch.from_numpy(Xtr).float().to(device)
    ytr_t = torch.from_numpy(ytr_n).float().to(device)
    Xva_t = torch.from_numpy(Xva).float().to(device)
    yva_t = torch.from_numpy(yva_n).float().to(device)
    Xte_t = torch.from_numpy(Xte).float().to(device)

    head = MLPHead(d_in=Xtr.shape[1], n_out=ytr.shape[1]).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    best_val = float("inf")
    best_state = None
    bad = 0
    N = Xtr_t.shape[0]
    for ep in range(epochs):
        head.train()
        perm = torch.randperm(N, device=device)
        for i in range(0, N, batch_size):
            idx = perm[i:i+batch_size]
            p = head(Xtr_t[idx])
            loss = F.huber_loss(p, ytr_t[idx], delta=1.0)
            opt.zero_grad(); loss.backward(); opt.step()
        head.eval()
        with torch.no_grad():
            pv = head(Xva_t)
        val = F.mse_loss(pv, yva_t).item()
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
        pte = head(Xte_t).cpu().numpy()
    pte = pte * sd + mu
    err = pte - yte
    rmse = float(np.sqrt(np.mean(err ** 2)))
    return rmse, pte


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--cond_mode", default="none", choices=["none", "rdkit5"])
    ap.add_argument("--pool", default="mean",
                    choices=["mean", "mean_all", "attn"],
                    help="frozen-embedding pooling strategy: "
                         "mean (safe-token region), mean_all (whole "
                         "attention_mask), attn (learnable query MHA).")
    ap.add_argument("--max_seq_len", type=int, default=128,
                    help="Only used when --pool attn.")
    ap.add_argument("--data_root", default="runs/eval_60k/admet_molnet/_data")
    ap.add_argument("--tasks", nargs="+", default=None,
                    help="default = all 10 (KA-GNN headline set)")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--baseline_json",
                    default="scripts/baselines/molnet_published.json")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    per_task_dir = os.path.join(args.out_dir, "per_task")
    os.makedirs(per_task_dir, exist_ok=True)

    cache_mode = "seq" if args.pool == "attn" else (
        "mean_all" if args.pool == "mean_all" else "mean"
    )
    cache_name = "seq_cache.npz" if cache_mode == "seq" else "emb_cache.npz"
    cache_path = os.path.join(args.out_dir, cache_name)

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     "..", "tools"))
    from extract_cagenmol_embeddings import EmbedCache
    from molnet_loader import load_molnet
    embed = EmbedCache(args.ckpt, cache_path=cache_path,
                       cond_mode=args.cond_mode,
                       mode=cache_mode,
                       max_seq_len=args.max_seq_len)

    tasks = args.tasks if args.tasks else list(ALL_TASKS)
    print(f"==> {len(tasks)} tasks  (cond_mode={args.cond_mode}, pool={args.pool})")

    results = {}
    for ti, name in enumerate(tasks):
        print(f"\n==> [{ti+1}/{len(tasks)}] {name}")
        bundle = load_molnet(name, root=args.data_root)
        smiles = bundle["smiles"]
        Y = bundle["y"]; mask = bundle["mask"].astype(np.float32)
        sp = bundle["split"]
        # Embed all SMILES, then index by split.
        out = embed.get(smiles, batch_size=args.batch_size)
        if args.pool == "attn":
            all_seqs, all_lens = out
            seqs_tr = all_seqs[sp["train_idx"]]; lens_tr = all_lens[sp["train_idx"]]
            seqs_va = all_seqs[sp["val_idx"]];   lens_va = all_lens[sp["val_idx"]]
            seqs_te = all_seqs[sp["test_idx"]];  lens_te = all_lens[sp["test_idx"]]
        else:
            emb = out
            Xtr = emb[sp["train_idx"]]
            Xva = emb[sp["val_idx"]]
            Xte = emb[sp["test_idx"]]
        ytr = Y[sp["train_idx"]]; ytv = Y[sp["val_idx"]]; yte = Y[sp["test_idx"]]
        mtr = mask[sp["train_idx"]]; mva = mask[sp["val_idx"]]; mte = mask[sp["test_idx"]]
        seed_scores = []
        seed_preds = []
        for seed in args.seeds:
            torch.manual_seed(seed); np.random.seed(seed)
            t0 = time.time()
            if bundle["is_regression"]:
                if args.pool == "attn":
                    score, pred = train_regression_attn(
                        seqs_tr, lens_tr, ytr,
                        seqs_va, lens_va, ytv,
                        seqs_te, lens_te, yte,
                        epochs=args.epochs, patience=args.patience,
                        batch_size=args.batch_size,
                    )
                else:
                    score, pred = train_regression(
                        Xtr, ytr, Xva, ytv, Xte, yte,
                        epochs=args.epochs, patience=args.patience,
                        batch_size=args.batch_size,
                    )
                metric = "RMSE"
            else:
                if args.pool == "attn":
                    score, pred = train_classification_attn(
                        seqs_tr, lens_tr, ytr, mtr,
                        seqs_va, lens_va, ytv, mva,
                        seqs_te, lens_te, yte, mte,
                        epochs=args.epochs, patience=args.patience,
                        batch_size=args.batch_size,
                    )
                else:
                    score, pred = train_classification(
                        Xtr, ytr, mtr, Xva, ytv, mva, Xte, yte, mte,
                        epochs=args.epochs, patience=args.patience,
                        batch_size=args.batch_size,
                    )
                metric = "ROC-AUC"
            seed_scores.append(score)
            seed_preds.append(pred)
            print(f"   seed={seed}  {metric}={score:.4f}  ({time.time()-t0:.1f}s)")
        mean, std = float(np.mean(seed_scores)), float(np.std(seed_scores))
        results[name] = {"metric": metric,
                         "mean": mean, "std": std,
                         "seeds": seed_scores,
                         "is_regression": bool(bundle["is_regression"]),
                         "n_train": int(len(sp["train_idx"])),
                         "n_test": int(len(sp["test_idx"]))}
        print(f"   AGG  {metric} = {mean:.4f} ± {std:.4f}")
        np.savez(os.path.join(per_task_dir, f"{name}_preds.npz"),
                 seeds=np.asarray(args.seeds),
                 preds=np.stack(seed_preds, axis=0),
                 truth=yte,
                 smiles=np.asarray([smiles[i] for i in sp["test_idx"]], dtype=object))

    with open(os.path.join(args.out_dir, "results.json"), "w") as f:
        json.dump({"cond_mode": args.cond_mode,
                   "pool": args.pool,
                   "results": results}, f, indent=2)

    # ---- Markdown table vs published baselines ----
    baselines = {}
    if os.path.exists(args.baseline_json):
        with open(args.baseline_json) as f:
            baselines = json.load(f)

    # Use the explicit order from the baseline JSON if provided.
    method_order = baselines.get("_methods_order")
    if not method_order:
        method_order = []
        for r in baselines.values():
            if isinstance(r, dict) and "methods" in r:
                for m in r["methods"]:
                    if m not in method_order:
                        method_order.append(m)
    md = []
    md.append(f"# MoleculeNet — frozen CAGenMolv2 "
              f"(cond_mode = {args.cond_mode}, pool = {args.pool})\n")
    md.append("Scaffold split (Bemis-Murcko, 80/10/10), 3 head-init seeds.")
    md.append("Classification = ROC-AUC ↑; regression = RMSE ↓.")
    md.append("Published baselines cited from KA-GNN (Nature Mach Intell 2025) "
              "in `scripts/baselines/molnet_published.json`.\n")
    md.append("| dataset | dir | ours | " + " | ".join(method_order) + " |")
    md.append("|---|---" + "|---" * (1 + len(method_order)) + "|")
    for name in tasks:
        r = results[name]
        is_reg = r["is_regression"]
        dir_ = "↓" if is_reg else "↑"
        ours_str = f"{r['mean']:.3f} ± {r['std']:.3f}"
        cells = [name, dir_, ours_str]
        b = baselines.get(name, {})
        method_scores = b.get("methods", {})
        for m in method_order:
            v = method_scores.get(m)
            if v is None:
                cells.append("—")
            else:
                cells.append(v)
        md.append("| " + " | ".join(cells) + " |")
    md.append("")
    md.append("Citations:")
    for name in tasks:
        b = baselines.get(name, {})
        src = b.get("source", "—")
        md.append(f"- `{name}`: {src}")
    with open(os.path.join(args.out_dir, "results_table.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print(f"\n==> wrote {args.out_dir}/results_table.md")

    # Also emit the transposed (methods-as-rows) view via the dedicated
    # utility so layout/ranking stays consistent with re-render runs.
    try:
        import subprocess
        subprocess.run([
            sys.executable,
            os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "..", "tools", "render_molnet_transposed.py"),
            "--results", os.path.join(args.out_dir, "results.json"),
            "--baselines", args.baseline_json,
        ], check=True)
    except Exception as e:
        print(f"   transposed-table render failed: {e}")


if __name__ == "__main__":
    main()
