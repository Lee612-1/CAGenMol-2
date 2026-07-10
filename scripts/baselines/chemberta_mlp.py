"""ChemBERTa (frozen [CLS]) + 2-layer MLP baseline for {logp, mw, qed, sa, mr}.

Pipeline:
  1. Tokenize every SMILES with `seyonec/ChemBERTa-zinc-base-v1`, batch
     through the frozen encoder, take the [CLS] hidden as a 768-d
     embedding. Cache to NPZ so re-runs are instant.
  2. Train an MLP (768 → 256 → 5) on z-normalized targets with Huber loss,
     30 epochs, AdamW lr=1e-3, batch=128. De-normalize at predict time.
  3. Predict on the test set.

Reads:  runs/eval_60k/proppred/data/{train_baseline,test}.csv
Writes: runs/eval_60k/proppred/baselines/chemberta_emb_cache.npz
        runs/eval_60k/proppred/baselines/chemberta_mlp.pt
        runs/eval_60k/proppred/baselines/chemberta_mlp_preds.csv

Expected wall-clock on a 4070Ti for the full 30k/5k split: ~10-15 min.
"""

import argparse
import os
import time
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F


PROPS = ("logp", "mw", "qed", "sa", "mr")


def _embed_cls(model, tok, smiles: List[str], device, batch_size=128,
               max_length=256) -> np.ndarray:
    model.eval()
    out_chunks = []
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(smiles), batch_size):
            batch = smiles[i:i+batch_size]
            enc = tok(batch, return_tensors="pt", padding=True,
                       truncation=True, max_length=max_length)
            enc = {k: v.to(device) for k, v in enc.items()}
            out = model(**enc, output_hidden_states=False, return_dict=True)
            # ChemBERTa is RoBERTa; pooler_output exists, else use last_hidden_state[:, 0]
            cls = out.last_hidden_state[:, 0]
            out_chunks.append(cls.float().cpu().numpy())
            if (i // batch_size) % 20 == 0:
                print(f"   embed {i+len(batch)}/{len(smiles)}  "
                      f"({time.time()-t0:.1f}s)")
    return np.concatenate(out_chunks, axis=0)


class MLP(nn.Module):
    def __init__(self, d_in=768, d_hidden=256, n_out=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_hidden), nn.GELU(),
            nn.Linear(d_hidden, d_hidden), nn.GELU(),
            nn.Linear(d_hidden, n_out),
        )

    def forward(self, x):
        return self.net(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="runs/eval_60k/proppred/data/train_baseline.csv")
    ap.add_argument("--test", default="runs/eval_60k/proppred/data/test.csv")
    ap.add_argument("--out_dir", default="runs/eval_60k/proppred/baselines")
    ap.add_argument("--model_name", default="seyonec/ChemBERTa-zinc-base-v1")
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--max_length", type=int, default=256)
    ap.add_argument("--mlp_hidden", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--mlp_batch", type=int, default=256)
    ap.add_argument("--props", nargs="+", default=list(PROPS))
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    train_df = pd.read_csv(args.train)
    test_df = pd.read_csv(args.test)
    print(f"==> train={len(train_df)} test={len(test_df)}")
    train_smiles = train_df["smiles"].tolist()
    test_smiles = test_df["smiles"].tolist()

    cache_path = os.path.join(args.out_dir, "chemberta_emb_cache.npz")
    if os.path.exists(cache_path):
        cache = np.load(cache_path)
        if cache["train"].shape[0] == len(train_smiles) and cache["test"].shape[0] == len(test_smiles):
            print(f"==> embedding cache hit ({cache_path})")
            Xtr = cache["train"]; Xte = cache["test"]
        else:
            print(f"   cache shape mismatch — recomputing")
            Xtr = Xte = None
    else:
        Xtr = Xte = None
    if Xtr is None:
        from transformers import AutoTokenizer, AutoModel
        print(f"==> loading {args.model_name}")
        tok = AutoTokenizer.from_pretrained(args.model_name)
        model = AutoModel.from_pretrained(args.model_name).to(args.device)
        print(f"==> embedding {len(train_smiles)} train mols")
        Xtr = _embed_cls(model, tok, train_smiles, args.device,
                          args.batch_size, args.max_length)
        print(f"==> embedding {len(test_smiles)} test mols")
        Xte = _embed_cls(model, tok, test_smiles, args.device,
                          args.batch_size, args.max_length)
        np.savez(cache_path, train=Xtr, test=Xte)
        print(f"   cached embeddings -> {cache_path}")
        del model

    # Targets — z-normalize per prop using train mean/std
    ytr = train_df[list(args.props)].to_numpy().astype(np.float32)
    yte = test_df[list(args.props)].to_numpy().astype(np.float32)
    mu = ytr.mean(axis=0)
    sd = ytr.std(axis=0) + 1e-6
    ytr_n = (ytr - mu) / sd

    device = args.device
    Xtr_t = torch.from_numpy(Xtr).float().to(device)
    Xte_t = torch.from_numpy(Xte).float().to(device)
    ytr_n_t = torch.from_numpy(ytr_n).float().to(device)

    mlp = MLP(d_in=Xtr.shape[1], d_hidden=args.mlp_hidden,
              n_out=len(args.props)).to(device)
    opt = torch.optim.AdamW(mlp.parameters(), lr=args.lr, weight_decay=1e-4)
    N = Xtr_t.shape[0]
    bs = args.mlp_batch
    for ep in range(args.epochs):
        mlp.train()
        perm = torch.randperm(N, device=device)
        tot = 0.0; nb = 0
        for i in range(0, N, bs):
            idx = perm[i:i+bs]
            p = mlp(Xtr_t[idx])
            loss = F.huber_loss(p, ytr_n_t[idx], delta=1.0)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        if ep % 5 == 0 or ep == args.epochs - 1:
            print(f"   epoch {ep:3d}  train_huber={tot/nb:.4f}")

    mlp.eval()
    with torch.no_grad():
        yp_n = mlp(Xte_t).cpu().numpy()
    yp = yp_n * sd[None, :] + mu[None, :]

    out_df = pd.DataFrame({"smiles": test_df["smiles"]})
    from scipy.stats import pearsonr
    for i, p in enumerate(args.props):
        out_df[f"true_{p}"] = yte[:, i]
        out_df[f"pred_{p}"] = yp[:, i]
        mae = float(np.mean(np.abs(yp[:, i] - yte[:, i])))
        r2 = float(1 - np.sum((yp[:, i] - yte[:, i]) ** 2)
                   / np.sum((yte[:, i] - yte[:, i].mean()) ** 2))
        corr = float(pearsonr(yp[:, i], yte[:, i])[0])
        print(f"   {p:5s}  MAE={mae:.4f}  R2={r2:+.3f}  Pearson={corr:+.3f}")
    out_path = os.path.join(args.out_dir, "chemberta_mlp_preds.csv")
    out_df.to_csv(out_path, index=False)
    torch.save({"mu": mu.tolist(), "sd": sd.tolist(),
                "state_dict": mlp.state_dict(),
                "props": list(args.props)},
               os.path.join(args.out_dir, "chemberta_mlp.pt"))
    print(f"==> wrote {out_path}")


if __name__ == "__main__":
    main()
