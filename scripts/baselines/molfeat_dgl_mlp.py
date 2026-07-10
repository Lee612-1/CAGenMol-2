"""PretrainedDGLTransformer + MLP baseline (matched to chemberta_mlp).

Reads the 300-d `gin_supervised_contextpred` embeddings produced by
`molfeat_dgl_gbr.py` (cached at `runs/eval_60k/proppred/baselines/molfeat_dgl_emb_cache.npz`),
trains a 2-layer MLP jointly on 5 properties with Huber loss, and emits
per-mol predictions for `eval_proppred.py` to pick up.

Architecture matches `chemberta_mlp.py` apart from the input dimension
(300 vs 768), so the two MLP-on-frozen-embedding baselines are directly
comparable.

Run with either the `admet1` env (already has molfeat + dgl + torch) or
`genmol` env (no molfeat, but torch + numpy is enough since this script
only reads the cache).

Reads:  runs/eval_60k/proppred/baselines/molfeat_dgl_emb_cache.npz
        runs/eval_60k/proppred/data/{train_baseline,test}.csv  (for targets)
Writes: runs/eval_60k/proppred/baselines/molfeat_dgl_mlp_preds.csv
        runs/eval_60k/proppred/baselines/molfeat_dgl_mlp.pt
"""

import argparse
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F


PROPS = ("logp", "mw", "qed", "sa", "mr")


class MLP(nn.Module):
    def __init__(self, d_in: int, d_hidden: int = 256, n_out: int = 5):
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
    ap.add_argument("--cache",
                    default="runs/eval_60k/proppred/baselines/molfeat_dgl_emb_cache.npz")
    ap.add_argument("--out_dir", default="runs/eval_60k/proppred/baselines")
    ap.add_argument("--mlp_hidden", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--mlp_batch", type=int, default=256)
    ap.add_argument("--props", nargs="+", default=list(PROPS))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    if not os.path.exists(args.cache):
        raise FileNotFoundError(
            f"{args.cache} missing — run scripts/baselines/molfeat_dgl_gbr.py "
            f"first to populate the embedding cache."
        )
    cache = np.load(args.cache)
    Xtr = cache["train"]; Xte = cache["test"]
    train_df = pd.read_csv(args.train)
    test_df = pd.read_csv(args.test)
    assert Xtr.shape[0] == len(train_df), f"cache train mismatch {Xtr.shape[0]} vs {len(train_df)}"
    assert Xte.shape[0] == len(test_df), f"cache test mismatch {Xte.shape[0]} vs {len(test_df)}"
    print(f"==> train={len(train_df)} test={len(test_df)} d_in={Xtr.shape[1]}")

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

    from scipy.stats import pearsonr
    out_df = pd.DataFrame({"smiles": test_df["smiles"]})
    for i, p in enumerate(args.props):
        out_df[f"true_{p}"] = yte[:, i]
        out_df[f"pred_{p}"] = yp[:, i]
        mae = float(np.mean(np.abs(yp[:, i] - yte[:, i])))
        r2 = float(1 - np.sum((yp[:, i] - yte[:, i]) ** 2)
                   / np.sum((yte[:, i] - yte[:, i].mean()) ** 2))
        corr = float(pearsonr(yp[:, i], yte[:, i])[0])
        print(f"   {p:5s}  MAE={mae:.4f}  R2={r2:+.3f}  Pearson={corr:+.3f}")
    out_path = os.path.join(args.out_dir, "molfeat_dgl_mlp_preds.csv")
    out_df.to_csv(out_path, index=False)
    torch.save({"mu": mu.tolist(), "sd": sd.tolist(),
                "state_dict": mlp.state_dict(),
                "props": list(args.props)},
               os.path.join(args.out_dir, "molfeat_dgl_mlp.pt"))
    print(f"==> wrote {out_path}")


if __name__ == "__main__":
    main()
