"""MapLight-style baseline: PretrainedDGLTransformer + sklearn GBR.

Reference: https://github.com/maplightrx/MapLight-TDC/blob/main/maplight_gnn.py

Pipeline:
  1. Featurize every SMILES via molfeat's PretrainedDGLTransformer with the
     `gin_supervised_contextpred` kind (300-d graph embedding from the
     DGL-LifeSci checkpoint, same as MapLight uses).
  2. Train one sklearn GradientBoostingRegressor per property (5 props).
  3. Cache the featurizations so re-runs are instant.

Run with the `admet1` env — it has molfeat + dgl + dgllife installed.
`genmol` env lacks dgl. We don't pull dgl into genmol because dgl's
torch ABI doesn't always line up with the genmol stack.

Reads:  runs/eval_60k/proppred/data/{train_baseline,test}.csv
Writes: runs/eval_60k/proppred/baselines/molfeat_dgl_emb_cache.npz
        runs/eval_60k/proppred/baselines/molfeat_dgl_gbr_preds.csv

Usage (from CAGenMolv2 repo root):
    /home/lyt/miniconda3/envs/admet1/bin/python \\
        scripts/baselines/molfeat_dgl_gbr.py
"""

import argparse
import os
import time
import warnings
from typing import List

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)


def featurize(smiles: List[str], transformer) -> np.ndarray:
    """Apply the molfeat transformer to a list of SMILES.

    PretrainedDGLTransformer batches internally; just pass a list and it
    returns a [N, 300] numpy array. Failed mols come back as NaN rows —
    fill with column means so GBR doesn't choke."""
    t0 = time.time()
    feats = transformer(smiles)
    feats = np.asarray(feats, dtype=np.float64)
    # Replace NaN rows (failed SMILES) with column-mean
    nan_rows = np.any(np.isnan(feats), axis=1)
    n_bad = int(nan_rows.sum())
    if n_bad > 0:
        col_mean = np.nanmean(feats, axis=0)
        feats[nan_rows] = col_mean
        print(f"   {n_bad}/{len(smiles)} failed featurization -> filled with col mean")
    print(f"   featurized {len(smiles)} mols ({time.time()-t0:.1f}s, dim={feats.shape[1]})")
    return feats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="runs/eval_60k/proppred/data/train_baseline.csv")
    ap.add_argument("--test", default="runs/eval_60k/proppred/data/test.csv")
    ap.add_argument("--out_dir", default="runs/eval_60k/proppred/baselines")
    ap.add_argument("--kind", default="gin_supervised_contextpred",
                    help="molfeat PretrainedDGLTransformer kind name")
    ap.add_argument("--pooling", default="mean")
    ap.add_argument("--n_estimators", type=int, default=200)
    ap.add_argument("--max_depth", type=int, default=5)
    ap.add_argument("--props", nargs="+",
                    default=["logp", "mw", "qed", "sa", "mr"])
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    print(f"==> loading molfeat PretrainedDGLTransformer({args.kind!r}, pooling={args.pooling!r})")
    from molfeat.trans.pretrained import PretrainedDGLTransformer
    transformer = PretrainedDGLTransformer(kind=args.kind, dtype=float,
                                            pooling=args.pooling)

    train_df = pd.read_csv(args.train)
    test_df = pd.read_csv(args.test)
    print(f"==> train={len(train_df)} test={len(test_df)}")

    cache_path = os.path.join(args.out_dir, "molfeat_dgl_emb_cache.npz")
    if os.path.exists(cache_path):
        cache = np.load(cache_path)
        if (cache["train"].shape[0] == len(train_df)
                and cache["test"].shape[0] == len(test_df)):
            print(f"==> embedding cache hit ({cache_path})")
            Xtr = cache["train"]; Xte = cache["test"]
        else:
            print(f"   cache shape mismatch — recomputing")
            Xtr = Xte = None
    else:
        Xtr = Xte = None
    if Xtr is None:
        print(f"==> featurizing train")
        Xtr = featurize(train_df["smiles"].tolist(), transformer)
        print(f"==> featurizing test")
        Xte = featurize(test_df["smiles"].tolist(), transformer)
        np.savez(cache_path, train=Xtr, test=Xte)
        print(f"   cached -> {cache_path}")

    from sklearn.ensemble import GradientBoostingRegressor
    from scipy.stats import pearsonr

    preds = {p: np.zeros(len(test_df)) for p in args.props}
    for p in args.props:
        ytr = train_df[p].to_numpy()
        yte = test_df[p].to_numpy()
        t0 = time.time()
        reg = GradientBoostingRegressor(n_estimators=args.n_estimators,
                                        max_depth=args.max_depth,
                                        random_state=0)
        reg.fit(Xtr, ytr)
        yp = reg.predict(Xte)
        mae = float(np.mean(np.abs(yp - yte)))
        var = float(np.var(yte))
        r2 = float(1 - np.mean((yp - yte) ** 2) / var) if var > 1e-12 else float("nan")
        corr = float(pearsonr(yp, yte)[0])
        preds[p] = yp
        print(f"   {p:5s}  MAE={mae:.4f}  R2={r2:+.3f}  Pearson={corr:+.3f}  "
              f"({time.time()-t0:.1f}s)")

    out_df = pd.DataFrame({"smiles": test_df["smiles"]})
    for p in args.props:
        out_df[f"true_{p}"] = test_df[p].to_numpy()
        out_df[f"pred_{p}"] = preds[p]
    out_path = os.path.join(args.out_dir, "molfeat_dgl_gbr_preds.csv")
    out_df.to_csv(out_path, index=False)
    print(f"==> wrote {out_path}")


if __name__ == "__main__":
    main()
