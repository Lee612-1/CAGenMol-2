"""Morgan FP + GradientBoostingRegressor baseline for {logp, mw, qed, sa, mr}.

Reads:  runs/eval_60k/proppred/data/{train_baseline,test}.csv
Writes: runs/eval_60k/proppred/baselines/morgan_gbr_preds.csv
            columns: smiles, true_<p>, pred_<p>  for p in {logp,mw,qed,sa,mr}

This is the cheapest sanity baseline. 30k mols × 2048-bit Morgan FP × 5
sklearn GBR (200 trees, max_depth=5) takes ~5-10 min on this 4070Ti box's CPU.
"""

import argparse
import os
import time
from typing import Dict, List

import numpy as np
import pandas as pd


def _smi_to_fp(smi: str, radius: int = 2, n_bits: int = 2048) -> np.ndarray:
    from rdkit import Chem
    from rdkit.Chem import AllChem
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return np.zeros(n_bits, dtype=np.uint8)
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=radius, nBits=n_bits)
    arr = np.zeros(n_bits, dtype=np.uint8)
    from rdkit.DataStructs import ConvertToNumpyArray
    ConvertToNumpyArray(fp, arr)
    return arr


def featurize(smiles: List[str], radius=2, n_bits=2048) -> np.ndarray:
    from multiprocessing import Pool
    print(f"   featurizing {len(smiles)} mols (Morgan r={radius}, bits={n_bits})")
    t0 = time.time()
    # Single-process is fast enough for 30k; avoid pickling complexity.
    feats = np.stack([_smi_to_fp(s, radius, n_bits) for s in smiles], axis=0)
    print(f"   ({time.time()-t0:.1f}s)")
    return feats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="runs/eval_60k/proppred/data/train_baseline.csv")
    ap.add_argument("--test", default="runs/eval_60k/proppred/data/test.csv")
    ap.add_argument("--out_dir", default="runs/eval_60k/proppred/baselines")
    ap.add_argument("--n_estimators", type=int, default=200)
    ap.add_argument("--max_depth", type=int, default=5)
    ap.add_argument("--props", nargs="+",
                    default=["logp", "mw", "qed", "sa", "mr"])
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    train_df = pd.read_csv(args.train)
    test_df = pd.read_csv(args.test)
    print(f"==> train={len(train_df)} test={len(test_df)}")

    Xtr = featurize(train_df["smiles"].tolist())
    Xte = featurize(test_df["smiles"].tolist())

    preds = {p: np.zeros(len(test_df), dtype=np.float64) for p in args.props}
    from sklearn.ensemble import GradientBoostingRegressor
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
        from scipy.stats import pearsonr
        r2 = float(1 - np.sum((yp - yte) ** 2) / np.sum((yte - yte.mean()) ** 2))
        corr = float(pearsonr(yp, yte)[0])
        preds[p] = yp
        print(f"   {p:5s}  MAE={mae:.4f}  R2={r2:+.3f}  Pearson={corr:+.3f}  "
              f"({time.time()-t0:.1f}s)")

    out_df = pd.DataFrame({"smiles": test_df["smiles"]})
    for p in args.props:
        out_df[f"true_{p}"] = test_df[p].to_numpy()
        out_df[f"pred_{p}"] = preds[p]
    out_path = os.path.join(args.out_dir, "morgan_gbr_preds.csv")
    out_df.to_csv(out_path, index=False)
    print(f"==> wrote {out_path}")


if __name__ == "__main__":
    main()
