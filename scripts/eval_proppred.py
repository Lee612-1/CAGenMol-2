"""Property-prediction eval — our model + baselines, side-by-side table.

Reads:
  runs/eval_60k/proppred/data/test.csv
  runs/eval_60k/proppred/baselines/morgan_gbr_preds.csv         (if exists)
  runs/eval_60k/proppred/baselines/chemberta_mlp_preds.csv      (if exists)

Predicts with the CAGenMolv2 sampler, saves
  runs/eval_60k/proppred/baselines/cagenmolv2_preds.csv

Aggregates everything into a single table:
  runs/eval_60k/proppred/results.json
  runs/eval_60k/proppred/results_table.md

Metrics per (method, property): MAE, RMSE, R², Pearson r.
"""

import argparse
import json
import os
import time
from typing import Dict, List

import numpy as np
import pandas as pd


PROPS = ("logp", "mw", "qed", "sa", "mr")


def _metrics(true: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
    if true.size == 0:
        return dict(MAE=float("nan"), RMSE=float("nan"),
                    R2=float("nan"), Pearson=float("nan"))
    err = pred - true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    var = float(np.var(true))
    r2 = float(1 - np.mean(err ** 2) / var) if var > 1e-12 else float("nan")
    from scipy.stats import pearsonr
    corr = float(pearsonr(pred, true)[0]) if true.size > 1 else float("nan")
    return dict(MAE=mae, RMSE=rmse, R2=r2, Pearson=corr)


def _predict_ours(ckpt: str, smiles: List[str], batch_size: int = 64,
                  device: str = "cuda") -> Dict[str, np.ndarray]:
    """Run sampler.predict_continuous in batches. Returns
    {prop: np.array} for value, and stores std/conf in a sibling dict."""
    from genmol.sampler import Sampler
    sampler = Sampler(ckpt)
    sampler.model.to(device)
    vals: Dict[str, List[float]] = {p: [] for p in PROPS}
    confs: Dict[str, List[float]] = {p: [] for p in PROPS}
    stds: Dict[str, List[float]] = {p: [] for p in PROPS}
    t0 = time.time()
    for i in range(0, len(smiles), batch_size):
        batch = smiles[i:i+batch_size]
        out = sampler.predict_continuous(batch)
        for p in PROPS:
            vals[p].extend(out[p])
            stds[p].extend(out.get(f"{p}_std", [float("nan")] * len(batch)))
            confs[p].extend(out.get(f"{p}_conf", [float("nan")] * len(batch)))
        if (i // batch_size) % 10 == 0:
            print(f"   ours predicted {i+len(batch)}/{len(smiles)} "
                  f"({time.time()-t0:.1f}s)")
    return ({p: np.asarray(vals[p], dtype=np.float64) for p in PROPS},
            {p: np.asarray(stds[p], dtype=np.float64) for p in PROPS},
            {p: np.asarray(confs[p], dtype=np.float64) for p in PROPS})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--test", default="runs/eval_60k/proppred/data/test.csv")
    ap.add_argument("--baselines_dir",
                    default="runs/eval_60k/proppred/baselines")
    ap.add_argument("--out_dir", default="runs/eval_60k/proppred")
    ap.add_argument("--ours_batch", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--skip_ours", action="store_true")
    ap.add_argument("--props", nargs="+", default=list(PROPS))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.baselines_dir, exist_ok=True)

    test_df = pd.read_csv(args.test)
    smiles = test_df["smiles"].tolist()
    truth = {p: test_df[p].to_numpy() for p in args.props}
    print(f"==> test n={len(smiles)}")

    # ---------------- Predict with our model ----------------
    ours_path = os.path.join(args.baselines_dir, "cagenmolv2_preds.csv")
    if args.skip_ours and os.path.exists(ours_path):
        print(f"==> ours: cache hit -> {ours_path}")
    else:
        print(f"==> ours: predicting {len(smiles)} mols from ckpt {args.ckpt}")
        vals, stds, confs = _predict_ours(args.ckpt, smiles, args.ours_batch, args.device)
        ours_df = pd.DataFrame({"smiles": smiles})
        for p in args.props:
            ours_df[f"true_{p}"] = truth[p]
            ours_df[f"pred_{p}"] = vals[p]
            ours_df[f"std_{p}"] = stds[p]
            ours_df[f"conf_{p}"] = confs[p]
        ours_df.to_csv(ours_path, index=False)
        print(f"   wrote {ours_path}")

    # ---------------- Aggregate all methods ----------------
    method_files = [
        ("ours_cagenmolv2", ours_path),
        ("morgan_gbr", os.path.join(args.baselines_dir, "morgan_gbr_preds.csv")),
        ("chemberta_mlp", os.path.join(args.baselines_dir, "chemberta_mlp_preds.csv")),
        ("molfeat_dgl_gbr",
         os.path.join(args.baselines_dir, "molfeat_dgl_gbr_preds.csv")),
        ("molfeat_dgl_mlp",
         os.path.join(args.baselines_dir, "molfeat_dgl_mlp_preds.csv")),
    ]

    results: Dict[str, Dict[str, Dict[str, float]]] = {}
    for method, path in method_files:
        if not os.path.exists(path):
            print(f"   skip {method}: {path} not found")
            continue
        df = pd.read_csv(path)
        results[method] = {}
        for p in args.props:
            pred_col = f"pred_{p}"
            true_col = f"true_{p}"
            if pred_col not in df.columns or true_col not in df.columns:
                results[method][p] = dict(
                    MAE=float("nan"), RMSE=float("nan"),
                    R2=float("nan"), Pearson=float("nan"))
                continue
            results[method][p] = _metrics(
                df[true_col].to_numpy(), df[pred_col].to_numpy()
            )
        # Aggregate: mean R² across props (excluding NaN)
        r2s = [results[method][p]["R2"] for p in args.props
               if results[method][p]["R2"] == results[method][p]["R2"]]
        results[method]["__mean_R2"] = float(np.mean(r2s)) if r2s else float("nan")
        maes = [results[method][p]["MAE"] for p in args.props
                if results[method][p]["MAE"] == results[method][p]["MAE"]]
        results[method]["__mean_MAE"] = float(np.mean(maes)) if maes else float("nan")

    with open(os.path.join(args.out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"==> wrote {args.out_dir}/results.json")

    # ---------------- Pretty markdown table ----------------
    md = []
    md.append("# Property prediction — test set (n={})".format(len(smiles)))
    md.append("")
    md.append("Lower is better for MAE / RMSE; higher is better for R² / Pearson.\n")

    # Per-method × per-prop nested table
    md.append("## Per-property metrics")
    md.append("")
    header = "| method | metric | " + " | ".join(args.props) + " | mean |"
    sep = "|---|---" + "|---" * (len(args.props) + 1) + "|"
    md.append(header)
    md.append(sep)
    for method, mres in results.items():
        for metric_name in ("MAE", "RMSE", "R2", "Pearson"):
            row = [f"`{method}`", metric_name]
            vals = []
            for p in args.props:
                v = mres[p][metric_name]
                vals.append(v)
                row.append(f"{v:.4f}" if v == v else "—")
            mean = (float(np.nanmean(vals)) if any(v == v for v in vals)
                    else float("nan"))
            row.append(f"{mean:.4f}" if mean == mean else "—")
            md.append("| " + " | ".join(row) + " |")
        md.append(sep)
    md.append("")

    # Aggregate row
    md.append("## At-a-glance ranking (mean across {} props)".format(
        len(args.props)))
    md.append("")
    md.append("| method | mean MAE ↓ | mean R² ↑ |")
    md.append("|---|---|---|")
    rows = sorted(results.items(),
                  key=lambda kv: kv[1].get("__mean_R2", -1e9), reverse=True)
    for method, mres in rows:
        md.append(f"| `{method}` | {mres.get('__mean_MAE', float('nan')):.4f} | "
                  f"{mres.get('__mean_R2', float('nan')):+.4f} |")

    with open(os.path.join(args.out_dir, "results_table.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print(f"==> wrote {args.out_dir}/results_table.md")


if __name__ == "__main__":
    main()
