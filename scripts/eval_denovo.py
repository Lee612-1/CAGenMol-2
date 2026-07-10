"""De novo molecule generation benchmark — GenMol Table 1 / Figure 4 protocol.

Replicates the protocol from "GenMol: A Drug Discovery Generalist with Discrete
Diffusion" (https://arxiv.org/abs/2501.06158, Section 5.1):

    Generate 1000 molecules per (tau, r) setting, three random seeds, report
    mean ± std of:
        - Validity      = #valid / 1000
        - Uniqueness    = #unique-among-valid / #valid
        - Diversity     = mean pairwise Tanimoto distance over Morgan fp
                          (1 - similarity), computed on the *unique valid* set
        - Quality       = #(valid ∧ unique ∧ QED ≥ 0.6 ∧ SA ≤ 4) / 1000
        - Sampling time = wall-clock of the de_novo_generation call

    Five (tau, r) operating points (matches the paper's Table 1 + Figure 4):
        (0.5, 0.5)  (0.5, 1.0)  (0.5, 10.0)  (1.0, 10.0)  (1.5, 10.0)

The TDC Oracle('qed') and Oracle('sa') match the paper's QED / SA exactly
(both are RDKit-backed). Diversity uses RDKit Morgan(r=2, 2048-bit) and the
Tanimoto bulk similarity, matching the standard MOSES / Guacamol convention.

Usage:
    python scripts/eval_denovo.py \
        --ckpt /home/lyt/cagenmolv2/cagenmol_upload_files/100000.ckpt \
        --out_dir runs/denovo_eval \
        --num_samples 1000 --num_seeds 3
"""

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np


# (tau, r) settings — Table 1 / Figure 4 of the GenMol paper.
SETTINGS: List[Tuple[float, float]] = [
    (0.5, 0.5),
    (0.5, 1.0),
    (0.5, 10.0),
    (1.0, 10.0),
    (1.5, 10.0),
]


def compute_metrics(smiles: List[str], num_samples: int,
                    qed_oracle, sa_oracle, diversity_evaluator) -> Dict[str, float]:
    """All five metrics matching the GenMol paper.

    `smiles` is the raw output of sampler.de_novo_generation — invalid
    decodes are already filtered to '' by safe_to_smiles inside the sampler,
    so we just count truthy strings as valid (consistent with the official
    eval script at genmol/scripts/exps/denovo/run.py:46).
    """
    # Validity: fraction of attempts that returned a non-empty SMILES.
    valid_smiles = [s for s in smiles if s]
    validity = len(valid_smiles) / num_samples

    # Uniqueness: among valid, fraction unique. Matches official:
    #   df = df.drop_duplicates('smiles');  uniqueness = len(df) / len(valid)
    unique_smiles = list(dict.fromkeys(valid_smiles))   # order-preserving
    uniqueness = len(unique_smiles) / max(len(valid_smiles), 1)

    # Diversity: TDC's Evaluator('diversity') on the unique-valid set.
    if len(unique_smiles) >= 2:
        diversity = float(diversity_evaluator(unique_smiles))
    else:
        diversity = float("nan")

    # Quality: same path as official — drop duplicates first, then filter.
    qeds = qed_oracle(unique_smiles)
    sas = sa_oracle(unique_smiles)
    n_quality = sum(1 for q, s in zip(qeds, sas) if q >= 0.6 and s <= 4)
    quality = n_quality / num_samples

    return {
        "validity": validity,
        "uniqueness": uniqueness,
        "diversity": diversity,
        "quality": quality,
        "n_valid": len(valid_smiles),
        "n_unique": len(unique_smiles),
        "n_quality": n_quality,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="checkpoint path")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--num_samples", type=int, default=1000)
    ap.add_argument("--num_seeds", type=int, default=3)
    ap.add_argument("--min_add_len", type=int, default=40,
                    help="min #safe tokens to add — matches GenMol official "
                         "denovo hparams.yaml")
    ap.add_argument("--settings", type=str, default="all",
                    help="comma-separated list of indices into SETTINGS, or "
                         "'all' (default). e.g. '0,3' runs only (0.5,0.5) "
                         "and (1.0,10.0).")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    if args.settings == "all":
        settings = list(SETTINGS)
    else:
        idxs = [int(x) for x in args.settings.split(",")]
        settings = [SETTINGS[i] for i in idxs]

    print(f"==> loading sampler from {args.ckpt}")
    # Import here so module help / errors before model load are fast.
    from tdc import Oracle, Evaluator
    from genmol.sampler import Sampler

    sampler = Sampler(args.ckpt)
    qed_oracle = Oracle("qed")
    sa_oracle = Oracle("sa")
    diversity_evaluator = Evaluator("diversity")

    all_rows: List[Dict] = []
    smiles_dump: Dict[str, List[List[str]]] = {}

    for tau, r in settings:
        key = f"tau{tau}_r{r}"
        per_seed = {"validity": [], "uniqueness": [], "diversity": [],
                    "quality": [], "time_s": []}
        smiles_dump[key] = []
        print(f"\n==> setting tau={tau} r={r}")
        for seed in range(args.num_seeds):
            import torch
            torch.manual_seed(seed)
            import random
            random.seed(seed)
            np.random.seed(seed)
            t0 = time.time()
            samples = sampler.de_novo_generation(
                num_samples=args.num_samples,
                softmax_temp=tau,
                randomness=r,
                min_add_len=args.min_add_len,
            )
            dt = time.time() - t0
            m = compute_metrics(samples, args.num_samples, qed_oracle,
                                sa_oracle, diversity_evaluator)
            per_seed["validity"].append(m["validity"])
            per_seed["uniqueness"].append(m["uniqueness"])
            per_seed["diversity"].append(m["diversity"])
            per_seed["quality"].append(m["quality"])
            per_seed["time_s"].append(dt)
            smiles_dump[key].append(samples)
            print(f"   seed {seed}: V={m['validity']:.3f} "
                  f"U={m['uniqueness']:.3f} D={m['diversity']:.3f} "
                  f"Q={m['quality']:.3f} t={dt:.1f}s "
                  f"(n_valid={m['n_valid']} n_unique={m['n_unique']} "
                  f"n_quality={m['n_quality']})")

        row = {
            "tau": tau,
            "r": r,
            "validity_mean":   np.mean(per_seed["validity"]),
            "validity_std":    np.std(per_seed["validity"]),
            "uniqueness_mean": np.mean(per_seed["uniqueness"]),
            "uniqueness_std":  np.std(per_seed["uniqueness"]),
            "diversity_mean":  np.nanmean(per_seed["diversity"]),
            "diversity_std":   np.nanstd(per_seed["diversity"]),
            "quality_mean":    np.mean(per_seed["quality"]),
            "quality_std":     np.std(per_seed["quality"]),
            "time_mean":       np.mean(per_seed["time_s"]),
            "time_std":        np.std(per_seed["time_s"]),
        }
        all_rows.append(row)
        print(f"   AGG  V={row['validity_mean']*100:.1f}±{row['validity_std']*100:.1f}  "
              f"U={row['uniqueness_mean']*100:.1f}±{row['uniqueness_std']*100:.1f}  "
              f"Q={row['quality_mean']*100:.1f}±{row['quality_std']*100:.1f}  "
              f"D={row['diversity_mean']:.3f}±{row['diversity_std']:.3f}  "
              f"t={row['time_mean']:.1f}±{row['time_std']:.1f}s")

    # ---- save raw results --------------------------------------------------
    out_json = os.path.join(args.out_dir, "results.json")
    with open(out_json, "w") as f:
        json.dump({"settings": [list(s) for s in settings],
                   "num_samples": args.num_samples,
                   "num_seeds": args.num_seeds,
                   "rows": all_rows}, f, indent=2)
    print(f"\n==> results -> {out_json}")

    out_smi = os.path.join(args.out_dir, "smiles_per_setting.json")
    with open(out_smi, "w") as f:
        json.dump(smiles_dump, f)
    print(f"==> smiles  -> {out_smi}")

    # ---- pretty Table 1 -----------------------------------------------------
    table_lines = []
    table_lines.append(
        f"{'(tau, r)':>14s}  "
        f"{'Validity (%)':>14s}  {'Uniq (%)':>12s}  {'Quality (%)':>14s}  "
        f"{'Diversity':>14s}  {'Time (s)':>12s}"
    )
    table_lines.append("-" * len(table_lines[0]))
    for row in all_rows:
        table_lines.append(
            f"  ({row['tau']:.1f}, {row['r']:>4.1f})  "
            f"{row['validity_mean']*100:>6.1f} ± {row['validity_std']*100:.1f}    "
            f"{row['uniqueness_mean']*100:>4.1f} ± {row['uniqueness_std']*100:.1f}   "
            f"{row['quality_mean']*100:>6.1f} ± {row['quality_std']*100:.1f}    "
            f"{row['diversity_mean']:>5.3f} ± {row['diversity_std']:.3f}  "
            f"{row['time_mean']:>5.1f} ± {row['time_std']:.1f}"
        )
    table_str = "\n".join(table_lines)
    print("\n" + table_str)
    with open(os.path.join(args.out_dir, "table.txt"), "w") as f:
        f.write(table_str + "\n")

    # ---- Figure 4 reproduction (Quality vs Diversity) ----------------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available — skipping Figure 4 plot")
        return

    xs = [row["diversity_mean"] for row in all_rows]
    ys = [row["quality_mean"] * 100 for row in all_rows]
    xerr = [row["diversity_std"] for row in all_rows]
    yerr = [row["quality_std"] * 100 for row in all_rows]
    labels = [f"({row['tau']:.1f}, {row['r']:.1f})" for row in all_rows]

    fig, ax = plt.subplots(figsize=(5.2, 5.0))
    ax.errorbar(xs, ys, xerr=xerr, yerr=yerr, fmt="*",
                color="#1f6feb", markersize=14, capsize=3, linewidth=1.2,
                label="CAGenMolv2 (ours)")
    for xv, yv, lab in zip(xs, ys, labels):
        ax.annotate(lab, (xv, yv), xytext=(7, 5), textcoords="offset points",
                    fontsize=9, color="#1f6feb")

    # Reference: SAFE-GPT and GenMol from the paper's Table 1 (paper-reported
    # numbers for the same protocol; provided here only for visual reference).
    paper_safegpt = (0.879, 54.7)       # diversity, quality
    paper_genmol_best = (0.818, 84.6)    # GenMol N=1, tau=0.5, r=0.5
    ax.scatter([paper_safegpt[0]], [paper_safegpt[1]],
               s=120, marker="*", color="#d62728", label="SAFE-GPT (paper)")
    ax.annotate("SAFE-GPT", paper_safegpt, xytext=(7, -10),
                textcoords="offset points", fontsize=9, color="#d62728")
    ax.scatter([paper_genmol_best[0]], [paper_genmol_best[1]],
               s=120, marker="*", color="#2ca02c",
               label="GenMol N=1 τ=0.5,r=0.5 (paper)")
    ax.annotate("GenMol (paper)", paper_genmol_best, xytext=(7, -10),
                textcoords="offset points", fontsize=9, color="#2ca02c")

    ax.set_xlabel("Diversity (mean pairwise Tanimoto distance)")
    ax.set_ylabel("Quality (%)")
    ax.set_title("Quality–Diversity trade-off (de novo, N=1)")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", fontsize=9)
    fig.tight_layout()
    fig_path = os.path.join(args.out_dir, "figure4.png")
    fig.savefig(fig_path, dpi=200)
    fig_path_pdf = os.path.join(args.out_dir, "figure4.pdf")
    fig.savefig(fig_path_pdf)
    print(f"==> figure -> {fig_path}  and  {fig_path_pdf}")


if __name__ == "__main__":
    main()
