"""Compare EFO refinement vs pre-training-only baseline on one SBDD pocket.

For a chosen pocket, this script runs BOTH:

  A) baseline: generate 100 mols with the pretrained model (pocket + QED +
     SA conditioning), no EFO refinement, then Vina-dock all.
  B) EFO:      seed a pool via the same generation, iterate T rounds of
     mask-and-refill with score-guided TopK, then Vina-dock the final
     top-100.

Reports side-by-side:

  - Mean Vina score
  - High-Affinity fraction (% ≤ reference ligand)
  - Success Rate (% Vina<-8.18 ∧ QED>0.25 ∧ SA_norm>0.59)
  - QED / SA / Diversity averages
  - EFO progress curve (best & mean_topK per iteration)

Uses the same qvina02 pipeline as the existing sbdd eval so results are
directly comparable to `runs/eval_100k/sbdd/summary.json`.

Usage:
    python scripts/eval_efo_vs_baseline.py \\
        --prep runs/sbdd_eval/test_prep_attn.pkl \\
        --ckpt cagenmol_upload_files/100000.ckpt \\
        --pocket_idx 0 \\
        --out_dir runs/eval_100k_efo/comparison_pkt0 \\
        --vina_binary CAGenMol/qvina02 \\
        --n_iter 5 --n_seed 100 --top_k 32 --n_children_per_parent 4 \\
        --exhaustiveness 4 --final_exhaustiveness 8 --n_procs 8
"""

import argparse
import csv
import json
import os
import pickle
import random
import re
import sys
import time
from typing import List, Optional

import numpy as np
import torch


_SAN_RX = re.compile(r"[^A-Za-z0-9_]+")


def _safe_filename(s, n=48):
    return _SAN_RX.sub("_", s)[:n]


def _sr_metrics(vinas, qeds, sas_norm, ref_vina):
    """Return {mean_vina, HA%, SR%, mean_qed, mean_sa_norm, n_valid_dock}."""
    n = len(vinas)
    valid = [i for i, v in enumerate(vinas) if v < 99]
    return {
        "n": n, "n_valid_dock": len(valid),
        "mean_vina": float(np.mean([vinas[i] for i in valid])) if valid else None,
        "mean_qed": float(np.mean(qeds)) if len(qeds) else None,
        "mean_sa_norm": float(np.mean(sas_norm)) if len(sas_norm) else None,
        "high_affinity_frac": float(sum(
            1 for v in vinas if v < 99 and v <= ref_vina) / max(n, 1)),
        "success_rate": float(sum(
            1 for v, q, sn in zip(vinas, qeds, sas_norm)
            if v < 99 and v < -8.18 and q > 0.25 and sn > 0.59
        ) / max(n, 1)),
    }


def _diversity(smiles_list):
    try:
        from tdc import Evaluator
        div = Evaluator("diversity")
        return float(div(smiles_list)) if len(smiles_list) >= 2 else float("nan")
    except Exception:
        return float("nan")


def _write_csv(path, smiles, vinas, ref_vina, qeds, sas_raw, sas_norm, extra_col=None):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        header = ["rank", "smiles", "vina", "ref_vina", "qed", "sa_raw", "sa_norm"]
        if extra_col is not None:
            header.append(extra_col[0])
        w.writerow(header)
        for i, smi in enumerate(smiles):
            row = [i, smi, f"{vinas[i]:.4f}", f"{ref_vina:.4f}",
                    f"{qeds[i]:.4f}", f"{sas_raw[i]:.4f}", f"{sas_norm[i]:.4f}"]
            if extra_col is not None:
                row.append(f"{extra_col[1][i]:.4f}")
            w.writerow(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--data_root", default=None)
    ap.add_argument("--pocket_idx", type=int, default=0)

    ap.add_argument("--n_baseline", type=int, default=100,
                    help="how many baseline mols to generate for A) baseline")

    # EFO
    ap.add_argument("--n_iter", type=int, default=5)
    ap.add_argument("--n_seed", type=int, default=100)
    ap.add_argument("--top_k", type=int, default=32)
    ap.add_argument("--n_children_per_parent", type=int, default=4)
    ap.add_argument("--mutate_batch", type=int, default=32)
    ap.add_argument("--mask_frac_lo", type=float, default=0.05)
    ap.add_argument("--mask_frac_hi", type=float, default=0.4)
    ap.add_argument("--no_anneal", action="store_true",
                    help="disable mask fraction annealing (default: on)")
    ap.add_argument("--diversity_lambda", type=float, default=0.3)
    ap.add_argument("--no_elite", action="store_true",
                    help="disable per-iter elite-only filter (default: on)")
    ap.add_argument("--final_n", type=int, default=100,
                    help="how many top-scored mols from the final EFO pool to Vina-eval")

    # EFO score weights (Vina is primary; QED / SA are light regularisers
    # so the pool doesn't drift down on drug-likeness while chasing Vina).
    ap.add_argument("--w_qed", type=float, default=0.3,
                    help="weight on QED in EFO score (default 0.3, small "
                         "guard so QED does not drop; 0 disables)")
    ap.add_argument("--w_sa", type=float, default=0.3,
                    help="weight on normalised SA in EFO score (default 0.3)")
    ap.add_argument("--failed_dock_penalty", type=float, default=-5.0)

    # Sampling
    ap.add_argument("--qed_cond", type=float, default=0.7)
    ap.add_argument("--sa_cond_raw", type=float, default=2.5)
    ap.add_argument("--softmax_temp", type=float, default=0.5)
    ap.add_argument("--randomness", type=float, default=0.5)
    ap.add_argument("--min_add_len", type=int, default=40)

    # Vina
    ap.add_argument("--vina_binary", default="/home/liyanting/genmol/qvina02")
    ap.add_argument("--exhaustiveness", type=int, default=4)
    ap.add_argument("--final_exhaustiveness", type=int, default=8)
    ap.add_argument("--n_procs", type=int, default=16)
    ap.add_argument("--vina_timeout_s", type=int, default=100)

    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.vina_binary = args.vina_binary.strip()

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     "..", "src"))
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)

    os.makedirs(args.out_dir, exist_ok=True)
    dock_work = os.path.join(args.out_dir, "_dock_work")
    os.makedirs(dock_work, exist_ok=True)
    rec_pdbqt_dir = os.path.join(args.out_dir, "receptor_pdbqt")
    os.makedirs(rec_pdbqt_dir, exist_ok=True)

    with open(args.prep, "rb") as f: recs = pickle.load(f)
    if args.data_root:
        for r in recs:
            base = os.path.relpath(
                r["receptor_pdb"],
                "/home/lyt/cagenmolv2/extracted_crossdocked/crossdocked_v1.1_rmsd1.0",
            )
            r["receptor_pdb"] = os.path.join(args.data_root, base)
    rec = recs[args.pocket_idx]
    tag = _safe_filename(rec["key"].replace("/", "__"))
    print(f"==> pocket [{args.pocket_idx}]: {rec['key']}")

    from genmol.sampler import Sampler
    from eval_sbdd import receptor_to_pdbqt, dock_one
    from post_train_ppo_sbdd_v1full import dock_batch_parallel
    from efo_inference import EFO, VinaScore
    from tdc import Oracle
    qed_oracle = Oracle("qed"); sa_oracle = Oracle("sa")

    print(f"==> loading pretrained sampler {args.ckpt}")
    sampler = Sampler(args.ckpt)

    # receptor + reference-ligand dock
    receptor_pdbqt = receptor_to_pdbqt(rec["receptor_pdb"], rec_pdbqt_dir)
    ref_vina = float(dock_one({
        "smi": rec["ligand_smiles"], "receptor_pdbqt": receptor_pdbqt,
        "box_center": rec["ligand_center"], "work_dir": dock_work,
        "vina_binary": args.vina_binary,
        "exhaustiveness": args.final_exhaustiveness,
        "timeout_s": args.vina_timeout_s,
    }))
    if ref_vina >= 99: ref_vina = 99.9
    print(f"    ref_vina = {ref_vina:.2f}")

    # =======================================================================
    # A) BASELINE — plain pocket-conditional generation (no EFO)
    # =======================================================================
    print(f"\n{'='*70}\n  A) BASELINE — {args.n_baseline} mols, no EFO\n{'='*70}")
    t_bA = time.time()

    p_atoms_h = rec["pocket_atoms_h"]
    p_atoms_mask = np.ones(p_atoms_h.shape[0], dtype=bool)
    cond = {"qed": float(args.qed_cond), "sa": float(args.sa_cond_raw)}

    collected, seen = [], set()
    while len(collected) < args.n_baseline:
        n_req = min(args.n_baseline - len(collected) + 20, 64)
        samples = sampler.pocket_conditional_generation(
            pocket_emb=rec["pocket_emb"], pocket_atoms_h=p_atoms_h,
            pocket_atoms_mask=p_atoms_mask, condition=cond,
            num_samples=n_req, softmax_temp=args.softmax_temp,
            randomness=args.randomness, min_add_len=args.min_add_len,
            cfg_scale=1.0,
        )
        for s in samples:
            if s and s not in seen:
                seen.add(s); collected.append(s)
                if len(collected) >= args.n_baseline: break
    baseline_smi = collected[:args.n_baseline]
    print(f"    generated {len(baseline_smi)} baseline SMILES")

    print(f"    docking baseline (exh={args.final_exhaustiveness}) ...")
    t0 = time.time()
    A_vinas = dock_batch_parallel(
        baseline_smi, receptor_pdbqt, rec["ligand_center"], dock_work,
        args.vina_binary, args.n_procs, args.final_exhaustiveness,
        args.vina_timeout_s,
    ).tolist()
    print(f"    dock done in {time.time()-t0:.0f}s")
    A_qeds = qed_oracle(baseline_smi)
    A_sas_raw = sa_oracle(baseline_smi)
    A_sas_norm = [(10.0 - v) / 9.0 for v in A_sas_raw]
    A_metrics = _sr_metrics(A_vinas, A_qeds, A_sas_norm, ref_vina)
    A_metrics["diversity"] = _diversity(baseline_smi)
    A_metrics["wall_clock_s"] = float(time.time() - t_bA)
    A_csv = os.path.join(args.out_dir, f"{tag}__A_baseline.csv")
    _write_csv(A_csv, baseline_smi, A_vinas, ref_vina, A_qeds, A_sas_raw, A_sas_norm)
    print(f"    -> {A_csv}")
    print(f"    A: vina={A_metrics['mean_vina']:.2f}  "
          f"HA={A_metrics['high_affinity_frac']*100:.0f}%  "
          f"SR={A_metrics['success_rate']*100:.0f}%  "
          f"QED={A_metrics['mean_qed']:.2f}  "
          f"SA={A_metrics['mean_sa_norm']:.2f}  "
          f"Div={A_metrics['diversity']:.2f}")

    # =======================================================================
    # B) EFO — same model, iterative mask/refill/TopK
    # =======================================================================
    print(f"\n{'='*70}\n  B) EFO — n_iter={args.n_iter}, n_seed={args.n_seed}, "
          f"top_k={args.top_k}\n{'='*70}")
    t_bB = time.time()

    # in-loop scoring uses Vina too, at (fast) --exhaustiveness
    score_fn = VinaScore(
        receptor_pdbqt=receptor_pdbqt,
        ligand_center=rec["ligand_center"], work_dir=dock_work,
        vina_binary=args.vina_binary, n_procs=args.n_procs,
        exh=args.exhaustiveness, timeout_s=args.vina_timeout_s,
        ref_vina=ref_vina,
        w_qed=args.w_qed, w_sa=args.w_sa,
        failed_penalty=args.failed_dock_penalty,
    )
    efo = EFO(
        sampler, rec, score_fn=score_fn,
        qed_cond=args.qed_cond, sa_cond_raw=args.sa_cond_raw,
        mask_frac_lo=args.mask_frac_lo, mask_frac_hi=args.mask_frac_hi,
        softmax_temp=args.softmax_temp, randomness=args.randomness,
        min_add_len=args.min_add_len, seed=args.seed,
        anneal_mask=not args.no_anneal,
        diversity_lambda=args.diversity_lambda,
        best_of_n=not args.no_elite,
    )
    pool = efo.run(
        n_iter=args.n_iter, n_seed=args.n_seed, top_k=args.top_k,
        n_children_per_parent=args.n_children_per_parent,
        mutate_batch=args.mutate_batch, score_batch=args.n_procs * 2,
    )

    top_smi = [s for s, _ in pool[:args.final_n]]
    print(f"\n  final Vina eval on top-{len(top_smi)} (exh={args.final_exhaustiveness}) ...")
    t0 = time.time()
    B_vinas = dock_batch_parallel(
        top_smi, receptor_pdbqt, rec["ligand_center"], dock_work,
        args.vina_binary, args.n_procs, args.final_exhaustiveness,
        args.vina_timeout_s,
    ).tolist()
    print(f"    dock done in {time.time()-t0:.0f}s")
    B_qeds = qed_oracle(top_smi)
    B_sas_raw = sa_oracle(top_smi)
    B_sas_norm = [(10.0 - v) / 9.0 for v in B_sas_raw]
    B_metrics = _sr_metrics(B_vinas, B_qeds, B_sas_norm, ref_vina)
    B_metrics["diversity"] = _diversity(top_smi)
    B_metrics["wall_clock_s"] = float(time.time() - t_bB)
    efo_scores = [pool[i][1] for i in range(len(top_smi))]
    B_csv = os.path.join(args.out_dir, f"{tag}__B_efo.csv")
    _write_csv(B_csv, top_smi, B_vinas, ref_vina, B_qeds, B_sas_raw, B_sas_norm,
                extra_col=("efo_score", efo_scores))
    print(f"    -> {B_csv}")
    print(f"    B: vina={B_metrics['mean_vina']:.2f}  "
          f"HA={B_metrics['high_affinity_frac']*100:.0f}%  "
          f"SR={B_metrics['success_rate']*100:.0f}%  "
          f"QED={B_metrics['mean_qed']:.2f}  "
          f"SA={B_metrics['mean_sa_norm']:.2f}  "
          f"Div={B_metrics['diversity']:.2f}")

    # =======================================================================
    # Compare summary
    # =======================================================================
    print(f"\n{'='*70}\n  SUMMARY — pocket {rec['key']}\n{'='*70}")
    print(f"  ref_vina                {ref_vina:+.2f}")
    print(f"  {'metric':<20s}  {'baseline (A)':>15s}  {'EFO (B)':>15s}  {'Δ':>10s}")
    def _p(k, unit=""):
        a = A_metrics[k]; b = B_metrics[k]
        if a is None or b is None: return
        if isinstance(a, float):
            d = b - a
            marker = " ↑" if (k in ("high_affinity_frac", "success_rate",
                                     "mean_qed", "mean_sa_norm", "diversity")
                              and d > 0) else (" ↓" if (k == "mean_vina" and d < 0) else "")
            fmt = "{:+.2f}" if k == "mean_vina" else ("{:.3f}")
            print(f"  {k:<20s}  {fmt.format(a):>15s}  {fmt.format(b):>15s}  {d:+.3f}{marker}")
    _p("mean_vina")
    _p("high_affinity_frac")
    _p("success_rate")
    _p("mean_qed")
    _p("mean_sa_norm")
    _p("diversity")
    print(f"  wall_clock            {A_metrics['wall_clock_s']:>12.1f}s  "
          f"{B_metrics['wall_clock_s']:>12.1f}s")

    summary = {
        "pocket_key": rec["key"], "pocket_idx": args.pocket_idx,
        "ref_vina": ref_vina,
        "baseline_A": A_metrics, "efo_B": B_metrics,
        "delta_SR_pct": (B_metrics["success_rate"] - A_metrics["success_rate"]) * 100,
        "delta_HA_pct": (B_metrics["high_affinity_frac"] - A_metrics["high_affinity_frac"]) * 100,
        "efo_progress": efo.progress,
        "efo_flags": {"anneal_mask": not args.no_anneal,
                       "diversity_lambda": args.diversity_lambda,
                       "elite_only": not args.no_elite,
                       "w_qed": args.w_qed, "w_sa": args.w_sa,
                       "failed_dock_penalty": args.failed_dock_penalty,
                       "n_iter": args.n_iter, "top_k": args.top_k,
                       "n_children_per_parent": args.n_children_per_parent},
        "csv_A": A_csv, "csv_B": B_csv,
    }
    with open(os.path.join(args.out_dir, f"{tag}__comparison.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n==> summary → {args.out_dir}/{tag}__comparison.json")


if __name__ == "__main__":
    main()
