"""Prospective (wet-lab) candidate generation for a single pocket.

Pipeline
--------
  1. Load a pocket record produced by scripts/prep_target_from_pdb.py.
  2. Pocket-conditioned de-novo seeding with **randomised drug-like conditions**
     (QED / SA / MW>=300 / logP sampled per batch) for a broad, diverse library.
  3. AdaFO evolution (reuses scripts/efo_inference.py:EFO) with a fast
     consensus-oriented inner score (qvina low-exh + free pose H-bond bonus +
     soft SA/MW/logP shaping).
  4. Delivery: re-dock the top survivors with THREE engines
     (qvina high-exh + smina/Vinardo + gnina/CNN), count pose H-bonds, apply the
     HARD gate (H-bonds >= 2 AND SA <= sa_max), rank by a cross-validated
     consensus score, MMR-diversify to --n_deliver, and export poses + complexes
     + candidates.csv + summary.json for MD.

Runs in the **genmol** conda env. Long runs: launch in the background.

Example
-------
    python cagenmol2/scripts/generate_wetlab_candidates.py \\
      --prep runs/targets_prep.pkl --pocket_idx 0 \\
      --ckpt cagenmol2/ckpt/generator.ckpt \\
      --qvina qvina02 \\
      --smina smina --gnina gnina \\
      --n_deliver 200 --out_dir runs/4CI1
"""

import argparse
import csv
import json
import os
import pickle
import random
import sys
import time
from typing import List, Optional, Tuple

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)


# ---- condition ranges (raw physical units; model normalises internally) ----
DEFAULT_RANGES = {
    "qed":  (0.50, 0.85),
    "sa":   (1.80, 3.50),   # raw SA (1 easy .. 10 hard)
    "mw":   (320.0, 480.0), # >= 300 per expert
    "logp": (1.0, 4.0),
}


def _ro5_violations(smi: str, mw: float, logp: float) -> int:
    """Lipinski Rule-of-Five violation count {MW>500, logP>5, HBD>5, HBA>10}."""
    v = int((mw or 0) > 500) + int((logp or 0) > 5)
    try:
        from rdkit import Chem
        from rdkit.Chem import Lipinski
        m = Chem.MolFromSmiles(smi)
        if m is not None:
            v += int(Lipinski.NumHDonors(m) > 5) + int(Lipinski.NumHAcceptors(m) > 10)
    except Exception:
        pass
    return v


def _safety_likely(smi: str, tpsa_min=60.0, tpsa_max=100.0, logp_max=2.7,
                   fsp3_min=0.35, arom_max=2, hbd_max=2) -> bool:
    """Cheap RDKit pre-filter toward the joint DILI + hERG-clean chemical axis.

    Derived empirically from admet_ai on the 293 v2/v3 seeds (see /tmp/diag_desc):
    the two dominant hard-gate killers pull in OPPOSITE directions on TPSA —
    DILI<0.5 favours LOW TPSA (~55) + high Fsp3 + few aromatic rings, while
    hERG<0.5 favours HIGH TPSA (~83) + low logP + low HBD. The only non-conflicting
    shared levers are **Fsp3** (strongly helps DILI, neutral for hERG) and
    **aromatic-ring count** (helps DILI), plus **low logP** (helps hERG/SR-MMP).
    So we raise the Fsp3 floor, cap aromatic rings, tighten logP, and use a
    moderate TPSA *window* (not a floor) to avoid both the DILI-bad high-TPSA tail
    and the hERG-bad low-TPSA tail. Concentrates the pool BEFORE the expensive
    3-engine + admet_ai delivery stage; the admet_ai hard-gate makes the real call."""
    try:
        from rdkit import Chem
        from rdkit.Chem import Descriptors, Crippen, rdMolDescriptors as rd
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return False
        tpsa = Descriptors.TPSA(m)
        return (tpsa_min <= tpsa <= tpsa_max
                and Crippen.MolLogP(m) <= logp_max
                and Descriptors.FractionCSP3(m) >= fsp3_min
                and rd.CalcNumAromaticRings(m) <= arom_max
                and rd.CalcNumHBD(m) <= hbd_max)
    except Exception:
        return False


def _import_efo():
    from efo_inference import EFO
    return EFO


class DiverseEFO:
    """Wraps EFO with per-row randomised conditions (composition over
    inheritance so we can override just the two condition-building methods)."""

    def __init__(self, base_efo, cond_ranges, seed=0):
        self.e = base_efo
        self.ranges = cond_ranges
        self._rng = np.random.default_rng(seed)
        # monkey-patch the two condition builders on the instance
        base_efo._build_prefix = self._build_prefix
        base_efo.seed_pool = self.seed_pool

    # per-row random scalar targets for keys in self.ranges
    def _sample_props(self, B):
        from genmol.mixed_sequence import SCALAR_KEYS, NUM_SCALARS
        device = self.e.sampler.model.device
        props = torch.zeros(B, NUM_SCALARS, device=device)
        pmask = torch.zeros(B, NUM_SCALARS, device=device)
        for key, (lo, hi) in self.ranges.items():
            idx = SCALAR_KEYS.index(key)
            vals = self._rng.uniform(lo, hi, size=B).astype(np.float32)
            props[:, idx] = torch.from_numpy(vals).to(device)
            pmask[:, idx] = 1.0
        return props, pmask

    def _build_prefix(self, batch_size):
        """Same as EFO._build_prefix but with randomised per-row scalars."""
        model = self.e.sampler.model
        device = model.device
        B = int(batch_size)
        props, pmask = self._sample_props(B)
        has_pocket = torch.ones(B, dtype=torch.bool, device=device)
        p_atoms_h = torch.from_numpy(self.e.pocket["pocket_atoms_h"]).float() \
            .unsqueeze(0).expand(B, -1, -1).to(device)
        p_atoms_m = torch.ones(p_atoms_h.shape[1], dtype=torch.bool, device=device) \
            .unsqueeze(0).expand(B, -1)
        p_emb = torch.from_numpy(self.e.pocket["pocket_emb"]).float() \
            .unsqueeze(0).expand(B, -1).to(device)
        pocket_cond, scalar_cond = model.build_prefix(
            props, pmask, has_pocket, p_emb,
            pocket_atoms_h=p_atoms_h, pocket_atoms_mask=p_atoms_m)
        return pocket_cond, scalar_cond, has_pocket

    @torch.no_grad()
    def seed_pool(self, n_seed, batch_size=32, cfg_scale=1.0):
        """De-novo seed; each round draws a fresh random condition dict so the
        library spans the whole drug-like box."""
        e = self.e
        p_atoms_h = e.pocket["pocket_atoms_h"]
        p_atoms_m = np.ones(p_atoms_h.shape[0], dtype=bool)
        p_emb = e.pocket["pocket_emb"]
        collected, seen, rounds = [], set(), 0
        while len(collected) < n_seed and rounds < 60:
            rounds += 1
            cond = {k: float(self._rng.uniform(lo, hi))
                    for k, (lo, hi) in self.ranges.items()}
            samples = e.sampler.pocket_conditional_generation(
                pocket_emb=p_emb, pocket_atoms_h=p_atoms_h,
                pocket_atoms_mask=p_atoms_m, condition=cond,
                num_samples=min(batch_size, max(n_seed - len(collected), 8)),
                softmax_temp=e.softmax_temp, randomness=e.randomness,
                min_add_len=e.min_add_len, cfg_scale=cfg_scale,
                top_p=getattr(e, "top_p", 1.0))
            for s in samples:
                if s and s not in seen:
                    seen.add(s); collected.append(s)
                    if len(collected) >= n_seed:
                        break
        return collected[:n_seed]


# ============================================================ delivery stage
def consensus_rank_and_export(smiles, receptor_pdbqt, receptor_pdb, center,
                              box_size, out_dir, args, ref_vina, ligand_smiles,
                              ref_smina=None, ref_gnina_aff=None):
    """Three-engine consensus, hard gate, MMR-diversify, export deliverables."""
    import dock_consensus as dc
    from efo_inference import EFO

    dock_work = os.path.join(out_dir, "_final_dock")
    os.makedirs(dock_work, exist_ok=True)
    n = len(smiles)
    print(f"\n==> delivery stage on {n} survivors")

    # qvina (high exhaustiveness, keep pose)
    print("    qvina high-exh ...")
    qv = dc.dock_qvina_batch(smiles, receptor_pdbqt, center, dock_work,
                             args.qvina, args.n_procs, args.final_exhaustiveness,
                             args.vina_timeout_s, box_size, keep_pose=True)
    qvina = np.array([d[0] for d in qv], np.float32)
    qposes = [d[1] for d in qv]

    # smina / Vinardo
    print("    smina/Vinardo ...")
    sm = dc.dock_smina_batch(smiles, receptor_pdbqt, center, dock_work,
                             args.smina, args.n_procs, args.final_exhaustiveness,
                             args.smina_timeout_s, box_size, scoring="vinardo",
                             keep_pose=False)
    smina = np.array([d[0] for d in sm], np.float32)

    # gnina CNN rescore on the qvina pose (optional)
    have_gnina = dc.gnina_available(args.gnina) and not args.no_gnina
    cnn_score = np.full(n, np.nan, np.float32)
    cnn_aff = np.full(n, np.nan, np.float32)
    if have_gnina:
        print("    gnina CNN rescore ...")
        for i, pose in enumerate(qposes):
            if pose:
                cs, ca = dc.gnina_rescore(receptor_pdbqt, pose, args.gnina,
                                          args.gnina_timeout_s, use_gpu=True)
                if cs is not None: cnn_score[i] = cs
                if ca is not None: cnn_aff[i] = ca
    else:
        print("    gnina unavailable -> 2-engine consensus (qvina + smina)")

    # pose H-bonds
    rp = dc.ReceptorPolar(receptor_pdb)
    hbonds = np.array([dc.count_hbonds(rp, p) if p else 0 for p in qposes], np.int32)

    # properties + reference similarity
    props = dc.compute_properties(smiles)
    sa, mw, logp, qed = props["sa"], props["mw"], props["logp"], props["qed"]
    tani = np.array([dc.tanimoto(s, ligand_smiles) if ligand_smiles else 0.0
                     for s in smiles], np.float32)
    scaf = [dc.scaffold_smiles(s) for s in smiles]

    # ---- consensus score (higher = better) ----
    def _z(x, valid):
        v = x[valid]
        if v.size < 2:
            return np.zeros_like(x)
        mu, sd = float(v.mean()), float(v.std() + 1e-6)
        return (x - mu) / sd
    ok_q = qvina < dc.FAILED
    ok_s = smina < dc.FAILED
    both = ok_q & ok_s
    # lower dock energy is better -> negate the z-score
    zq = -_z(qvina, ok_q); zs = -_z(smina, ok_s)
    consensus = np.where(both, 0.5 * (zq + zs), np.where(ok_q, zq, np.where(ok_s, zs, -5.0)))
    # penalise physics-engine disagreement (unreliable binders)
    disagree = np.where(both, np.abs(zq - zs), 0.0)
    consensus = consensus - args.w_disagree * disagree
    # CNN agreement bonus where available
    if have_gnina:
        ok_c = ~np.isnan(cnn_aff)
        consensus = np.where(ok_c, consensus + args.w_cnn * _z(np.nan_to_num(cnn_aff), ok_c), consensus)

    # ---- HARD gate on delivered set ----
    gate = ((hbonds >= args.min_hbonds) & (sa <= args.sa_max)
            & (mw >= args.mw_min) & props["valid"] & ok_q)
    # drug-likeness / synthesizability bar (opt-in; defaults are permissive so the
    # scalar campaign reproduces its old behaviour)
    gate = gate & (qed >= args.qed_min)
    ro5 = np.array([_ro5_violations(smiles[i], float(mw[i]), float(logp[i]))
                    for i in range(n)], np.int32)
    gate = gate & (ro5 <= args.ro5_max)
    # every-engine >= / <= reference (opt-in via --beat_ref): "超越或持平"
    if args.beat_ref:
        beat = qvina <= ref_vina + args.ref_tol           # lower is better
        if ref_smina is not None:
            beat = beat & ok_s & (smina <= ref_smina + args.ref_tol)
        if have_gnina and ref_gnina_aff is not None:
            beat = beat & (~np.isnan(cnn_aff)) & (cnn_aff >= ref_gnina_aff - args.ref_tol)
        gate = gate & beat
        parts = [f"qvina<={ref_vina + args.ref_tol:.2f}"]
        if ref_smina is not None: parts.append(f"smina<={ref_smina + args.ref_tol:.2f}")
        if have_gnina and ref_gnina_aff is not None:
            parts.append(f"gnina_aff>={ref_gnina_aff - args.ref_tol:.2f}")
        print(f"    beat-reference gate: {' & '.join(parts)}")
    n_gate = int(gate.sum())
    print(f"    hard gate (H-bonds>={args.min_hbonds} & SA<={args.sa_max} "
          f"& MW>={args.mw_min:.0f} & QED>={args.qed_min:.2f} & Ro5<={args.ro5_max}"
          f"{' & beat-ref' if args.beat_ref else ''}): {n_gate}/{n} pass")

    idx = [i for i in range(n) if gate[i]]

    # ---- ADMET safety hard-gate + scored-ADME ranking blend (opt-in) ----
    # Run admet_ai (batched, cross-env) only on the molecules that already pass
    # the binding/synth gate, keep those clearing all 5 safety red-lines, and
    # add their composite ADME desirability into the consensus used for ranking.
    admet_by_i = {}
    if getattr(args, "admet_gate", False) and idx:
        import pandas as pd
        from admet_scorer import AdmetScorer
        print(f"    ADMET gate: scoring {len(idx)} gate-passers with admet_ai ...")
        scorer = AdmetScorer()
        gated = scorer.gate(pd.DataFrame({"smiles": [smiles[i] for i in idx]}))
        keep = []
        for pos, i in enumerate(idx):
            row = gated.iloc[pos]
            admet_by_i[i] = row
            if bool(row["hard_safety"]):
                keep.append(i)
                consensus[i] = consensus[i] + args.w_admet * float(row["adme_score"])
        print(f"    ADMET safety hard-gate (reactive/PAINS/hERG/genotox/hepatotox): "
              f"{len(keep)}/{len(idx)} pass")
        # diagnostic: dump ALL gate-passers with per-endpoint safety flags so a
        # zero-yield run still reveals which red-line dominated the rejections.
        try:
            dbg = gated.copy()
            dbg["smiles"] = [smiles[i] for i in idx][:len(dbg)]
            dbg_path = os.path.join(out_dir, "admet_gate_debug.csv")
            dbg_cols = ["smiles", "hard_safety", "adme_score",
                        "p1_reactive", "p2_pains", "p10_herg", "p11_genotox",
                        "p12_hepatotox", "hERG", "DILI", "AMES", "SR-p53",
                        "SR-ATAD5", "ClinTox", "SR-MMP", "Carcinogens_Lagunin"]
            dbg[[c for c in dbg_cols if c in dbg.columns]].to_csv(dbg_path, index=False)
            for c in ["p1_reactive", "p2_pains", "p10_herg", "p11_genotox", "p12_hepatotox"]:
                if c in dbg.columns:
                    print(f"      [diag] {c:14s} {int(dbg[c].sum())}/{len(dbg)} pass")
        except Exception as _e:
            print(f"      [diag] debug dump skipped: {_e}")
        idx = keep

    # Diversity-aware selection among survivors: MMR + per-scaffold and
    # per-functional-class quotas (directly counters the amide/sulfonamide
    # dominance the chemist flagged). Falls back to MMR-only if quotas disabled.
    from genmol.diversity import diversity_select, DiversityConfig, class_histogram
    sub_smiles = [smiles[i] for i in idx]
    sub_scores = [float(consensus[i]) for i in idx]
    sel = diversity_select(
        sub_smiles, sub_scores, n=min(args.n_deliver, len(idx)),
        config=DiversityConfig(
            max_per_scaffold=(None if args.max_per_scaffold <= 0 else args.max_per_scaffold),
            max_frac_per_class=(None if args.max_frac_per_class <= 0 else args.max_frac_per_class),
            mmr_lambda=args.diversity_lambda,
        ),
    )
    order = [idx[j] for j in sel]
    hist = class_histogram([smiles[i] for i in order])
    print(f"    delivered functional-class mix: {hist}")

    # ---- export ----
    poses_dir = os.path.join(out_dir, "poses"); os.makedirs(poses_dir, exist_ok=True)
    comp_dir = os.path.join(out_dir, "complexes"); os.makedirs(comp_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "candidates.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        admet_cols = ["adme_score", "hard_safety", "DILI", "hERG", "AMES",
                      "cyp_inhib_count", "Solubility_AqSolDB",
                      "Clearance_Hepatocyte_AZ", "gate_n_fail"]
        w.writerow(["rank", "smiles", "consensus", "qvina", "smina_vinardo",
                    "gnina_cnnscore", "gnina_cnnaffinity", "n_hbonds",
                    "sa", "mw", "logp", "qed", "tanimoto_to_ref", "scaffold"]
                   + admet_cols + ["pose_sdf", "complex_pdb"])
        cyp_veith = ["CYP1A2_Veith", "CYP2C9_Veith", "CYP2C19_Veith",
                     "CYP2D6_Veith", "CYP3A4_Veith"]

        def _admet_cells(i):
            row = admet_by_i.get(i)
            if row is None:
                return [""] * len(admet_cols)
            def f(c, nd=3):
                v = row.get(c)
                return "" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{float(v):.{nd}f}"
            cyp_cnt = sum(1 for c in cyp_veith
                          if c in row and float(row[c]) > 0.5)
            return [f("adme_score"), int(bool(row.get("hard_safety", False))),
                    f("DILI"), f("hERG"), f("AMES"), cyp_cnt,
                    f("Solubility_AqSolDB"), f("Clearance_Hepatocyte_AZ", 1),
                    int(row.get("gate_n_fail", -1))]
        for rank, i in enumerate(order):
            pid = f"{rank:03d}"
            pose_sdf = os.path.join(poses_dir, f"{pid}.sdf")
            comp_pdb = os.path.join(comp_dir, f"{pid}.pdb")
            if qposes[i]:
                dc.pose_pdbqt_to_sdf(qposes[i], pose_sdf)
                dc.write_complex_pdb(receptor_pdb, qposes[i], comp_pdb)
            w.writerow([rank, smiles[i], f"{consensus[i]:.4f}",
                        f"{qvina[i]:.3f}", f"{smina[i]:.3f}",
                        "" if np.isnan(cnn_score[i]) else f"{cnn_score[i]:.3f}",
                        "" if np.isnan(cnn_aff[i]) else f"{cnn_aff[i]:.3f}",
                        int(hbonds[i]), f"{sa[i]:.3f}", f"{mw[i]:.1f}",
                        f"{logp[i]:.3f}", f"{qed[i]:.3f}", f"{tani[i]:.3f}",
                        scaf[i]]
                       + _admet_cells(i)
                       + [os.path.relpath(pose_sdf, out_dir) if qposes[i] else "",
                          os.path.relpath(comp_pdb, out_dir) if qposes[i] else ""])
    print(f"    wrote {len(order)} candidates -> {csv_path}")

    # clean remaining pose temp files not exported
    for i, p in enumerate(qposes):
        if p and i not in order:
            try: os.remove(p)
            except OSError: pass

    summary = {
        "n_survivors": n, "n_pass_gate": n_gate, "n_delivered": len(order),
        "ref_vina": ref_vina, "ref_smina": ref_smina, "ref_gnina_aff": ref_gnina_aff,
        "ligand_smiles": ligand_smiles,
        "gnina_used": bool(have_gnina),
        "selection": "pareto" if args.pareto else "scalar",
        "beat_ref": bool(args.beat_ref), "ref_tol": args.ref_tol,
        "min_hbonds": args.min_hbonds, "sa_max": args.sa_max,
        "qed_min": args.qed_min, "ro5_max": args.ro5_max,
        "admet_gate": bool(getattr(args, "admet_gate", False)),
        "admet_prefilter": bool(getattr(args, "admet_prefilter", False)),
        "delivered_adme_score_mean": (
            float(np.mean([float(admet_by_i[i]["adme_score"]) for i in order
                           if i in admet_by_i]))
            if any(i in admet_by_i for i in order) else None),
        "delivered_stats": {
            "qvina_mean": float(np.mean([qvina[i] for i in order])) if order else None,
            "smina_mean": float(np.mean([smina[i] for i in order])) if order else None,
            "gnina_aff_mean": (float(np.nanmean([cnn_aff[i] for i in order]))
                               if order and have_gnina else None),
            "hbonds_mean": float(np.mean([int(hbonds[i]) for i in order])) if order else None,
            "sa_mean": float(np.mean([sa[i] for i in order])) if order else None,
            "qed_mean": float(np.mean([qed[i] for i in order])) if order else None,
            "mw_mean": float(np.mean([mw[i] for i in order])) if order else None,
            "n_unique_scaffolds": len({scaf[i] for i in order}),
        },
    }
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"    summary: pass_gate={n_gate} delivered={len(order)} "
          f"scaffolds={summary['delivered_stats']['n_unique_scaffolds']}")
    return summary


# ============================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", required=True)
    ap.add_argument("--pocket_idx", type=int, default=0)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out_dir", required=True)

    # engines
    ap.add_argument("--qvina", default=os.environ.get("CAGENESIS_QVINA") or os.environ.get("CAGEN_QVINA") or "qvina02")
    ap.add_argument("--smina", default=os.environ.get("CAGENESIS_SMINA") or os.environ.get("CAGEN_SMINA") or "smina")
    ap.add_argument("--gnina", default=os.environ.get("CAGENESIS_GNINA") or os.environ.get("CAGEN_GNINA") or "gnina")
    ap.add_argument("--no_gnina", action="store_true")
    ap.add_argument("--n_procs", type=int, default=16)
    ap.add_argument("--inner_exhaustiveness", type=int, default=4)
    ap.add_argument("--final_exhaustiveness", type=int, default=8)
    ap.add_argument("--vina_timeout_s", type=int, default=120)
    ap.add_argument("--smina_timeout_s", type=int, default=200)
    ap.add_argument("--gnina_timeout_s", type=int, default=180)

    # search breadth / diversity
    ap.add_argument("--n_seed", type=int, default=500)
    ap.add_argument("--top_k", type=int, default=128)
    ap.add_argument("--n_iter", type=int, default=6)
    ap.add_argument("--n_children_per_parent", type=int, default=3)
    ap.add_argument("--mutate_batch", type=int, default=64)
    ap.add_argument("--diversity_lambda", type=float, default=0.5)
    ap.add_argument("--max_per_scaffold", type=int, default=3,
                    help="delivery cap: max molecules sharing a Murcko scaffold (<=0 disables)")
    ap.add_argument("--max_frac_per_class", type=float, default=0.35,
                    help="delivery cap: max fraction of set per functional class, "
                         "e.g. amide/sulfonamide (<=0 disables)")
    ap.add_argument("--mask_frac_lo", type=float, default=0.10)
    ap.add_argument("--mask_frac_hi", type=float, default=0.40)
    ap.add_argument("--softmax_temp", type=float, default=0.7)
    ap.add_argument("--randomness", type=float, default=0.6)
    ap.add_argument("--top_p", type=float, default=1.0,
                    help="nucleus truncation for seed generation (<1.0 widens chemistry; 1.0=off)")
    ap.add_argument("--min_add_len", type=int, default=40)

    # delivery
    ap.add_argument("--n_deliver", type=int, default=200)
    ap.add_argument("--final_pool", type=int, default=400,
                    help="max survivors carried into the 3-engine delivery stage")
    ap.add_argument("--min_hbonds", type=int, default=2)
    ap.add_argument("--sa_max", type=float, default=4.5)
    ap.add_argument("--mw_min", type=float, default=300.0,
                    help="hard MW lower bound on the delivered set (expert: >=300)")
    ap.add_argument("--w_disagree", type=float, default=0.5)
    ap.add_argument("--w_cnn", type=float, default=0.5)

    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_medchem_filter", action="store_true",
                    help="disable the generation-time hydrazine/PAINS/Brenk/reactive filter")

    # ---- multi-objective (NSGA-II Pareto) EFO ----
    ap.add_argument("--pareto", action="store_true",
                    help="use MultiObjectiveDockScore + NSGA-II constrained-domination "
                         "selection over {binding, QED, SA-ease} (default: scalar campaign)")
    ap.add_argument("--w_binding", type=float, default=1.0,
                    help="pareto tie-break / crowding weight for binding objective")
    ap.add_argument("--w_qed", type=float, default=1.0)
    ap.add_argument("--w_sa", type=float, default=1.0)
    ap.add_argument("--w_hbond", type=float, default=0.6,
                    help="H-bond bonus inside the binding objective")
    ap.add_argument("--sa_target", type=float, default=2.5,
                    help="SA-ease objective is (sa_target - SA); higher=easier")

    # ---- drug-likeness / synth constraints (opt-in; permissive defaults keep
    #      the scalar campaign reproducing its old behaviour) ----
    ap.add_argument("--qed_min", type=float, default=0.0,
                    help="hard-gate & constraint: minimum QED (0.0 disables)")
    ap.add_argument("--ro5_max", type=int, default=99,
                    help="hard-gate & constraint: max Lipinski Ro5 violations (99 disables)")

    # ---- ADMET constraints (opt-in): hard-gate the 5 safety red-lines via
    #      admet_ai + blend the scored-ADME desirability into delivery ranking ----
    ap.add_argument("--admet_gate", action="store_true",
                    help="delivery: run admet_ai on gate-passers, keep only those "
                         "passing ALL 5 safety red-lines (reactive/PAINS/hERG/"
                         "genotox/hepatotox), and blend the scored-7-prop ADME "
                         "desirability into the consensus ranking")
    ap.add_argument("--w_admet", type=float, default=1.0,
                    help="ranking weight on the composite ADME desirability (--admet_gate)")
    ap.add_argument("--admet_prefilter", action="store_true",
                    help="cheap RDKit TPSA>=55 & logP<=3.2 & Fsp3>=0.25 pre-filter on "
                         "survivors before the expensive 3-engine + admet_ai stage")

    # ---- every-engine beat-reference gate (opt-in): '超越或持平' ----
    ap.add_argument("--beat_ref", action="store_true",
                    help="require every docking engine to tie-or-beat the reference ligand "
                         "(qvina/smina <= ref, gnina cnn-affinity >= ref); docks ref with all 3")
    ap.add_argument("--ref_tol", type=float, default=0.0,
                    help="slack for the beat-ref gate (kcal/mol for energies, pKd for gnina); "
                         "0.0 = strict tie-or-beat")
    # reference-score overrides: pin the beat-ref bar to fixed values instead of a
    # single (stochastic) reference re-dock. gnina CNN rescoring in particular can
    # swing ~1.5 pKd run-to-run, so pinning keeps the bar consistent/comparable
    # across runs. If all three are set, the reference docking is skipped entirely.
    ap.add_argument("--ref_vina_override", type=float, default=None)
    ap.add_argument("--ref_smina_override", type=float, default=None)
    ap.add_argument("--ref_gnina_override", type=float, default=None)

    # ---- condition-range overrides (default: DEFAULT_RANGES) ----
    ap.add_argument("--qed_lo", type=float, default=None)
    ap.add_argument("--qed_hi", type=float, default=None)
    ap.add_argument("--sa_lo", type=float, default=None)
    ap.add_argument("--sa_hi", type=float, default=None)
    ap.add_argument("--mw_lo", type=float, default=None)
    ap.add_argument("--mw_hi", type=float, default=None)
    ap.add_argument("--logp_lo", type=float, default=None)
    ap.add_argument("--logp_hi", type=float, default=None)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    import dock_consensus as dc
    from genmol.sampler import Sampler
    from eval_sbdd import receptor_to_pdbqt
    EFO = _import_efo()

    with open(args.prep, "rb") as f:
        recs = pickle.load(f)
    rec = recs[args.pocket_idx]
    center = rec["ligand_center"]
    box_size = tuple(rec.get("box_size", [20, 20, 20]))
    print(f"==> target {rec['key']} (idx {args.pocket_idx})  center={center}")

    # condition ranges (CLI overrides win over DEFAULT_RANGES)
    ranges = {k: list(v) for k, v in DEFAULT_RANGES.items()}
    for key, (lo_attr, hi_attr) in {
        "qed": ("qed_lo", "qed_hi"), "sa": ("sa_lo", "sa_hi"),
        "mw": ("mw_lo", "mw_hi"), "logp": ("logp_lo", "logp_hi"),
    }.items():
        lo, hi = getattr(args, lo_attr), getattr(args, hi_attr)
        if lo is not None: ranges[key][0] = lo
        if hi is not None: ranges[key][1] = hi
    ranges = {k: tuple(v) for k, v in ranges.items()}
    print(f"==> condition ranges: {ranges}")

    mol_filter = None
    if not args.no_medchem_filter:
        from genmol.chem_filters import structural_filter
        # structure-only in the inner loop (blacklist + PAINS/Brenk) — QED/SA/MW
        # gating still happens at the delivery gate. This keeps the EFO population
        # free of hydrazine/reactive/PAINS chemistry the chemist flagged.
        mol_filter = structural_filter()
        print("==> medicinal-chemistry filter ON (hydrazine/PAINS/Brenk/reactive)")
    sampler = Sampler(args.ckpt, mol_filter=mol_filter)
    rec_pdbqt_dir = os.path.join(args.out_dir, "receptor_pdbqt")
    receptor_pdbqt = receptor_to_pdbqt(rec["receptor_pdb"], rec_pdbqt_dir)

    # reference-ligand baseline
    dock_work = os.path.join(args.out_dir, "_inner_dock"); os.makedirs(dock_work, exist_ok=True)
    ref_vina = 0.0
    ref_smina = None
    ref_gnina_aff = None
    have_gnina = dc.gnina_available(args.gnina) and not args.no_gnina
    # fully pinned reference (all three overrides given): skip the stochastic
    # reference re-dock entirely and use the fixed bar.
    fully_pinned = (args.ref_vina_override is not None and
                    args.ref_smina_override is not None and
                    (not have_gnina or args.ref_gnina_override is not None))
    if args.beat_ref and fully_pinned:
        ref_vina = float(args.ref_vina_override)
        ref_smina = float(args.ref_smina_override)
        ref_gnina_aff = (None if args.ref_gnina_override is None
                         else float(args.ref_gnina_override))
        print(f"==> reference bar PINNED (no re-dock): ref_vina={ref_vina:.2f} "
              f"ref_smina={ref_smina:.2f} "
              f"ref_gnina_aff={'n/a' if ref_gnina_aff is None else f'{ref_gnina_aff:.2f}'}")
    elif rec.get("ligand_smiles"):
        print("==> docking reference ligand for baseline ...")
        rv = dc.dock_qvina_batch([rec["ligand_smiles"]], receptor_pdbqt, center,
                                 dock_work, args.qvina, 1, args.final_exhaustiveness,
                                 args.vina_timeout_s, box_size,
                                 keep_pose=args.beat_ref)
        rv_energy = rv[0][0]
        ref_vina = 0.0 if rv_energy >= dc.FAILED else float(rv_energy)
        if args.ref_vina_override is not None:
            ref_vina = float(args.ref_vina_override)
        print(f"    ref_vina = {ref_vina:.2f}")
        if args.beat_ref:
            # dock the reference with ALL three engines so the beat-ref gate has a
            # per-engine baseline ('超越或持平' on every score). Any *_override wins.
            ref_pose = rv[0][1]
            rs = dc.dock_smina_batch([rec["ligand_smiles"]], receptor_pdbqt, center,
                                     dock_work, args.smina, 1, args.final_exhaustiveness,
                                     args.smina_timeout_s, box_size, scoring="vinardo",
                                     keep_pose=False)[0][0]
            ref_smina = None if rs >= dc.FAILED else float(rs)
            if args.ref_smina_override is not None:
                ref_smina = float(args.ref_smina_override)
            if ref_smina is not None:
                print(f"    ref_smina = {ref_smina:.2f}")
            if have_gnina and ref_pose:
                _, ca = dc.gnina_rescore(receptor_pdbqt, ref_pose, args.gnina,
                                         args.gnina_timeout_s, use_gpu=True)
                ref_gnina_aff = None if ca is None else float(ca)
                if args.ref_gnina_override is not None:
                    ref_gnina_aff = float(args.ref_gnina_override)
                if ref_gnina_aff is not None:
                    print(f"    ref_gnina_aff = {ref_gnina_aff:.2f}")

    # inner-loop score
    if args.pareto:
        print("==> multi-objective EFO: NSGA-II Pareto over {binding, QED, SA-ease}")
        score_fn = dc.MultiObjectiveDockScore(
            receptor_pdbqt=receptor_pdbqt, receptor_pdb=rec["receptor_pdb"],
            box_center=center, work_dir=dock_work, vina_binary=args.qvina,
            n_procs=args.n_procs, exh=args.inner_exhaustiveness,
            timeout_s=args.vina_timeout_s, box_size=box_size, ref_vina=ref_vina,
            w_hbond=args.w_hbond, sa_target=args.sa_target,
            qed_min=args.qed_min if args.qed_min > 0 else 0.0,
            sa_max=args.sa_max, ro5_max_violations=args.ro5_max,
            mw_lo=ranges["mw"][0], mw_hi=ranges["mw"][1],
            logp_lo=ranges["logp"][0], logp_hi=ranges["logp"][1])
    else:
        score_fn = dc.ConsensusDockScore(
            receptor_pdbqt=receptor_pdbqt, receptor_pdb=rec["receptor_pdb"],
            box_center=center, work_dir=dock_work, vina_binary=args.qvina,
            n_procs=args.n_procs, exh=args.inner_exhaustiveness,
            timeout_s=args.vina_timeout_s, box_size=box_size, ref_vina=ref_vina,
            mw_lo=ranges["mw"][0], sa_soft=args.sa_max)

    efo = EFO(sampler, rec, score_fn=score_fn,
              mask_frac_lo=args.mask_frac_lo, mask_frac_hi=args.mask_frac_hi,
              softmax_temp=args.softmax_temp, randomness=args.randomness,
              min_add_len=args.min_add_len, seed=args.seed,
              diversity_lambda=args.diversity_lambda,
              selection=("pareto" if args.pareto else "scalar"),
              objective_weights=([args.w_binding, args.w_qed, args.w_sa]
                                 if args.pareto else None))
    efo.top_p = args.top_p          # nucleus truncation for seed diversity
    DiverseEFO(efo, ranges, seed=args.seed)  # patches condition builders

    def _efo_progress(it, total, nf, npool):
        print(f"    [efo] round {it}/{total} · feasible {nf}/{npool}", flush=True)

    t0 = time.time()
    pool = efo.run(n_iter=args.n_iter, n_seed=args.n_seed, top_k=args.top_k,
                   n_children_per_parent=args.n_children_per_parent,
                   mutate_batch=args.mutate_batch, score_batch=args.n_procs * 4,
                   progress_cb=_efo_progress)
    print(f"==> AdaFO done in {(time.time()-t0)/60:.1f} min, pool={len(pool)}")

    survivors = [s for s, _ in pool[:args.final_pool]]
    if args.admet_prefilter:
        kept = [s for s in survivors if _safety_likely(s)]
        print(f"==> ADMET pre-filter (TPSA 60-100 & logP<=2.7 & Fsp3>=0.35 & "
              f"aromRings<=2 & HBD<=2): {len(kept)}/{len(survivors)} survivors kept")
        survivors = kept if kept else survivors  # never empty the delivery pool
    consensus_rank_and_export(survivors, receptor_pdbqt, rec["receptor_pdb"],
                              center, box_size, args.out_dir, args, ref_vina,
                              rec.get("ligand_smiles"),
                              ref_smina=ref_smina, ref_gnina_aff=ref_gnina_aff)
    print(f"\n==> DONE {rec['key']}: deliverables in {args.out_dir}")


if __name__ == "__main__":
    main()
