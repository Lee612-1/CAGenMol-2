"""Property optimisation v2 — the honest formulation.

TASK (redesigned)
-----------------
Given a molecule `s0` with RDKit property `p0`, produce an optimised
molecule `s*` such that:
  (i)  RDKit(s*) has moved in a REQUESTED DIRECTION (up or down) by
       at least Δ σ_prior  (i.e. the property genuinely shifted, and
       shifted the right way);
  (ii) Tanimoto(s*, s0) is HIGH — the scaffold is preserved.

There is no "target property vector" the user has to invent; the
target is simply "move this property up (or down) by Δ standard
deviations", which is what a chemist actually wants during lead-op.

Pure conditional generation (`cond_gen`) is intentionally OUT of scope:
it ignores the seed by construction and therefore fails requirement
(ii). What we want to know is whether the model's own combination of
(generation + prediction + confidence) can move molecules in property
space while preserving scaffold. This is the AdaFO-D directional editor
(confidence-scaled random-span mask); the saliency-guided AdaFO-S is in
`eval_propopt_v3.py`.

SEED SET
--------
100 in-distribution seeds drawn from the pretrained model's own de-
novo distribution (τ=0.5, r=0.5 — the highest-quality setting from
§1). Falling back to SBDD reference ligands if de-novo fails.

METHODS
-------
  base            s* := s0 (identity — establishes the "no
                  optimisation" baseline; every metric column is
                  computed with s* = s0)
  propopt_random  seed-init EFO with UNIFORM random-span remask.
                  Prop target is (p0 + Δσ) or (p0 - Δσ), injected
                  through the known-scalar prefix.
  propopt_conf    seed-init EFO with CONFIDENCE-GUIDED remask —
                  mask fraction per parent is high when
                    u = |pred - target|/σ + (1 - conf)
                  is high. Small masks preserve seed; large masks
                  rewrite.

CONFIGS
-------
Cross of {prop in --props} × {direction in {up, down}} × {Δ in
--deltas} — the paper reports each row separately so readers can
see which regimes are easy vs. hard.

METRICS (per config, aggregated over the seeds)
-----------------------------------------------
  Δrealized:    mean( RDKit(s*) - RDKit(s0) )   — signed
  SR@Δ:         % where sign(Δrealized) matches direction AND
                |Δrealized| ≥ Δσ_prior / 2
  SR@Δ ∧ Sim:   above, further AND-ed with Tanimoto(s*, s0) ≥ 0.20
                — this is the scaffold-preserving success rate
  Sim:          mean Tanimoto(s*, s0) (Morgan-r2, 1024-bit)
  Scaf%:        % where Bemis-Murcko scaffold(s*) == scaffold(s0)
  Valid%:       % where s* parses to a valid RDKit mol

USAGE
-----
    python scripts/eval_propopt_v2.py \\
        --ckpt cagenmol_upload_files/100000.ckpt \\
        --out_dir runs/eval_100k/propopt_v2/results \\
        --n_seeds 100 --n_iter 3 --n_children 4 \\
        --props qed sa logp --directions up down --deltas 0.5 1.0
"""

import argparse
import csv as csvmod
import json
import os
import random
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch


# ============================================================
# Property priors (dataset-wide σ from the safe-gpt-prop sample)
# ============================================================

PROPS_ALL  = ("logp", "mw", "qed", "sa", "mr")
DIST_MEAN  = {"logp": 2.333, "mw": 371.558, "qed": 0.684,
              "sa": 3.491,  "mr": 98.646}
DIST_STD   = {"logp": 2.483, "mw": 131.271, "qed": 0.166,
              "sa": 0.860,  "mr": 37.334}
# For SA specifically, moving *down* (better SA) means smaller
# raw_SA — so the sign convention is: "up" = RDKit value goes UP.
# For QED "up" = better (higher); for SA "up" = worse (higher raw_SA).
# We keep the convention that "up" always means "RDKit value increases"
# so the reader can interpret each row independently.


# ============================================================
# Utilities
# ============================================================

def _tanimoto(a: str, b: str) -> float:
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem, DataStructs
        ma, mb = Chem.MolFromSmiles(a), Chem.MolFromSmiles(b)
        if ma is None or mb is None: return 0.0
        fa = AllChem.GetMorganFingerprintAsBitVect(ma, 2, 1024)
        fb = AllChem.GetMorganFingerprintAsBitVect(mb, 2, 1024)
        return float(DataStructs.TanimotoSimilarity(fa, fb))
    except Exception:
        return 0.0


def _bm_scaffold(smi: str) -> Optional[str]:
    try:
        from rdkit import Chem
        from rdkit.Chem.Scaffolds import MurckoScaffold
        m = Chem.MolFromSmiles(smi)
        if m is None: return None
        sc = MurckoScaffold.GetScaffoldForMol(m)
        s = Chem.MolToSmiles(sc, canonical=True)
        return s or None
    except Exception:
        return None


def _rdkit_prop(smi: str, prop: str) -> Optional[float]:
    try:
        from rdkit import Chem
        from rdkit.Chem import Crippen, Descriptors, QED
        m = Chem.MolFromSmiles(smi)
        if m is None: return None
        if prop == "logp": return float(Crippen.MolLogP(m))
        if prop == "mw":   return float(Descriptors.MolWt(m))
        if prop == "qed":  return float(QED.qed(m))
        if prop == "mr":   return float(Crippen.MolMR(m))
        if prop == "sa":
            try:
                from rdkit.Contrib.SA_Score import sascorer
                return float(sascorer.calculateScore(m))
            except Exception:
                return None
        raise ValueError(prop)
    except Exception:
        return None


# ============================================================
# Confidence-guided EFO — molonly layout (no pocket)
# ============================================================

def _mmr_topk(scored, top_k, lambda_div=0.3):
    if lambda_div <= 0 or len(scored) <= top_k:
        return sorted(scored, key=lambda t: -t[1])[:top_k]
    from rdkit import Chem
    from rdkit.Chem import AllChem, DataStructs
    fps, valid = [], []
    for smi, sc in scored:
        m = Chem.MolFromSmiles(smi)
        if m is None: continue
        fps.append(AllChem.GetMorganFingerprintAsBitVect(m, 2, 1024))
        valid.append((smi, sc))
    if len(valid) <= top_k:
        return sorted(valid, key=lambda t: -t[1])
    remaining = list(range(len(valid)))
    best0 = max(remaining, key=lambda i: valid[i][1])
    selected = [best0]; remaining.remove(best0)
    while len(selected) < top_k and remaining:
        def mmr(i):
            max_sim = max(
                DataStructs.TanimotoSimilarity(fps[i], fps[j]) for j in selected
            )
            return valid[i][1] - lambda_div * max_sim
        best_i = max(remaining, key=mmr)
        selected.append(best_i); remaining.remove(best_i)
    return [valid[i] for i in selected]


class PropOptEFO:
    """Seed-init EFO for single-property (single-prop) optimisation.

    Score for the loop = -|pred - target|/σ_prior + sim_bonus·Tanimoto(seed).
    The "pred" comes from the model's own predict_continuous (fast; GPU
    forward, ~5ms/mol). The sim_bonus keeps the pool from drifting.
    """

    def __init__(self, sampler, prop: str, target_val: float,
                 seed_smi: str,
                 mask_lo=0.10, mask_hi=0.50,
                 softmax_temp=0.5, randomness=0.5,
                 confidence_guided=True,
                 sim_bonus=0.5, seed=0):
        self.sampler = sampler
        self.prop = prop
        self.target = float(target_val)
        self.seed_smi = seed_smi
        self.mask_lo = float(mask_lo); self.mask_hi = float(mask_hi)
        self.softmax_temp = softmax_temp; self.randomness = randomness
        self.conf_guided = confidence_guided
        self.sim_bonus = float(sim_bonus)
        self.rng = random.Random(seed)
        self.progress = []

    def _score(self, smis: List[str]) -> np.ndarray:
        if not smis: return np.zeros(0, dtype=np.float32)
        pred = self.sampler.predict_continuous(smis)
        vals = np.asarray(pred[self.prop], dtype=np.float32)
        # normalised distance to target — smaller is better
        norm = DIST_STD[self.prop] + 1e-6
        r = -np.abs(vals - self.target) / norm
        # + sim bonus  (Tanimoto to seed)
        if self.sim_bonus > 0:
            sims = np.asarray(
                [_tanimoto(s, self.seed_smi) for s in smis],
                dtype=np.float32,
            )
            r = r + self.sim_bonus * sims
        return r

    def _mask_frac_for_parent(self, parent_smi: str) -> float:
        if not self.conf_guided:
            return self.rng.uniform(self.mask_lo, self.mask_hi)
        pred = self.sampler.predict_continuous([parent_smi])
        v = float(pred[self.prop][0])
        c = float(pred[self.prop + "_conf"][0])
        far = min(abs(v - self.target) / (DIST_STD[self.prop] + 1e-6), 3.0)
        u = far + (1.0 - c)          # in [0, 4]
        u_norm = min(u / 4.0, 1.0)
        return self.mask_lo + u_norm * (self.mask_hi - self.mask_lo)

    @torch.no_grad()
    def _mutate(self, parents: List[str], mask_fracs: List[float]) -> List[str]:
        from genmol.mixed_sequence import (PREFIX_LEN_MOLONLY, SUFFIX_LEN,
                                             NUM_SCALARS, SCALAR_KEYS)
        sampler = self.sampler; model = sampler.model; device = model.device
        B = len(parents)
        if B == 0: return []
        input_ids, attn = sampler._tokenize_and_wrap(
            parents, layout="molonly", is_safe=False,
        )
        input_ids = input_ids.to(device); attn = attn.to(device)
        for b in range(B):
            L_valid = int(attn[b].sum().item())
            safe_start = PREFIX_LEN_MOLONLY
            safe_end = L_valid - SUFFIX_LEN
            safe_len = safe_end - safe_start
            if safe_len < 4: continue
            frac = mask_fracs[b]
            ml = max(1, int(round(safe_len * frac)))
            ml = min(ml, safe_len - 1)
            s = self.rng.randint(safe_start, safe_end - ml)
            input_ids[b, s:s + ml] = model.mask_index

        # target conditioning via known scalars
        props = torch.zeros(B, NUM_SCALARS, device=device)
        pmask = torch.zeros(B, NUM_SCALARS, device=device)
        if self.prop in SCALAR_KEYS:
            i = SCALAR_KEYS.index(self.prop)
            props[:, i] = self.target
            pmask[:, i] = 1.0
        has_pocket = torch.zeros(B, dtype=torch.bool, device=device)
        p_emb = torch.zeros(B, model.pocket_dim, device=device)
        pocket_cond, scalar_cond = model.build_prefix(
            props, pmask, has_pocket, p_emb,
        )
        samples = sampler.generate(
            input_ids, layout="molonly",
            softmax_temp=self.softmax_temp, randomness=self.randomness,
            pocket_cond=pocket_cond, scalar_cond=scalar_cond,
            has_pocket=has_pocket, cfg_scale=1.0,
        )
        return [s for s in samples if s]

    def run(self, n_iter: int, n_children: int, top_k: int = 8
            ) -> Tuple[str, float]:
        """Return the best (smi, score) after `n_iter` iterations."""
        pool: List[Tuple[str, float]] = [
            (self.seed_smi, float(self._score([self.seed_smi])[0]))
        ]
        for it in range(n_iter):
            parents = [t[0] for t in pool[:top_k]]
            mask_fracs = [self._mask_frac_for_parent(p) for p in parents]
            # repeat each parent n_children times
            batch_p, batch_f = [], []
            for p, f in zip(parents, mask_fracs):
                for _ in range(n_children):
                    batch_p.append(p); batch_f.append(f)
            mutants = self._mutate(batch_p, batch_f)
            pool_set = {t[0] for t in pool}
            seen = set(); fresh = []
            for s in mutants:
                if s and s not in pool_set and s not in seen:
                    seen.add(s); fresh.append(s)
            if fresh:
                sc = self._score(fresh)
                merged = list(pool) + list(zip(fresh, sc.tolist()))
                pool = _mmr_topk(merged, top_k=max(top_k * 2, top_k),
                                 lambda_div=0.3)
            self.progress.append({
                "iter": it + 1, "n_fresh": len(fresh),
                "best": pool[0][1],
                "mean_mask_frac": float(np.mean(mask_fracs)) if mask_fracs else None,
            })
        return pool[0]


# ============================================================
# Seed generation
# ============================================================

def _de_novo_seeds(sampler, n: int, softmax_temp=0.5, randomness=0.5,
                    min_add_len=40) -> List[str]:
    seen = set(); out = []
    while len(out) < n:
        take = min(64, n - len(out) + 16)
        smis = sampler.de_novo_generation(
            num_samples=take, softmax_temp=softmax_temp,
            randomness=randomness, min_add_len=min_add_len,
        )
        for s in smis:
            if s and s not in seen:
                seen.add(s); out.append(s)
                if len(out) >= n: break
    return out[:n]


# ============================================================
# Metrics
# ============================================================

def _eval_pair(seed_smi: str, final_smi: Optional[str], prop: str,
               direction: str, delta_sigma: float, sim_min: float = 0.20
               ) -> Dict[str, float]:
    """Compare final vs seed. Return per-mol metric row."""
    row = {"seed": seed_smi, "final": final_smi or ""}
    p0 = _rdkit_prop(seed_smi, prop)
    p1 = _rdkit_prop(final_smi, prop) if final_smi else None
    delta_prior = delta_sigma * DIST_STD[prop]
    row["p0"] = p0; row["p1"] = p1; row["delta_prior"] = delta_prior
    if p0 is None or p1 is None:
        row.update({
            "valid": 0, "delta_realized": 0.0, "sr_dir": 0,
            "sr_dir_and_sim": 0, "sim": 0.0, "scaf_same": 0,
        })
        return row
    row["valid"] = 1
    d = p1 - p0
    row["delta_realized"] = float(d)
    # directional success at Δ/2 (moved half of requested magnitude in the
    # correct direction)
    if direction == "up":
        sr_dir = int(d >= delta_prior / 2)
    else:
        sr_dir = int(d <= -delta_prior / 2)
    row["sr_dir"] = sr_dir
    sim = _tanimoto(seed_smi, final_smi)
    row["sim"] = sim
    row["sr_dir_and_sim"] = int(sr_dir and sim >= sim_min)
    row["scaf_same"] = int(_bm_scaffold(seed_smi) == _bm_scaffold(final_smi)
                             and _bm_scaffold(seed_smi) is not None)
    return row


def _aggregate(rows: List[dict]) -> Dict[str, float]:
    if not rows: return {"n": 0}
    valid = [r for r in rows if r.get("valid")]
    n = len(rows); nv = len(valid)
    if not nv:
        return {"n": n, "n_valid": 0, "valid_frac": 0.0}
    return {
        "n": n, "n_valid": nv, "valid_frac": nv / n,
        "delta_realized_mean": float(np.mean([r["delta_realized"] for r in valid])),
        "delta_realized_abs":  float(np.mean([abs(r["delta_realized"]) for r in valid])),
        "sr_dir_pct":         100.0 * np.mean([r["sr_dir"] for r in rows]),
        "sr_dir_and_sim_pct": 100.0 * np.mean([r["sr_dir_and_sim"] for r in rows]),
        "sim_mean":           float(np.mean([r["sim"] for r in valid])),
        "scaf_same_pct":      100.0 * np.mean([r["scaf_same"] for r in rows]),
    }


# ============================================================
# Main
# ============================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seed_json", default=None)
    ap.add_argument("--n_seeds", type=int, default=100)

    # sweep
    ap.add_argument("--props", nargs="+", default=["qed", "sa", "logp"])
    ap.add_argument("--directions", nargs="+", default=["up", "down"])
    ap.add_argument("--deltas", nargs="+", type=float, default=[0.5, 1.0],
                    help="requested move magnitude in units of σ_prior")

    # methods
    ap.add_argument("--methods", nargs="+",
                    default=["base", "propopt_random", "propopt_conf"])

    # EFO
    ap.add_argument("--n_iter", type=int, default=3)
    ap.add_argument("--n_children", type=int, default=4)
    ap.add_argument("--top_k", type=int, default=8)
    ap.add_argument("--mask_frac_lo", type=float, default=0.10)
    ap.add_argument("--mask_frac_hi", type=float, default=0.50)
    ap.add_argument("--sim_bonus", type=float, default=0.5)

    # sampling
    ap.add_argument("--softmax_temp", type=float, default=0.5)
    ap.add_argument("--randomness", type=float, default=0.5)
    ap.add_argument("--min_add_len", type=int, default=40)

    # eval knobs
    ap.add_argument("--sim_min", type=float, default=0.20,
                    help="Sim threshold for the scaffold-preserving SR metric")

    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     "..", "src"))
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)

    os.makedirs(args.out_dir, exist_ok=True)

    from genmol.sampler import Sampler
    print(f"==> loading Sampler({args.ckpt})")
    sampler = Sampler(args.ckpt)

    # ---- seeds ----
    if args.seed_json and os.path.exists(args.seed_json):
        with open(args.seed_json) as f:
            seeds = json.load(f)[: args.n_seeds]
    else:
        print(f"==> generating {args.n_seeds} de-novo seeds "
              f"(τ={args.softmax_temp}, r={args.randomness})")
        seeds = _de_novo_seeds(
            sampler, args.n_seeds,
            softmax_temp=args.softmax_temp, randomness=args.randomness,
            min_add_len=args.min_add_len,
        )
    print(f"==> got {len(seeds)} valid seeds")
    with open(os.path.join(args.out_dir, "seed_smiles.json"), "w") as f:
        json.dump(seeds, f, indent=2)

    # ---- run every (prop, direction, delta, method) ----
    all_rows: List[dict] = []
    summary: Dict[str, Dict] = {}
    for prop in args.props:
        for direction in args.directions:
            for delta in args.deltas:
                cfg_name = f"{prop}_{direction}_d{delta:.1f}"
                summary[cfg_name] = {}
                print(f"\n{'='*70}\n  CONFIG {cfg_name}\n{'='*70}")
                for method in args.methods:
                    t0 = time.time()
                    per_mol: List[dict] = []
                    for i, s0 in enumerate(seeds):
                        p0 = _rdkit_prop(s0, prop)
                        if p0 is None:
                            per_mol.append({
                                "seed_i": i, "seed": s0, "final": "",
                                "valid": 0, "config": cfg_name, "method": method,
                            })
                            continue
                        target = p0 + (delta * DIST_STD[prop]
                                        if direction == "up"
                                        else -delta * DIST_STD[prop])
                        # method dispatch
                        if method == "base":
                            final = s0
                        elif method in ("propopt_random", "propopt_conf"):
                            efo = PropOptEFO(
                                sampler, prop, target, s0,
                                mask_lo=args.mask_frac_lo,
                                mask_hi=args.mask_frac_hi,
                                softmax_temp=args.softmax_temp,
                                randomness=args.randomness,
                                confidence_guided=(method == "propopt_conf"),
                                sim_bonus=args.sim_bonus,
                                seed=args.seed + i,
                            )
                            top, _ = efo.run(
                                n_iter=args.n_iter,
                                n_children=args.n_children,
                                top_k=args.top_k,
                            )
                            final = top
                        else:
                            raise ValueError(method)
                        row = _eval_pair(s0, final, prop, direction, delta,
                                          sim_min=args.sim_min)
                        row.update({"seed_i": i, "config": cfg_name,
                                     "method": method})
                        per_mol.append(row)
                        if (i + 1) % max(1, len(seeds) // 5) == 0:
                            print(f"    [{method:>16s}]  {i+1}/{len(seeds)}", flush=True)
                    all_rows.extend(per_mol)
                    agg = _aggregate(per_mol)
                    agg["wall_min"] = (time.time() - t0) / 60
                    summary[cfg_name][method] = agg
                    print(f"    -> {method}: "
                          f"Δreal={agg.get('delta_realized_mean', float('nan')):+.3f} "
                          f"SR_dir={agg.get('sr_dir_pct', 0):.1f}% "
                          f"SR_dir+sim={agg.get('sr_dir_and_sim_pct', 0):.1f}% "
                          f"Sim={agg.get('sim_mean', 0):.2f} "
                          f"Scaf={agg.get('scaf_same_pct', 0):.1f}% "
                          f"({(time.time()-t0)/60:.1f}m)", flush=True)

    # ---- write outputs ----
    csv_path = os.path.join(args.out_dir, "per_mol.csv")
    if all_rows:
        keys = list(all_rows[0].keys())
        for r in all_rows:
            for k in r:
                if k not in keys: keys.append(k)
        with open(csv_path, "w", newline="") as f:
            w = csvmod.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in all_rows: w.writerow(r)
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump({
            "summary": summary, "args": vars(args),
            "dist_std": DIST_STD,
        }, f, indent=2)

    # ---- markdown table ----
    md = [
        "# PropOpt v2 — single-property directional optimisation",
        "",
        "Given a de-novo seed with prop `p0`, optimise toward "
        "`p0 ± Δσ_prior`. Success requires the property to actually "
        "move in the requested direction by at least half of the "
        f"requested magnitude, AND (for `SR_dir+sim`) Tanimoto to "
        f"the seed to be ≥ {args.sim_min:.2f} (scaffold preserved).",
        "",
        f"- N seeds = {len(seeds)}, EFO iterations = {args.n_iter}, "
        f"children/parent = {args.n_children}, top-K = {args.top_k}.",
        f"- Reward per EFO score = `-|pred(s*) - target| / σ_prior "
        f"+ {args.sim_bonus:.1f}·Tanimoto(s*, seed)`.",
        "",
    ]
    for prop in args.props:
        for direction in args.directions:
            for delta in args.deltas:
                cfg = f"{prop}_{direction}_d{delta:.1f}"
                md.append(f"## `{cfg}` — {prop} {direction} by {delta:.1f}σ  "
                          f"(σ = {DIST_STD[prop]:.3f}, so Δ ≈ "
                          f"{delta * DIST_STD[prop]:.3f} in raw units)")
                md.append("")
                md.append("| Method | Δrealized | |Δrealized| | SR_dir (%) | "
                          "**SR_dir+sim (%)** | Sim | Scaf% | Valid% | Wall(min) |")
                md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
                for m in args.methods:
                    a = summary[cfg][m]
                    md.append(
                        f"| {'**' + m + '**' if m == 'propopt_conf' else m} "
                        f"| {a.get('delta_realized_mean', float('nan')):+.3f} "
                        f"| {a.get('delta_realized_abs', float('nan')):.3f} "
                        f"| {a.get('sr_dir_pct', 0):.1f} "
                        f"| **{a.get('sr_dir_and_sim_pct', 0):.1f}** "
                        f"| {a.get('sim_mean', 0):.2f} "
                        f"| {a.get('scaf_same_pct', 0):.1f} "
                        f"| {a.get('valid_frac', 0) * 100:.1f} "
                        f"| {a.get('wall_min', 0):.1f} |"
                    )
                md.append("")

    md_path = os.path.join(args.out_dir, "results_table.md")
    with open(md_path, "w") as f: f.write("\n".join(md))
    print(f"\n==> wrote {md_path}")
    print(f"==> wrote {csv_path}")
    print(f"==> wrote {os.path.join(args.out_dir, 'summary.json')}")


if __name__ == "__main__":
    main()
