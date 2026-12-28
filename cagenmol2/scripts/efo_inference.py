"""Evolutionary Fragment Optimization (EFO) — inference-time refinement.

Implements Eqs. (13-14) of CAGenMol v1 (arXiv:2604.11483):

    Eq. 13 (Reconstruct):   x' ~ p_theta(x_mask | x \\ x_mask, h_c)
    Eq. 14 (Vocab update):  V_{t+1} = TopK(V_t ∪ Decompose(x'), S)

Given a pocket condition, EFO iteratively:
  1. Sample parents from the top-K pool (fragment vocabulary V_t).
  2. For each parent, mask a random SAFE-token substring.
  3. Reconstruct via `sampler.generate` — the same MDLM unmask loop we
     use for de-novo generation; because MDLM step_confidence only
     touches positions that are still `mask_index`, the un-masked context
     is preserved verbatim (this is exactly Eq. 13).
  4. Score all new candidates + the current pool; keep top-K = V_{t+1}.

Score functions
---------------
  --score_mode props    QED × SA_norm   (fastest, no docking; use when you
                                          only need a smoke-test)
  --score_mode vina     -(vina - ref)   (v1 paper's default; slow but real)

Score for DrugCLIP retrieval is deliberately *not* included here — user
feedback said it was too noisy for post-training. Vina remains the gold
standard for EFO ranking too, per the paper.

Dependencies
------------
Runs in the `genmol`/`cagenmol` env. Vina scoring reuses
`scripts/post_train_ppo_sbdd_v1full.dock_batch_parallel`.

Usage as a library
------------------
    from efo_inference import EFO
    efo = EFO(sampler, pocket_rec, score_fn=..., ...)
    final_pool = efo.run(n_iter=5, n_children_per_parent=4, top_k=64)

Usage from the CLI (single pocket, from ckpt)
---------------------------------------------
    python scripts/efo_inference.py \\
        --prep runs/sbdd_eval/test_prep_attn.pkl \\
        --ckpt /path/to/100000.ckpt \\
        --pocket_idx 0 \\
        --out_dir runs/eval_100k_efo/single_pocket \\
        --score_mode vina --n_iter 5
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
from typing import Callable, List, Optional, Tuple

import numpy as np
import torch


_SAN_RX = re.compile(r"[^A-Za-z0-9_]+")


def _safe_filename(s: str, n: int = 24) -> str:
    return _SAN_RX.sub("_", s)[:n]


# ============================================================
# Score functions
# ============================================================

class PropsScore:
    """Fast QED × SA_norm score. No structural signal."""

    def __init__(self):
        from tdc import Oracle
        self.qed = Oracle("qed")
        self.sa = Oracle("sa")

    def __call__(self, smiles_list: List[str]) -> np.ndarray:
        if not smiles_list:
            return np.zeros(0, dtype=np.float32)
        q = np.asarray(self.qed(smiles_list), dtype=np.float32)
        s = np.asarray(self.sa(smiles_list), dtype=np.float32)
        sn = (10.0 - s) / 9.0
        return (q * sn).astype(np.float32)


class VinaScore:
    """Real docking score — v1 paper's EFO default."""

    def __init__(self, receptor_pdbqt, ligand_center, work_dir,
                 vina_binary, n_procs, exh, timeout_s, ref_vina=0.0,
                 failed_penalty=-5.0, w_qed=0.0, w_sa=0.0):
        self.receptor_pdbqt = receptor_pdbqt
        self.ligand_center = ligand_center
        self.work_dir = work_dir
        self.vina_binary = vina_binary
        self.n_procs = n_procs
        self.exh = exh
        self.timeout_s = timeout_s
        self.ref_vina = float(ref_vina)
        self.failed_penalty = float(failed_penalty)
        self.w_qed = float(w_qed)
        self.w_sa = float(w_sa)
        if w_qed > 0 or w_sa > 0:
            from tdc import Oracle
            self.qed_oracle = Oracle("qed")
            self.sa_oracle = Oracle("sa")
        else:
            self.qed_oracle = self.sa_oracle = None
        # For reporting:
        self.last_vinas: Optional[np.ndarray] = None
        self.last_qeds: Optional[np.ndarray] = None
        self.last_sas: Optional[np.ndarray] = None

    def __call__(self, smiles_list: List[str]) -> np.ndarray:
        if not smiles_list:
            self.last_vinas = np.zeros(0, dtype=np.float32)
            self.last_qeds = self.last_sas = np.zeros(0, dtype=np.float32)
            return np.zeros(0, dtype=np.float32)
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from post_train_ppo_sbdd_v1full import dock_batch_parallel
        vinas = dock_batch_parallel(
            smiles_list, self.receptor_pdbqt, self.ligand_center,
            self.work_dir, self.vina_binary, self.n_procs, self.exh,
            self.timeout_s,
        )
        self.last_vinas = vinas
        # higher-is-better dock reward
        r = np.where(
            vinas >= 99, self.failed_penalty, -(vinas - self.ref_vina)
        ).astype(np.float32)
        if self.qed_oracle is not None:
            q = np.asarray(self.qed_oracle(smiles_list), dtype=np.float32)
            s = np.asarray(self.sa_oracle(smiles_list), dtype=np.float32)
            sn = (10.0 - s) / 9.0
            self.last_qeds = q; self.last_sas = sn
            r = r + self.w_qed * q + self.w_sa * sn
        return r


# ============================================================
# EFO core
# ============================================================

class EFO:
    """Evolutionary Fragment Optimization.

    Parameters
    ----------
    sampler : genmol.sampler.Sampler
        A loaded CAGenMolv2 sampler.
    pocket : dict
        One record from test_prep_attn.pkl (with pocket_atoms_h, pocket_emb,
        receptor_pdb, ligand_smiles, ligand_center).
    score_fn : callable(smiles_list) -> np.ndarray
        Higher = better.
    qed_cond, sa_cond_raw : float | None
        Fixed prefix conditions for both initial-pool generation and
        reconstruct. None = UNK.
    mask_frac_lo, mask_frac_hi : float
        Random mask span length = uniform in
        [mask_frac_lo, mask_frac_hi] × safe_region_len.
    """

    def __init__(self, sampler, pocket: dict, score_fn: Callable,
                 qed_cond: Optional[float] = 0.7,
                 sa_cond_raw: Optional[float] = 2.5,
                 mask_frac_lo: float = 0.05, mask_frac_hi: float = 0.4,
                 softmax_temp: float = 0.5, randomness: float = 0.5,
                 min_add_len: int = 40, seed: int = 0,
                 anneal_mask: bool = True,
                 diversity_lambda: float = 0.3,
                 best_of_n: bool = True):
        """
        Parameters
        ----------
        anneal_mask : if True, mask fraction shrinks over iterations
            (linear from mask_frac_hi to mask_frac_lo). Early iters
            explore, late iters fine-tune.
        diversity_lambda : MMR penalty on Tanimoto similarity when
            selecting Top-K (score - λ * max_sim_to_selected). 0 disables.
        best_of_n : if True, only the best mutant per parent enters the
            pool (n_children_per_parent controls how many are generated,
            but only 1 wins). Prevents low-quality mutants from crowding.
        """
        self.sampler = sampler
        self.pocket = pocket
        self.score_fn = score_fn
        self.qed_cond = qed_cond
        self.sa_cond_raw = sa_cond_raw
        self.mask_frac_lo = mask_frac_lo
        self.mask_frac_hi = mask_frac_hi
        self.softmax_temp = softmax_temp
        self.randomness = randomness
        self.min_add_len = min_add_len
        self.anneal_mask = anneal_mask
        self.diversity_lambda = diversity_lambda
        self.best_of_n = best_of_n
        self.rng = random.Random(seed)
        self._np_rng = np.random.default_rng(seed)
        self._cur_iter = 0
        self._total_iters = 1

        self._pocket_cond_cache = None      # cached (pocket_cond, scalar_cond, has_pocket)
        self.progress: List[dict] = []      # [{iter, best, mean_topK, size, ...}]

    # ---- mask fraction schedule (Innovation A: annealing) ------------------
    def _current_mask_range(self):
        if not self.anneal_mask or self._total_iters <= 1:
            return self.mask_frac_lo, self.mask_frac_hi
        # linear: iter 0 -> full [lo, hi];  iter N -> narrow [lo, lo+eps]
        t = self._cur_iter / max(self._total_iters, 1)
        hi = self.mask_frac_hi + (self.mask_frac_lo - self.mask_frac_hi) * t
        return self.mask_frac_lo, max(hi, self.mask_frac_lo + 1e-3)

    # ---- diversity-aware TopK (Innovation B: MMR) --------------------------
    @staticmethod
    def _mmr_topk(scored_pool, top_k, lambda_div):
        """scored_pool: list[(smiles, score)]. Greedy MMR select."""
        if lambda_div <= 0 or len(scored_pool) <= top_k:
            return sorted(scored_pool, key=lambda t: -t[1])[:top_k]
        from rdkit import Chem
        from rdkit.Chem import AllChem, DataStructs
        fps, valid = [], []
        for smi, sc in scored_pool:
            m = Chem.MolFromSmiles(smi)
            if m is None: continue
            fps.append(AllChem.GetMorganFingerprintAsBitVect(m, 2, 1024))
            valid.append((smi, sc))
        if len(valid) <= top_k:
            return sorted(valid, key=lambda t: -t[1])
        # start with best-scored
        remaining = list(range(len(valid)))
        best0 = max(remaining, key=lambda i: valid[i][1])
        selected = [best0]; remaining.remove(best0)
        while len(selected) < top_k and remaining:
            def mmr(i):
                max_sim = max(
                    DataStructs.TanimotoSimilarity(fps[i], fps[j])
                    for j in selected
                )
                return valid[i][1] - lambda_div * max_sim
            best_i = max(remaining, key=mmr)
            selected.append(best_i); remaining.remove(best_i)
        return [valid[i] for i in selected]

    # ---- prefix (built once per pocket) ----------------------------------

    def _build_prefix(self, batch_size: int):
        """Build (pocket_cond, scalar_cond, has_pocket) for the given batch
        size. Uses the same fixed condition as the initial-pool generation
        for consistency across the whole run."""
        from genmol.mixed_sequence import SCALAR_KEYS, NUM_SCALARS
        model = self.sampler.model
        device = model.device
        B = int(batch_size)
        props = torch.zeros(B, NUM_SCALARS, device=device)
        pmask = torch.zeros(B, NUM_SCALARS, device=device)
        if self.qed_cond is not None:
            props[:, SCALAR_KEYS.index("qed")] = float(self.qed_cond)
            pmask[:, SCALAR_KEYS.index("qed")] = 1.0
        if self.sa_cond_raw is not None:
            props[:, SCALAR_KEYS.index("sa")] = float(self.sa_cond_raw)
            pmask[:, SCALAR_KEYS.index("sa")] = 1.0
        has_pocket = torch.ones(B, dtype=torch.bool, device=device)
        p_atoms_h = torch.from_numpy(self.pocket["pocket_atoms_h"]).float() \
                        .unsqueeze(0).expand(B, -1, -1).to(device)
        p_atoms_m = torch.ones(p_atoms_h.shape[1], dtype=torch.bool, device=device) \
                        .unsqueeze(0).expand(B, -1)
        p_emb = torch.from_numpy(self.pocket["pocket_emb"]).float() \
                        .unsqueeze(0).expand(B, -1).to(device)
        pocket_cond, scalar_cond = model.build_prefix(
            props, pmask, has_pocket, p_emb,
            pocket_atoms_h=p_atoms_h, pocket_atoms_mask=p_atoms_m,
        )
        return pocket_cond, scalar_cond, has_pocket

    # ---- initial pool: de-novo pocket-conditional generation --------------

    @torch.no_grad()
    def seed_pool(self, n_seed: int, batch_size: int = 32,
                  cfg_scale: float = 1.0) -> List[str]:
        """Draw n_seed valid SMILES from the pretrained model for this pocket."""
        cond = {}
        if self.qed_cond is not None: cond["qed"] = float(self.qed_cond)
        if self.sa_cond_raw is not None: cond["sa"] = float(self.sa_cond_raw)
        p_atoms_h = self.pocket["pocket_atoms_h"]
        p_atoms_m = np.ones(p_atoms_h.shape[0], dtype=bool)
        p_emb = self.pocket["pocket_emb"]

        collected, seen = [], set()
        rounds = 0
        while len(collected) < n_seed and rounds < 20:
            rounds += 1
            samples = self.sampler.pocket_conditional_generation(
                pocket_emb=p_emb, pocket_atoms_h=p_atoms_h,
                pocket_atoms_mask=p_atoms_m, condition=cond,
                num_samples=min(batch_size, max(n_seed - len(collected), 8)),
                softmax_temp=self.softmax_temp,
                randomness=self.randomness,
                min_add_len=self.min_add_len,
                cfg_scale=cfg_scale,
            )
            for s in samples:
                if s and s not in seen:
                    seen.add(s); collected.append(s)
                    if len(collected) >= n_seed:
                        break
        return collected[:n_seed]

    # ---- one mutate: mask a SAFE span, refill via `generate` --------------

    @torch.no_grad()
    def _mutate_batch(self, parent_smiles: List[str]) -> List[str]:
        """Turn a list of B parents into a batch of B mutants."""
        from genmol.mixed_sequence import PREFIX_LEN_POCKET, SUFFIX_LEN
        from genmol.utils.utils_chem import safe_to_smiles
        from genmol.utils.bracket_safe_converter import bracketsafe2safe

        sampler = self.sampler
        model = sampler.model
        device = model.device
        B = len(parent_smiles)
        if B == 0: return []

        # 1) Tokenize + wrap all parents in the pocket layout.
        input_ids, attention_mask = sampler._tokenize_and_wrap(
            parent_smiles, layout="pocket", is_safe=False,
        )
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)

        # 2) Random-mask a substring in each row's SAFE region.
        mask_lo, mask_hi = self._current_mask_range()
        for b in range(B):
            L_valid = int(attention_mask[b].sum().item())
            safe_start = PREFIX_LEN_POCKET
            safe_end = L_valid - SUFFIX_LEN
            safe_len = safe_end - safe_start
            if safe_len < 4: continue
            frac = self.rng.uniform(mask_lo, mask_hi)
            mask_len = max(1, int(round(safe_len * frac)))
            mask_len = min(mask_len, safe_len - 1)
            span_start = self.rng.randint(safe_start, safe_end - mask_len)
            input_ids[b, span_start:span_start + mask_len] = model.mask_index

        # 3) Build per-batch prefix.
        pocket_cond, scalar_cond, has_pocket = self._build_prefix(B)

        # 4) Run the same MDLM unmask loop we use for de-novo — it fills
        #    only positions that are still `mask_index`, i.e. exactly Eq. (13).
        samples = sampler.generate(
            input_ids, layout="pocket",
            softmax_temp=self.softmax_temp, randomness=self.randomness,
            pocket_cond=pocket_cond, scalar_cond=scalar_cond,
            has_pocket=has_pocket, cfg_scale=1.0,
        )

        # `sampler.generate` already decodes to SMILES and drops non-largest
        # fragments; empty rows just don't contribute.
        return [s for s in samples if s]

    # ---- main loop ---------------------------------------------------------

    def run(self, n_iter: int = 5, n_seed: int = 200, top_k: int = 64,
            n_children_per_parent: int = 4, mutate_batch: int = 32,
            score_batch: int = 128, verbose: bool = True
            ) -> List[Tuple[str, float]]:
        """Full EFO: seed → iterate → return final scored pool.

        Returns
        -------
        list of (smiles, score), sorted by descending score.
        """
        # --- seed ---
        if verbose: print(f"  [efo] seeding pool with {n_seed} de-novo mols ...")
        t0 = time.time()
        seed_smi = self.seed_pool(n_seed)
        if verbose:
            print(f"  [efo] seeded {len(seed_smi)} valid unique SMILES "
                  f"in {time.time()-t0:.1f}s")
        if not seed_smi:
            return []

        # --- score seed ---
        t0 = time.time()
        seed_scores = self._score_in_chunks(seed_smi, score_batch)
        if verbose:
            print(f"  [efo] scored seed in {time.time()-t0:.1f}s   "
                  f"best={seed_scores.max():+.3f} mean={seed_scores.mean():+.3f}")
        pool = self._mmr_topk(
            list(zip(seed_smi, seed_scores.tolist())),
            top_k=max(top_k * 3, n_seed // 2),
            lambda_div=self.diversity_lambda,
        )

        # Log initial progress
        top = pool[:top_k]
        self.progress.append({
            "iter": 0, "n_pool": len(pool), "n_top": len(top),
            "best": top[0][1], "mean_top": float(np.mean([t[1] for t in top])),
            "mask_range": self._current_mask_range(),
        })

        # --- iterate ---
        self._total_iters = n_iter
        for it in range(1, n_iter + 1):
            self._cur_iter = it - 1
            mask_lo_i, mask_hi_i = self._current_mask_range()
            # Parents = top-K
            parents = [t[0] for t in pool[:top_k]]
            # For each parent, produce n_children_per_parent mutants
            all_children: List[str] = []
            t_mut = time.time()
            for start in range(0, len(parents) * n_children_per_parent, mutate_batch):
                # Repeat parents so we get exactly n_children_per_parent per parent
                idx = start
                batch_parents: List[str] = []
                while len(batch_parents) < mutate_batch and idx < len(parents) * n_children_per_parent:
                    batch_parents.append(parents[idx % len(parents)])
                    idx += 1
                mutants = self._mutate_batch(batch_parents)
                all_children.extend(mutants)
            # De-duplicate + drop any that are already in the pool
            pool_smi = {t[0] for t in pool}
            fresh = []
            seen_here = set()
            for s in all_children:
                if s and s not in pool_smi and s not in seen_here:
                    seen_here.add(s); fresh.append(s)
            t_mut = time.time() - t_mut

            # Score
            t_sc = time.time()
            child_scores = self._score_in_chunks(fresh, score_batch)
            t_sc = time.time() - t_sc

            # Elite filter (Innovation C): keep only the top top_k fresh so
            # poor mutants don't crowd the pool.
            if self.best_of_n and len(fresh) > top_k:
                order = np.argsort(-child_scores)[:top_k]
                fresh = [fresh[i] for i in order]
                child_scores = child_scores[order]

            # Merge + diversity-aware Top (Eq. 14 + Innovation B: MMR)
            merged = list(pool) + list(zip(fresh, child_scores.tolist()))
            pool = self._mmr_topk(
                merged, top_k=max(top_k * 3, top_k),
                lambda_div=self.diversity_lambda,
            )

            top = pool[:top_k]
            self.progress.append({
                "iter": it, "n_pool": len(pool), "n_fresh": len(fresh),
                "n_top": len(top),
                "best": top[0][1],
                "mean_top": float(np.mean([t[1] for t in top])),
                "mask_range": (mask_lo_i, mask_hi_i),
                "t_mutate_s": t_mut, "t_score_s": t_sc,
            })
            if verbose:
                print(f"  [efo] iter {it}/{n_iter}  mask=[{mask_lo_i:.2f},{mask_hi_i:.2f}]  "
                      f"fresh={len(fresh):3d}  "
                      f"best={top[0][1]:+.3f}  "
                      f"mean_top{top_k}={self.progress[-1]['mean_top']:+.3f}  "
                      f"(mutate {t_mut:.1f}s + score {t_sc:.1f}s)")

        return pool

    def _score_in_chunks(self, smiles_list: List[str], batch: int) -> np.ndarray:
        if not smiles_list: return np.zeros(0, dtype=np.float32)
        out = []
        for i in range(0, len(smiles_list), batch):
            out.append(self.score_fn(smiles_list[i:i + batch]))
        return np.concatenate(out).astype(np.float32)


# ============================================================
# CLI: single-pocket EFO
# ============================================================

def _pocket_from_prep(prep_path: str, idx: int, data_root: Optional[str]) -> dict:
    with open(prep_path, "rb") as f: recs = pickle.load(f)
    if data_root:
        for rec in recs:
            rp = rec["receptor_pdb"]
            if not os.path.isabs(rp) or not os.path.exists(rp):
                parts = rp.split("crossdocked_v1.1_rmsd1.0/")
                rel = parts[-1] if len(parts) > 1 else os.path.basename(rp)
                rec["receptor_pdb"] = os.path.join(data_root, rel)
    return recs[idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--data_root", default=None)
    ap.add_argument("--pocket_idx", type=int, default=0)

    ap.add_argument("--score_mode", choices=["vina", "props"], default="vina")
    ap.add_argument("--n_iter", type=int, default=5)
    ap.add_argument("--n_seed", type=int, default=200)
    ap.add_argument("--top_k", type=int, default=64)
    ap.add_argument("--n_children_per_parent", type=int, default=4)
    ap.add_argument("--mutate_batch", type=int, default=32)
    ap.add_argument("--score_batch", type=int, default=64)
    ap.add_argument("--mask_frac_lo", type=float, default=0.2)
    ap.add_argument("--mask_frac_hi", type=float, default=0.5)

    ap.add_argument("--qed_cond", type=float, default=0.7)
    ap.add_argument("--sa_cond_raw", type=float, default=2.5)
    ap.add_argument("--softmax_temp", type=float, default=0.5)
    ap.add_argument("--randomness", type=float, default=0.5)
    ap.add_argument("--min_add_len", type=int, default=40)

    # Vina
    ap.add_argument("--vina_binary", default=os.environ.get("CAGENESIS_QVINA") or os.environ.get("CAGEN_QVINA") or "qvina02")
    ap.add_argument("--exhaustiveness", type=int, default=4)
    ap.add_argument("--n_procs", type=int, default=16)
    ap.add_argument("--vina_timeout_s", type=int, default=100)
    ap.add_argument("--final_exhaustiveness", type=int, default=8)
    ap.add_argument("--final_top_dock", type=int, default=100,
                    help="how many top mols to re-dock at high exhaustiveness "
                         "for the final CSV (only used with score_mode=vina; "
                         "for score_mode=props we dock top_final_dock at exh=8 "
                         "just for the summary)")

    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     "..", "src"))
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)

    os.makedirs(args.out_dir, exist_ok=True)
    dock_work = os.path.join(args.out_dir, "_dock_work")
    os.makedirs(dock_work, exist_ok=True)
    rec_pdbqt_dir = os.path.join(args.out_dir, "receptor_pdbqt")
    os.makedirs(rec_pdbqt_dir, exist_ok=True)

    rec = _pocket_from_prep(args.prep, args.pocket_idx, args.data_root)
    tag = _safe_filename(rec["key"].replace("/", "__"))
    print(f"==> pocket [{args.pocket_idx}]: {rec['key']}")

    from genmol.sampler import Sampler
    from eval_sbdd import receptor_to_pdbqt, dock_one
    sampler = Sampler(args.ckpt)

    # Receptor → pdbqt + reference-ligand dock (for baseline)
    receptor_pdbqt = receptor_to_pdbqt(rec["receptor_pdb"], rec_pdbqt_dir)
    print(f"    docking reference ligand for baseline ...")
    ref_vina = float(dock_one({
        "smi": rec["ligand_smiles"], "receptor_pdbqt": receptor_pdbqt,
        "box_center": rec["ligand_center"], "work_dir": dock_work,
        "vina_binary": args.vina_binary.strip(),
        "exhaustiveness": args.final_exhaustiveness,
        "timeout_s": args.vina_timeout_s,
    }))
    if ref_vina >= 99: ref_vina = 0.0
    print(f"    ref_vina = {ref_vina:.2f}")

    # Score fn
    if args.score_mode == "props":
        score_fn = PropsScore()
    else:
        score_fn = VinaScore(
            receptor_pdbqt=receptor_pdbqt,
            ligand_center=rec["ligand_center"],
            work_dir=dock_work, vina_binary=args.vina_binary.strip(),
            n_procs=args.n_procs, exh=args.exhaustiveness,
            timeout_s=args.vina_timeout_s, ref_vina=ref_vina,
        )

    efo = EFO(
        sampler, rec, score_fn=score_fn,
        qed_cond=args.qed_cond, sa_cond_raw=args.sa_cond_raw,
        mask_frac_lo=args.mask_frac_lo, mask_frac_hi=args.mask_frac_hi,
        softmax_temp=args.softmax_temp, randomness=args.randomness,
        min_add_len=args.min_add_len, seed=args.seed,
    )
    t0 = time.time()
    pool = efo.run(
        n_iter=args.n_iter, n_seed=args.n_seed, top_k=args.top_k,
        n_children_per_parent=args.n_children_per_parent,
        mutate_batch=args.mutate_batch, score_batch=args.score_batch,
    )
    wall = time.time() - t0

    # Final Vina evaluation on top-final_top_dock
    top_smi = [s for s, _ in pool[:args.final_top_dock]]
    print(f"\n==> final Vina eval on top-{len(top_smi)} (exh={args.final_exhaustiveness}) ...")
    from post_train_ppo_sbdd_v1full import dock_batch_parallel
    from tdc import Oracle
    qed_o = Oracle("qed"); sa_o = Oracle("sa")
    final_vinas = dock_batch_parallel(
        top_smi, receptor_pdbqt, rec["ligand_center"], dock_work,
        args.vina_binary.strip(), args.n_procs,
        args.final_exhaustiveness, args.vina_timeout_s,
    )
    final_qeds = np.asarray(qed_o(top_smi), dtype=np.float32)
    final_sas_raw = np.asarray(sa_o(top_smi), dtype=np.float32)
    final_sas_norm = (10.0 - final_sas_raw) / 9.0

    csv_path = os.path.join(args.out_dir, f"{tag}__efo_top{len(top_smi)}.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rank", "smiles", "efo_score", "vina", "ref_vina",
                     "qed", "sa_raw", "sa_norm"])
        for i, (smi, score) in enumerate(pool[:args.final_top_dock]):
            w.writerow([i, smi, f"{score:.4f}",
                         f"{final_vinas[i]:.4f}", f"{ref_vina:.4f}",
                         f"{final_qeds[i]:.4f}", f"{final_sas_raw[i]:.4f}",
                         f"{final_sas_norm[i]:.4f}"])
    print(f"==> wrote {csv_path}")

    # Summary
    valid_v = final_vinas[final_vinas < 99]
    summary = {
        "pocket_key": rec["key"], "pocket_idx": args.pocket_idx,
        "ref_vina": ref_vina, "n_top": len(top_smi),
        "wall_clock_s": wall,
        "mean_vina": float(valid_v.mean()) if valid_v.size else None,
        "mean_qed": float(final_qeds.mean()),
        "mean_sa_norm": float(final_sas_norm.mean()),
        "high_affinity_frac": float(
            sum(1 for v in final_vinas if v < 99 and v <= ref_vina) / max(len(top_smi), 1)),
        "success_rate": float(sum(
            1 for v, q, sn in zip(final_vinas, final_qeds, final_sas_norm)
            if v < 99 and v < -8.18 and q > 0.25 and sn > 0.59
        ) / max(len(top_smi), 1)),
        "progress": efo.progress, "csv": csv_path,
    }
    with open(os.path.join(args.out_dir, f"{tag}__efo_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n==> {tag}: vina={summary['mean_vina']}  "
          f"HA={summary['high_affinity_frac']*100:.0f}%  "
          f"SR={summary['success_rate']*100:.0f}%  wall={wall/60:.1f}m")


if __name__ == "__main__":
    main()
