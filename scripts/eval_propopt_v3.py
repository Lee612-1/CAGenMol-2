"""Property optimisation v3 --- target-conditioned token-saliency editing.

Idea (user's design). Embed the target property value into the wrapped
sequence together with the molecule to be edited. The model tells us,
per token, which tokens conflict with the target, and we mask exactly
the region it flags and let the model rewrite it under the target.

Saliency signal. For each molecule-token position i we mask ONLY that
position and read the model's log-prob of the original token under two
prefixes:
    lp_tgt(i) = log p_theta(x_i = tok_i | rest, TARGET)
    lp_unc(i) = log p_theta(x_i = tok_i | rest, UNCONDITIONAL)
The contrastive saliency
    s_i = lp_unc(i) - lp_tgt(i)
is large exactly when conditioning on the target makes the current token
LESS likely than it was unconditionally --- i.e. the target "wants" this
token changed. This isolates the target's effect from tokens that are
merely locally unusual.

Where v2 (AdaFO / AdaFO-D) masked a RANDOM contiguous span, we mask the
contiguous span with MAXIMUM total saliency: a sliding window over the
safe region, pick the window the model flags hardest. This keeps edits
local (one SAFE fragment -> scaffold preserved) while spending every
mutation on the region that actually conflicts with the target. The rest
of the search --- pool, MMR diversity, confidence-scaled mask fraction,
greedy accept on -|pred-target|/sigma + sim_bonus*Tanimoto --- is reused
verbatim from v2 so the comparison isolates the masking policy.

Method name in the paper: AdaFO-S (saliency-guided variant of AdaFO).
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

REPO = "/home/lyt/cagenmolv2/CAGenMolv2"
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "scripts"))

import eval_propopt_v2 as V2   # reuse engine: PropOptEFO/_score/_mmr_topk/_eval_pair/etc.

DIST_STD = V2.DIST_STD


# ============================================================
# Saliency-guided EFO: v2's pool search, saliency-chosen span
# ============================================================

class SaliencyEFO(V2.PropOptEFO):
    """v2 PropOptEFO with the random contiguous span replaced by the
    contiguous span of maximum contrastive target-saliency.

    Reuses v2's __init__, _score, _mask_frac_for_parent and run() as-is.
    Only the mask-position policy inside _mutate is overridden.
    """

    def __init__(self, *a, contrastive=True, sal_temp=1.0, **kw):
        super().__init__(*a, **kw)
        self.contrastive = bool(contrastive)
        self.sal_temp = float(sal_temp)      # >0: jitter window pick per child
        self._sal_cache: Dict[str, Tuple] = {}

    # ---- target / uncond prefixes for a batch of size B ----
    def _prefixes(self, B):
        from genmol.mixed_sequence import NUM_SCALARS, SCALAR_KEYS
        model = self.sampler.model
        device = model.device
        props = torch.zeros(B, NUM_SCALARS, device=device)
        pmask = torch.zeros(B, NUM_SCALARS, device=device)
        if self.prop in SCALAR_KEYS:
            j = SCALAR_KEYS.index(self.prop)
            props[:, j] = self.target
            pmask[:, j] = 1.0
        has_pocket = torch.zeros(B, dtype=torch.bool, device=device)
        p_emb = torch.zeros(B, model.pocket_dim, device=device)
        pc_t, sc_t = model.build_prefix(props, pmask, has_pocket, p_emb)
        pc_u, sc_u, hp_u = self.sampler._build_uncond_prefix(B, "molonly")
        return (pc_t, sc_t, has_pocket), (pc_u, sc_u, hp_u)

    @torch.no_grad()
    def _saliency(self, smi: str):
        """Return (ids_row, attn_row, safe_positions, saliency[np]).
        Cached per SMILES. Saliency high => target wants token changed."""
        if smi in self._sal_cache:
            return self._sal_cache[smi]
        from genmol.mixed_sequence import PREFIX_LEN_MOLONLY, SUFFIX_LEN
        model = self.sampler.model
        device = model.device
        ids, attn = self.sampler._tokenize_and_wrap([smi], layout="molonly",
                                                    is_safe=False)
        ids = ids.to(device); attn = attn.to(device)
        L_valid = int(attn[0].sum().item())
        pos = list(range(PREFIX_LEN_MOLONLY, L_valid - SUFFIX_LEN))
        n = len(pos)
        if n == 0:
            out = (ids[0], attn[0], [], np.zeros(0, dtype=np.float32))
            self._sal_cache[smi] = out
            return out
        rep = ids[0:1].expand(n, -1).clone()
        rep_attn = attn[0:1].expand(n, -1).clone()
        idx = torch.arange(n, device=device)
        pos_t = torch.tensor(pos, device=device)
        orig = ids[0, pos_t]
        rep[idx, pos_t] = model.mask_index
        (pc_t, sc_t, hp_t), (pc_u, sc_u, hp_u) = self._prefixes(n)
        lg_t = model(rep, rep_attn, pocket_cond=pc_t, scalar_cond=sc_t,
                     has_pocket=hp_t)
        lp_t = torch.log_softmax(lg_t.float(), -1)[idx, pos_t, orig]
        if self.contrastive:
            lg_u = model(rep, rep_attn, pocket_cond=pc_u, scalar_cond=sc_u,
                         has_pocket=hp_u)
            lp_u = torch.log_softmax(lg_u.float(), -1)[idx, pos_t, orig]
            sal = (lp_u - lp_t)
        else:
            sal = -lp_t
        out = (ids[0].clone(), attn[0].clone(), pos,
               sal.detach().cpu().numpy())
        self._sal_cache[smi] = out
        return out

    def _best_window(self, pos, sal, ml, child_i):
        """Contiguous window of width ml over safe positions maximising
        summed saliency. child_i>0 adds bounded jitter so siblings from
        the same parent explore neighbouring windows (diversity)."""
        n = len(pos)
        ml = max(1, min(ml, n))
        # prefix sums of saliency over the ordered safe positions
        csum = np.concatenate([[0.0], np.cumsum(sal)])
        wsum = csum[ml:] + 0.0 - csum[:n - ml + 1]   # window sums, len n-ml+1
        if self.sal_temp > 0 and child_i > 0:
            # softmax-sample a start; siblings diversify around the peak
            w = wsum / (self.sal_temp * (np.std(wsum) + 1e-6))
            w = w - w.max()
            p = np.exp(w); p = p / p.sum()
            start = int(self.rng.choices(range(len(p)), weights=p)[0])
        else:
            start = int(np.argmax(wsum))
        return pos[start], ml    # (absolute start position, length)

    @torch.no_grad()
    def _mutate(self, parents: List[str], mask_fracs: List[float]) -> List[str]:
        from genmol.mixed_sequence import (PREFIX_LEN_MOLONLY, SUFFIX_LEN,
                                            NUM_SCALARS, SCALAR_KEYS)
        sampler = self.sampler; model = sampler.model; device = model.device
        B = len(parents)
        if B == 0:
            return []
        input_ids, attn = sampler._tokenize_and_wrap(
            parents, layout="molonly", is_safe=False)
        input_ids = input_ids.to(device); attn = attn.to(device)
        # per-parent counter for sibling jitter
        seen_count: Dict[str, int] = {}
        for b in range(B):
            L_valid = int(attn[b].sum().item())
            safe_start = PREFIX_LEN_MOLONLY
            safe_end = L_valid - SUFFIX_LEN
            safe_len = safe_end - safe_start
            if safe_len < 4:
                continue
            frac = mask_fracs[b]
            ml = max(1, int(round(safe_len * frac)))
            ml = min(ml, safe_len - 1)
            _, _, pos, sal = self._saliency(parents[b])
            ci = seen_count.get(parents[b], 0); seen_count[parents[b]] = ci + 1
            if len(pos) == 0:
                s = self.rng.randint(safe_start, safe_end - ml)
            else:
                s, ml = self._best_window(pos, sal, ml, ci)
            input_ids[b, s:s + ml] = model.mask_index

        props = torch.zeros(B, NUM_SCALARS, device=device)
        pmask = torch.zeros(B, NUM_SCALARS, device=device)
        if self.prop in SCALAR_KEYS:
            i = SCALAR_KEYS.index(self.prop)
            props[:, i] = self.target
            pmask[:, i] = 1.0
        has_pocket = torch.zeros(B, dtype=torch.bool, device=device)
        p_emb = torch.zeros(B, model.pocket_dim, device=device)
        pocket_cond, scalar_cond = model.build_prefix(
            props, pmask, has_pocket, p_emb)
        samples = sampler.generate(
            input_ids, layout="molonly",
            softmax_temp=self.softmax_temp, randomness=self.randomness,
            pocket_cond=pocket_cond, scalar_cond=scalar_cond,
            has_pocket=has_pocket, cfg_scale=1.0)
        return [s for s in samples if s]


# ============================================================
# Harness (mirrors eval_propopt_v2.main structure)
# ============================================================

def _run_config(sampler, seeds, prop, direction, delta, args, method):
    sign = 1.0 if direction == "up" else -1.0
    rows = []
    for i, s0 in enumerate(seeds):
        p0 = V2._rdkit_prop(s0, prop)
        if p0 is None:
            rows.append({"seed_i": i, "seed": s0, "final": "", "valid": 0,
                         "config": f"{prop}_{direction}_d{delta:.1f}",
                         "method": method})
            continue
        target = p0 + sign * delta * DIST_STD[prop]
        if method == "base":
            final = s0
        elif method in ("saliency", "saliency_noctr"):
            ed = SaliencyEFO(
                sampler, prop, target, s0,
                mask_lo=args.mask_frac_lo, mask_hi=args.mask_frac_hi,
                softmax_temp=args.softmax_temp, randomness=args.randomness,
                confidence_guided=True, sim_bonus=args.sim_bonus,
                contrastive=(method == "saliency"),
                sal_temp=args.sal_temp, seed=args.seed + i)
            final, _ = ed.run(args.n_iter, args.n_children, top_k=args.top_k)
            final = final[0] if isinstance(final, tuple) else final
        elif method == "random":   # v2 baseline through the same harness
            ed = V2.PropOptEFO(
                sampler, prop, target, s0,
                mask_lo=args.mask_frac_lo, mask_hi=args.mask_frac_hi,
                softmax_temp=args.softmax_temp, randomness=args.randomness,
                confidence_guided=True, sim_bonus=args.sim_bonus,
                seed=args.seed + i)
            best = ed.run(args.n_iter, args.n_children, top_k=args.top_k)
            final = best[0]
        else:
            raise ValueError(method)
        row = V2._eval_pair(s0, final, prop, direction, delta,
                            sim_min=args.sim_min)
        row.update({"seed_i": i, "config": f"{prop}_{direction}_d{delta:.1f}",
                    "method": method})
        rows.append(row)
        if (i + 1) % max(1, len(seeds) // 4) == 0:
            print(f"    [{method:>14s} {prop}_{direction}_d{delta:.1f}] "
                  f"{i+1}/{len(seeds)}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(REPO, "..",
                    "cagenmol_upload_files/100000.ckpt"))
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--n_seeds", type=int, default=100)
    ap.add_argument("--props", nargs="+", default=["qed", "sa", "logp"])
    ap.add_argument("--directions", nargs="+", default=["up", "down"])
    ap.add_argument("--deltas", nargs="+", type=float, default=[0.5, 1.0])
    ap.add_argument("--methods", nargs="+", default=["base", "saliency"])
    ap.add_argument("--n_iter", type=int, default=3)
    ap.add_argument("--n_children", type=int, default=4)
    ap.add_argument("--top_k", type=int, default=8)
    ap.add_argument("--mask_frac_lo", type=float, default=0.10)
    ap.add_argument("--mask_frac_hi", type=float, default=0.50)
    ap.add_argument("--sim_bonus", type=float, default=0.5)
    ap.add_argument("--sal_temp", type=float, default=1.0)
    ap.add_argument("--softmax_temp", type=float, default=0.5)
    ap.add_argument("--randomness", type=float, default=0.5)
    ap.add_argument("--sim_min", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seed_json", default=None)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    from genmol.sampler import Sampler
    print(f"==> loading Sampler({args.ckpt})")
    sampler = Sampler(args.ckpt)

    if args.seed_json and os.path.exists(args.seed_json):
        seeds = json.load(open(args.seed_json))[: args.n_seeds]
    else:
        print(f"==> generating {args.n_seeds} de-novo seeds")
        seeds = V2._de_novo_seeds(sampler, args.n_seeds,
                                  args.softmax_temp, args.randomness, 40)
    with open(os.path.join(args.out_dir, "seed_smiles.json"), "w") as f:
        json.dump(seeds, f, indent=2)
    print(f"==> {len(seeds)} seeds")

    all_rows = []
    summary = {}
    for prop in args.props:
        for direction in args.directions:
            for delta in args.deltas:
                cfg = f"{prop}_{direction}_d{delta:.1f}"
                summary[cfg] = {}
                print(f"\n=== {cfg} ===")
                for method in args.methods:
                    t0 = time.time()
                    rows = _run_config(sampler, seeds, prop, direction, delta,
                                       args, method)
                    all_rows.extend(rows)
                    agg = V2._aggregate(rows)
                    agg["wall_min"] = (time.time() - t0) / 60
                    summary[cfg][method] = agg
                    print(f"    -> {method}: SR_dir={agg.get('sr_dir_pct',0):.1f}% "
                          f"SR_dir+sim={agg.get('sr_dir_and_sim_pct',0):.1f}% "
                          f"Sim={agg.get('sim_mean',0):.2f} "
                          f"Scaf={agg.get('scaf_same_pct',0):.1f}% "
                          f"({agg['wall_min']:.1f}m)", flush=True)

    csv_path = os.path.join(args.out_dir, "per_mol.csv")
    if all_rows:
        keys = []
        for r in all_rows:
            for k in r:
                if k not in keys: keys.append(k)
        with open(csv_path, "w", newline="") as f:
            w = csvmod.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in all_rows: w.writerow(r)
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump({"summary": summary, "args": vars(args),
                   "dist_std": DIST_STD}, f, indent=2)

    def _mean(metric, method):
        vals = [summary[c][method].get(metric) for c in summary
                if method in summary[c]]
        vals = [v for v in vals if v is not None]
        return float(np.mean(vals)) if vals else 0.0
    print("\n=== cross-config means ===")
    for method in args.methods:
        print(f"  {method:>14s}: SR_dir+sim={_mean('sr_dir_and_sim_pct',method):.1f}% "
              f"Sim={_mean('sim_mean',method):.2f} "
              f"Scaf={_mean('scaf_same_pct',method):.1f}%")
    print(f"\n==> {csv_path}")
    print(f"==> {os.path.join(args.out_dir,'summary.json')}")


if __name__ == "__main__":
    main()
