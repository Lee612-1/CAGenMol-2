"""Diversity controls for the delivered candidate set (CAGenMolv2).

The medicinal chemist's second complaint was monotony: the delivered molecules
were dominated by a few connective motifs (amide 53-65%, sulfonamide/sulfonyl
26-40%). That bias is *structural* (the BRICS-sliced training corpus — see
`scripts/RECHEMISTRY_NOTE.md`), so it cannot be removed from the generated pool
without retraining. What we CAN do now is make sure the set the expert actually
*sees* is diverse: cap how many molecules of the delivered set share a dominant
functional class or Murcko scaffold, and prefer chemically dissimilar picks.

This module is a post-ranking selection layer. Given SMILES + a quality score
(higher = better, e.g. the docking consensus), `diversity_select` greedily takes
the best molecules subject to per-scaffold and per-functional-class quotas, with
a Tanimoto-MMR tie-breaker so near-duplicates don't all get in.

RDKit-only, no torch — safe to import anywhere. Import rdkit before torch in any
entrypoint that also loads the generator (memory `rdkit_preload_order`).
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs
from rdkit.Chem.Scaffolds import MurckoScaffold


# --- functional-class taxonomy ------------------------------------------------
# Ordered most-specific -> most-generic; a molecule is labeled by the FIRST class
# whose SMARTS it matches, so `sulfonamide` wins over the generic `sulfonyl`, and
# `amide` is only assigned when nothing more specific applies. This is what the
# per-class quota balances against, directly targeting the amide/sulfonamide
# dominance the chemist flagged.
_CLASS_SMARTS: List[Tuple[str, str]] = [
    ("urea",          "[NX3][CX3](=[OX1])[NX3]"),
    ("carbamate",     "[NX3][CX3](=[OX1])[OX2]"),
    ("sulfonamide",   "[SX4](=[OX1])(=[OX1])[NX3]"),
    ("sulfone",       "[#6][SX4](=[OX1])(=[OX1])[#6]"),
    ("sulfonyl",      "[SX4](=[OX1])(=[OX1])"),
    ("ester",         "[#6][CX3](=[OX1])[OX2][#6]"),
    ("amide",         "[NX3][CX3](=[OX1])[#6]"),
    ("amine",         "[NX3;!$(NC=O);!$(N=*);!$(N#*)]"),
    ("ether",         "[OD2]([#6])[#6]"),
    ("aromatic_het",  "[n,o,s]"),
]


def _compiled_classes():
    global _COMPILED
    try:
        return _COMPILED
    except NameError:
        pass
    _COMPILED = [(name, Chem.MolFromSmarts(sm)) for name, sm in _CLASS_SMARTS]
    return _COMPILED


def functional_class(mol_or_smiles) -> str:
    """Label a molecule by its dominant connective functional class.

    Returns the first matching class name from `_CLASS_SMARTS`, else 'carbocyclic'
    (no recognized heteroatom motif) or 'invalid'."""
    mol = (mol_or_smiles if isinstance(mol_or_smiles, Chem.Mol)
           else Chem.MolFromSmiles(mol_or_smiles) if mol_or_smiles else None)
    if mol is None:
        return "invalid"
    for name, patt in _compiled_classes():
        if patt is not None and mol.HasSubstructMatch(patt):
            return name
    return "carbocyclic"


def murcko_scaffold(mol_or_smiles) -> str:
    mol = (mol_or_smiles if isinstance(mol_or_smiles, Chem.Mol)
           else Chem.MolFromSmiles(mol_or_smiles) if mol_or_smiles else None)
    if mol is None:
        return ""
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
    except Exception:
        return ""


@dataclass
class DiversityConfig:
    """Delivery-time diversity quotas. Any bound = None disables it."""
    max_per_scaffold: Optional[int] = 3      # <=N molecules sharing a Murcko scaffold
    max_frac_per_class: Optional[float] = 0.35  # <=this fraction of the set per functional class
    mmr_lambda: float = 0.6                   # 1=pure score, 0=pure diversity tie-break
    fp_radius: int = 2
    fp_bits: int = 2048


def _fp(mol, cfg: DiversityConfig):
    return AllChem.GetMorganFingerprintAsBitVect(mol, cfg.fp_radius, cfg.fp_bits)


def diversity_select(
    smiles: Sequence[str],
    scores: Sequence[float],
    n: int,
    config: Optional[DiversityConfig] = None,
) -> List[int]:
    """Greedily select up to `n` indices maximizing quality while enforcing
    per-scaffold and per-functional-class quotas, with a Tanimoto-MMR tie-break.

    scores: higher = better (e.g. -consensus if consensus is an energy, or any
            quality where larger wins). Selection is over the *given* order-free
            set; the returned indices are into the input arrays.

    Quotas are applied as hard caps first; if the caps are too tight to reach `n`
    (small/monotonous pool), they are relaxed (scaffold cap, then class cap) so we
    still deliver `n` rather than starve — relaxation is reported via a warning
    print so the caller knows the pool, not the selector, was the limit.
    """
    cfg = config or DiversityConfig()
    idx_all = [i for i in range(len(smiles)) if smiles[i]]
    mols = {i: Chem.MolFromSmiles(smiles[i]) for i in idx_all}
    idx_all = [i for i in idx_all if mols[i] is not None]
    if not idx_all:
        return []
    n = min(n, len(idx_all))

    scaf = {i: murcko_scaffold(mols[i]) for i in idx_all}
    cls = {i: functional_class(mols[i]) for i in idx_all}
    fps = {i: _fp(mols[i], cfg) for i in idx_all}

    # min-max normalize scores to [0,1] so the MMR quality term is on the same
    # scale as Tanimoto similarity (also [0,1]); otherwise mmr_lambda is meaningless.
    lo = min(scores[i] for i in idx_all)
    hi = max(scores[i] for i in idx_all)
    span = (hi - lo) or 1.0
    norm = {i: (scores[i] - lo) / span for i in idx_all}

    def _run(max_scaf: Optional[int], max_cls_frac: Optional[float]) -> List[int]:
        selected: List[int] = []
        scaf_count: Dict[str, int] = defaultdict(int)
        cls_count: Dict[str, int] = defaultdict(int)
        max_cls = (int(max_cls_frac * n) if max_cls_frac is not None else None)
        max_cls = None if max_cls is None else max(max_cls, 1)
        remaining = set(idx_all)
        while len(selected) < n and remaining:
            best_i, best_val = None, None
            for i in remaining:
                if max_scaf is not None and scaf[i] and scaf_count[scaf[i]] >= max_scaf:
                    continue
                if max_cls is not None and cls_count[cls[i]] >= max_cls:
                    continue
                # MMR: quality minus similarity to already-selected
                if selected:
                    sim = max(DataStructs.TanimotoSimilarity(fps[i], fps[j])
                              for j in selected)
                else:
                    sim = 0.0
                val = cfg.mmr_lambda * norm[i] - (1 - cfg.mmr_lambda) * sim
                if best_val is None or val > best_val:
                    best_val, best_i = val, i
            if best_i is None:      # every remaining item is quota-blocked
                break
            selected.append(best_i)
            remaining.discard(best_i)
            if scaf[best_i]:
                scaf_count[scaf[best_i]] += 1
            cls_count[cls[best_i]] += 1
        return selected

    picked = _run(cfg.max_per_scaffold, cfg.max_frac_per_class)
    if len(picked) < n and cfg.max_per_scaffold is not None:
        print(f"    [diversity] scaffold cap {cfg.max_per_scaffold} too tight "
              f"({len(picked)}/{n}); relaxing scaffold cap")
        picked = _run(None, cfg.max_frac_per_class)
    if len(picked) < n and cfg.max_frac_per_class is not None:
        print(f"    [diversity] class cap {cfg.max_frac_per_class:.0%} too tight "
              f"({len(picked)}/{n}); relaxing class cap")
        picked = _run(None, None)
    return picked


def class_histogram(smiles: Sequence[str]) -> Dict[str, int]:
    """{functional_class: count} over a SMILES list — for reporting/QC."""
    h: Dict[str, int] = defaultdict(int)
    for s in smiles:
        h[functional_class(s)] += 1
    return dict(sorted(h.items(), key=lambda kv: -kv[1]))
