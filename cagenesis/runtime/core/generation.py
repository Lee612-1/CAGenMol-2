"""Generation engine — wraps `genmol.sampler.Sampler` for the demo (genmol env).

Responsibilities:
  * load the generator checkpoint once and reuse it across jobs (it is ~1.5 GB);
  * translate the API's fixed / range / unset property trichotomy into the
    `Sampler` conditioning calls (range = per-round uniform draw, the campaign's
    `DiverseEFO` idiom);
  * attach the medicinal-chemistry filter so every batch is clean;
  * oversample until `n_target` unique molecules are collected;
  * predict realized properties for the fast (no-docking) path.

rdkit/safe are imported before torch here (memory `rdkit_preload_order`); this is
the module that first pulls in the generator, so the guard lives at its top.
"""
from __future__ import annotations

# --- rdkit-before-torch guard (must precede any torch import) ---
from rdkit import Chem  # noqa: F401
import safe as _safe     # noqa: F401

import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import settings

sys.path.insert(0, str(settings.paths.src_dir))
from genmol.sampler import Sampler                       # noqa: E402
from genmol.chem_filters import MedChemFilter, structural_filter, MedChemConfig  # noqa: E402
from genmol.mixed_sequence import SCALAR_KEYS            # noqa: E402

# the 5 exposed real scalar slots (user_prop reserved/untrained -> never sent)
REAL_SLOTS = tuple(k for k in SCALAR_KEYS if k != "user_prop")


class ConditionSampler:
    """Yields a fresh `condition` dict per round from the fixed/range/unset spec.

    spec: {slot: {"mode": "fixed"|"range"|"unset", "value"|"lo"/"hi": ...}}
    Only keys in REAL_SLOTS are honored. Fixed -> constant; range -> per-round
    uniform draw; unset -> omitted (model uses its learned unk_emb)."""

    def __init__(self, spec: Dict[str, dict], seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.fixed: Dict[str, float] = {}
        self.ranges: Dict[str, Tuple[float, float]] = {}
        for slot, s in (spec or {}).items():
            if slot not in REAL_SLOTS:
                continue
            mode = s.get("mode", "unset")
            if mode == "fixed" and s.get("value") is not None:
                self.fixed[slot] = float(s["value"])
            elif mode == "range" and s.get("lo") is not None and s.get("hi") is not None:
                lo, hi = float(s["lo"]), float(s["hi"])
                self.ranges[slot] = (min(lo, hi), max(lo, hi))

    @property
    def any_condition(self) -> bool:
        return bool(self.fixed or self.ranges)

    def draw(self) -> Dict[str, float]:
        cond = dict(self.fixed)
        for slot, (lo, hi) in self.ranges.items():
            cond[slot] = float(self.rng.uniform(lo, hi))
        return cond


def build_filter(apply_medchem: bool, full_props: bool = False) -> Optional[MedChemFilter]:
    """structural (hot-loop) filter by default; full property-gated filter when
    the caller wants QED/SA/Lipinski enforced at generation time too."""
    if not apply_medchem:
        return None
    return MedChemFilter() if full_props else structural_filter()


class GenerationEngine:
    _sampler_cache: Dict[str, Sampler] = {}

    def __init__(self, ckpt: Optional[str] = None):
        self.ckpt = str(ckpt or settings.paths.generator_ckpt)

    def _sampler(self, mol_filter) -> Sampler:
        # cache one loaded model per checkpoint; swap the (cheap) filter per call
        s = GenerationEngine._sampler_cache.get(self.ckpt)
        if s is None:
            s = Sampler(self.ckpt, mol_filter=mol_filter)
            GenerationEngine._sampler_cache[self.ckpt] = s
        else:
            s.mol_filter = mol_filter
        return s

    def generate(
        self,
        *,
        pocket_record: Optional[dict] = None,
        properties: Optional[Dict[str, dict]] = None,
        n_target: int = 200,
        num_samples: int = 32,
        softmax_temp: float = 0.7,
        randomness: float = 0.6,
        top_p: float = 0.95,
        cfg_scale: float = 1.0,
        min_add_len: int = 40,
        apply_medchem_filter: bool = True,
        seed: int = 0,
        max_rounds: int = 80,
        progress_cb=None,
    ) -> List[str]:
        """Oversample until `n_target` unique filtered SMILES are collected."""
        mol_filter = build_filter(apply_medchem_filter)
        sampler = self._sampler(mol_filter)
        cond_sampler = ConditionSampler(properties or {}, seed=seed)

        pocket_kwargs = {}
        if pocket_record is not None:
            pocket_kwargs = dict(
                pocket_emb=pocket_record["pocket_emb"],
                pocket_atoms_h=pocket_record["pocket_atoms_h"],
                pocket_atoms_mask=np.ones(
                    pocket_record["pocket_atoms_h"].shape[0], dtype=bool),
            )

        collected: List[str] = []
        seen = set()
        rounds = 0
        while len(collected) < n_target and rounds < max_rounds:
            rounds += 1
            cond = cond_sampler.draw()
            batch = min(num_samples, max(n_target - len(collected), 8))
            if pocket_record is not None:
                samples = sampler.pocket_conditional_generation(
                    condition=cond or None, num_samples=batch,
                    softmax_temp=softmax_temp, randomness=randomness,
                    min_add_len=min_add_len, cfg_scale=cfg_scale, top_p=top_p,
                    **pocket_kwargs)
            elif cond:
                samples = sampler.conditional_generation(
                    condition=cond, num_samples=batch,
                    softmax_temp=softmax_temp, randomness=randomness,
                    min_add_len=min_add_len, cfg_scale=cfg_scale, top_p=top_p)
            else:
                samples = sampler.de_novo_generation(
                    num_samples=batch, softmax_temp=softmax_temp,
                    randomness=randomness, min_add_len=min_add_len,
                    cfg_scale=cfg_scale, top_p=top_p)
            for s in samples:
                if s and s not in seen:
                    seen.add(s)
                    collected.append(s)
                    if len(collected) >= n_target:
                        break
            if progress_cb:
                progress_cb(len(collected), n_target, rounds)
        return collected[:n_target]

    def predict_properties(self, smiles: Sequence[str]) -> Dict[str, List[float]]:
        """Realized-property estimate from the model's own head (fast, no docking)."""
        sampler = self._sampler(None)
        if not smiles:
            return {k: [] for k in REAL_SLOTS}
        return sampler.predict_continuous(list(smiles))
