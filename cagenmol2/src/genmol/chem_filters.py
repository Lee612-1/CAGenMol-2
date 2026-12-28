"""Generation-time medicinal-chemistry filtering for CAGenMolv2.

A medicinal chemist flagged two problems in the delivered candidates: hydrazine
(N-N) motifs were grossly over-represented (up to ~39% of molecules for 6GFZ) and
there was no drug-likeness / synthesizability / toxicophore constraint anywhere in
the *generation* path — the only gate was a lenient post-hoc SA<=4.5, and SAscore
rates hydrazides as "easy" so it never caught them.

This module is the reusable fix. `MedChemFilter` combines:
  * a hard SMARTS blacklist (hydrazine/hydrazide/hydrazone + a curated reactive /
    toxicophore set) — this is what eliminates the N-N artifact outright;
  * RDKit's PAINS (A/B/C) + Brenk + NIH `FilterCatalog`;
  * property gates (QED, SAscore, Lipinski/Veber).

It is deliberately RDKit-only in the hot path (SAscore is a lazy, cached import) so
it can run on every generated batch inside `Sampler.generate` without dragging in
torch/TDC model loads. Wire it in via the `mol_filter` argument on `Sampler`, and
into the EFO / DiverseEFO seed+mutate loops so the optimizer explores clean
chemistry rather than only pruning the delivered tail.

Import rdkit before torch in any entrypoint that also uses the generator
(see memory `rdkit_preload_order`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, QED, rdMolDescriptors
from rdkit.Chem import FilterCatalog
from rdkit.Chem.FilterCatalog import FilterCatalogParams


# --- hard structural blacklist ------------------------------------------------
# SMARTS -> human-readable reason. The N-N group at the top is the direct cause of
# the over-represented hydrazine/hydrazide/hydrazone chemistry; the rest is a
# conservative reactive/toxicophore set that has no place in a de-novo drug-like
# library. Keep this list editable — `MedChemFilter(extra_smarts=...)` extends it.
_DEFAULT_BLACKLIST: Dict[str, str] = {
    # --- the reported artifact ---
    "[NX3;!$(N=*);!$(N-[#6]=[OX1])]-[NX3;!$(N=*)]": "hydrazine (N-N single bond)",
    "[NX3][NX3]C(=O)": "hydrazide",
    "[CX3]=[NX2][NX3]": "hydrazone (C=N-N)",
    "[#6]=[NX2]-[NX3]": "hydrazone/azine",
    "[NX2]=[NX2]": "azo / diazene",
    "[NX3+]=[NX2-]=[NX1]": "azide",
    "[$([NX1-]=[NX2+]=[NX1-]),$([NX1]#[NX2+]-[NX1-])]": "azide",
    # --- reactive / unstable / toxicophore groups ---
    "[CX3](=O)[F,Cl,Br,I]": "acyl halide",
    "[CX3H1](=O)[#6]": "aldehyde",
    "[SX2][SX2]": "disulfide",
    "[OX2][OX2]": "peroxide",
    "C1[O;R1]1": "epoxide",
    "[N;R0]=[N;R0]": "acyclic azo",
    "[NX3][NX3][NX3]": "triazane",
    "[CX3]=[CX3][CX3]=[OX1]": "Michael acceptor (enone)",
    "[SX4](=O)(=O)[F,Cl,Br,I]": "sulfonyl halide",
    "[NX3][CX3](=[OX1])[OX2][NX3]": "acyl-hydrazide/carbazate",
    "[#6][NX2]=[OX1]": "nitroso",
    "[$([NX3](=O)=O),$([NX3+](=O)[O-])][#6]": "nitro-aliphatic",
    "[CX3](=[OX1])[CX3](=[OX1])": "1,2-dicarbonyl",
    "[PX4](=O)([OX2H1,OX1-])([OX2H1,OX1-])": "phosphonic acid",
    "[SX2H]": "thiol",
    "[CX4]([F,Cl,Br,I])[F,Cl,Br,I]": "gem-dihalide",
    "[c,C][Se,se,Te,te]": "selenium/tellurium",
}


@dataclass
class FilterResult:
    """Outcome for a single molecule."""
    smiles: str
    passed: bool
    reasons: List[str] = field(default_factory=list)      # why it FAILED (empty if passed)
    flags: Dict[str, bool] = field(default_factory=dict)  # per-category, for UI display
    props: Dict[str, float] = field(default_factory=dict)  # mw/logp/qed/sa/... when computed


@dataclass
class MedChemConfig:
    """Filter toggles + thresholds. All gates independently switchable."""
    use_blacklist: bool = True
    use_pains: bool = True
    use_brenk: bool = True
    use_nih: bool = False
    qed_min: Optional[float] = 0.3          # None disables
    sa_max: Optional[float] = 5.0           # raw 1(easy)-10(hard); None disables
    # Lipinski / Veber drug-likeness (soft, all optional; None disables that bound)
    mw_max: Optional[float] = 600.0
    logp_max: Optional[float] = 5.5
    hbd_max: Optional[int] = 5
    hba_max: Optional[int] = 10
    tpsa_max: Optional[float] = 140.0
    rotb_max: Optional[int] = 10
    max_ro5_violations: int = 1             # allow up to N Lipinski violations before rejecting


# lazy, cached SAscore (RDKit Contrib) so the hot path never imports torch/TDC.
_sascorer = None
_sascorer_missing = False


def _sa_score(mol) -> Optional[float]:
    global _sascorer, _sascorer_missing
    if _sascorer_missing:
        return None
    if _sascorer is None:
        try:
            from rdkit.Chem import RDConfig  # noqa
            import os, sys
            sa_path = os.path.join(RDConfig.RDContribDir, "SA_Score")
            if sa_path not in sys.path:
                sys.path.append(sa_path)
            import sascorer  # type: ignore
            _sascorer = sascorer
        except Exception:
            _sascorer_missing = True
            return None
    try:
        return float(_sascorer.calculateScore(mol))
    except Exception:
        return None


class MedChemFilter:
    """Reusable medicinal-chemistry filter.

    Usage:
        f = MedChemFilter()                       # sensible defaults
        f.passes("c1ccccc1NNC(=O)C")              # -> False (hydrazide)
        kept = f.filter(list_of_smiles)           # keep only passing SMILES
        rows = f.annotate(list_of_smiles)         # per-mol FilterResult for the UI
    """

    def __init__(self, config: Optional[MedChemConfig] = None,
                 extra_smarts: Optional[Dict[str, str]] = None,
                 disable_smarts_reasons: Sequence[str] = ()):
        self.cfg = config or MedChemConfig()
        # compile the SMARTS blacklist
        bl = dict(_DEFAULT_BLACKLIST)
        if extra_smarts:
            bl.update(extra_smarts)
        self._smarts: List[Tuple[object, str]] = []
        for smarts, reason in bl.items():
            if reason in disable_smarts_reasons:
                continue
            patt = Chem.MolFromSmarts(smarts)
            if patt is not None:
                self._smarts.append((patt, reason))
        # build the FilterCatalog (PAINS/Brenk/NIH) once
        params = FilterCatalogParams()
        if self.cfg.use_pains:
            for cat in ("PAINS_A", "PAINS_B", "PAINS_C"):
                params.AddCatalog(getattr(FilterCatalogParams.FilterCatalogs, cat))
        if self.cfg.use_brenk:
            params.AddCatalog(FilterCatalogParams.FilterCatalogs.BRENK)
        if self.cfg.use_nih:
            params.AddCatalog(FilterCatalogParams.FilterCatalogs.NIH)
        self._catalog = FilterCatalog.FilterCatalog(params)

    # -- core ------------------------------------------------------------------
    def check(self, smiles: str, compute_props: bool = True) -> FilterResult:
        """Full evaluation of one SMILES. Fail-open on unparseable input
        (upstream generation already drops RDKit-invalid molecules)."""
        res = FilterResult(smiles=smiles, passed=True)
        mol = Chem.MolFromSmiles(smiles) if smiles else None
        if mol is None:
            res.passed = False
            res.reasons.append("invalid SMILES")
            return res

        # 1. hard SMARTS blacklist
        if self.cfg.use_blacklist:
            hits = [reason for patt, reason in self._smarts if mol.HasSubstructMatch(patt)]
            res.flags["blacklist"] = bool(hits)
            if hits:
                res.passed = False
                res.reasons.extend(sorted(set(hits)))

        # 2. PAINS / Brenk / NIH
        if self._catalog.GetNumEntries():
            entry = self._catalog.GetFirstMatch(mol)
            hit = entry is not None
            res.flags["pains_brenk"] = hit
            if hit:
                res.passed = False
                res.reasons.append(f"structural alert: {entry.GetDescription()}")

        if compute_props:
            self._apply_property_gates(mol, res)
        return res

    def _apply_property_gates(self, mol, res: FilterResult) -> None:
        c = self.cfg
        mw = Descriptors.MolWt(mol)
        logp = Crippen.MolLogP(mol)
        hbd = rdMolDescriptors.CalcNumHBD(mol)
        hba = rdMolDescriptors.CalcNumHBA(mol)
        tpsa = rdMolDescriptors.CalcTPSA(mol)
        rotb = rdMolDescriptors.CalcNumRotatableBonds(mol)
        qed = QED.qed(mol)
        sa = _sa_score(mol)
        res.props.update(dict(mw=mw, logp=logp, hbd=hbd, hba=hba, tpsa=tpsa,
                              rotb=rotb, qed=qed))
        if sa is not None:
            res.props["sa"] = sa

        if c.qed_min is not None and qed < c.qed_min:
            res.passed = False
            res.reasons.append(f"QED {qed:.2f} < {c.qed_min}")
        if c.sa_max is not None and sa is not None and sa > c.sa_max:
            res.passed = False
            res.reasons.append(f"SA {sa:.2f} > {c.sa_max}")

        # Lipinski Ro5: count violations, allow up to max_ro5_violations
        ro5 = 0
        if mw > 500: ro5 += 1
        if logp > 5: ro5 += 1
        if hbd > 5: ro5 += 1
        if hba > 10: ro5 += 1
        if ro5 > c.max_ro5_violations:
            res.passed = False
            res.reasons.append(f"Lipinski violations {ro5} > {c.max_ro5_violations}")
        res.flags["ro5_ok"] = ro5 <= c.max_ro5_violations

        # hard property ceilings (Veber-ish), each optional
        for val, cap, name in ((mw, c.mw_max, "MW"), (logp, c.logp_max, "logP"),
                               (hbd, c.hbd_max, "HBD"), (hba, c.hba_max, "HBA"),
                               (tpsa, c.tpsa_max, "TPSA"), (rotb, c.rotb_max, "RotB")):
            if cap is not None and val > cap:
                res.passed = False
                res.reasons.append(f"{name} {val:.0f} > {cap}")

    # -- convenience -----------------------------------------------------------
    def passes(self, smiles: str, compute_props: bool = True) -> bool:
        return self.check(smiles, compute_props=compute_props).passed

    def filter(self, smiles_list: Sequence[str], compute_props: bool = True) -> List[str]:
        """Return only the passing SMILES (order preserved)."""
        return [s for s in smiles_list
                if s and self.check(s, compute_props=compute_props).passed]

    def annotate(self, smiles_list: Sequence[str],
                 compute_props: bool = True) -> List[FilterResult]:
        """Per-molecule FilterResult for UI display (flags + reasons + props)."""
        return [self.check(s, compute_props=compute_props) for s in smiles_list]


# a cheap, structure-only default for the generation hot path (no property calc):
def structural_filter() -> MedChemFilter:
    """Blacklist + PAINS/Brenk only, no property gates — fastest, for the inner
    generation/EFO loop where property gating happens later at delivery."""
    return MedChemFilter(MedChemConfig(qed_min=None, sa_max=None, mw_max=None,
                                       logp_max=None, hbd_max=None, hba_max=None,
                                       tpsa_max=None, rotb_max=None,
                                       max_ro5_violations=99))
