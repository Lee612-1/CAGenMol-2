"""Cheminformatics primitives: standardization, scaffolds, medchem hygiene, diversity, SAFE alignment."""
from __future__ import annotations

import itertools
import os
import re
import sys
import threading
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Crippen, Descriptors, FilterCatalog, QED as RDQED, rdMolDescriptors
try:
    from rdkit.Chem import rdFingerprintGenerator
except Exception:
    rdFingerprintGenerator = None
from rdkit.Chem.FilterCatalog import FilterCatalogParams
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

# Lazy-loaded RDKit Contrib SA_Score
_SASCORER = None
_SASCORER_TRIED = False

# Reactive / toxicophore SMARTS blacklist (aligned with CAGenMol-2 chem_filters.py)
_REACTIVE_BLACKLIST: Dict[str, str] = {
    "[NX3;!$(N=*);!$(N-[#6]=[OX1])]-[NX3;!$(N=*)]": "hydrazine",
    "[NX3][NX3]C(=O)": "hydrazide",
    "[#6]=[NX2]-[NX3]": "hydrazone_azine",
    "[NX2]=[NX2]": "azo_diazene",
    "[NX3+]=[NX2-]=[NX1]": "azide",
    "[CX3](=O)[F,Cl,Br,I]": "acyl_halide",
    "[CX3H1](=O)[#6]": "aldehyde",
    "[SX2][SX2]": "disulfide",
    "[OX2][OX2]": "peroxide",
    "C1[O;R1]1": "epoxide",
    "[CX3]=[CX3][CX3]=[OX1]": "michael_enone",
    "[SX4](=O)(=O)[F,Cl,Br,I]": "sulfonyl_halide",
    "[#6][NX2]=[OX1]": "nitroso",
    "[$([NX3](=O)=O),$([NX3+](=O)[O-])][#6]": "nitro",
    "[CX3](=[OX1])[CX3](=[OX1])": "1_2_dicarbonyl",
    "[SX2H]": "thiol",
    "[CX4]([F,Cl,Br,I])[F,Cl,Br,I]": "gem_dihalide",
}

_INIT_LOCK = threading.Lock()
_COMPILED_BLACKLIST: Optional[List[Tuple[Chem.Mol, str]]] = None
_PAINS_CATALOG: Optional[FilterCatalog.FilterCatalog] = None
_BRENK_CATALOG: Optional[FilterCatalog.FilterCatalog] = None
_LFC = rdMolStandardize.LargestFragmentChooser()
_UNCH = rdMolStandardize.Uncharger()


def _get_sascorer():
    global _SASCORER, _SASCORER_TRIED
    if not _SASCORER_TRIED:
        with _INIT_LOCK:
            if not _SASCORER_TRIED:
                mod = None
                try:
                    from rdkit.Chem import RDConfig
                    sa_dir = os.path.join(RDConfig.RDContribDir, "SA_Score")
                    if sa_dir not in sys.path:
                        sys.path.append(sa_dir)
                    import sascorer  # type: ignore
                    mod = sascorer
                except Exception:
                    mod = None
                _SASCORER = mod
                _SASCORER_TRIED = True
    return _SASCORER


def _get_filters():
    global _COMPILED_BLACKLIST, _PAINS_CATALOG, _BRENK_CATALOG
    if _BRENK_CATALOG is None:
        with _INIT_LOCK:
            if _BRENK_CATALOG is None:
                bl: List[Tuple[Chem.Mol, str]] = []
                for sma, name in _REACTIVE_BLACKLIST.items():
                    p = Chem.MolFromSmarts(sma)
                    if p is not None:
                        bl.append((p, name))
                p_params = FilterCatalogParams()
                for cat in ("PAINS_A", "PAINS_B", "PAINS_C"):
                    p_params.AddCatalog(getattr(FilterCatalogParams.FilterCatalogs, cat))
                p_cat = FilterCatalog.FilterCatalog(p_params)
                b_params = FilterCatalogParams()
                b_params.AddCatalog(FilterCatalogParams.FilterCatalogs.BRENK)
                b_cat = FilterCatalog.FilterCatalog(b_params)
                _COMPILED_BLACKLIST = bl
                _PAINS_CATALOG = p_cat
                _BRENK_CATALOG = b_cat
    return _COMPILED_BLACKLIST, _PAINS_CATALOG, _BRENK_CATALOG


def canonicalize(smiles: str, largest_frag: bool = False, uncharge: bool = False) -> Optional[str]:
    """Return canonical isomeric SMILES with atom-map numbers cleared, or None if invalid/disconnected."""
    if not smiles or not isinstance(smiles, str):
        return None
    s = smiles.strip()
    if not s:
        return None
    mol = Chem.MolFromSmiles(s)
    if mol is None or mol.GetNumHeavyAtoms() == 0:
        return None
    try:
        if largest_frag:
            mol = _LFC.choose(mol)
        else:
            if len(Chem.GetMolFrags(mol)) > 1:
                return None
        if uncharge:
            mol = _UNCH.uncharge(mol)
        for a in mol.GetAtoms():
            if a.GetAtomMapNum() != 0:
                a.SetAtomMapNum(0)
        Chem.SanitizeMol(mol)
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    except Exception:
        return None


def canonical_nostereo(smiles: str) -> Optional[str]:
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return None
    try:
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
    except Exception:
        return None


def heavy_atom_graph_signature(smiles: str) -> str:
    """Element-labeled heavy-atom adjacency signature (ignores bond order/charge/stereo)."""
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return ""
    rw = Chem.RWMol(mol)
    for a in rw.GetAtoms():
        a.SetFormalCharge(0)
        a.SetNumExplicitHs(0)
        a.SetNoImplicit(False)
        a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        a.SetIsAromatic(False)
        a.SetAtomMapNum(0)
        a.SetIsotope(0)
    for b in rw.GetBonds():
        b.SetBondType(Chem.BondType.SINGLE)
        b.SetIsAromatic(False)
        b.SetStereo(Chem.BondStereo.STEREONONE)
    try:
        return Chem.MolToSmiles(rw.GetMol(), canonical=True, isomericSmiles=False)
    except Exception:
        return ""


def murcko_scaffold(smiles: str, generic: bool = False) -> str:
    """Return canonical stereo-stripped Bemis-Murcko scaffold (typed or generic), or '' if acyclic."""
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return ""
    try:
        scaf = MurckoScaffold.GetScaffoldForMol(mol)
        if scaf is None or scaf.GetNumHeavyAtoms() == 0:
            return ""
        if generic:
            scaf = MurckoScaffold.MakeScaffoldGeneric(scaf)
        return Chem.MolToSmiles(scaf, canonical=True, isomericSmiles=False)
    except Exception:
        return ""


_MORGAN_GENS: Dict[Tuple[int, int], object] = {}


def morgan_fp(smiles: str, radius: int = 2, nbits: int = 2048):
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return None
    if rdFingerprintGenerator is not None:
        key = (radius, nbits)
        gen = _MORGAN_GENS.get(key)
        if gen is None:
            gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=nbits, includeChirality=True)
            _MORGAN_GENS[key] = gen
        return gen.GetFingerprint(mol)
    return AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=nbits, useChirality=True)


def tanimoto(smi1: str, smi2: str, radius: int = 2, nbits: int = 2048) -> float:
    fp1 = morgan_fp(smi1, radius=radius, nbits=nbits)
    fp2 = morgan_fp(smi2, radius=radius, nbits=nbits)
    if fp1 is None or fp2 is None:
        return 0.0
    return float(DataStructs.TanimotoSimilarity(fp1, fp2))


def compute_rdkit_profile(smiles: str, allowed_elements: Optional[Set[str]] = None) -> Optional[Dict]:
    """Compute exact 2D physicochemical descriptors, scaffolds, and MedChem hygiene flags."""
    can = canonicalize(smiles, largest_frag=False, uncharge=False)
    if can is None:
        return None
    mol = Chem.MolFromSmiles(can)
    if mol is None:
        return None

    elems = {a.GetSymbol() for a in mol.GetAtoms()}
    elem_ok = True if allowed_elements is None else elems.issubset(allowed_elements)
    formal_charge = int(Chem.GetFormalCharge(mol))

    sa_mod = _get_sascorer()
    sa_val = float(sa_mod.calculateScore(mol)) if sa_mod is not None else float("nan")

    blacklist, pains_cat, brenk_cat = _get_filters()
    bl_hits = sorted({name for patt, name in blacklist if mol.HasSubstructMatch(patt)})
    pains_hit = bool(pains_cat.HasMatch(mol))
    brenk_hit = bool(brenk_cat.HasMatch(mol))

    scaf_typed = murcko_scaffold(can, generic=False)
    scaf_generic = murcko_scaffold(can, generic=True)

    n_rings = int(rdMolDescriptors.CalcNumRings(mol))
    n_arom_rings = int(rdMolDescriptors.CalcNumAromaticRings(mol))
    n_aliph_rings = max(0, n_rings - n_arom_rings)
    fsp3_val = float(rdMolDescriptors.CalcFractionCSP3(mol))

    return {
        "smiles": can,
        "smiles_nostereo": canonical_nostereo(can) or can,
        "graph_sig": heavy_atom_graph_signature(can),
        "mw": float(Descriptors.MolWt(mol)),
        "logp": float(Crippen.MolLogP(mol)),
        "qed": float(RDQED.qed(mol)),
        "sa": sa_val,
        "mr": float(Crippen.MolMR(mol)),
        "tpsa": float(rdMolDescriptors.CalcTPSA(mol)),
        "hbd": int(rdMolDescriptors.CalcNumHBD(mol)),
        "hba": int(rdMolDescriptors.CalcNumHBA(mol)),
        "rotb": int(rdMolDescriptors.CalcNumRotatableBonds(mol)),
        "rings": n_rings,
        "arom_rings": n_arom_rings,
        "aliph_rings": n_aliph_rings,
        "fsp3": fsp3_val,
        "heavy_atoms": int(mol.GetNumHeavyAtoms()),
        "formal_charge": formal_charge,
        "elements_ok": bool(elem_ok),
        "pains": int(pains_hit),
        "brenk": int(brenk_hit),
        "reactive_hits": bl_hits,
        "reactive_count": len(bl_hits),
        "medchem_clean": bool(elem_ok and not pains_hit and not bl_hits and abs(formal_charge) <= 1),
        "murcko_scaffold": scaf_typed,
        "generic_scaffold": scaf_generic,
    }


def has_smarts(smiles: str, smarts: str) -> bool:
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    patt = Chem.MolFromSmarts(smarts) if smarts else None
    if mol is None or patt is None:
        return False
    return bool(mol.HasSubstructMatch(patt))


def select_diverse_portfolio(
    candidates: Sequence[Tuple[str, float, str]],
    k: int,
    max_tanimoto: float = 0.55,
    require_distinct_scaffold: bool = True,
) -> List[Tuple[str, float, str]]:
    """Select up to k candidates with distinct scaffolds (acyclic shares one key) and pairwise Tanimoto <= max_tanimoto.

    Uses exact maximum-diversity subset search when len(candidates) <= 18 (always true for
    terminal portfolio verification where N <= 5), maximizing cardinality first and sum of
    scores second; falls back to greedy for large search archives.
    """
    ordered = sorted(candidates, key=lambda x: -x[1])
    items: List[Tuple[str, float, str, object, str]] = []
    for smi, score, scaf in ordered:
        fp = morgan_fp(smi)
        if fp is None:
            continue
        scaf_key = scaf if scaf else "__ACYCLIC__"
        items.append((smi, float(score), scaf, fp, scaf_key))

    n = len(items)
    if n == 0 or k <= 0:
        return []

    if n <= 18:
        # Precompute compatibility matrix
        compat = [[True] * n for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                ok = True
                if require_distinct_scaffold and items[i][4] == items[j][4]:
                    ok = False
                elif DataStructs.TanimotoSimilarity(items[i][3], items[j][3]) > max_tanimoto:
                    ok = False
                compat[i][j] = compat[j][i] = ok

        best_subset: Tuple[int, ...] = ()
        best_key = (-1, -1e18)
        for sz in range(min(k, n), 0, -1):
            found_at_sz = False
            for comb in itertools.combinations(range(n), sz):
                if all(compat[a][b] for idx_a, a in enumerate(comb) for b in comb[idx_a + 1:]):
                    sc_sum = sum(items[i][1] for i in comb)
                    cand_key = (sz, sc_sum)
                    if cand_key > best_key:
                        best_key = cand_key
                        best_subset = comb
                        found_at_sz = True
            if found_at_sz:
                break
        return [(items[i][0], items[i][1], items[i][2]) for i in best_subset]

    selected: List[Tuple[str, float, str]] = []
    sel_fps = []
    sel_scafs: Set[str] = set()
    for smi, score, scaf, fp, scaf_key in items:
        if len(selected) >= k:
            break
        if require_distinct_scaffold and scaf_key in sel_scafs:
            continue
        if sel_fps and max(DataStructs.BulkTanimotoSimilarity(fp, sel_fps)) > max_tanimoto:
            continue
        selected.append((smi, score, scaf))
        sel_fps.append(fp)
        if require_distinct_scaffold:
            sel_scafs.add(scaf_key)
    return selected


def mmr_select(
    items: Sequence[Tuple[str, float]],
    k: int,
    lambda_div: float = 0.35,
) -> List[Tuple[str, float]]:
    """Maximal Marginal Relevance selection balancing score (higher=better) and fingerprint diversity."""
    if len(items) <= k or lambda_div <= 0:
        return sorted(items, key=lambda x: -x[1])[:k]
    fps = []
    valid = []
    for smi, sc in items:
        fp = morgan_fp(smi)
        if fp is not None:
            fps.append(fp)
            valid.append((smi, float(sc)))
    if len(valid) <= k:
        return sorted(valid, key=lambda x: -x[1])
    scores = np.array([v[1] for v in valid], dtype=np.float64)
    s_std = float(np.std(scores))
    norm_scores = (scores - np.mean(scores)) / (s_std + 1e-8)

    chosen_idx = [int(np.argmax(norm_scores))]
    remaining = set(range(len(valid))) - set(chosen_idx)
    while len(chosen_idx) < k and remaining:
        best_i = -1
        best_val = -1e18
        chosen_fps = [fps[j] for j in chosen_idx]
        for i in remaining:
            max_sim = max(DataStructs.BulkTanimotoSimilarity(fps[i], chosen_fps))
            val = (1.0 - lambda_div) * norm_scores[i] - lambda_div * max_sim
            if val > best_val:
                best_val = val
                best_i = i
        chosen_idx.append(best_i)
        remaining.remove(best_i)
    return [valid[i] for i in chosen_idx]


# ==============================================================================
# Atom-identity-verified SAFE token alignment (for CP-LLR & Scaffold Hopping)
# ==============================================================================

_ORGANIC_1 = set("BCNOPSFIbcnops")


def parse_safe_atom_symbols(tok_strs: Sequence[str]) -> Tuple[List[str], List[List[int]]]:
    """Extract ordered heavy-atom element symbols from SAFE subword token strings."""
    atoms: List[str] = []
    tok_atom_indices: List[List[int]] = []
    for ts in tok_strs:
        idxs: List[int] = []
        i = 0
        n = len(ts)
        while i < n:
            if ts[i] == "[":
                j = ts.find("]", i + 1)
                if j == -1:
                    i += 1
                    continue
                inner = ts[i + 1:j]
                m = re.match(r"^\d*([A-Z][a-z]?|[a-z])", inner)
                if m:
                    sym = m.group(1)
                    if sym.upper() != "H":
                        idxs.append(len(atoms))
                        atoms.append(sym.capitalize())
                i = j + 1
                continue
            ch = ts[i]
            if ch in ("C", "B") and i + 1 < n and ts[i + 1] in ("l", "r"):
                idxs.append(len(atoms))
                atoms.append(ts[i:i + 2])
                i += 2
                continue
            if ch in _ORGANIC_1:
                idxs.append(len(atoms))
                atoms.append(ch.upper())
            i += 1
        tok_atom_indices.append(idxs)
    return atoms, tok_atom_indices


def safe_core_token_flags(
    safe_str: str,
    tok_strs: Sequence[str],
    core_mode: str = "murcko",
    core_smarts: Optional[str] = None,
) -> Tuple[np.ndarray, bool]:
    """Return (is_core_token[len(tok_strs)] bool array, exact_alignment_ok).

    Because valid SAFE strings are valid SMILES with dot-separated ring-linked fragments,
    Chem.MolFromSmiles(safe_str) preserves the exact SAFE left-to-right heavy-atom order.
    We verify 1-to-1 element identity alignment against tok_strs before labeling core tokens.
    """
    n_tok = len(tok_strs)
    flags = np.zeros(n_tok, dtype=bool)
    if n_tok == 0 or not safe_str:
        return flags, False

    mol_safe = Chem.MolFromSmiles(safe_str)
    if mol_safe is None or mol_safe.GetNumAtoms() == 0:
        return flags, False

    rdkit_syms = [a.GetSymbol() for a in mol_safe.GetAtoms()]
    tok_syms, tok_atom_idxs = parse_safe_atom_symbols(tok_strs)
    exact_match = (rdkit_syms == tok_syms)
    if not exact_match:
        return flags, False

    core_atoms: Set[int] = set()
    if core_mode == "smarts" and core_smarts:
        patt = Chem.MolFromSmarts(core_smarts)
        if patt is not None:
            for match in mol_safe.GetSubstructMatches(patt):
                core_atoms.update(match)
    elif core_mode == "murcko":
        scaf = MurckoScaffold.GetScaffoldForMol(mol_safe)
        if scaf is not None and scaf.GetNumHeavyAtoms() > 0:
            for match in mol_safe.GetSubstructMatches(scaf):
                core_atoms.update(match)
    elif core_mode == "both":
        scaf = MurckoScaffold.GetScaffoldForMol(mol_safe)
        if scaf is not None and scaf.GetNumHeavyAtoms() > 0:
            for match in mol_safe.GetSubstructMatches(scaf):
                core_atoms.update(match)
        if core_smarts:
            patt = Chem.MolFromSmarts(core_smarts)
            if patt is not None:
                for match in mol_safe.GetSubstructMatches(patt):
                    core_atoms.update(match)

    for ti, idxs in enumerate(tok_atom_idxs):
        if any(a_idx in core_atoms for a_idx in idxs):
            flags[ti] = True
    # Also protect syntax-only punctuation tokens strictly sandwiched between two core tokens
    for ti in range(1, n_tok - 1):
        if not tok_atom_idxs[ti] and flags[ti - 1] and flags[ti + 1] and "." not in tok_strs[ti]:
            flags[ti] = True
    return flags, True


def safe_alert_token_flags(safe_str: str, tok_strs: Sequence[str]) -> Tuple[np.ndarray, bool]:
    """Identify SAFE tokens overlapping any reactive-blacklist or PAINS substructure match.

    Uses the same 1-to-1 heavy-atom element alignment verification as `safe_core_token_flags`
    so `cp_llr_edit` can prioritize repairing MedChem-failing moieties on alert-bearing leads.
    """
    n_tok = len(tok_strs)
    flags = np.zeros(n_tok, dtype=bool)
    if n_tok == 0 or not safe_str:
        return flags, False
    mol_safe = Chem.MolFromSmiles(safe_str)
    if mol_safe is None or mol_safe.GetNumAtoms() == 0:
        return flags, False
    rdkit_syms = [a.GetSymbol() for a in mol_safe.GetAtoms()]
    tok_syms, tok_atom_idxs = parse_safe_atom_symbols(tok_strs)
    if rdkit_syms != tok_syms:
        return flags, False

    blacklist, pains_cat, _ = _get_filters()
    alert_atoms: Set[int] = set()
    for patt, _ in blacklist:
        for match in mol_safe.GetSubstructMatches(patt):
            alert_atoms.update(match)
    if pains_cat.HasMatch(mol_safe):
        for entry in pains_cat.GetMatches(mol_safe):
            try:
                for fm in entry.GetFilterMatches(mol_safe):
                    for _, mol_a_idx in fm.atomPairs:
                        alert_atoms.add(int(mol_a_idx))
            except Exception:
                pass
    if not alert_atoms:
        return flags, True

    # Expand 1 bond to adjacent non-ring heteroatom (e.g. -O- next to -C(F)(F)F) for clean substituent excision
    expanded_atoms = set(alert_atoms)
    for a_idx in list(alert_atoms):
        atom = mol_safe.GetAtomWithIdx(a_idx)
        for nb in atom.GetNeighbors():
            if not nb.IsInRing() and nb.GetSymbol() in ("O", "S", "N", "F", "Cl", "Br"):
                expanded_atoms.add(nb.GetIdx())
    for ti, idxs in enumerate(tok_atom_idxs):
        if any(a_idx in expanded_atoms for a_idx in idxs):
            flags[ti] = True
    return flags, True
