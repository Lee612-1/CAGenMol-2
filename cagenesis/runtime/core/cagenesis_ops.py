"""CAGenesis white-box masked-diffusion operators over frozen CAGenMol-2.

Implements the paper's core control primitives directly on the studio's
already-loaded CAGenMol-2 Sampler (no extra checkpoint memory):
  1. Atom-identity-verified SAFE alignment for Murcko/SMARTS core protection
     and reactive/PAINS alert token localization.
  2. Single-pass B=2 contrastive Pure LLR edit-site saliency + hard Core-Mask
     Projection (CP-MIC / cp_llr_edit) with variable-length splicing, joint
     2-site peripheral editing, and acyclic SAFE dot-attachment decoration.
  3. Complementary Murcko-masking 3D bioisosteric scaffold hopping (scaffold_hop).
"""
from __future__ import annotations

import random
import re
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from rdkit import Chem
from rdkit.Chem import FilterCatalog
from rdkit.Chem.FilterCatalog import FilterCatalogParams
from rdkit.Chem.Scaffolds import MurckoScaffold

from .studio_chem import canonical, similarity

EMPIRICAL_PROP_STD: Dict[str, float] = {
    "logp": 1.35,
    "mw": 85.0,
    "qed": 0.16,
    "sa": 0.78,
    "mr": 24.0,
}

NATIVE_BOUNDS: Dict[str, Tuple[float, float]] = {
    "logp": (-3.0, 7.5),
    "mw": (120.0, 650.0),
    "qed": (0.15, 0.98),
    "sa": (1.2, 6.5),
    "mr": (35.0, 175.0),
}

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

_ORGANIC_1 = set("BCNOPSFIbcnops")
_COMPILED_BL: Optional[List[Tuple[Chem.Mol, str]]] = None
_PAINS_CAT: Optional[FilterCatalog.FilterCatalog] = None


def _get_alert_catalogs():
    global _COMPILED_BL, _PAINS_CAT
    if _PAINS_CAT is None:
        bl = []
        for sma, name in _REACTIVE_BLACKLIST.items():
            patt = Chem.MolFromSmarts(sma)
            if patt is not None:
                bl.append((patt, name))
        params = FilterCatalogParams()
        for cat in ("PAINS_A", "PAINS_B", "PAINS_C"):
            params.AddCatalog(getattr(FilterCatalogParams.FilterCatalogs, cat))
        _COMPILED_BL = bl
        _PAINS_CAT = FilterCatalog.FilterCatalog(params)
    return _COMPILED_BL, _PAINS_CAT


def murcko_scaffold_smiles(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return ""
    try:
        scaf = MurckoScaffold.GetScaffoldForMol(mol)
        if scaf is None or scaf.GetNumHeavyAtoms() == 0:
            return ""
        return Chem.MolToSmiles(scaf, canonical=True, isomericSmiles=False)
    except Exception:
        return ""


def parse_safe_atom_symbols(tok_strs: Sequence[str]) -> Tuple[List[str], List[List[int]]]:
    """Extract ordered heavy-atom element symbols from SAFE subword tokens."""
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
    """Return (is_core_token bool array, exact_alignment_ok) via 1-to-1 element verification."""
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

    core_atoms: Set[int] = set()
    if core_mode in ("murcko", "both"):
        scaf = MurckoScaffold.GetScaffoldForMol(mol_safe)
        if scaf is not None and scaf.GetNumHeavyAtoms() > 0:
            for match in mol_safe.GetSubstructMatches(scaf):
                core_atoms.update(match)
    if core_mode in ("smarts", "both") and core_smarts:
        patt = Chem.MolFromSmarts(core_smarts)
        if patt is not None:
            for match in mol_safe.GetSubstructMatches(patt):
                core_atoms.update(match)

    for ti, idxs in enumerate(tok_atom_idxs):
        if any(a_idx in core_atoms for a_idx in idxs):
            flags[ti] = True
    for ti in range(1, n_tok - 1):
        if not tok_atom_idxs[ti] and flags[ti - 1] and flags[ti + 1] and "." not in tok_strs[ti]:
            flags[ti] = True
    return flags, True


def safe_alert_token_flags(safe_str: str, tok_strs: Sequence[str]) -> Tuple[np.ndarray, bool]:
    """Identify SAFE tokens overlapping reactive-blacklist or PAINS substructure matches."""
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

    blacklist, pains_cat = _get_alert_catalogs()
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

    expanded = set(alert_atoms)
    for a_idx in list(alert_atoms):
        atom = mol_safe.GetAtomWithIdx(a_idx)
        for nb in atom.GetNeighbors():
            if not nb.IsInRing() and nb.GetSymbol() in ("O", "S", "N", "F", "Cl", "Br"):
                expanded.add(nb.GetIdx())
    for ti, idxs in enumerate(tok_atom_idxs):
        if any(a_idx in expanded for a_idx in idxs):
            flags[ti] = True
    return flags, True


def _is_balanced_safe_span(tok_strs: Sequence[str], st: int, en: int) -> bool:
    """Verify syntactic closure of SAFE span [st:en): balanced ()/[], no '.', closed ring digits."""
    sub = tok_strs[st:en]
    if not sub or any("." in t for t in sub):
        return False
    p_depth = 0
    b_depth = 0
    ring_counts: Dict[str, int] = {}
    for t in sub:
        i = 0
        while i < len(t):
            ch = t[i]
            if ch == "[":
                b_depth += 1
                i += 1
            elif ch == "]":
                b_depth -= 1
                if b_depth < 0:
                    return False
                i += 1
            elif b_depth == 0:
                if ch == "(":
                    p_depth += 1
                    i += 1
                elif ch == ")":
                    p_depth -= 1
                    if p_depth < 0:
                        return False
                    i += 1
                elif ch == "%" and i + 2 < len(t) and t[i + 1:i + 3].isdigit():
                    tok_d = t[i:i + 3]
                    ring_counts[tok_d] = ring_counts.get(tok_d, 0) + 1
                    i += 3
                elif ch.isdigit():
                    ring_counts[ch] = ring_counts.get(ch, 0) + 1
                    i += 1
                else:
                    i += 1
            else:
                i += 1
    if p_depth != 0 or b_depth != 0:
        return False
    if any((cnt % 2) != 0 for cnt in ring_counts.values()):
        return False
    return bool(re.search(r"[A-Za-z]", "".join(sub)))


def _build_safe_attachment_strings(smi: str, max_sites: int = 3) -> List[Tuple[str, str]]:
    """Build SAFE dot-attachment templates at open CH/NH sites for fully-core scaffolds."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return []
    sites: List[Tuple[int, int]] = []
    ring_info = mol.GetRingInfo()
    for a in mol.GetAtoms():
        if a.GetSymbol() not in ("C", "N") or a.GetFormalCharge() != 0 or a.GetTotalNumHs() < 1:
            continue
        n_rings = ring_info.NumAtomRings(a.GetIdx())
        if n_rings >= 2:
            continue
        prio = 0 if a.GetIsAromatic() else (1 if n_rings == 1 else 2)
        sites.append((prio, a.GetIdx()))
    if not sites:
        return []
    sites.sort(key=lambda x: (x[0], x[1]))
    chosen = [idx for _, idx in sites[: max_sites * 2]]
    random.shuffle(chosen)
    chosen = chosen[:max_sites]

    out: List[Tuple[str, str]] = []
    for a_idx in chosen:
        try:
            rw = Chem.RWMol(mol)
            dummy = Chem.Atom(0)
            dummy.SetIsotope(999)
            d_idx = rw.AddAtom(dummy)
            rw.AddBond(a_idx, d_idx, Chem.BondType.SINGLE)
            m2 = rw.GetMol()
            Chem.SanitizeMol(m2)
            root_idx = 0 if a_idx != 0 else (1 if mol.GetNumAtoms() > 1 else 0)
            s_dum = Chem.MolToSmiles(m2, canonical=True, isomericSmiles=True, rootedAtAtom=root_idx)
            used_digits = set(re.findall(r"%\d\d|\d", s_dum.replace("[999*]", "")))
            ring_lbl = next((c for c in ("9", "8", "7", "%10", "%11", "%12") if c not in used_digits), None)
            if ring_lbl is None:
                continue
            if "([999*])" in s_dum:
                s_base = s_dum.replace("([999*])", ring_lbl, 1)
            elif "[999*]" in s_dum and not s_dum.startswith("[999*]"):
                s_base = s_dum.replace("[999*]", ring_lbl, 1)
            else:
                continue
            if Chem.MolFromSmiles(f"{s_base}.C{ring_lbl}") is not None:
                out.append((f"{s_base}.", ring_lbl))
        except Exception:
            continue
    return out


def _extract_target_props(properties: Dict[str, Any]) -> Dict[str, float]:
    clean: Dict[str, float] = {}
    for k, target in (properties or {}).items():
        if k not in NATIVE_BOUNDS or target is None:
            continue
        mode = target.mode if hasattr(target, "mode") else target.get("mode", "fixed")
        val = (target.value if hasattr(target, "value") else target.get("value")) if mode == "fixed" else None
        if mode == "range":
            lo = target.lo if hasattr(target, "lo") else target.get("lo")
            hi = target.hi if hasattr(target, "hi") else target.get("hi")
            if lo is not None and hi is not None:
                val = 0.5 * (float(lo) + float(hi))
        if val is not None and np.isfinite(float(val)):
            lo_b, hi_b = NATIVE_BOUNDS[k]
            clean[k] = float(np.clip(float(val), lo_b, hi_b))
    return clean


def _build_prefix_tensors(sampler, batch_size: int, target_props: Dict[str, float], pocket_rec: Optional[Dict[str, Any]]):
    import torch
    from genmol.mixed_sequence import NUM_SCALARS, SCALAR_KEYS

    model = sampler.model
    device = model.device
    props = torch.zeros(batch_size, NUM_SCALARS, device=device)
    pmask = torch.zeros(batch_size, NUM_SCALARS, device=device)
    for k, v in target_props.items():
        if k in SCALAR_KEYS:
            idx = SCALAR_KEYS.index(k)
            props[:, idx] = v
            pmask[:, idx] = 1.0

    if pocket_rec is not None:
        layout = "pocket"
        has_pocket = torch.ones(batch_size, dtype=torch.bool, device=device)
        p_emb = pocket_rec.get("pocket_emb")
        p_emb_t = (
            torch.as_tensor(p_emb, dtype=torch.float32, device=device).flatten().unsqueeze(0).expand(batch_size, -1).contiguous()
            if p_emb is not None
            else torch.zeros(batch_size, model.pocket_dim, device=device)
        )
        kwargs: Dict[str, Any] = {}
        if getattr(model, "pocket_adapter_type", "linear") == "attn":
            atoms_h = pocket_rec.get("pocket_atoms_h")
            if atoms_h is not None:
                h_arr = np.asarray(atoms_h, dtype=np.float32)[:400]
                h_t = torch.from_numpy(h_arr).to(device).unsqueeze(0).expand(batch_size, -1, -1).contiguous()
                m_arr = pocket_rec.get("pocket_atoms_mask")
                if m_arr is not None:
                    m_t = torch.as_tensor(np.asarray(m_arr, dtype=bool)[: len(h_arr)], device=device).unsqueeze(0).expand(batch_size, -1).contiguous()
                else:
                    m_t = torch.ones(batch_size, h_t.shape[1], dtype=torch.bool, device=device)
                kwargs["pocket_atoms_h"] = h_t
                kwargs["pocket_atoms_mask"] = m_t
        pc, sc = model.build_prefix(props, pmask, has_pocket, p_emb_t, pocket_mask=has_pocket, **kwargs)
        return pc, sc, has_pocket, layout

    layout = "molonly"
    has_pocket = torch.zeros(batch_size, dtype=torch.bool, device=device)
    p_emb_t = torch.zeros(batch_size, model.pocket_dim, device=device)
    pc, sc = model.build_prefix(props, pmask, has_pocket, p_emb_t)
    return pc, sc, has_pocket, layout


def compute_pure_llr_profile(
    sampler,
    parent: str,
    target_props: Dict[str, float],
    pocket_rec: Optional[Dict[str, Any]] = None,
    protect_core_mode: str = "murcko",
    core_smarts: Optional[str] = None,
    n_windows: int = 4,
) -> Dict[str, Any]:
    """Single-pass B=2 contrastive Pure LLR localization and core/alert alignment."""
    import torch
    from genmol.mixed_sequence import PREFIX_LEN_MOLONLY, PREFIX_LEN_POCKET, SCALAR_KEYS, SUFFIX_LEN

    model = sampler.model
    device = model.device
    active_pocket = pocket_rec is not None
    layout = "pocket" if active_pocket else "molonly"
    prefix_len = PREFIX_LEN_POCKET if active_pocket else PREFIX_LEN_MOLONLY
    max_safe_len = model.config.model.max_position_embeddings - prefix_len - SUFFIX_LEN

    safe_str = sampler._encode_safe(parent, False)
    safe_ids = sampler.tokenizer(safe_str, add_special_tokens=False)["input_ids"]
    if len(safe_ids) < 3:
        raise ValueError("起始分子过短，无法执行 Pure LLR 局部定位。")
    if len(safe_ids) > max_safe_len:
        raise ValueError("起始分子超过模型上下文长度，无法执行 Pure LLR 编辑。")

    wrapped = sampler._wrap_pocket(safe_ids) if active_pocket else sampler._wrap_molonly(safe_ids)
    ids_row = torch.tensor(wrapped, dtype=torch.long, device=device)
    attn_row = torch.ones_like(ids_row)
    ids2 = ids_row.unsqueeze(0).expand(2, -1)
    attn2 = attn_row.unsqueeze(0).expand(2, -1)

    pc_u, sc_u, hp_u = sampler._build_uncond_prefix(1, layout)
    pc_c, sc_c, hp_c, _ = _build_prefix_tensors(sampler, 1, target_props, pocket_rec)
    pc2 = torch.cat([pc_u, pc_c], dim=0)
    sc2 = torch.cat([sc_u, sc_c], dim=0)
    hp2 = torch.cat([hp_u, hp_c], dim=0)

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float32):
        out2 = model.backbone(
            ids2,
            attention_mask=attn2,
            pocket_cond=pc2,
            scalar_cond=sc2,
            has_pocket=hp2,
            pocket_positions=model.pocket_positions,
            scalar_positions_molonly=model.scalar_positions_molonly,
            scalar_positions_pocket=model.scalar_positions_pocket,
        )

    safe_start = prefix_len
    n_tok = len(safe_ids)
    safe_end = safe_start + n_tok
    orig = ids_row[safe_start:safe_end]
    idx_t = torch.arange(n_tok, device=device)

    sh0 = model._gather_scalar_hidden(out2["sequence_output"][:1], hp2[:1])
    vals0, _, confs0 = model.prop_head.decode(sh0)
    if target_props:
        u_terms = []
        for pk, pv in target_props.items():
            j = SCALAR_KEYS.index(pk)
            y_hat = float(vals0[0, j].item())
            c_hat = float(np.clip(confs0[0, j].item(), 0.0, 1.0))
            u_terms.append(min(abs(y_hat - pv) / EMPIRICAL_PROP_STD[pk], 3.0) + (1.0 - c_hat))
        u = float(np.mean(u_terms))
    else:
        u = 1.5
    alpha = 0.08 + (u / 4.0) * (0.25 - 0.08)
    ml_base = max(1, min(n_tok - 1, int(round(alpha * n_tok))))

    lp_u = torch.log_softmax(out2["logits"][0, safe_start:safe_end].float(), dim=-1)
    lp_c = torch.log_softmax(out2["logits"][1, safe_start:safe_end].float(), dim=-1)
    llr = (lp_u[idx_t, orig] - lp_c[idx_t, orig]).detach().cpu().numpy()

    tok_strs = sampler.tokenizer.convert_ids_to_tokens(safe_ids)
    safe_str_eff = "".join(tok_strs)
    if protect_core_mode != "none":
        core_flags, align_ok = safe_core_token_flags(
            safe_str_eff, tok_strs, core_mode=protect_core_mode, core_smarts=core_smarts
        )
    else:
        core_flags = np.zeros(n_tok, dtype=bool)
        align_ok = True

    alert_flags, alert_ok = safe_alert_token_flags(safe_str_eff, tok_strs)
    has_noncore_alert = bool(alert_ok and np.any(alert_flags & (~core_flags)))
    non_core_positions = [i for i in range(n_tok) if not core_flags[i]]

    chosen_windows: List[Tuple[int, int, float, float, float]] = []
    if align_ok and non_core_positions:
        max_span_w = max(ml_base + 2, min(10, len(non_core_positions)))
        cand_wins: List[Tuple[float, float, float, int, int]] = []
        for st in range(n_tok):
            if protect_core_mode != "none" and core_flags[st]:
                continue
            for en in range(st + 1, min(n_tok, st + max_span_w) + 1):
                if protect_core_mode != "none" and core_flags[en - 1]:
                    break
                if not _is_balanced_safe_span(tok_strs, st, en):
                    continue
                w_len = en - st
                mean_llr = float(np.mean(llr[st:en]))
                w_pref = 0.05 if 1 <= w_len <= 5 else -0.05 * (w_len - 5)
                alert_bonus = 0.0
                if has_noncore_alert:
                    n_alert_in = int(alert_flags[st:en].sum())
                    n_alert_tot = int((alert_flags & (~core_flags)).sum())
                    if n_alert_in > 0:
                        alert_bonus = 10.0 * (n_alert_in / max(n_alert_tot, 1)) + 2.0 * (n_alert_in / w_len)
                cand_wins.append((mean_llr + w_pref + alert_bonus, mean_llr, alert_bonus, st, w_len))
        if not cand_wins:
            for st in non_core_positions:
                if _is_balanced_safe_span(tok_strs, st, st + 1):
                    val = float(llr[st])
                    cand_wins.append((val, val, 0.0, st, 1))
        cand_wins.sort(key=lambda x: -x[0])
        for sel_sc, raw_llr, a_bonus, st, ml_w in cand_wins:
            if len(chosen_windows) >= n_windows:
                break
            too_close = False
            for cs, cw, _, _, _ in chosen_windows:
                ov = max(0, min(st + ml_w, cs + cw) - max(st, cs))
                union = max(1, ml_w + cw - ov)
                if ov / union > 0.45:
                    too_close = True
                    break
            if not too_close:
                chosen_windows.append((st, ml_w, sel_sc, raw_llr, a_bonus))

    selected_positions: Set[int] = set()
    for st, mw, _, _, _ in chosen_windows:
        selected_positions.update(range(st, st + mw))

    # Build verified 2D atom-level Pure LLR highlight SVG directly on parent SAFE graph
    saliency_svg = ""
    if align_ok:
        try:
            from .studio_chem import depiction_saliency
            _, tok_atom_idxs = parse_safe_atom_symbols(tok_strs)
            atom_llr: Dict[int, float] = {}
            core_atoms: List[int] = []
            selected_atoms: List[int] = []
            alert_atoms: List[int] = []
            for ti, a_idxs in enumerate(tok_atom_idxs):
                for a_idx in a_idxs:
                    atom_llr[a_idx] = float(llr[ti])
                    if core_flags[ti]:
                        core_atoms.append(a_idx)
                    if ti in selected_positions:
                        selected_atoms.append(a_idx)
                    if alert_flags[ti]:
                        alert_atoms.append(a_idx)
            saliency_svg = depiction_saliency(safe_str_eff, atom_llr, core_atoms, selected_atoms, alert_atoms)
        except Exception:
            saliency_svg = ""

    token_saliency = [
        {
            "index": i,
            "token": tok_strs[i],
            "llr": round(float(llr[i]), 3),
            "is_core": bool(core_flags[i]),
            "is_alert": bool(alert_flags[i]),
            "selected": i in selected_positions,
        }
        for i in range(n_tok)
    ]

    return {
        "safe_ids": safe_ids,
        "tok_strs": tok_strs,
        "core_flags": core_flags,
        "alert_flags": alert_flags,
        "has_noncore_alert": has_noncore_alert,
        "align_ok": align_ok,
        "ml_base": ml_base,
        "chosen_windows": chosen_windows,
        "token_saliency": token_saliency,
        "saliency_svg": saliency_svg,
        "active_pocket": active_pocket,
        "max_safe_len": max_safe_len,
    }


def execute_cp_llr_edit(sampler, req, pocket_rec: Optional[Dict[str, Any]], cb) -> Tuple[List[str], Dict[str, Any]]:
    """Core-Projected Single-Pass Pure LLR Editing (CP-MIC)."""
    import torch

    t0 = time.monotonic()
    parent = req.smiles[0]
    parent_scaf = murcko_scaffold_smiles(parent)
    target_props = _extract_target_props(req.properties)
    if not target_props and getattr(req, "target", None) is not None:
        target_props = {req.edit_property: float(req.target)}
    protect_core_mode = getattr(req, "protect_core_mode", "murcko") or "murcko"
    core_smarts = getattr(req, "core_smarts", None)
    n_windows = int(np.clip(getattr(req, "n_windows", 4), 1, 5))

    cb("cp_llr", "Pure LLR 单前向对比定位 + 核心掩码投影", 1, 3)
    prof = compute_pure_llr_profile(
        sampler,
        parent,
        target_props=target_props,
        pocket_rec=pocket_rec,
        protect_core_mode=protect_core_mode,
        core_smarts=core_smarts,
        n_windows=n_windows,
    )
    if protect_core_mode != "none" and not prof["align_ok"]:
        raise ValueError("未能完成精确 SAFE 原子对齐，为保护核心骨架未执行编辑。")

    safe_ids = prof["safe_ids"]
    tok_strs = prof["tok_strs"]
    core_flags = prof["core_flags"]
    alert_flags = prof["alert_flags"]
    has_noncore_alert = prof["has_noncore_alert"]
    chosen_windows = prof["chosen_windows"]
    active_pocket = prof["active_pocket"]
    max_safe_len = prof["max_safe_len"]
    mask_idx = sampler.model.mask_index

    pool_budget = int(np.clip(max(req.pool_size, req.n), 4, 64))
    n_refills = max(2, min(8, int(np.ceil(pool_budget / max(1, len(chosen_windows) or 2)))))
    length_deltas = (-1, 0, 1, 2, 3, -2)
    batch_rows: List[List[int]] = []
    mode_lbl = "cp_llr_windows"

    if not chosen_windows:
        att_specs = _build_safe_attachment_strings(parent, max_sites=n_windows)
        if att_specs:
            mode_lbl = "safe_attachment_decoration"
            for base_dot, rlbl in att_specs:
                b_ids = sampler.tokenizer(base_dot, add_special_tokens=False, truncation=True, max_length=max_safe_len - 6)["input_ids"]
                r_ids = sampler.tokenizer(rlbl, add_special_tokens=False)["input_ids"]
                for ri in range(n_refills):
                    tail_len = (1, 2, 3)[ri % 3]
                    new_safe = list(b_ids) + [mask_idx] + list(r_ids) + [mask_idx] * tail_len
                    if len(new_safe) <= max_safe_len:
                        batch_rows.append(sampler._wrap_pocket(new_safe) if active_pocket else sampler._wrap_molonly(new_safe))
        else:
            mode_lbl = "append_substituent"
            for delta in (2, 3, 4)[:n_windows]:
                new_safe = list(safe_ids) + [mask_idx] * delta
                if len(new_safe) <= max_safe_len:
                    w_row = sampler._wrap_pocket(new_safe) if active_pocket else sampler._wrap_molonly(new_safe)
                    for _ in range(n_refills):
                        batch_rows.append(w_row)
    else:
        wants_trim = bool(
            target_props.get("qed", 0.0) >= 0.55
            or (target_props.get("mw") is not None and target_props["mw"] < 420.0)
            or (target_props.get("logp") is not None and target_props["logp"] < 3.0)
        )
        for st, ml_w, _, _, _ in chosen_windows:
            is_full_branch = (
                ml_w >= 3
                and tok_strs[st] == "("
                and tok_strs[st + ml_w - 1] == ")"
                and _is_balanced_safe_span(tok_strs, st + 1, st + ml_w - 1)
            )
            inner_st, inner_en = (st + 1, st + ml_w - 1) if is_full_branch else (st, st + ml_w)
            eff_w = inner_en - inner_st
            is_alert_win = bool(has_noncore_alert and alert_flags[st:st + ml_w].any())
            for ri in range(n_refills):
                if is_alert_win and eff_w >= 5:
                    new_len = (1, 2, 3, 4, 5, max(2, eff_w - 3))[ri % 6]
                    new_safe = list(safe_ids[:inner_st]) + [mask_idx] * new_len + list(safe_ids[inner_en:])
                elif is_full_branch and wants_trim and ri == n_refills - 1 and eff_w >= 2:
                    new_safe = list(safe_ids[:inner_st]) + [mask_idx] + list(safe_ids[inner_en:])
                elif is_full_branch and wants_trim and n_refills >= 4 and ri == n_refills - 2 and st > 0 and eff_w >= 2:
                    new_safe = list(safe_ids[:st]) + list(safe_ids[st + ml_w:])
                else:
                    dl = length_deltas[ri % len(length_deltas)]
                    new_safe = list(safe_ids[:inner_st]) + [mask_idx] * max(1, eff_w + dl) + list(safe_ids[inner_en:])
                if len(new_safe) <= max_safe_len:
                    batch_rows.append(sampler._wrap_pocket(new_safe) if active_pocket else sampler._wrap_molonly(new_safe))

        # Joint 2-site non-core editing for coupled liabilities
        if protect_core_mode != "none" and len(chosen_windows) >= 2 and n_refills >= 2:
            disjoint = []
            for i1 in range(len(chosen_windows)):
                s1, w1, _, _, _ = chosen_windows[i1]
                for i2 in range(i1 + 1, len(chosen_windows)):
                    s2, w2, _, _, _ = chosen_windows[i2]
                    if s1 + w1 <= s2 or s2 + w2 <= s1:
                        lo, hi = ((s1, s1 + w1), (s2, s2 + w2)) if s1 < s2 else ((s2, s2 + w2), (s1, s1 + w1))
                        disjoint.append((lo, hi))
            for (s1, e1), (s2, e2) in disjoint[:2]:
                if (e1 - s1) >= 3 and tok_strs[s1] == "(" and tok_strs[e1 - 1] == ")" and _is_balanced_safe_span(tok_strs, s1 + 1, e1 - 1):
                    s1, e1 = s1 + 1, e1 - 1
                if (e2 - s2) >= 3 and tok_strs[s2] == "(" and tok_strs[e2 - 1] == ")" and _is_balanced_safe_span(tok_strs, s2 + 1, e2 - 1):
                    s2, e2 = s2 + 1, e2 - 1
                for dl in (0, 1):
                    new_safe = (
                        list(safe_ids[:s1])
                        + [mask_idx] * max(1, (e1 - s1) + dl)
                        + list(safe_ids[e1:s2])
                        + [mask_idx] * max(1, (e2 - s2) + dl)
                        + list(safe_ids[e2:])
                    )
                    if len(new_safe) <= max_safe_len:
                        batch_rows.append(sampler._wrap_pocket(new_safe) if active_pocket else sampler._wrap_molonly(new_safe))

    if len(batch_rows) > pool_budget:
        idxs = np.linspace(0, len(batch_rows) - 1, pool_budget, dtype=int).tolist()
        batch_rows = [batch_rows[i] for i in idxs]

    cb("cp_llr", f"条件扩散双向填充 ({len(batch_rows)} 候选)", 2, 3)
    raw: List[str] = []
    if batch_rows:
        L_max = max(len(r) for r in batch_rows)
        x_batch = torch.full((len(batch_rows), L_max), sampler.pad_index, dtype=torch.long, device=sampler.model.device)
        for b, r in enumerate(batch_rows):
            x_batch[b, : len(r)] = torch.tensor(r, dtype=torch.long, device=sampler.model.device)
        pc, sc, hp, layout = _build_prefix_tensors(sampler, len(batch_rows), target_props, pocket_rec)
        with torch.no_grad():
            raw = sampler.generate(
                x_batch,
                layout=layout,
                softmax_temp=float(np.clip(req.temperature, 0.3, 1.3)),
                randomness=1.5,
                top_p=0.95,
                pocket_cond=pc,
                scalar_cond=sc,
                has_pocket=hp,
                cfg_scale=float(np.clip(req.cfg_scale, 1.0, 3.0)),
                cfg_schedule="linear_up",
                apply_filter=False,
            )

    core_patt = Chem.MolFromSmarts(core_smarts) if core_smarts else None
    collected: List[str] = []
    seen: Set[str] = {parent}
    rej = Counter()
    core_preserved_count = 0
    for item in raw:
        try:
            smi = canonical(item)
        except ValueError:
            rej["invalid"] += 1
            continue
        if smi in seen:
            rej["duplicate_or_unchanged"] += 1
            continue
        if similarity(smi, parent) < req.similarity:
            rej["similarity"] += 1
            continue
        if sampler.mol_filter is not None and not sampler.mol_filter.check(smi).passed:
            rej["structural_alert"] += 1
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None or mol.GetNumHeavyAtoms() < 6:
            rej["too_small"] += 1
            continue
        murcko_ok = (not parent_scaf) or (murcko_scaffold_smiles(smi) == parent_scaf)
        smarts_ok = (core_patt is None) or mol.HasSubstructMatch(core_patt, useChirality=True)
        if protect_core_mode == "murcko" and not murcko_ok:
            rej["core_changed"] += 1
            continue
        if protect_core_mode == "smarts" and not smarts_ok:
            rej["core_smarts_lost"] += 1
            continue
        if protect_core_mode == "both" and not (murcko_ok and smarts_ok):
            rej["core_changed"] += 1
            continue
        seen.add(smi)
        collected.append(smi)
        if murcko_ok:
            core_preserved_count += 1

    telemetry = {
        "operator": "cp_llr_edit",
        "mode": mode_lbl,
        "parent_smiles": parent,
        "parent_scaffold": parent_scaf,
        "protect_core_mode": protect_core_mode,
        "core_smarts": core_smarts,
        "target_props": target_props,
        "align_ok": prof["align_ok"],
        "total_tokens": len(tok_strs),
        "core_tokens": int(core_flags.sum()),
        "alert_tokens": int(alert_flags.sum()),
        "ml_base": prof["ml_base"],
        "top_windows": [
            {
                "span": [st, st + mw],
                "tokens": tok_strs[st:st + mw],
                "mean_llr": round(raw_llr, 3),
                "alert_bonus": round(a_bonus, 2),
                "selection_score": round(sel_sc, 3),
            }
            for st, mw, sel_sc, raw_llr, a_bonus in chosen_windows
        ],
        "token_saliency": prof["token_saliency"],
        "saliency_svg": prof.get("saliency_svg", ""),
        "attempted_draws": len(batch_rows),
        "accepted_unique": len(collected),
        "core_preserved": core_preserved_count,
        "rejection_counts": dict(rej),
        "elapsed_s": round(time.monotonic() - t0, 3),
    }
    cb("cp_llr", f"完成 {len(collected)} 个核心保护候选", 3, 3)
    return collected, telemetry


def execute_scaffold_hop(sampler, req, pocket_rec: Optional[Dict[str, Any]], cb) -> Tuple[List[str], Dict[str, Any]]:
    """Complementary Murcko-Masking 3D Bioisosteric Scaffold Hopping."""
    import torch
    from genmol.mixed_sequence import PREFIX_LEN_MOLONLY, PREFIX_LEN_POCKET, SUFFIX_LEN

    t0 = time.monotonic()
    parent = req.smiles[0]
    parent_scaf = murcko_scaffold_smiles(parent)
    target_props = _extract_target_props(req.properties)
    active_pocket = pocket_rec is not None
    prefix_len = PREFIX_LEN_POCKET if active_pocket else PREFIX_LEN_MOLONLY
    max_safe_len = sampler.model.config.model.max_position_embeddings - prefix_len - SUFFIX_LEN
    mask_idx = sampler.model.mask_index

    cb("scaffold_hop", "构建互补骨架掩码（保留外围药效团）", 1, 3)
    safe_str = sampler._encode_safe(parent, False)
    safe_ids = sampler.tokenizer(safe_str, add_special_tokens=False, truncation=True, max_length=max_safe_len)["input_ids"]
    n_tok = len(safe_ids)
    tok_strs = sampler.tokenizer.convert_ids_to_tokens(safe_ids)
    safe_str_eff = "".join(tok_strs)
    core_flags, align_ok = safe_core_token_flags(safe_str_eff, tok_strs, core_mode="murcko")
    alert_flags, _ = safe_alert_token_flags(safe_str_eff, tok_strs)
    p_clean = not bool(alert_flags.any())
    core_indices = [i for i in range(n_tok) if core_flags[i]]
    use_complementary = p_clean and align_ok and (4 <= len(core_indices) <= int(0.75 * n_tok))

    rng = random.Random(req.seed)
    # Match exact planned draw budget (never silently double charged pool_size)
    n_draws = int(np.clip(max(req.pool_size, req.n), 4, 64))
    target_min_tok = max(40, int(np.clip(round(target_props.get("mw", 370.0) / 6.8), 40, 70)))
    batch_rows: List[List[int]] = []
    strategy = "complementary_murcko_mask" if use_complementary else ("central_span_rebuild" if (p_clean and n_tok >= 16) else "pocket_bioisosteric_rebuild")

    for _ in range(n_draws):
        if use_complementary:
            new_safe: List[int] = []
            i = 0
            while i < n_tok:
                if core_flags[i]:
                    j = i
                    while j < n_tok and core_flags[j]:
                        j += 1
                    run_len = j - i
                    dl = rng.choice([0, 1, 2, 3, 4]) if run_len >= 4 else rng.choice([1, 2, 3])
                    new_safe.extend([mask_idx] * max(4, run_len + dl))
                    i = j
                else:
                    new_safe.append(safe_ids[i])
                    i += 1
        elif p_clean and n_tok >= 16:
            ml = max(8, int(round(n_tok * rng.uniform(0.60, 0.80))))
            st = rng.randint(0, max(0, n_tok - ml))
            pad_extra = max(0, target_min_tok - n_tok)
            dl = rng.choice([2, 4, 6]) + pad_extra
            new_safe = list(safe_ids[:st]) + [mask_idx] * max(10, ml + dl) + list(safe_ids[st + ml:])
        else:
            n_gen = rng.randint(target_min_tok, min(max_safe_len, target_min_tok + 14))
            new_safe = [mask_idx] * n_gen

        if len(new_safe) <= max_safe_len:
            batch_rows.append(sampler._wrap_pocket(new_safe) if active_pocket else sampler._wrap_molonly(new_safe))

    cb("scaffold_hop", f"3D 生物电子等排骨架跃迁填充 ({len(batch_rows)} 候选)", 2, 3)
    raw: List[str] = []
    if batch_rows:
        L_max = max(len(r) for r in batch_rows)
        x_batch = torch.full((len(batch_rows), L_max), sampler.pad_index, dtype=torch.long, device=sampler.model.device)
        for b, r in enumerate(batch_rows):
            x_batch[b, : len(r)] = torch.tensor(r, dtype=torch.long, device=sampler.model.device)
        pc, sc, hp, layout = _build_prefix_tensors(sampler, len(batch_rows), target_props, pocket_rec)
        with torch.no_grad():
            raw = sampler.generate(
                x_batch,
                layout=layout,
                softmax_temp=float(np.clip(req.temperature, 0.3, 1.3)),
                randomness=1.55,
                top_p=0.95,
                pocket_cond=pc,
                scalar_cond=sc,
                has_pocket=hp,
                cfg_scale=float(np.clip(req.cfg_scale, 1.0, 3.0)),
                cfg_schedule="linear_up",
                apply_filter=False,
            )

    collected: List[str] = []
    seen: Set[str] = {parent}
    rej = Counter()
    novel_scaffolds: Set[str] = set()
    for item in raw:
        try:
            smi = canonical(item)
        except ValueError:
            rej["invalid"] += 1
            continue
        if smi in seen:
            rej["duplicate"] += 1
            continue
        if sampler.mol_filter is not None and not sampler.mol_filter.check(smi).passed:
            rej["structural_alert"] += 1
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None or mol.GetNumHeavyAtoms() < 8:
            rej["too_small"] += 1
            continue
        scaf = murcko_scaffold_smiles(smi)
        if not scaf:
            rej["acyclic"] += 1
            continue
        if parent_scaf and scaf == parent_scaf:
            rej["same_scaffold"] += 1
            continue
        seen.add(smi)
        collected.append(smi)
        if scaf:
            novel_scaffolds.add(scaf)

    telemetry = {
        "operator": "scaffold_hop",
        "strategy": strategy,
        "parent_smiles": parent,
        "parent_scaffold": parent_scaf,
        "target_props": target_props,
        "core_tokens_masked": int(core_flags.sum()),
        "total_tokens": n_tok,
        "attempted_draws": len(batch_rows),
        "accepted_unique": len(collected),
        "novel_scaffold_count": len(novel_scaffolds),
        "rejection_counts": dict(rej),
        "elapsed_s": round(time.monotonic() - t0, 3),
    }
    cb("scaffold_hop", f"完成 {len(collected)} 个新骨架跃迁候选", 3, 3)
    return collected, telemetry
