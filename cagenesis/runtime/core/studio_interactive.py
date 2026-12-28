"""Interactive 2D atom/fragment map and SMARTS/SAFE-mask builder for human-in-the-loop editing."""
from __future__ import annotations

from collections import deque
from typing import Any, Dict, List, Sequence

from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit.Chem.Scaffolds import MurckoScaffold

from .studio_chem import canonical, descriptors


def _murcko_atom_indices(mol: Chem.Mol) -> List[int]:
    try:
        scaf = MurckoScaffold.GetScaffoldForMol(mol)
        if scaf is None or scaf.GetNumAtoms() == 0:
            return []
        match = mol.GetSubstructMatch(scaf)
        return sorted(set(match)) if match else []
    except Exception:
        return []


def _alert_atom_indices(mol: Chem.Mol) -> Dict[int, List[str]]:
    out: Dict[int, List[str]] = {}
    try:
        from .cagenesis_ops import _get_alert_catalogs
        bl, pains = _get_alert_catalogs()
        for patt, name in bl:
            for match in mol.GetSubstructMatches(patt):
                for idx in match:
                    out.setdefault(idx, [])
                    if name not in out[idx]:
                        out[idx].append(name)
        for entry in pains.GetMatches(mol):
            desc = entry.GetDescription()
            patt = entry.GetFilterMatches(mol)
            for fm in patt:
                for _, atom_idx in fm.atomPairs:
                    out.setdefault(atom_idx, [])
                    if desc not in out[atom_idx]:
                        out[atom_idx].append(desc)
    except Exception:
        pass
    return out


def interactive_molecule_map(smiles: str, width: int = 460, height: int = 270) -> Dict[str, Any]:
    """Render clean 2D RDKit SVG plus exact per-atom screen coordinates, rings, Murcko core & alert tags."""
    smi = canonical(smiles)
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        raise ValueError("无效的 SMILES")
    if mol.GetNumHeavyAtoms() > 96:
        raise ValueError("交互式二维原子选择支持最多 96 个重原子的分子")

    w = max(280, min(720, int(width)))
    h = max(180, min(480, int(height)))
    rdDepictor.Compute2DCoords(mol)

    drawer = rdMolDraw2D.MolDraw2DSVG(w, h)
    opts = drawer.drawOptions()
    opts.clearBackground = False
    opts.padding = 0.14
    opts.bondLineWidth = 1.8
    opts.addStereoAnnotation = True
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    svg = drawer.GetDrawingText()

    core_set = set(_murcko_atom_indices(mol))
    alert_map = _alert_atom_indices(mol)
    ri = mol.GetRingInfo()
    atom_rings = [list(r) for r in ri.AtomRings()]
    atom_to_rings: Dict[int, List[int]] = {}
    for r_idx, ring in enumerate(atom_rings):
        for a_idx in ring:
            atom_to_rings.setdefault(a_idx, []).append(r_idx)

    atoms: List[Dict[str, Any]] = []
    for atom in mol.GetAtoms():
        idx = atom.GetIdx()
        pt = drawer.GetDrawCoords(idx)
        atoms.append({
            "idx": idx,
            "symbol": atom.GetSymbol(),
            "x": round(float(pt.x), 2),
            "y": round(float(pt.y), 2),
            "is_core": idx in core_set,
            "is_aromatic": bool(atom.GetIsAromatic()),
            "in_ring": bool(atom.IsInRing()),
            "ring_ids": atom_to_rings.get(idx, []),
            "alerts": alert_map.get(idx, []),
        })

    bonds = [
        {"a": b.GetBeginAtomIdx(), "b": b.GetEndAtomIdx(), "order": float(b.GetBondTypeAsDouble())}
        for b in mol.GetBonds()
    ]

    return {
        "smiles": smi,
        "width": w,
        "height": h,
        "svg": svg,
        "atoms": atoms,
        "bonds": bonds,
        "rings": [{"id": i, "atoms": r} for i, r in enumerate(atom_rings)],
        "core_atoms": sorted(core_set),
        "alert_atoms": sorted(alert_map.keys()),
        "descriptors": descriptors(smi),
    }


def _connected_components(mol: Chem.Mol, selected: set[int]) -> List[List[int]]:
    visited = set()
    comps: List[List[int]] = []
    for start in sorted(selected):
        if start in visited:
            continue
        comp = []
        q = deque([start])
        visited.add(start)
        while q:
            cur = q.popleft()
            comp.append(cur)
            for nb in mol.GetAtomWithIdx(cur).GetNeighbors():
                ni = nb.GetIdx()
                if ni in selected and ni not in visited:
                    visited.add(ni)
                    q.append(ni)
        comps.append(sorted(comp))
    comps.sort(key=lambda c: (-len(c), c[0]))
    return comps


def atoms_to_smarts(smiles: str, atom_indices: Sequence[int]) -> Dict[str, Any]:
    """Convert clicked RDKit atom indices into an exact validated core SMARTS for cp_llr_edit."""
    from .studio_schema import MolecularConstraints

    smi = canonical(smiles)
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        raise ValueError("无效的 SMILES")
    n_atoms = mol.GetNumAtoms()
    sel = sorted({int(i) for i in atom_indices if 0 <= int(i) < n_atoms})
    if not sel:
        raise ValueError("请至少点选 1 个原子以构建核心子结构 SMARTS")
    if len(sel) >= n_atoms:
        raise ValueError("不能将全部原子锁定为核心（至少需留出 1 个可编辑外围位点）")

    comps = _connected_components(mol, set(sel))
    warning = None
    target_atoms = comps[0]
    if len(comps) > 1:
        warning = f"选中的原子包含 {len(comps)} 个不连通片段，已自动选取最大连通核心（{len(target_atoms)} 个原子）生成 SMARTS。"

    # Prefer isomeric fragment SMILES (parsed as SMARTS) because it preserves aromatic vs aliphatic
    # atom distinctions (c vs C) needed for true stereochemical matching AND is human-readable;
    # fall back to isomeric SMARTS and finally non-isomeric SMARTS with an explicit warning.
    candidates_iso = []
    try:
        frag_smi = Chem.MolFragmentToSmiles(mol, atomsToUse=target_atoms, isomericSmiles=True, canonical=True)
        if frag_smi:
            candidates_iso.append(frag_smi)
    except Exception:
        pass
    try:
        frag_sma = Chem.MolFragmentToSmarts(mol, atomsToUse=target_atoms, isomericSmarts=True)
        if frag_sma:
            candidates_iso.append(frag_sma)
    except Exception:
        pass

    smarts = None
    stereo_preserved = True
    for cand in candidates_iso:
        try:
            MolecularConstraints.patterns([cand])
            patt_iso = Chem.MolFromSmarts(cand)
            if patt_iso is not None and mol.HasSubstructMatch(patt_iso, useChirality=True):
                smarts = cand
                break
        except ValueError:
            continue

    if smarts is None:
        stereo_preserved = False
        smarts = Chem.MolFragmentToSmarts(mol, atomsToUse=target_atoms, isomericSmarts=False)
        MolecularConstraints.patterns([smarts])
        patt = Chem.MolFromSmarts(smarts)
        if patt is None or not mol.HasSubstructMatch(patt, useChirality=False):
            raise ValueError("无法为所选原子构建有效子结构 SMARTS，请尝试选中完整环或连续片段")
        stereo_note = "所选局部片段无法完整保留手性中心立体化学，已降级为非手性拓扑 SMARTS。"
        warning = f"{warning} {stereo_note}".strip() if warning else stereo_note

    return {
        "smiles": smi,
        "selected_atoms": target_atoms,
        "atom_count": len(target_atoms),
        "core_smarts": smarts,
        "stereo_preserved": stereo_preserved,
        "warning": warning,
    }
