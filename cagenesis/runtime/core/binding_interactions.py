"""Real 3D protein-ligand binding interaction geometry analyzer and PyMOL exporter.

Computes geometric non-covalent interactions directly from 3D coordinates of:
  - Receptor PDB + Ligand SDF (QuickVina / Smina docked poses)
  - Receptor PDB + Ligand PDB (co-crystal reference ligands)
  - Co-folded complex mmCIF (Boltz-2 protein + ligand chain 'L')

All contacts are strictly geometric measurements (Euclidean distances and ring/bond
angles) derived from the given 3D coordinates — never inferred or fabricated.
"""
from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Standard protein residue polar donor/acceptor, charge, aromatic, and hydrophobic tables
_AA_DONORS = {
    "ARG": {"NE", "NH1", "NH2"},
    "ASN": {"ND2"},
    "CYS": {"SG"},
    "GLN": {"NE2"},
    "HIS": {"ND1", "NE2"},
    "LYS": {"NZ"},
    "SER": {"OG"},
    "THR": {"OG1"},
    "TRP": {"NE1"},
    "TYR": {"OH"},
}
_AA_ACCEPTORS = {
    "ASN": {"OD1"},
    "ASP": {"OD1", "OD2"},
    "CYS": {"SG"},
    "GLN": {"OE1"},
    "GLU": {"OE1", "OE2"},
    "HIS": {"ND1", "NE2"},
    "MET": {"SD"},
    "SER": {"OG"},
    "THR": {"OG1"},
    "TYR": {"OH"},
}
_AA_POS = {"ARG": {"NE", "NH1", "NH2"}, "LYS": {"NZ"}}
_AA_NEG = {"ASP": {"OD1", "OD2"}, "GLU": {"OE1", "OE2"}}
_AA_AROMATIC_RINGS = {
    "PHE": [{"CG", "CD1", "CD2", "CE1", "CE2", "CZ"}],
    "TYR": [{"CG", "CD1", "CD2", "CE1", "CE2", "CZ"}],
    "HIS": [{"CG", "ND1", "CD2", "CE1", "NE2"}],
    "TRP": [{"CG", "CD1", "NE1", "CE2", "CD2"}, {"CD2", "CE2", "CE3", "CZ2", "CZ3", "CH2"}],
}
_AA_HYDROPHOBIC = {
    "ALA": {"CB"},
    "VAL": {"CB", "CG1", "CG2"},
    "LEU": {"CB", "CG", "CD1", "CD2"},
    "ILE": {"CB", "CG1", "CG2", "CD1"},
    "MET": {"CB", "CG", "CE"},
    "PHE": {"CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ"},
    "TRP": {"CB", "CG", "CD1", "CD2", "CE2", "CE3", "CZ2", "CZ3", "CH2"},
    "PRO": {"CB", "CG", "CD"},
    "TYR": {"CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ"},
    "LYS": {"CB", "CG", "CD"},
    "ARG": {"CB", "CG"},
    "THR": {"CG2"},
    "CYS": {"CB"},
    "GLU": {"CB", "CG"},
    "GLN": {"CB", "CG"},
}
_STD_AA = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    "MSE", "HID", "HIE", "HIP", "CYX",
}


def _pdb_element(line: str) -> str:
    if len(line) >= 78 and line[76:78].strip():
        return line[76:78].strip().upper()
    name = line[12:16].strip()
    chars = "".join(c for c in name if c.isalpha())
    return chars[:1].upper() if chars else ""


def _parse_protein_pdb(pdb_path: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Return (protein_atoms, protein_aromatic_rings) from model 0 heavy atoms."""
    atoms: List[Dict[str, Any]] = []
    res_atoms: Dict[Tuple[str, str, str], Dict[str, np.ndarray]] = defaultdict(dict)
    with open(pdb_path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("ENDMDL"):
                break
            if not line.startswith("ATOM  "):
                continue
            altloc = line[16:17] if len(line) > 16 else " "
            if altloc not in (" ", "A"):
                continue
            elem = _pdb_element(line)
            if elem == "H":
                continue
            aname = line[12:16].strip()
            resname = line[17:20].strip().upper()
            chain = line[21:22].strip() or "A"
            icode = line[26:27].strip() if len(line) > 26 else ""
            resseq = line[22:26].strip() + icode
            try:
                xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=np.float64)
            except ValueError:
                continue
            is_donor = (aname == "N" and resname != "PRO") or (aname in _AA_DONORS.get(resname, ()))
            is_acceptor = aname == "O" or aname == "OXT" or (aname in _AA_ACCEPTORS.get(resname, ()))
            is_pos = aname in _AA_POS.get(resname, ())
            is_neg = aname in _AA_NEG.get(resname, ())
            is_hydro = aname in _AA_HYDROPHOBIC.get(resname, ())
            atoms.append({
                "chain": chain,
                "resseq": resseq,
                "resname": resname,
                "atom": aname,
                "elem": elem,
                "xyz": xyz,
                "donor": is_donor,
                "acceptor": is_acceptor,
                "pos": is_pos,
                "neg": is_neg,
                "hydro": is_hydro,
            })
            if resname in _AA_AROMATIC_RINGS:
                res_atoms[(chain, resseq, resname)][aname] = xyz

    rings: List[Dict[str, Any]] = []
    for (chain, resseq, resname), amap in res_atoms.items():
        for ring_set in _AA_AROMATIC_RINGS.get(resname, ()):
            pts = [amap[k] for k in ring_set if k in amap]
            if len(pts) >= 5:
                arr = np.asarray(pts, dtype=np.float64)
                c, normal = _ring_plane(arr)
                rings.append({
                    "chain": chain,
                    "resseq": resseq,
                    "resname": resname,
                    "center": c,
                    "normal": normal,
                })
    return atoms, rings


def _ring_plane(pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    center = pts.mean(axis=0)
    centered = pts - center
    try:
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        normal = vt[-1]
        norm = np.linalg.norm(normal)
        normal = normal / norm if norm > 1e-8 else np.array([0.0, 0.0, 1.0])
    except Exception:
        normal = np.array([0.0, 0.0, 1.0])
    return center, normal


def _ligand_features_from_rdmol(mol) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Extract 3D heavy-atom chemical features and aromatic rings from an RDKit Mol with conformer."""
    from rdkit import Chem

    conf = mol.GetConformer()
    # Validated RDKit chemical feature SMARTS for H-bond acceptors (excludes amide/sulfonamide/pyrrolic N & organic C-F)
    non_acc_n = set()
    for sma in ("[NX3][CX3](=[OX1])", "[NX3][SX4](=[OX1])=[OX1]", "[nX3H1]", "[N+]", "[NX3]([#6])([#6])[#6]c"):
        pat = Chem.MolFromSmarts(sma)
        if pat:
            for m in mol.GetSubstructMatches(pat):
                non_acc_n.add(m[0])
    acid_idxs = set()
    for sma in ("[CX3](=O)[OX2H1,OX1-]", "[SX4](=O)(=O)[OX2H1,OX1-]", "[PX4](=O)([OX2H1,OX1-])"):
        pat = Chem.MolFromSmarts(sma)
        if pat:
            for m in mol.GetSubstructMatches(pat):
                acid_idxs.update(m)
    basic_n_idxs = set()
    for sma in ("[NX3;H2,H1,H0;!$(NC=O);!$(NS=O);!$(N[a]);!$(N=*)][#6]", "[CX3](=N)[NH2]"):
        pat = Chem.MolFromSmarts(sma)
        if pat:
            for m in mol.GetSubstructMatches(pat):
                if mol.GetAtomWithIdx(m[0]).GetAtomicNum() == 7:
                    basic_n_idxs.add(m[0])

    atoms: List[Dict[str, Any]] = []
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() <= 1:
            continue
        idx = atom.GetIdx()
        pos = conf.GetAtomPosition(idx)
        xyz = np.array([float(pos.x), float(pos.y), float(pos.z)], dtype=np.float64)
        sym = atom.GetSymbol().upper()
        n_hs = atom.GetTotalNumHs(includeNeighbors=True)
        fc = atom.GetFormalCharge()
        neighbors = list(atom.GetNeighbors())
        has_polar_nbr = any(n.GetAtomicNum() in (7, 8, 9, 15, 16) for n in neighbors)

        is_donor = sym in ("N", "O", "S") and n_hs > 0
        # Organic C-F is excluded from H-bond acceptors; amide/sulfonamide/pyrrolic N excluded via non_acc_n
        is_acceptor = (
            (sym == "O" and fc <= 0)
            or (sym == "N" and fc <= 0 and idx not in non_acc_n and atom.GetTotalValence() <= 3)
        )
        # Formal charge or physiologically protonatable aliphatic amine / amidine (excludes neutral aromatic pyridines)
        is_pos = fc > 0 or (sym == "N" and idx in basic_n_idxs)
        is_neg = fc < 0 or (sym == "O" and idx in acid_idxs)
        is_halogen = sym in ("CL", "BR", "I")
        halogen_bond_vec = None
        if is_halogen and neighbors:
            nb_pos = conf.GetAtomPosition(neighbors[0].GetIdx())
            nb_xyz = np.array([float(nb_pos.x), float(nb_pos.y), float(nb_pos.z)], dtype=np.float64)
            v = xyz - nb_xyz
            vn = np.linalg.norm(v)
            if vn > 1e-6:
                halogen_bond_vec = v / vn
        is_hydro = sym == "C" and not has_polar_nbr
        atoms.append({
            "idx": idx,
            "atom": f"{sym}{idx + 1}",
            "elem": sym,
            "xyz": xyz,
            "donor": is_donor,
            "acceptor": is_acceptor,
            "pos": is_pos,
            "neg": is_neg,
            "halogen": is_halogen,
            "halogen_vec": halogen_bond_vec,
            "hydro": is_hydro,
        })

    rings: List[Dict[str, Any]] = []
    ri = mol.GetRingInfo()
    for ring in ri.AtomRings():
        if len(ring) in (5, 6) and all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring):
            pts = np.asarray(
                [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in ring],
                dtype=np.float64,
            )
            c, normal = _ring_plane(pts)
            rings.append({"indices": list(ring), "center": c, "normal": normal})
    return atoms, rings


def _parse_ligand_sdf(sdf_path: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    from rdkit import Chem
    suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=False, sanitize=True)
    mol = suppl[0] if len(suppl) > 0 else None
    if mol is None:
        suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=False, sanitize=False)
        mol = suppl[0] if len(suppl) > 0 else None
        if mol is not None:
            try:
                Chem.SanitizeMol(mol)
            except Exception:
                pass
    if mol is None or mol.GetNumConformers() == 0:
        raise ValueError("无法解析配体 SDF 三维坐标")
    return _ligand_features_from_rdmol(mol)


def _parse_ligand_pdb(pdb_path: str, ref_smiles: Optional[str] = None) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Parse co-crystal ligand PDB; try RDKit MolFromPDBFile (+ optional bond-order template), else raw PDB coords."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.MolFromPDBFile(str(pdb_path), removeHs=False, sanitize=True)
    if mol is not None and ref_smiles:
        try:
            tmpl = Chem.MolFromSmiles(ref_smiles)
            if tmpl is not None:
                assigned = AllChem.AssignBondOrdersFromTemplate(tmpl, Chem.RemoveHs(mol))
                if assigned is not None and assigned.GetNumConformers() > 0:
                    mol = assigned
        except Exception:
            pass
    if mol is not None and mol.GetNumConformers() > 0:
        return _ligand_features_from_rdmol(mol)

    # Coordinate-only fallback for non-standard co-crystal HETATM blocks
    atoms: List[Dict[str, Any]] = []
    with open(pdb_path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("ENDMDL"):
                break
            if not (line.startswith("HETATM") or line.startswith("ATOM  ")):
                continue
            elem = _pdb_element(line)
            if elem == "H":
                continue
            aname = line[12:16].strip() or elem
            try:
                xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=np.float64)
            except ValueError:
                continue
            atoms.append({
                "idx": len(atoms),
                "atom": aname,
                "elem": elem,
                "xyz": xyz,
                "donor": elem in ("N", "O"),
                "acceptor": elem in ("N", "O"),
                "pos": False,
                "neg": False,
                "halogen": elem in ("CL", "BR", "I"),
                "halogen_vec": None,
                "hydro": elem == "C",
            })
    if not atoms:
        raise ValueError("未找到有效的共晶配体三维原子坐标")
    return atoms, []


def _parse_boltz_cif(cif_path: str, ref_smiles: Optional[str] = None) -> Tuple[
    List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]
]:
    """Extract protein atoms/rings and ligand chain 'L' atoms/rings from a Boltz-2 mmCIF complex."""
    from Bio.PDB import MMCIFParser

    parser = MMCIFParser(QUIET=True)
    structure = parser.get_structure("boltz", str(cif_path))
    model = next(structure.get_models())

    prot_atoms: List[Dict[str, Any]] = []
    res_atoms: Dict[Tuple[str, str, str], Dict[str, np.ndarray]] = defaultdict(dict)
    lig_lines: List[str] = []
    lig_raw_atoms: List[Dict[str, Any]] = []

    serial = 0
    for chain in model:
        cid = chain.id.strip() or "A"
        for res in chain:
            rname = res.get_resname().strip().upper()
            icode = str(res.id[2]).strip()
            resseq = f"{res.id[1]}{icode}"
            is_protein = res.id[0] == " " and rname in _STD_AA and cid != "L"
            if is_protein:
                for atom in res:
                    elem = (atom.element or atom.get_name()[:1]).strip().upper()
                    if elem == "H":
                        continue
                    aname = atom.get_name().strip()
                    xyz = np.asarray(atom.get_coord(), dtype=np.float64)
                    prot_atoms.append({
                        "chain": cid,
                        "resseq": resseq,
                        "resname": rname,
                        "atom": aname,
                        "elem": elem,
                        "xyz": xyz,
                        "donor": (aname == "N" and rname != "PRO") or (aname in _AA_DONORS.get(rname, ())),
                        "acceptor": aname in ("O", "OXT") or (aname in _AA_ACCEPTORS.get(rname, ())),
                        "pos": aname in _AA_POS.get(rname, ()),
                        "neg": aname in _AA_NEG.get(rname, ()),
                        "hydro": aname in _AA_HYDROPHOBIC.get(rname, ()),
                    })
                    if rname in _AA_AROMATIC_RINGS:
                        res_atoms[(cid, resseq, rname)][aname] = xyz
            elif cid == "L":
                if rname in ("HOH", "WAT"):
                    continue
                for atom in res:
                    elem = (atom.element or atom.get_name()[:1]).strip().upper()
                    if elem == "H":
                        continue
                    serial += 1
                    aname = atom.get_name().strip()
                    xyz = np.asarray(atom.get_coord(), dtype=np.float64)
                    lig_lines.append(
                        f"HETATM{serial:5d} {aname:<4s} LIG L   1    {xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00  0.00          {elem:>2s}\n"
                    )
                    lig_raw_atoms.append({
                        "idx": len(lig_raw_atoms),
                        "atom": aname,
                        "elem": elem,
                        "xyz": xyz,
                        "donor": elem in ("N", "O"),
                        "acceptor": elem in ("N", "O"),
                        "pos": False,
                        "neg": False,
                        "halogen": elem in ("CL", "BR", "I"),
                        "halogen_vec": None,
                        "hydro": elem == "C",
                    })

    prot_rings: List[Dict[str, Any]] = []
    for (chain, resseq, resname), amap in res_atoms.items():
        for ring_set in _AA_AROMATIC_RINGS.get(resname, ()):
            pts = [amap[k] for k in ring_set if k in amap]
            if len(pts) >= 5:
                c, normal = _ring_plane(np.asarray(pts, dtype=np.float64))
                prot_rings.append({"chain": chain, "resseq": resseq, "resname": resname, "center": c, "normal": normal})

    # Try RDKit typing on extracted ligand block + optional SMILES bond-order assignment
    lig_atoms, lig_rings = lig_raw_atoms, []
    if lig_lines:
        try:
            from rdkit import Chem
            from rdkit.Chem import AllChem

            block = "".join(lig_lines) + "END\n"
            mol = Chem.MolFromPDBBlock(block, removeHs=False, sanitize=True)
            if mol is not None and ref_smiles:
                try:
                    tmpl = Chem.MolFromSmiles(ref_smiles)
                    if tmpl is not None:
                        assigned = AllChem.AssignBondOrdersFromTemplate(tmpl, Chem.RemoveHs(mol))
                        if assigned is not None and assigned.GetNumConformers() > 0:
                            mol = assigned
                except Exception:
                    pass
            if mol is not None and mol.GetNumConformers() > 0:
                lig_atoms, lig_rings = _ligand_features_from_rdmol(mol)
        except Exception:
            pass
    return prot_atoms, prot_rings, lig_atoms, lig_rings


def _compute_interactions(
    prot_atoms: List[Dict[str, Any]],
    prot_rings: List[Dict[str, Any]],
    lig_atoms: List[Dict[str, Any]],
    lig_rings: List[Dict[str, Any]],
    *,
    source_kind: str,
) -> Dict[str, Any]:
    if not prot_atoms or not lig_atoms:
        raise ValueError("蛋白或配体缺少有效三维重原子坐标")

    p_xyz = np.asarray([a["xyz"] for a in prot_atoms], dtype=np.float64)
    l_xyz = np.asarray([a["xyz"] for a in lig_atoms], dtype=np.float64)
    lig_center = l_xyz.mean(axis=0)

    # Bounding pre-filter around ligand (max interaction radius 6.0 Å + ligand radius)
    lig_rad = float(np.linalg.norm(l_xyz - lig_center, axis=1).max()) + 6.5
    p_dist_center = np.linalg.norm(p_xyz - lig_center, axis=1)
    near_p_idx = np.where(p_dist_center <= lig_rad)[0]

    pocket_res_map: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    interactions: List[Dict[str, Any]] = []
    hydro_best: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    seen_pairs = set()

    for pi in near_p_idx:
        pa = prot_atoms[int(pi)]
        dists = np.linalg.norm(l_xyz - pa["xyz"], axis=1)
        min_d = float(dists.min())
        if min_d > 5.0:
            continue
        rkey = (pa["chain"], pa["resseq"], pa["resname"])
        rec = pocket_res_map.get(rkey)
        if rec is None:
            rec = {
                "chain": pa["chain"],
                "resseq": pa["resseq"],
                "resname": pa["resname"],
                "label": f"{pa['chain']}:{pa['resname']}{pa['resseq']}",
                "min_dist": round(min_d, 2),
                "interactions": set(),
            }
            pocket_res_map[rkey] = rec
        elif min_d < rec["min_dist"]:
            rec["min_dist"] = round(min_d, 2)

        close_l_idxs = np.where(dists <= 4.0)[0]
        for li in close_l_idxs:
            d = float(dists[int(li)])
            la = lig_atoms[int(li)]
            pair_id = (pa["chain"], pa["resseq"], pa["atom"], la["idx"])

            # 1. Steric clash warning (< 2.2 Å)
            if d < 2.2:
                kind = "covalent_proximity" if (pa["resname"] == "CYS" and pa["atom"] == "SG" and la["elem"] == "C") else "clash"
                interactions.append(_mk_contact(kind, pa, la, d))
                rec["interactions"].add(kind)
                continue

            # 2. Cysteine covalent proximity note (2.2 - 3.8 Å)
            if pa["resname"] == "CYS" and pa["atom"] == "SG" and la["elem"] == "C" and d <= 3.8:
                if ("covalent_proximity", pair_id) not in seen_pairs:
                    seen_pairs.add(("covalent_proximity", pair_id))
                    interactions.append(_mk_contact("covalent_proximity", pa, la, d))
                    rec["interactions"].add("covalent_proximity")

            # 3. Salt bridge (<= 4.0 Å) — takes precedence over plain hbond on the same atom pair (charge-assisted H-bond)
            is_salt_pair = False
            if d <= 4.0 and ((pa["pos"] and la["neg"]) or (pa["neg"] and la["pos"])):
                is_salt_pair = True
                if ("salt_bridge", pair_id) not in seen_pairs:
                    seen_pairs.add(("salt_bridge", pair_id))
                    interactions.append(_mk_contact("salt_bridge", pa, la, d))
                    rec["interactions"].add("salt_bridge")

            # 4. Hydrogen bond (<= 3.5 Å, donor <-> acceptor, skipping duplicate pair already recorded as salt_bridge)
            if not is_salt_pair and d <= 3.5 and ((pa["donor"] and la["acceptor"]) or (pa["acceptor"] and la["donor"])):
                if ("hbond", pair_id) not in seen_pairs:
                    seen_pairs.add(("hbond", pair_id))
                    interactions.append(_mk_contact("hbond", pa, la, d))
                    rec["interactions"].add("hbond")

            # 5. Halogen bond (<= 3.5 Å, directional C-X...A >= 115 deg if vector present)
            if d <= 3.5 and la.get("halogen") and pa["elem"] in ("O", "N", "S"):
                ok_angle = True
                if la.get("halogen_vec") is not None:
                    v_xa = (pa["xyz"] - la["xyz"]) / max(d, 1e-6)
                    # cos(180 - theta) = dot(C->X, X->A); theta >= 115° => dot >= cos(65°) = 0.42
                    ok_angle = float(np.dot(la["halogen_vec"], v_xa)) >= 0.42
                if ok_angle and ("halogen_bond", pair_id) not in seen_pairs:
                    seen_pairs.add(("halogen_bond", pair_id))
                    interactions.append(_mk_contact("halogen_bond", pa, la, d))
                    rec["interactions"].add("halogen_bond")

            # 6. Hydrophobic contact (<= 4.0 Å, keep closest per residue)
            if d <= 4.0 and pa["hydro"] and la["hydro"]:
                prev = hydro_best.get(rkey)
                if prev is None or d < prev["distance"]:
                    hydro_best[rkey] = _mk_contact("hydrophobic", pa, la, d)

    for rkey, hcontact in hydro_best.items():
        interactions.append(hcontact)
        if rkey in pocket_res_map:
            pocket_res_map[rkey]["interactions"].add("hydrophobic")

    # 7. Pi-pi stacking (<= 5.0 Å between aromatic centroids)
    for pr in prot_rings:
        rkey = (pr["chain"], pr["resseq"], pr["resname"])
        for lr in lig_rings:
            d = float(np.linalg.norm(pr["center"] - lr["center"]))
            if d <= 5.0:
                cos_ang = abs(float(np.dot(pr["normal"], lr["normal"])))
                ang_deg = math.degrees(math.acos(max(-1.0, min(1.0, cos_ang))))
                geom = "parallel" if ang_deg <= 30.0 else "t_shaped" if ang_deg >= 60.0 else "offset"
                interactions.append({
                    "type": "pi_stack",
                    "geometry": geom,
                    "chain": pr["chain"],
                    "resseq": pr["resseq"],
                    "resname": pr["resname"],
                    "residue_label": f"{pr['chain']}:{pr['resname']}{pr['resseq']}",
                    "protein_atom": "RING",
                    "ligand_atom": "RING",
                    "distance": round(d, 2),
                    "p_xyz": [round(float(v), 3) for v in pr["center"]],
                    "l_xyz": [round(float(v), 3) for v in lr["center"]],
                })
                if rkey in pocket_res_map:
                    pocket_res_map[rkey]["interactions"].add("pi_stack")

    # 8. Cation-pi (<= 5.5 Å)
    for pi in near_p_idx:
        pa = prot_atoms[int(pi)]
        if not pa["pos"]:
            continue
        rkey = (pa["chain"], pa["resseq"], pa["resname"])
        for lr in lig_rings:
            d = float(np.linalg.norm(pa["xyz"] - lr["center"]))
            if d <= 5.5:
                interactions.append({
                    "type": "cation_pi",
                    "chain": pa["chain"],
                    "resseq": pa["resseq"],
                    "resname": pa["resname"],
                    "residue_label": f"{pa['chain']}:{pa['resname']}{pa['resseq']}",
                    "protein_atom": pa["atom"],
                    "ligand_atom": "RING",
                    "distance": round(d, 2),
                    "p_xyz": [round(float(v), 3) for v in pa["xyz"]],
                    "l_xyz": [round(float(v), 3) for v in lr["center"]],
                })
                if rkey in pocket_res_map:
                    pocket_res_map[rkey]["interactions"].add("cation_pi")
                break

    # Deduplicate same (type, residue) keeping shortest contact for clean visualization (except H-bonds where up to 2 per residue is common)
    interactions.sort(key=lambda x: (
        {"clash": 0, "salt_bridge": 1, "hbond": 2, "halogen_bond": 3, "pi_stack": 4, "cation_pi": 5, "covalent_proximity": 6, "hydrophobic": 7}.get(x["type"], 9),
        x["distance"],
    ))
    per_res_type: Dict[Tuple[str, str], int] = defaultdict(int)
    pruned: List[Dict[str, Any]] = []
    for item in interactions:
        cap = 2 if item["type"] in ("hbond", "clash") else 1
        k = (item["type"], item["residue_label"])
        if per_res_type[k] >= cap:
            continue
        per_res_type[k] += 1
        pruned.append(item)

    all_pocket_residues = sorted(
        [
            {**r, "interactions": sorted(r["interactions"])}
            for r in pocket_res_map.values()
        ],
        key=lambda r: (0 if r["interactions"] else 1, r["min_dist"]),
    )
    pocket_residues = all_pocket_residues[:36]
    displayed_interactions = pruned[:48]

    counts = {
        "hbond": sum(1 for x in pruned if x["type"] == "hbond"),
        "salt_bridge": sum(1 for x in pruned if x["type"] == "salt_bridge"),
        "halogen_bond": sum(1 for x in pruned if x["type"] == "halogen_bond"),
        "pi_stack": sum(1 for x in pruned if x["type"] == "pi_stack"),
        "cation_pi": sum(1 for x in pruned if x["type"] == "cation_pi"),
        "hydrophobic": sum(1 for x in pruned if x["type"] == "hydrophobic"),
        "covalent_proximity": sum(1 for x in pruned if x["type"] == "covalent_proximity"),
        "clash": sum(1 for x in pruned if x["type"] == "clash"),
        "pocket_residues": len(all_pocket_residues),
        "total_interactions": len(pruned),
        "displayed_interactions": len(displayed_interactions),
        "truncated": len(pruned) > len(displayed_interactions) or len(all_pocket_residues) > len(pocket_residues),
    }

    caveat = {
        "cocrystal": "Interactions computed geometrically from experimental co-crystal coordinates (water-mediated bridges not included).",
        "docking": "Interactions computed geometrically from QuickVina docked pose (rigid receptor); computational proxy, not experimental crystallography.",
        "boltz2": "Interactions computed geometrically from Boltz-2 predicted co-folded complex; computational model, not experimental crystallography.",
    }.get(source_kind, "Geometric 3D contact analysis.")

    return {
        "source_kind": source_kind,
        "ligand_center": [round(float(v), 3) for v in lig_center],
        "summary": counts,
        "interactions": displayed_interactions,
        "pocket_residues": pocket_residues,
        "caveat": caveat,
    }


def _mk_contact(kind: str, pa: Dict[str, Any], la: Dict[str, Any], dist: float) -> Dict[str, Any]:
    return {
        "type": kind,
        "chain": pa["chain"],
        "resseq": pa["resseq"],
        "resname": pa["resname"],
        "residue_label": f"{pa['chain']}:{pa['resname']}{pa['resseq']}",
        "protein_atom": pa["atom"],
        "ligand_atom": la["atom"],
        "distance": round(dist, 2),
        "p_xyz": [round(float(v), 3) for v in pa["xyz"]],
        "l_xyz": [round(float(v), 3) for v in la["xyz"]],
    }


def analyze_docked_pose(receptor_pdb: str, ligand_sdf: str) -> Dict[str, Any]:
    prot_atoms, prot_rings = _parse_protein_pdb(receptor_pdb)
    lig_atoms, lig_rings = _parse_ligand_sdf(ligand_sdf)
    return _compute_interactions(prot_atoms, prot_rings, lig_atoms, lig_rings, source_kind="docking")


def analyze_cocrystal(receptor_pdb: str, ligand_pdb: str, ref_smiles: Optional[str] = None) -> Dict[str, Any]:
    prot_atoms, prot_rings = _parse_protein_pdb(receptor_pdb)
    lig_atoms, lig_rings = _parse_ligand_pdb(ligand_pdb, ref_smiles=ref_smiles)
    return _compute_interactions(prot_atoms, prot_rings, lig_atoms, lig_rings, source_kind="cocrystal")


def analyze_boltz_complex(cif_path: str, ref_smiles: Optional[str] = None) -> Dict[str, Any]:
    prot_atoms, prot_rings, lig_atoms, lig_rings = _parse_boltz_cif(cif_path, ref_smiles=ref_smiles)
    return _compute_interactions(prot_atoms, prot_rings, lig_atoms, lig_rings, source_kind="boltz2")


def build_pymol_script(
    *,
    title: str,
    complex_filename: str,
    analysis: Dict[str, Any],
    is_cif: bool = False,
    ligand_filename: Optional[str] = None,
) -> str:
    """Generate a clean, publication-ready PyMOL (.pml) script for local visualization."""
    lig_sel = "ref_ligand" if ligand_filename else ("chain L" if is_cif else "organic")
    load_lines = [f"load {complex_filename}, complex"]
    if ligand_filename:
        load_lines.append(f"load {ligand_filename}, ref_ligand")
    lines = [
        f"# PyMOL visualization script generated by CAGenMol-2 x CAGenesis ({title})",
        f"# Place this .pml in the same folder as '{complex_filename}'"
        + (f" and '{ligand_filename}'" if ligand_filename else "")
        + f", then run: pymol {Path(complex_filename).stem}.pml",
        "reinitialize",
        *load_lines,
        "bg_color white",
        "set ray_opaque_background, on",
        "set antialias, 2",
        "set cartoon_fancy_helices, 1",
        "set cartoon_transparency, 0.25",
        "set transparency, 0.72",
        "set dash_gap, 0.25",
        "set dash_radius, 0.07",
        "set label_size, 14",
        "set label_color, gray20",
        "hide everything",
        "show cartoon, polymer.protein",
        "color slate, polymer.protein",
        f"select ligand, {lig_sel}",
        "show sticks, ligand",
        "util.cbac ligand",
        "select pocket_5A, byres (polymer.protein within 5.0 of ligand)",
        "show sticks, pocket_5A and not (name C+O+N and not neighbor ligand)",
        "util.cbaw pocket_5A",
        "create pocket_surface, pocket_5A",
        "show surface, pocket_surface",
        "color gray90, pocket_surface",
        "label pocket_5A and name CA, '%s%s' % (resn, resi)",
    ]
    hb_i = 0
    for item in analysis.get("interactions") or []:
        if item["type"] in ("hbond", "salt_bridge", "halogen_bond", "pi_stack", "cation_pi"):
            hb_i += 1
            px, py, pz = item["p_xyz"]
            lx, ly, lz = item["l_xyz"]
            color = {
                "hbond": "marine",
                "salt_bridge": "orange",
                "halogen_bond": "forest",
                "pi_stack": "purple",
                "cation_pi": "magenta",
            }.get(item["type"], "marine")
            # Use exact detected endpoint coordinates via pseudoatoms so every line matches one exact detected contact
            lines.append(f"pseudoatom p_pt_{hb_i}, pos=[{px:.3f}, {py:.3f}, {pz:.3f}]")
            lines.append(f"pseudoatom l_pt_{hb_i}, pos=[{lx:.3f}, {ly:.3f}, {lz:.3f}]")
            lines.append(f"hide everything, p_pt_{hb_i} or l_pt_{hb_i}")
            lines.append(f"distance contact_{hb_i}, p_pt_{hb_i}, l_pt_{hb_i}")
            lines.append(f"color {color}, contact_{hb_i}")
    lines += [
        "zoom ligand, 8",
        "orient ligand",
    ]
    return "\n".join(lines) + "\n"
