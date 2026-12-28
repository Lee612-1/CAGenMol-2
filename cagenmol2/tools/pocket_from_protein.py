"""Convert a full protein (PDB) + a binding-site center into a pocket structure
suitable for DrugCLIP encoding.

Used at inference time: user supplies a PDB and an (x, y, z) center; we keep
heavy atoms within `cutoff` Å of the center and write a pocket file (or
directly call the DrugCLIP encoder when imported as a module).

Public API:
    pocket_from_pdb(pdb_path, center_xyz, cutoff=10.0,
                    skip_waters=True, skip_hetero=True)
        -> (atoms: List[str], coords: List[List[float]])

CLI:
    python pocket_from_protein.py --pdb 1abc.pdb \\
        --center 12.3 45.6 78.9 --cutoff 10.0 --out pocket.json
"""

import argparse
import json
import os
import sys
from typing import List, Sequence, Tuple


def _parse_pdb_atoms_with_biopython(pdb_path: str, skip_waters: bool, skip_hetero: bool):
    from Bio.PDB import PDBParser
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("p", pdb_path)
    atoms = []
    coords = []
    for atom in structure.get_atoms():
        if atom.element == "H":
            continue
        res = atom.get_parent()
        hetflag = res.get_full_id()[3][0]
        if hetflag == "W" and skip_waters:
            continue
        if hetflag.strip() and skip_hetero:
            continue
        sym = atom.element.strip() if atom.element else atom.name.strip()[0]
        atoms.append(sym)
        coords.append([float(c) for c in atom.coord])
    return atoms, coords


def _parse_pdb_atoms_plain(pdb_path: str, skip_waters: bool, skip_hetero: bool):
    """Minimal PDB parser fallback when Biopython is not installed.

    Only handles ATOM/HETATM lines in the canonical fixed-column layout.
    """
    atoms = []
    coords = []
    with open(pdb_path) as fh:
        for line in fh:
            if not (line.startswith("ATOM") or line.startswith("HETATM")):
                continue
            res_name = line[17:20].strip()
            if res_name == "HOH" and skip_waters:
                continue
            if line.startswith("HETATM") and skip_hetero and res_name != "HOH":
                continue
            element = line[76:78].strip()
            atom_name = line[12:16].strip()
            sym = element or atom_name[0:1]
            if sym == "H":
                continue
            try:
                x = float(line[30:38]); y = float(line[38:46]); z = float(line[46:54])
            except ValueError:
                continue
            atoms.append(sym)
            coords.append([x, y, z])
    return atoms, coords


def pocket_from_pdb(
    pdb_path: str,
    center_xyz: Sequence[float],
    cutoff: float = 10.0,
    skip_waters: bool = True,
    skip_hetero: bool = True,
) -> Tuple[List[str], List[List[float]]]:
    """Heavy atoms within `cutoff` Å of `center_xyz` from `pdb_path`.

    Returns (atoms, coords) where each atom symbol is one of the DrugCLIP pocket
    dict elements (C, N, O, S — anything else gets mapped to [UNK] downstream).
    """
    try:
        atoms, coords = _parse_pdb_atoms_with_biopython(pdb_path, skip_waters, skip_hetero)
    except Exception:
        atoms, coords = _parse_pdb_atoms_plain(pdb_path, skip_waters, skip_hetero)

    cx, cy, cz = float(center_xyz[0]), float(center_xyz[1]), float(center_xyz[2])
    cut2 = float(cutoff) * float(cutoff)
    keep_atoms, keep_coords = [], []
    for sym, (x, y, z) in zip(atoms, coords):
        dx, dy, dz = x - cx, y - cy, z - cz
        if dx * dx + dy * dy + dz * dz <= cut2:
            keep_atoms.append(sym)
            keep_coords.append([x, y, z])
    return keep_atoms, keep_coords


def pocket_from_ligand_pdb(
    pdb_path: str,
    ligand_pdb_or_sdf: str,
    cutoff: float = 8.0,
    skip_waters: bool = True,
) -> Tuple[List[str], List[List[float]]]:
    """Variant: pocket = heavy atoms within `cutoff` Å of any ligand atom."""
    rec_atoms, rec_coords = _parse_pdb_atoms_with_biopython(pdb_path, skip_waters, True)
    if ligand_pdb_or_sdf.endswith(".sdf"):
        from rdkit import Chem
        mol = next(iter(Chem.SDMolSupplier(ligand_pdb_or_sdf, removeHs=True)))
        if mol is None:
            raise ValueError(f"Could not read ligand from {ligand_pdb_or_sdf}")
        conf = mol.GetConformer()
        lig_coords = [[float(conf.GetAtomPosition(i).x),
                       float(conf.GetAtomPosition(i).y),
                       float(conf.GetAtomPosition(i).z)]
                      for i in range(mol.GetNumAtoms())]
    else:
        _, lig_coords = _parse_pdb_atoms_with_biopython(ligand_pdb_or_sdf, True, False)

    import numpy as np
    R = np.asarray(rec_coords, dtype=np.float32)
    L = np.asarray(lig_coords, dtype=np.float32)
    diff = R[:, None, :] - L[None, :, :]
    d2 = (diff * diff).sum(axis=-1)
    min_d2 = d2.min(axis=1)
    keep = min_d2 <= float(cutoff) * float(cutoff)
    return [rec_atoms[i] for i in range(len(rec_atoms)) if keep[i]], \
           [rec_coords[i] for i in range(len(rec_coords)) if keep[i]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdb", required=True, help="full protein PDB path")
    ap.add_argument("--center", nargs=3, type=float, metavar=("X", "Y", "Z"),
                    help="binding-site center coordinates")
    ap.add_argument("--ligand", default=None,
                    help="alternative: a ligand PDB/SDF — pocket is union of "
                         "atoms within --cutoff of any ligand atom")
    ap.add_argument("--cutoff", type=float, default=10.0,
                    help="Å radius for the pocket (default 10.0 for center; "
                         "use 6-8 for ligand-based extraction)")
    ap.add_argument("--out", default=None, help="output JSON path (default stdout)")
    args = ap.parse_args()

    if args.ligand:
        atoms, coords = pocket_from_ligand_pdb(args.pdb, args.ligand, cutoff=args.cutoff)
    elif args.center:
        atoms, coords = pocket_from_pdb(args.pdb, args.center, cutoff=args.cutoff)
    else:
        print("error: must give either --center or --ligand", file=sys.stderr)
        sys.exit(2)

    out = {"atoms": atoms, "coords": coords,
           "n_atoms": len(atoms), "source_pdb": os.path.abspath(args.pdb)}
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(out, fh)
        print(f"wrote {len(atoms)} atoms to {args.out}")
    else:
        json.dump(out, sys.stdout)
        print()


if __name__ == "__main__":
    main()
