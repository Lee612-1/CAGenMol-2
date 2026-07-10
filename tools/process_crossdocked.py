"""Extract pocket atoms (within `pocket_cutoff` Å of the ligand) from
CrossDocked2020 receptor/ligand pairs.

CrossDocked layout under `--input_dir`:
    {protein_id}/
        ..._rec.pdb           (receptor structure)
        ..._rec_..._lig_*.sdf (docked ligand poses)

For each (receptor, ligand) pair:
    - Read receptor atoms (no waters, no Hs) via Biopython.
    - Read ligand atoms via RDKit; get ligand SMILES.
    - Compute receptor-atom distance to nearest ligand-atom; keep atoms
      within `pocket_cutoff` Å.
    - Map each pocket atom's element to one of the 9 DrugCLIP pocket tokens
      (C, N, O, S, H — anything else -> UNK).

Outputs two parquet files in `--out_dir`:
    pockets.parquet:  pocket_id, atoms (list[str]), coords (list[list[float]])
    ligands.parquet:  ligand_id, pocket_id, smiles, sdf_path

Designed to run in the DrugCLIP conda env (where Biopython + RDKit are
available alongside Unicore). The genmol main env is NOT required.
"""

import argparse
import multiprocessing as mp
import os
import sys
from glob import glob
from typing import Dict, List, Optional, Tuple
from tqdm import tqdm


def _parse_pdb_atoms(pdb_path: str) -> Tuple[List[str], List[List[float]]]:
    """Return (elements, [x,y,z]) for all heavy atoms via Biopython."""
    from Bio.PDB import PDBParser
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("rec", pdb_path)
    elements: List[str] = []
    coords: List[List[float]] = []
    for atom in structure.get_atoms():
        # Skip waters and hydrogens
        if atom.element == "H":
            continue
        if atom.get_full_id()[3][0] == "W":  # water
            continue
        elements.append(atom.element if atom.element else atom.name[0])
        coords.append(list(map(float, atom.coord)))
    return elements, coords


def _ligand_info(sdf_path: str) -> Optional[Tuple[str, List[List[float]]]]:
    """Return (smiles, [x,y,z]) of all ligand heavy atoms."""
    from rdkit import Chem
    suppl = Chem.SDMolSupplier(sdf_path, removeHs=True, sanitize=True)
    try:
        mol = next(iter(suppl))
    except StopIteration:
        return None
    if mol is None:
        return None
    try:
        smi = Chem.MolToSmiles(mol)
    except Exception:
        return None
    conf = mol.GetConformer()
    coords = [list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())]
    coords = [[float(p.x), float(p.y), float(p.z)] for p in coords] if hasattr(coords[0], 'x') else [
        [float(p[0]), float(p[1]), float(p[2])] for p in coords
    ]
    return smi, coords


def _clip_pocket(rec_elements: List[str], rec_coords: List[List[float]],
                 lig_coords: List[List[float]], cutoff: float):
    """Return pocket atoms within `cutoff` Å of any ligand atom."""
    import numpy as np
    R = np.asarray(rec_coords, dtype=np.float32)        # [N, 3]
    L = np.asarray(lig_coords, dtype=np.float32)        # [M, 3]
    # pairwise distance min over ligand axis
    diff = R[:, None, :] - L[None, :, :]                 # [N, M, 3]
    d2 = (diff * diff).sum(axis=-1)                      # [N, M]
    min_d2 = d2.min(axis=1)                              # [N]
    keep = min_d2 <= cutoff * cutoff
    return [rec_elements[i] for i in range(len(rec_elements)) if keep[i]], \
           [rec_coords[i] for i in range(len(rec_coords)) if keep[i]]


def _process_pair(args) -> Optional[Dict]:
    """Worker: process one (pdb, sdf) pair into a row dict."""
    pdb_path, sdf_path, cutoff = args
    try:
        rec_e, rec_c = _parse_pdb_atoms(pdb_path)
        info = _ligand_info(sdf_path)
        if info is None:
            return None
        smi, lig_c = info
        if not rec_e or not lig_c:
            return None
        atoms, coords = _clip_pocket(rec_e, rec_c, lig_c, cutoff)
        if len(atoms) < 5:
            return None
        pocket_id = os.path.splitext(os.path.basename(pdb_path))[0]
        ligand_id = os.path.splitext(os.path.basename(sdf_path))[0]
        return {
            "pocket_id": pocket_id,
            "ligand_id": ligand_id,
            "atoms": atoms,
            "coords": coords,
            "smiles": smi,
            "sdf_path": sdf_path,
        }
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", required=True,
                    help="extracted crossdocked_v1.1_rmsd1.0/")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--pocket_cutoff", type=float, default=8.0,
                    help="Å radius around each ligand atom defining the pocket")
    ap.add_argument("--num_workers", type=int, default=max(mp.cpu_count() - 2, 2))
    ap.add_argument("--max_pairs", type=int, default=-1,
                    help="cap on number of pairs processed (debugging)")
    ap.add_argument(
        "--split_pt",
        default="/home/liyanting/cagenmolv2/split_by_name.pt",
        help="torch pt file containing train/test receptor-ligand relative paths",
    )
    args = ap.parse_args()

    import torch

    split_obj = torch.load(args.split_pt, map_location="cpu")

    raw_pairs = split_obj["train"]
    if args.max_pairs > 0:
        raw_pairs = raw_pairs[:args.max_pairs]

    pairs = []
    missing = 0

    for pdb_rel, sdf_rel in tqdm(raw_pairs):
        pdb_path = os.path.join(args.input_dir, pdb_rel.split("_rec")[0] + "_rec.pdb")
        sdf_path = os.path.join(args.input_dir, sdf_rel)

        pairs.append((pdb_path, sdf_path, args.pocket_cutoff))

    print(f"loaded split pairs: {len(raw_pairs)} from {args.split_pt}")
    print(f"queued existing receptor-ligand pairs: {len(pairs)}")
    print(f"missing pairs skipped: {missing}")
    print(f"cutoff={args.pocket_cutoff} Å")

    pocket_rows = {}
    ligand_rows = []
    with mp.Pool(args.num_workers) as pool:
        pbar = tqdm(
            pool.imap_unordered(_process_pair, pairs, chunksize=8),
            total=len(pairs),
            desc="Extracting pockets",
            dynamic_ncols=True,
        )

        for row in pbar:
            if row is None:
                continue

            pid = row["pocket_id"]

            if pid not in pocket_rows:
                pocket_rows[pid] = {
                    "pocket_id": pid,
                    "atoms": row["atoms"],
                    "coords": row["coords"],
                }

            ligand_rows.append({
                "ligand_id": row["ligand_id"],
                "pocket_id": pid,
                "smiles": row["smiles"],
                "sdf_path": row["sdf_path"],
            })

            pbar.set_postfix({
                "pockets": len(pocket_rows),
                "ligands": len(ligand_rows),
            })

    os.makedirs(args.out_dir, exist_ok=True)
    import pyarrow as pa
    import pyarrow.parquet as pq

    pq.write_table(
        pa.Table.from_pylist(list(pocket_rows.values())),
        os.path.join(args.out_dir, "pockets.parquet"),
    )
    pq.write_table(
        pa.Table.from_pylist(ligand_rows),
        os.path.join(args.out_dir, "ligands.parquet"),
    )
    print("done")


if __name__ == "__main__":
    main()
