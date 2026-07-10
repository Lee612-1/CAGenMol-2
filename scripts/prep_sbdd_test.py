"""Stage 1 — prep CrossDocked2020 SBDD test pockets for evaluation.

Runs in the **drugclip** conda env (needs DrugCLIP encoder).

Reads `/home/lyt/cagenmolv2/split_by_name.pt` (100 test pockets), and for each:
  - parses the pre-cut pocket10 PDB (heavy atoms inside 10 Å of ligand);
  - encodes it with DrugCLIP into a 128-d pocket_emb (L2-normalized);
  - reads the reference ligand SDF -> SMILES + center of mass (for Vina box);
  - locates the full receptor PDB (parent dir).

Output (pickle):
  list of dicts with keys:
    key                 - "BSD_ASPTE_1_130_0/2z3h_..."  (the original split id)
    pocket_pdb          - absolute path to *_pocket10.pdb
    receptor_pdb        - absolute path to *_rec.pdb (full protein, for Vina)
    ligand_sdf          - absolute path to *.sdf
    ligand_smiles       - canonical SMILES from the SDF
    ligand_center       - [x, y, z] center of mass of ligand heavy atoms (box_center)
    pocket_emb          - [128] float32 numpy (L2-normalized DrugCLIP embedding)
"""

import argparse
import os
import pickle
import sys
from typing import List

import numpy as np
import torch


def _read_receptor_heavy_atoms(receptor_pdb: str):
    """Parse heavy atoms from a receptor PDB."""
    atoms = []
    coords = []
    with open(receptor_pdb, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if not (line.startswith("ATOM") or line.startswith("HETATM")):
                continue
            res_name = line[17:20].strip()
            if res_name == "HOH":
                continue
            if line.startswith("HETATM") and res_name != "MSE":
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
            atoms.append(sym.upper())
            coords.append([x, y, z])
    return atoms, coords


def cut_pocket(receptor_pdb: str, ligand_coords: np.ndarray, cutoff: float = 10.0):
    """Cut the receptor heavy atoms within `cutoff` Å of ANY ligand atom.

    This is the same definition CrossDocked uses for `*_pocket10.pdb` (the
    pre-cut files are missing from our extraction, so we recreate them).
    """
    all_atoms, all_coords = _read_receptor_heavy_atoms(receptor_pdb)
    if not all_atoms:
        return [], []
    rc = np.asarray(all_coords, dtype=np.float32)         # [N, 3]
    lc = np.asarray(ligand_coords, dtype=np.float32)      # [M, 3]
    # min distance to any ligand atom per receptor atom
    d2 = ((rc[:, None, :] - lc[None, :, :]) ** 2).sum(-1)
    min_d = np.sqrt(d2.min(axis=1))
    keep = min_d <= cutoff
    atoms = [a for a, k in zip(all_atoms, keep) if k]
    coords = [c for c, k in zip(all_coords, keep) if k]
    return atoms, coords


def read_ligand_sdf(sdf_path: str):
    """Return (canonical_smiles, center [3], coords [M,3]) using RDKit."""
    from rdkit import Chem
    suppl = Chem.SDMolSupplier(sdf_path, sanitize=True, removeHs=True)
    mol = next((m for m in suppl if m is not None), None)
    if mol is None:
        return None, None, None
    smi = Chem.MolToSmiles(mol)
    conf = mol.GetConformer(0)
    coords = np.array([[conf.GetAtomPosition(i).x,
                        conf.GetAtomPosition(i).y,
                        conf.GetAtomPosition(i).z]
                       for i in range(mol.GetNumAtoms())])
    center = coords.mean(axis=0).tolist()
    return smi, center, coords


def find_receptor_pdb(crossdocked_root: str, pocket_pdb_rel: str) -> str:
    """The pocket file follows the pattern
        DYR_STAAU_2_158_0/4xe6_X_rec_3fqc_55v_lig_tt_docked_4_pocket10.pdb
    The full receptor is everything up to `_rec.pdb`, i.e.
        DYR_STAAU_2_158_0/4xe6_X_rec.pdb
    """
    sub_dir, fname = os.path.split(pocket_pdb_rel)
    # Strip everything from "_rec_" onward (the docked-pose info) and re-add _rec.pdb
    head = fname.split("_rec")[0] + "_rec.pdb"
    return os.path.join(crossdocked_root, sub_dir, head)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="/home/lyt/cagenmolv2/split_by_name.pt")
    ap.add_argument("--crossdocked_root",
                    default="/home/lyt/cagenmolv2/extracted_crossdocked/crossdocked_v1.1_rmsd1.0")
    ap.add_argument("--checkpoint",
                    default="/home/lyt/cagenmolv2/drugclip_data/checkpoint_best.pt")
    ap.add_argument("--dict_dir",
                    default="/home/lyt/cagenmolv2/DrugCLIP/data")
    ap.add_argument("--out", required=True, help="output pickle path")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=-1,
                    help="optional cap on number of pockets (for smoke testing)")
    args = ap.parse_args()

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "tools"))
    from drugclip_encoder import DrugCLIPEncoder

    print(f"==> loading split {args.split}")
    sp = torch.load(args.split, weights_only=False)
    test_list = sp["test"]
    if args.limit > 0:
        test_list = test_list[:args.limit]
    print(f"    {len(test_list)} test pockets")

    print(f"==> loading DrugCLIP from {args.checkpoint}")
    enc = DrugCLIPEncoder(checkpoint=args.checkpoint, dict_dir=args.dict_dir,
                          device=args.device)

    # Pre-parse all pockets so we can batch the DrugCLIP forward.
    atoms_list = []
    coords_list = []
    meta_list = []
    n_skipped = 0
    for pocket_rel, sdf_rel in test_list:
        ligand_sdf = os.path.join(args.crossdocked_root, sdf_rel)
        receptor_pdb = find_receptor_pdb(args.crossdocked_root, pocket_rel)
        if not os.path.exists(ligand_sdf):
            print(f"    skip (no ligand sdf): {ligand_sdf}")
            n_skipped += 1
            continue
        if not os.path.exists(receptor_pdb):
            print(f"    skip (no receptor): {receptor_pdb}")
            n_skipped += 1
            continue
        smiles, center, lig_coords = read_ligand_sdf(ligand_sdf)
        if smiles is None:
            print(f"    skip (bad sdf): {sdf_rel}")
            n_skipped += 1
            continue
        # cut pocket10 on the fly from receptor + ligand coords
        atoms, coords = cut_pocket(receptor_pdb, lig_coords, cutoff=10.0)
        if len(atoms) < 4:
            print(f"    skip (pocket too small, {len(atoms)} atoms): {pocket_rel}")
            n_skipped += 1
            continue
        atoms_list.append(atoms)
        coords_list.append(coords)
        meta_list.append({
            "key": pocket_rel,
            "pocket_pdb": None,                          # cut on the fly
            "receptor_pdb": receptor_pdb,
            "ligand_sdf": ligand_sdf,
            "ligand_smiles": smiles,
            "ligand_center": [float(c) for c in center],
        })
    print(f"==> {len(meta_list)} pockets prepared ({n_skipped} skipped)")

    print(f"==> encoding {len(atoms_list)} pockets with DrugCLIP")
    # 128-d CLIP-projected (legacy)
    embs = enc.encode_pockets_batch(atoms_list, coords_list, batch_size=16)
    print(f"    pocket_emb  shape={embs.shape}  "
          f"mean ||emb||={np.linalg.norm(embs, axis=1).mean():.4f}")
    # 512-d per-atom (new) — variable length, store per-row [L, 512]
    print(f"==> encoding per-atom pocket hiddens (Uni-Mol 512-d encoder output)")
    hs_pad, mask_pad = enc.encode_pocket_atoms_batch(
        atoms_list, coords_list, batch_size=8,
    )
    print(f"    pocket_atoms_h padded shape={hs_pad.shape}  "
          f"avg L_atoms={mask_pad.sum(1).mean():.1f}")

    out_records: List[dict] = []
    for i, (meta, emb) in enumerate(zip(meta_list, embs)):
        L_i = int(mask_pad[i].sum())
        meta["pocket_emb"] = emb.astype(np.float32)
        meta["pocket_atoms_h"] = hs_pad[i, :L_i].astype(np.float32)   # [L_i, 512]
        out_records.append(meta)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "wb") as f:
        pickle.dump(out_records, f)
    print(f"==> wrote {args.out}")


if __name__ == "__main__":
    main()
