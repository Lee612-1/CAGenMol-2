"""Prepare pocket records for prospective (wet-lab) targets from raw PDB IDs.

Runs in the **drugclip** conda env (needs BioPython + RDKit + the DrugCLIP
encoder / unicore / torch 1.13). For each PDB id:

  1. fetch <ID>.pdb from RCSB (or use a local --pdb_dir copy),
  2. auto-select the reference (co-crystal) ligand = the HETATM residue with the
     most heavy atoms after dropping waters / ions / common buffers,
     (override with --lig_resname / --lig_chain),
  3. box center = centroid of the reference-ligand heavy atoms,
  4. write a protein-only receptor.pdb (ATOM records only),
  5. reference SMILES from the RCSB chemical-component dictionary (fallback:
     RDKit bond-perception on the ligand PDB block),
  6. pocket = heavy atoms within 10 A of the center (model definition),
  7. DrugCLIP-encode -> pocket_emb [128] and pocket_atoms_h [L,512].

Output: a single pickle (list of records) whose schema matches the existing
test_prep_attn.pkl records consumed by scripts/efo_inference.py:
    key, receptor_pdb, ligand_sdf, ligand_smiles, ligand_center, box_size,
    pocket_emb (128,), pocket_atoms_h (L,512).

Usage
-----
    conda run -n drugclip env DRUGCLIP_REPO=/path/to/DrugCLIP \\
      python cagenmol2/scripts/prep_target_from_pdb.py --pdb_ids 4CI1 6GFZ \\
        --checkpoint /path/to/drugclip/checkpoint_best.pt \\
        --dict_dir /path/to/DrugCLIP/data \\
        --out runs/targets_prep.pkl
"""

import argparse
import os
import pickle
import sys
import urllib.request
from collections import defaultdict

import numpy as np

# Waters, ions, and common crystallization additives that are never the ligand.
_SKIP_HET = {
    "HOH", "DOD", "WAT",
    "ZN", "MG", "CA", "NA", "K", "CL", "MN", "FE", "CU", "NI", "CO", "CD", "HG",
    "SO4", "PO4", "PI", "PType", "NO3", "ACT", "FMT", "GOL", "EDO", "PEG", "PG4",
    "PGE", "1PE", "DMS", "MPD", "TRS", "BME", "IOD", "BR", "FLC", "CIT", "MES",
    "EPE", "IMD", "ACY", "TLA", "MLI", "SCN", "AZI", "NH4", "BCT", "CO3",
}


# ------------------------------------------------------------------ PDB I/O
def _fetch_pdb(pdb_id: str, pdb_dir: str) -> str:
    os.makedirs(pdb_dir, exist_ok=True)
    dest = os.path.join(pdb_dir, f"{pdb_id.upper()}.pdb")
    if os.path.exists(dest) and os.path.getsize(dest) > 1000:
        return dest
    url = f"https://files.rcsb.org/download/{pdb_id.upper()}.pdb"
    print(f"    fetching {url}")
    urllib.request.urlretrieve(url, dest)
    return dest


def _atom_element(line: str) -> str:
    el = line[76:78].strip()
    if not el:
        el = line[12:16].strip()[0:1]
    return el.upper()


def _iter_atom_lines(pdb_path):
    with open(pdb_path) as fh:
        for line in fh:
            rec = line[0:6].strip()
            if rec in ("ATOM", "HETATM"):
                yield rec, line


def _select_ligand(pdb_path, lig_resname=None, lig_chain=None):
    """Return (resname, chain, resseq, heavy_atom_coords[list], het_lines[list])."""
    groups = defaultdict(list)          # (resname,chain,resseq) -> list[line]
    for rec, line in _iter_atom_lines(pdb_path):
        if rec != "HETATM":
            continue
        resname = line[17:20].strip()
        if resname in _SKIP_HET:
            continue
        chain = line[21:22].strip()
        resseq = line[22:26].strip()
        groups[(resname, chain, resseq)].append(line)

    def heavy_coords(lines):
        out = []
        for ln in lines:
            if _atom_element(ln) == "H":
                continue
            out.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
        return out

    cands = []
    for (rn, ch, rs), lines in groups.items():
        hc = heavy_coords(lines)
        if len(hc) < 6:                 # too small to be a real ligand
            continue
        cands.append((rn, ch, rs, hc, lines))
    if not cands:
        raise RuntimeError(f"no drug-like HETATM ligand found in {pdb_path}")

    # Report all candidates for transparency.
    print("    ligand candidates (resname/chain/resseq/n_heavy):")
    for rn, ch, rs, hc, _ in sorted(cands, key=lambda c: -len(c[3])):
        print(f"      {rn:>4} {ch or '-'} {rs:>5}  {len(hc)}")

    if lig_resname:
        cands = [c for c in cands if c[0] == lig_resname]
        if lig_chain:
            cands = [c for c in cands if c[1] == lig_chain]
        if not cands:
            raise RuntimeError(f"--lig_resname {lig_resname} not found")
    # pick the largest (ties -> first encountered)
    rn, ch, rs, hc, lines = max(cands, key=lambda c: len(c[3]))
    print(f"    -> selected ligand {rn} chain {ch or '-'} resseq {rs} "
          f"({len(hc)} heavy atoms)")
    return rn, ch, rs, hc, lines


def _write_receptor(pdb_path, out_path):
    """Protein-only receptor: ATOM records, drop all HETATM/water. Keep only the
    first model, strip altloc B+."""
    n = 0
    with open(out_path, "w") as out:
        for rec, line in _iter_atom_lines(pdb_path):
            if rec != "ATOM":
                continue
            altloc = line[16:17]
            if altloc not in (" ", "A"):
                continue
            out.write(line)
            n += 1
        out.write("END\n")
    print(f"    wrote receptor ({n} protein atoms) -> {out_path}")
    return out_path


def _ligand_smiles(resname, het_lines, pdb_id):
    """Prefer the RCSB chem-comp canonical SMILES; fallback to RDKit perception."""
    # 1) RCSB chemical component dictionary
    try:
        url = f"https://data.rcsb.org/rest/v1/core/chemcomp/{resname}"
        with urllib.request.urlopen(url, timeout=30) as r:
            import json
            data = json.load(r)
        # The canonical SMILES live in the pdbx_chem_comp_descriptor LIST
        # (the summary rcsb_chem_comp_descriptor.SMILES field is often null).
        # Prefer a stereo-canonical entry, else any SMILES.
        smi = None
        pref = None
        for e in data.get("pdbx_chem_comp_descriptor", []) or []:
            t = e.get("type", "")
            d = e.get("descriptor")
            if not d:
                continue
            if t == "SMILES_CANONICAL" and pref is None:
                pref = d
            elif t == "SMILES" and smi is None:
                smi = d
        smi = pref or smi
        if smi:
            print(f"    reference SMILES (RCSB {resname}): {smi}")
            return smi
    except Exception as e:
        print(f"    [warn] RCSB chemcomp lookup failed ({e}); using RDKit perception")
    # 2) RDKit bond perception on the ligand PDB block
    try:
        from rdkit import Chem
        block = "".join(het_lines) + "END\n"
        m = Chem.MolFromPDBBlock(block, removeHs=True, sanitize=True)
        if m is not None:
            smi = Chem.MolToSmiles(m)
            print(f"    reference SMILES (RDKit perception): {smi}")
            return smi
    except Exception as e:
        print(f"    [warn] RDKit perception failed ({e})")
    print("    [warn] no reference SMILES; ref-vina baseline will be skipped")
    return None


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdb_ids", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--dict_dir", required=True)
    ap.add_argument("--pdb_dir", default=None,
                    help="cache dir for downloaded PDBs (default: <out_dir>/pdb)")
    ap.add_argument("--cutoff", type=float, default=10.0)
    ap.add_argument("--box_size", type=float, default=20.0)
    ap.add_argument("--device", default="cuda")
    # per-target ligand overrides: same length as --pdb_ids, "" = auto
    ap.add_argument("--lig_resname", nargs="*", default=None)
    ap.add_argument("--lig_chain", nargs="*", default=None)
    args = ap.parse_args()

    out_dir = os.path.dirname(os.path.abspath(args.out)) or "."
    os.makedirs(out_dir, exist_ok=True)
    pdb_dir = args.pdb_dir or os.path.join(out_dir, "pdb")
    rec_dir = os.path.join(out_dir, "receptors")
    os.makedirs(rec_dir, exist_ok=True)

    def _override(lst, i):
        if not lst or i >= len(lst):
            return None
        return lst[i] or None

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "..", "tools"))
    from pocket_from_protein import pocket_from_pdb
    from drugclip_encoder import DrugCLIPEncoder

    print(f"==> loading DrugCLIP encoder from {args.checkpoint}")
    enc = DrugCLIPEncoder(checkpoint=args.checkpoint, dict_dir=args.dict_dir,
                          device=args.device)

    records = []
    for i, pid in enumerate(args.pdb_ids):
        pid = pid.upper()
        print(f"\n==> target {pid}")
        pdb_path = _fetch_pdb(pid, pdb_dir)
        rn, ch, rs, hc, het_lines = _select_ligand(
            pdb_path, _override(args.lig_resname, i), _override(args.lig_chain, i))
        center = np.asarray(hc, dtype=np.float64).mean(axis=0).tolist()
        print(f"    box center = [{center[0]:.2f}, {center[1]:.2f}, {center[2]:.2f}]")

        receptor_pdb = _write_receptor(pdb_path, os.path.join(rec_dir, f"{pid}_rec.pdb"))
        ligand_smiles = _ligand_smiles(rn, het_lines, pid)

        atoms, coords = pocket_from_pdb(receptor_pdb, center, cutoff=args.cutoff)
        print(f"    pocket: {len(atoms)} atoms within {args.cutoff} A")
        if len(atoms) < 10:
            print("    [warn] very small pocket — check the center / ligand pick")

        pocket_emb = enc.encode_pocket(atoms, coords).astype(np.float32)
        atoms_h, _mask = enc.encode_pocket_atoms(atoms, coords)
        atoms_h = np.asarray(atoms_h, dtype=np.float32)
        print(f"    encoded: pocket_emb {pocket_emb.shape}, "
              f"pocket_atoms_h {atoms_h.shape}")

        records.append({
            "key": pid,
            "pdb_id": pid,
            "receptor_pdb": os.path.abspath(receptor_pdb),
            "ligand_sdf": None,
            "ligand_smiles": ligand_smiles,
            "ligand_resname": rn,
            "ligand_center": [float(c) for c in center],
            "box_size": [float(args.box_size)] * 3,
            "pocket_emb": pocket_emb,
            "pocket_atoms_h": atoms_h,
        })

    with open(args.out, "wb") as f:
        pickle.dump(records, f)
    print(f"\n==> wrote {len(records)} pocket record(s) to {args.out}")


if __name__ == "__main__":
    main()
