"""Build a mol library from drugclip_data/retrieval/mols.lmdb.

The retrieval LMDB ships with **pre-computed 3D structures** for ~2.94M
commercial diversity-library molecules (ChemDiv, Life Chemicals). Schema
per row (pickle):
    atoms:       list[str]              # atom element symbols
    coordinates: np.ndarray [N_atoms, 3]  # 3D Cartesian, Å
    smi:         str                      # SMILES
    IDs:         str                      # catalog id
    subset:      str                      # source library name

This script:
    1) reads each row,
    2) computes 5 RDKit properties from the SMILES (logp/mw/qed/sa/mol_mr),
    3) encodes the molecule via DrugCLIP mol_encoder **using the existing
       3D coords directly** (skip RDKit ETKDG / MMFFOptimize),
    4) writes one parquet that build_pocket_dataset.py consumes.

Output schema:
    mol_id (str), smiles (str),
    logp/mw/qed/sa/mol_mr (float64),
    mol_emb (list[float, 128]).

Note: the SAFE column is NOT produced here. `safe-mol`'s deps conflict with
the drugclip env. SAFE is computed downstream by build_pocket_dataset.py in
the genmol env, after the stratified pick (only ~100 mols per pocket need
SAFE encoding, vs. 2.94M here).

Runs in the drugclip conda env.
"""

import argparse
import multiprocessing as mp
import numpy as np
import os
import pickle
import sys

from rdkit import Chem, RDLogger, RDConfig
from rdkit.Chem import Crippen, Descriptors, QED
sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
import sascorer  # noqa: E402

RDLogger.DisableLog("rdApp.*")

# NOTE: this script runs in the **drugclip** conda env which doesn't carry
# safe-mol cleanly (safe-mol's transformers pin conflicts with unicore's old
# torch). We therefore output SMILES + 5 props + mol_emb here. The SAFE
# column is computed later by build_pocket_dataset.py in the genmol env,
# which has a working safe-mol install.


def _props_from_smi(smi: str):
    """Return (canon_smiles, logp, mw, qed, sa, mol_mr) or None on failure."""
    if not smi:
        return None
    mol = Chem.MolFromSmiles(smi)
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    try:
        out = (
            Chem.MolToSmiles(mol),
            float(Crippen.MolLogP(mol)),
            float(Descriptors.MolWt(mol)),
            float(QED.qed(mol)),
            float(sascorer.calculateScore(mol)),
            float(Crippen.MolMR(mol)),
        )
    except Exception:
        return None
    for v in out[1:]:
        if v != v:
            return None
    return out


def _process_chunk(args_):
    """Worker: take a list of (mol_id, smi) and return safe+props or None."""
    chunk = args_
    out = []
    for mol_id, smi in chunk:
        r = _props_from_smi(smi)
        if r is None:
            out.append(None)
            continue
        canon_smi, logp, mw, qed, sa, mol_mr = r
        out.append({
            "mol_id": mol_id, "smiles": canon_smi,
            "logp": logp, "mw": mw, "qed": qed, "sa": sa, "mol_mr": mol_mr,
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lmdb", required=True,
                    help="drugclip_data/retrieval/mols.lmdb")
    ap.add_argument("--out", required=True,
                    help="output parquet (single file)")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--dict_dir", required=True)
    ap.add_argument("--num_workers", type=int, default=max(mp.cpu_count() - 2, 2))
    ap.add_argument("--encode_batch_size", type=int, default=64)
    ap.add_argument("--limit", type=int, default=-1)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from drugclip_encoder import DrugCLIPEncoder
    import lmdb
    import numpy as np  # noqa: F811 used in inner function
    import pyarrow as pa
    import pyarrow.parquet as pq
    from tqdm import tqdm

    # ---- pass 1: read all rows (smi + atoms + coords) -----------------------
    print(f"==> reading rows from {args.lmdb}")
    env = lmdb.open(args.lmdb, subdir=False, readonly=True, lock=False,
                    readahead=False, meminit=False, max_readers=512)
    smiles_pairs = []      # [(mol_id, smi)] for property worker
    atoms_per_id = {}      # mol_id -> list[str]
    coords_per_id = {}     # mol_id -> list[list[float]]
    with env.begin() as txn:
        cursor = txn.cursor()
        for i, (k, v) in enumerate(cursor):
            if args.limit > 0 and i >= args.limit:
                break
            try:
                data = pickle.loads(v)
            except Exception:
                continue
            smi = data.get("smi")
            atoms = data.get("atoms")
            coords = data.get("coordinates")
            mol_id = data.get("IDs") or k.decode("ascii", errors="ignore") or str(i)
            if not smi or atoms is None or coords is None:
                continue
            # DrugCLIP convention: `coordinates` is a *list of conformations*
            # (each element is an [N, 3] ndarray). Take the first.
            try:
                if isinstance(coords, (list, tuple)) and len(coords) > 0:
                    first_conf = coords[0]
                else:
                    first_conf = coords
                coords_l = np.asarray(first_conf, dtype=np.float32).tolist()
                if not coords_l or not isinstance(coords_l[0], list):
                    continue
            except Exception:
                continue
            if len(atoms) != len(coords_l):
                continue
            smiles_pairs.append((mol_id, smi))
            atoms_per_id[mol_id] = [str(a) for a in atoms]
            coords_per_id[mol_id] = coords_l
    env.close()
    print(f"    {len(smiles_pairs)} rows with valid (smi, 3D)")

    # ---- pass 2: parallel SAFE + 5 props ------------------------------------
    print(f"==> computing SAFE + 5 props ({args.num_workers}-way pool)")
    pool = mp.Pool(args.num_workers)
    chunks = [smiles_pairs[i:i + 256] for i in range(0, len(smiles_pairs), 256)]
    rows_by_id = {}
    for batch in tqdm(pool.imap(_process_chunk, chunks, chunksize=4), total=len(chunks)):
        for r in batch:
            if r is None:
                continue
            rows_by_id[r["mol_id"]] = r
    pool.close(); pool.join()
    print(f"    {len(rows_by_id)} mols survived RDKit property pass")

    valid_ids = [mid for mid, _ in smiles_pairs if mid in rows_by_id]

    # ---- pass 3: DrugCLIP encode using existing 3D --------------------------
    print(f"==> DrugCLIP mol encoding ({len(valid_ids)} mols, batch={args.encode_batch_size})")
    enc = DrugCLIPEncoder(args.checkpoint, args.dict_dir, args.device)
    embs = enc.encode_mols_batch(
        [atoms_per_id[mid] for mid in valid_ids],
        [coords_per_id[mid] for mid in valid_ids],
        batch_size=args.encode_batch_size,
    )
    print(f"    encoded {embs.shape[0]} mols, dim={embs.shape[1]}")

    # ---- pass 4: write parquet ----------------------------------------------
    print(f"==> writing {args.out}")
    out_rows = []
    for mid, emb in zip(valid_ids, embs):
        r = rows_by_id[mid]
        out_rows.append({
            **r,
            "mol_emb": [float(x) for x in emb.tolist()],
        })
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    pq.write_table(pa.Table.from_pylist(out_rows), args.out)
    print(f"==> wrote {len(out_rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
