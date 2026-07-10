"""Build a mol library parquet from an LMDB. Supports two source schemas:

  1. **DrugCLIP train LMDB** (`/mnt/sdb/liyanting/drugclip_data/extracted/
     train_no_test_af/train.lmdb`)
       value = pickle.dumps({"smi": str, "atoms":..., "pocket_atoms":..., ...})
       → SMILES taken from `smi`. All 5 props (logp/mw/qed/sa/mol_mr) computed
       from RDKit.

  2. **safe-gpt-prop LMDB** (`/mnt/sdb/liyanting/safe-gpt-prop/data.lmdb`)
       value = JSON {"safe":..., "smiles":..., "logp":..., "mw":..., "qed":...}
       → SMILES taken from `smiles`. `logp/mw/qed` reused from the row;
       `sa` and `mol_mr` computed from RDKit.

Output schema (matches build_pocket_dataset.py's input expectations):
    safe (string), smiles (string), logp/mw/qed/sa/mol_mr (float)
"""

import argparse
import json
import multiprocessing as mp
import os
import pickle
import sys

from rdkit import Chem, RDLogger, RDConfig
from rdkit.Chem import Crippen, Descriptors, QED
sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
import sascorer  # noqa: E402
import safe as sf  # noqa: E402

RDLogger.DisableLog("rdApp.*")


def _decode_value(value_bytes):
    """Return a dict whether the value is pickle or JSON encoded."""
    # JSON path (utf-8 decodable + starts with '{').
    try:
        s = value_bytes.decode("utf-8")
        if s.startswith("{"):
            return json.loads(s), "json"
    except (UnicodeDecodeError, json.JSONDecodeError):
        pass
    try:
        return pickle.loads(value_bytes), "pickle"
    except Exception:
        return None, None


def _process_row(args_):
    smi, pre_props = args_     # pre_props: dict with logp/mw/qed if known, else {}
    if not smi:
        return None
    mol = Chem.MolFromSmiles(smi)
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    try:
        safe_str = sf.encode(smi)
    except Exception:
        return None
    if not safe_str:
        return None
    try:
        logp = float(pre_props.get("logp") if pre_props.get("logp") is not None
                     else Crippen.MolLogP(mol))
        mw = float(pre_props.get("mw") if pre_props.get("mw") is not None
                   else Descriptors.MolWt(mol))
        qed = float(pre_props.get("qed") if pre_props.get("qed") is not None
                    else QED.qed(mol))
        sa = float(pre_props.get("sa") if pre_props.get("sa") is not None
                   else sascorer.calculateScore(mol))
        mol_mr = float(pre_props.get("mol_mr") if pre_props.get("mol_mr") is not None
                       else Crippen.MolMR(mol))
    except Exception:
        return None
    for v in (logp, mw, qed, sa, mol_mr):
        if v != v:
            return None
    return {"safe": safe_str, "smiles": Chem.MolToSmiles(mol),
            "logp": logp, "mw": mw, "qed": qed, "sa": sa, "mol_mr": mol_mr}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lmdb", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--num_workers", type=int, default=max(mp.cpu_count() - 2, 2))
    ap.add_argument("--limit", type=int, default=-1)
    ap.add_argument("--subdir", action="store_true",
                    help="LMDB is a directory (safe-gpt-prop style); default is "
                         "single-file (DrugCLIP train.lmdb style)")
    ap.add_argument("--tail", action="store_true",
                    help="when --limit N is set, take the LAST N entries in cursor "
                         "order instead of the first (recommended for safe-gpt-prop "
                         "to grab the corpus tail unlikely to overlap with prior "
                         "training exposure)")
    args = ap.parse_args()

    import lmdb
    import pyarrow as pa
    import pyarrow.parquet as pq
    from tqdm import tqdm

    print(f"==> reading SMILES + pre-computed props from {args.lmdb}")
    env = lmdb.open(args.lmdb, subdir=args.subdir, readonly=True, lock=False,
                    readahead=False, meminit=False, max_readers=512)
    rows_to_process = []
    seen_smi = set()

    def _iter_kv(txn, tail: bool):
        cursor = txn.cursor()
        if tail:
            cursor.last()
            while True:
                k, v = cursor.item()
                if k:
                    yield k, v
                if not cursor.prev():
                    break
        else:
            for k, v in cursor:
                yield k, v

    with env.begin() as txn:
        for k, v in _iter_kv(txn, args.tail):
            if k == b"__len__" or k == b"__keys__":
                continue
            if args.limit > 0 and len(rows_to_process) >= args.limit:
                break
            data, fmt = _decode_value(v)
            if data is None:
                continue
            # DrugCLIP pickle: SMILES in 'smi'. safe-gpt-prop JSON: 'smiles'.
            smi = data.get("smi") or data.get("smiles")
            if not smi or smi in seen_smi:
                continue
            seen_smi.add(smi)
            pre = {k: data.get(k) for k in ("logp", "mw", "qed", "sa", "mol_mr")}
            rows_to_process.append((smi, pre))
    env.close()
    print(f"==> {len(rows_to_process)} unique SMILES ({'tail' if args.tail else 'head'} of LMDB)")

    print(f"==> processing in {args.num_workers}-way pool")
    rows = []
    pool = mp.Pool(args.num_workers)
    for r in tqdm(pool.imap_unordered(_process_row, rows_to_process, chunksize=128),
                   total=len(rows_to_process)):
        if r is not None:
            rows.append(r)
    pool.close(); pool.join()
    print(f"==> {len(rows)} mols survived processing")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), args.out)
    print(f"==> wrote {args.out}")


if __name__ == "__main__":
    main()
