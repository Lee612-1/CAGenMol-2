"""Encode per-atom DrugCLIP hidden tensors for every pocket in a DrugCLIP LMDB.

Runs in the **drugclip** conda env (needs DrugCLIPEncoder).

Writes ONE parquet keyed by pocket_id whose `pocket_atoms_h` column is a
variable-length 2-d float32 list-of-lists (shape [L_atoms, 512]). Use this as
the lookup table for the new 'attn' PocketAdapter during training.

Schema in (DrugCLIP LMDB):  pocket (str), pocket_atoms (list[str]),
                            pocket_coordinates (Nx3 np.ndarray), ...

Schema out (parquet):
    pocket_id (string) — primary key, same as encode_pockets_from_lmdb.py
    pocket_atoms_h (list[list[float, 512]])  — [L_atoms, 512] per pocket
    n_atoms (int32)                          — convenience (len(pocket_atoms_h))
"""

import argparse
import os
import pickle
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lmdb", required=True)
    ap.add_argument("--out", required=True, help="output parquet path")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--dict_dir", required=True)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max_atoms", type=int, default=511,
                    help="hard truncation per pocket; matches DrugCLIP's "
                         "internal cap so the encoder doesn't drop anything "
                         "we wouldn't have kept.")
    ap.add_argument("--limit", type=int, default=-1,
                    help="optional cap on number of entries (smoke testing)")
    ap.add_argument("--dedup", action="store_true",
                    help="keep only the FIRST instance per `pocket` field")
    ap.add_argument("--shard_size", type=int, default=20000,
                    help="rows per output parquet shard (atom tensors are "
                         "heavy, so shards keep peak memory bounded)")
    args = ap.parse_args()

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from drugclip_encoder import DrugCLIPEncoder

    import lmdb
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    from tqdm import tqdm

    print(f"==> loading DrugCLIP encoder from {args.checkpoint}")
    enc = DrugCLIPEncoder(checkpoint=args.checkpoint,
                          dict_dir=args.dict_dir,
                          device=args.device)

    print(f"==> opening LMDB {args.lmdb}")
    env = lmdb.open(args.lmdb, subdir=False, readonly=True, lock=False,
                    readahead=False, meminit=False)
    seen = set()
    out_dir = args.out
    if not out_dir.endswith(".parquet"):
        os.makedirs(out_dir, exist_ok=True)
        shard_path = lambda i: os.path.join(out_dir, f"shard_{i:05d}.parquet")
    else:
        os.makedirs(os.path.dirname(os.path.abspath(out_dir)) or ".", exist_ok=True)
        shard_path = lambda i: out_dir if i == 0 else \
                     out_dir.replace(".parquet", f".{i:05d}.parquet")

    n_in = 0
    n_kept = 0
    n_shard = 0
    pocket_ids: list[str] = []
    atoms_list: list[list[str]] = []
    coords_list: list = []
    saw_keys = []

    def flush(idx: int):
        nonlocal pocket_ids, atoms_list, coords_list, n_kept
        if not pocket_ids:
            return
        print(f"   shard {idx}: encoding {len(pocket_ids)} pockets ...")
        hs, mask = enc.encode_pocket_atoms_batch(
            atoms_list, coords_list, batch_size=args.batch_size,
        )
        # Convert to list-of-lists, trimmed by mask.
        rows = []
        for i, pid in enumerate(pocket_ids):
            L = int(mask[i].sum())
            h = hs[i, :L].astype("float32")
            rows.append({"pocket_id": pid,
                         "pocket_atoms_h": h.tolist(),
                         "n_atoms": L})
        table = pa.Table.from_pylist(rows)
        path = shard_path(idx)
        pq.write_table(table, path)
        print(f"   wrote {path}  ({len(rows)} rows)")
        pocket_ids.clear(); atoms_list.clear(); coords_list.clear()

    with env.begin() as txn:
        cur = txn.cursor()
        for raw_key, raw_val in tqdm(cur):
            try:
                row = pickle.loads(raw_val)
            except Exception:
                continue
            n_in += 1
            pid = row.get("pocket")
            if pid is None:
                continue
            if args.dedup and pid in seen:
                continue
            seen.add(pid)

            atoms = list(row.get("pocket_atoms", []))
            coords = list(row.get("pocket_coordinates", []))
            if not atoms or not coords:
                continue
            if len(atoms) > args.max_atoms:
                atoms = atoms[:args.max_atoms]
                coords = coords[:args.max_atoms]

            disambiguated_pid = f"{pid}#{n_in}" if not args.dedup else pid
            pocket_ids.append(disambiguated_pid)
            atoms_list.append(atoms)
            coords_list.append(coords)
            n_kept += 1

            if len(pocket_ids) >= args.shard_size:
                flush(n_shard); n_shard += 1
            if args.limit > 0 and n_kept >= args.limit:
                break

    flush(n_shard)
    print(f"==> {n_kept} pockets encoded ({n_in} read; "
          f"dedup={'on' if args.dedup else 'off'})")


if __name__ == "__main__":
    main()
