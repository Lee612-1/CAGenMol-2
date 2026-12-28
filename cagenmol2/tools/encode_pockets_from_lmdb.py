"""Read DrugCLIP-format LMDB (e.g., train_no_test_af/train.lmdb), encode every
unique pocket via DrugCLIP, write a parquet of (pocket_id, pocket_emb).

Schema in:
    LMDB row pickle dict with at least: pocket (pdb code str), pocket_atoms (list),
    pocket_coordinates (Nx3 np.ndarray)

Schema out:
    pocket_id (string) — primary key, taken from the LMDB `pocket` field plus
                          a row counter to disambiguate augmented variants
    pocket_emb (list[float] length 128)

Runs in the drugclip conda env.
"""

import argparse
import os
import pickle
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lmdb", required=True, help="path to .lmdb (e.g., train.lmdb)")
    ap.add_argument("--out", required=True, help="output parquet path")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--dict_dir", required=True)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=-1,
                    help="optional cap on number of entries (for smoke testing)")
    ap.add_argument("--dedup", action="store_true",
                    help="keep only the FIRST instance per `pocket` field")
    args = ap.parse_args()

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from drugclip_encoder import DrugCLIPEncoder

    import lmdb
    import pyarrow as pa
    import pyarrow.parquet as pq
    from tqdm import tqdm

    print(f"==> loading DrugCLIP encoder from {args.checkpoint}")
    enc = DrugCLIPEncoder(checkpoint=args.checkpoint, dict_dir=args.dict_dir, device=args.device)

    print(f"==> opening LMDB {args.lmdb}")
    env = lmdb.open(args.lmdb, subdir=False, readonly=True, lock=False,
                    readahead=False, meminit=False)
    seen_ids = set()
    rows_to_encode = []   # list of (pocket_id, atoms, coords)
    with env.begin() as txn:
        cursor = txn.cursor()
        n_seen = 0
        for k, v in cursor:
            n_seen += 1
            if args.limit > 0 and len(rows_to_encode) >= args.limit:
                break
            try:
                data = pickle.loads(v)
            except Exception:
                continue
            pocket_id_base = data.get("pocket")
            atoms = data.get("pocket_atoms")
            coords = data.get("pocket_coordinates")
            if atoms is None or coords is None:
                continue
            # `coords` may be ndarray or list-of-lists
            try:
                coords = [list(map(float, c)) for c in coords]
            except Exception:
                continue
            atoms = [str(a) for a in atoms]
            if not atoms or not coords or len(atoms) != len(coords):
                continue
            if args.dedup:
                if pocket_id_base in seen_ids:
                    continue
                seen_ids.add(pocket_id_base)
                pocket_id = pocket_id_base
            else:
                # disambiguate augmented variants with the LMDB row counter
                pocket_id = f"{pocket_id_base}_{n_seen:07d}"
            rows_to_encode.append((pocket_id, atoms, coords))
    env.close()
    print(f"==> queued {len(rows_to_encode)} pockets")

    print(f"==> encoding in batches of {args.batch_size}")
    out_rows = []
    for i in tqdm(range(0, len(rows_to_encode), args.batch_size)):
        chunk = rows_to_encode[i:i + args.batch_size]
        atoms_list = [c[1] for c in chunk]
        coords_list = [c[2] for c in chunk]
        embs = enc.encode_pockets_batch(atoms_list, coords_list, batch_size=args.batch_size)
        for (pid, _, _), e in zip(chunk, embs):
            out_rows.append({"pocket_id": pid, "pocket_emb": e.tolist()})

    print(f"==> writing {len(out_rows)} rows to {args.out}")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    pq.write_table(pa.Table.from_pylist(out_rows), args.out)
    print("done")


if __name__ == "__main__":
    main()
