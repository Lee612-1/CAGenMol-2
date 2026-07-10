"""Read a parquet of (pocket_id, atoms[list[str]], coords[list[list[float]]])
and write:
    --out       parquet of (pocket_id, pocket_emb[128])      legacy 128-d
    --out_atoms parquet of (pocket_id, pocket_atoms_h[L,512], n_atoms)  (NEW)

Used as the bridge between `process_crossdocked.py` (which extracts pocket
structures from PDB+SDF pairs) and `build_pocket_dataset.py`. Run in the
drugclip conda env.

Input schema:
    pocket_id: string
    atoms:     list[string]
    coords:    list[list[float]]

Output schemas:
    --out:        pocket_id (str), pocket_emb (list[float, 128])
    --out_atoms:  pocket_id (str), pocket_atoms_h (list[list[float, 512]]), n_atoms (int)
"""

import argparse
import os
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_parquet", required=True,
                    help="input pocket-structures parquet")
    ap.add_argument("--out", required=True,
                    help="output 128-d embeddings parquet (legacy linear adapter)")
    ap.add_argument("--out_atoms", default=None,
                    help="optional output for per-atom 512-d hidden tensors "
                         "(needed by the new 'attn' adapter). If omitted, "
                         "only the 128-d embedding parquet is written.")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--dict_dir", required=True)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--batch_size_atoms", type=int, default=8,
                    help="separate (smaller) batch size for the per-atom "
                         "encoding pass; atom tensors are heavy")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=-1)
    args = ap.parse_args()

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from drugclip_encoder import DrugCLIPEncoder

    import pyarrow as pa
    import pyarrow.parquet as pq
    from tqdm import tqdm

    print(f"==> loading DrugCLIP encoder")
    enc = DrugCLIPEncoder(args.checkpoint, args.dict_dir, args.device)

    print(f"==> reading pocket structures from {args.in_parquet}")
    tab = pq.read_table(args.in_parquet, columns=["pocket_id", "atoms", "coords"])
    rows = tab.to_pylist()
    if args.limit > 0:
        rows = rows[:args.limit]
    rows = [r for r in rows if r.get("atoms") and r.get("coords")
            and len(r["atoms"]) == len(r["coords"])]
    print(f"==> {len(rows)} pockets to encode")

    # ---- pass 1: 128-d pocket_emb (legacy) -----------------------------------
    out_rows_128 = []
    for i in tqdm(range(0, len(rows), args.batch_size), desc="128-d"):
        chunk = rows[i:i + args.batch_size]
        atoms_list = [list(map(str, r["atoms"])) for r in chunk]
        coords_list = [[list(map(float, c)) for c in r["coords"]] for r in chunk]
        embs = enc.encode_pockets_batch(atoms_list, coords_list,
                                        batch_size=args.batch_size)
        for r, e in zip(chunk, embs):
            out_rows_128.append({"pocket_id": r["pocket_id"], "pocket_emb": e.tolist()})
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    pq.write_table(pa.Table.from_pylist(out_rows_128), args.out)
    print(f"==> wrote {len(out_rows_128)} 128-d embeddings to {args.out}")

    if not args.out_atoms:
        return

    # ---- pass 2: per-atom 512-d hiddens (new, for 'attn' adapter) -----------
    out_rows_atoms = []
    for i in tqdm(range(0, len(rows), args.batch_size_atoms), desc="atoms-512"):
        chunk = rows[i:i + args.batch_size_atoms]
        atoms_list = [list(map(str, r["atoms"])) for r in chunk]
        coords_list = [[list(map(float, c)) for c in r["coords"]] for r in chunk]
        hs, mask = enc.encode_pocket_atoms_batch(
            atoms_list, coords_list, batch_size=args.batch_size_atoms,
        )
        for j, r in enumerate(chunk):
            L = int(mask[j].sum())
            out_rows_atoms.append({
                "pocket_id":      r["pocket_id"],
                "pocket_atoms_h": hs[j, :L].astype("float32").tolist(),
                "n_atoms":        L,
            })
    os.makedirs(os.path.dirname(args.out_atoms) or ".", exist_ok=True)
    pq.write_table(pa.Table.from_pylist(out_rows_atoms), args.out_atoms)
    print(f"==> wrote {len(out_rows_atoms)} per-atom hiddens to {args.out_atoms}")


if __name__ == "__main__":
    main()
