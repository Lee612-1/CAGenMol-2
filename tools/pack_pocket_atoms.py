"""Pack per-atom DrugCLIP hidden tensors from one or more parquets into a
SINGLE memory-mappable binary file + index, used by the training data loader
in mmap mode (zero per-DataLoader-worker RAM duplication via OS page cache).

Inputs:
  --in / --input   one or more paths. Each can be:
                     - a directory (all *.parquet inside it are taken)
                     - a glob (e.g. /path/shard_*.parquet)
                     - a single file
                   The order matters when the same pocket_id appears in
                   multiple sources — the FIRST occurrence wins.

Outputs (under --out_dir):
  atoms.bin            — tightly-packed float32 binary, [total_atoms × D]
  atoms_index.parquet  — pocket_id (str), offset_bytes (int64), n_atoms (int32)
  meta.json            — {n_pockets, total_atoms, atom_dim, dtype, ...}

Usage:
  python tools/pack_pocket_atoms.py \\
      --in /mnt/sdb/.../train_pocket_atoms \\
           /mnt/sdb/.../crossdocked_pocket_atoms.parquet \\
      --out_dir /mnt/sdb/.../atoms_mmap
"""

import argparse
import glob
import json
import os
import sys
from typing import List


def _resolve(spec_list: List[str]) -> List[str]:
    out: List[str] = []
    for s in spec_list:
        if os.path.isdir(s):
            out.extend(sorted(glob.glob(os.path.join(s, "*.parquet"))))
        elif any(c in s for c in "*?["):
            out.extend(sorted(glob.glob(s)))
        elif os.path.exists(s):
            out.append(s)
    # de-dup preserving order
    seen = set(); uniq = []
    for f in out:
        if f not in seen:
            seen.add(f); uniq.append(f)
    return uniq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", "--input", dest="inputs", nargs="+", required=True,
                    help="one or more parquet paths / globs / dirs")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--atom_dim", type=int, default=512,
                    help="expected per-atom hidden dim (the DrugCLIP "
                         "pocket encoder is 512-d)")
    ap.add_argument("--dtype", default="float32",
                    choices=("float32", "float16"),
                    help="storage dtype on disk. float16 halves the binary "
                         "size (and RAM under mmap) at minor precision cost.")
    ap.add_argument("--row_batch", type=int, default=2000,
                    help="how many parquet rows to materialize at once in "
                         "memory while writing the binary; keeps peak memory "
                         "bounded.")
    args = ap.parse_args()

    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    files = _resolve(args.inputs)
    if not files:
        raise SystemExit("no input files matched")
    print(f"==> {len(files)} input files:")
    for f in files:
        print(f"     {f}")

    os.makedirs(args.out_dir, exist_ok=True)
    bin_path = os.path.join(args.out_dir, "atoms.bin")
    idx_path = os.path.join(args.out_dir, "atoms_index.parquet")
    meta_path = os.path.join(args.out_dir, "meta.json")

    np_dtype = np.float32 if args.dtype == "float32" else np.float16
    bytes_per_atom = np_dtype().itemsize * args.atom_dim

    seen_ids = set()
    index_rows = []
    total_atoms = 0
    n_skipped_dup = 0
    n_skipped_shape = 0

    with open(bin_path, "wb") as fb:
        for fn in files:
            print(f"==> reading {fn}")
            pf = pq.ParquetFile(fn)
            for batch in pf.iter_batches(batch_size=args.row_batch,
                                         columns=["pocket_id", "pocket_atoms_h"]):
                ids = batch.column("pocket_id").to_pylist()
                hs = batch.column("pocket_atoms_h").to_pylist()
                for pid, h in zip(ids, hs):
                    if pid in seen_ids:
                        n_skipped_dup += 1
                        continue
                    if h is None:
                        continue
                    arr = np.asarray(h, dtype=np_dtype)
                    if arr.ndim != 2 or arr.shape[1] != args.atom_dim:
                        n_skipped_shape += 1
                        continue
                    seen_ids.add(pid)
                    offset_bytes = total_atoms * bytes_per_atom
                    fb.write(arr.tobytes(order="C"))
                    index_rows.append({
                        "pocket_id":    pid,
                        "offset_bytes": offset_bytes,
                        "n_atoms":      int(arr.shape[0]),
                    })
                    total_atoms += int(arr.shape[0])
            print(f"    cumulative: {len(index_rows)} pockets, "
                  f"{total_atoms} atoms, "
                  f"{total_atoms * bytes_per_atom / (1024**3):.2f} GB")

    pq.write_table(pa.Table.from_pylist(index_rows), idx_path)

    meta = {
        "n_pockets":      len(index_rows),
        "total_atoms":    total_atoms,
        "atom_dim":       args.atom_dim,
        "dtype":          args.dtype,
        "bytes_per_atom": bytes_per_atom,
        "atoms_bin":      "atoms.bin",
        "atoms_index":    "atoms_index.parquet",
        "n_skipped_dup":  n_skipped_dup,
        "n_skipped_shape": n_skipped_shape,
        "source_files":   files,
    }
    with open(meta_path, "w") as fm:
        json.dump(meta, fm, indent=2)

    size_gb = os.path.getsize(bin_path) / (1024**3)
    print(f"\n==> done")
    print(f"    unique pockets:   {len(index_rows):>12,d}")
    print(f"    total atoms:      {total_atoms:>12,d}")
    print(f"    atoms.bin size:   {size_gb:>12.2f} GB")
    print(f"    skipped (dup):    {n_skipped_dup:>12d}")
    print(f"    skipped (shape):  {n_skipped_shape:>12d}")
    print(f"    -> {bin_path}")
    print(f"    -> {idx_path}")
    print(f"    -> {meta_path}")


if __name__ == "__main__":
    main()
