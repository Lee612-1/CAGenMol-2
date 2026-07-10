"""Build small train/test CSVs for property-prediction baselines.

Reads `/home/lyt/cagenmolv2/cagenmol_upload_files/safe-gpt-prop-pq/part-000000.parquet`
(10M rows, precomputed RDKit props) and writes:
    runs/eval_60k/proppred/data/train_baseline.csv  (default 30k rows)
    runs/eval_60k/proppred/data/test.csv            (default 5k rows)

Split is deterministic: SHA1 of the canonical smiles → train/test bucket.
The two slices are disjoint by construction.

Columns: smiles, logp, mw, qed, sa, mr  (mr = mol_mr from the parquet).
"""

import argparse
import hashlib
import os
import sys
import time
from typing import List

import numpy as np
import pyarrow.parquet as pq


def _bucket(smi: str) -> int:
    """SHA1 last byte mod 1000 — 0-999 bucket id."""
    h = hashlib.sha1(smi.encode("utf-8")).digest()
    return h[-1] | (h[-2] << 8)   # 16-bit bucket, 0..65535


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet",
                    default="/home/lyt/cagenmolv2/cagenmol_upload_files/safe-gpt-prop-pq/part-000000.parquet")
    ap.add_argument("--out_dir", default="runs/eval_60k/proppred/data")
    ap.add_argument("--n_train", type=int, default=30000)
    ap.add_argument("--n_test", type=int, default=5000)
    # Two non-overlapping hash ranges
    ap.add_argument("--train_lo", type=int, default=0)
    ap.add_argument("--train_hi", type=int, default=50000)   # ~76% of hash space
    ap.add_argument("--test_lo", type=int, default=60000)
    ap.add_argument("--test_hi", type=int, default=65536)    # ~8.4% of hash space, disjoint
    ap.add_argument("--scan_chunk", type=int, default=200_000)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    print(f"==> reading parquet {args.parquet}")
    pf = pq.ParquetFile(args.parquet)
    print(f"    nrows={pf.metadata.num_rows}, ncols={pf.metadata.num_columns}")
    cols = ["smiles", "logp", "mw", "qed", "sa", "mol_mr"]

    train_rows: List[dict] = []
    test_rows: List[dict] = []
    t0 = time.time()
    scanned = 0
    # Read in row-group chunks so we don't pull 10M rows into memory.
    n_rg = pf.num_row_groups
    rng = np.random.default_rng(0)
    for rg_idx in range(n_rg):
        tbl = pf.read_row_group(rg_idx, columns=cols).to_pylist()
        # Shuffle within chunk so we don't accidentally bias by parquet order
        rng.shuffle(tbl)
        for r in tbl:
            scanned += 1
            smi = r["smiles"]
            if not smi:
                continue
            b = _bucket(smi)
            in_train = (args.train_lo <= b < args.train_hi) and len(train_rows) < args.n_train
            in_test = (args.test_lo <= b < args.test_hi) and len(test_rows) < args.n_test
            if not (in_train or in_test):
                continue
            try:
                row = {
                    "smiles": smi,
                    "logp": float(r["logp"]),
                    "mw": float(r["mw"]),
                    "qed": float(r["qed"]),
                    "sa": float(r["sa"]),
                    "mr": float(r["mol_mr"]),
                }
            except Exception:
                continue
            if any(v != v for v in (row["logp"], row["mw"], row["qed"],
                                    row["sa"], row["mr"])):
                continue
            if in_train:
                train_rows.append(row)
            elif in_test:
                test_rows.append(row)
        if len(train_rows) >= args.n_train and len(test_rows) >= args.n_test:
            print(f"   filled both at scanned={scanned} ({time.time()-t0:.1f}s)")
            break
        if rg_idx % 5 == 0:
            print(f"   rg {rg_idx+1}/{n_rg}  scanned={scanned}  "
                  f"train={len(train_rows)} test={len(test_rows)}")

    # Sanity: train/test must be disjoint (different smiles since they use
    # different hash buckets)
    train_smiles = set(r["smiles"] for r in train_rows)
    test_smiles = set(r["smiles"] for r in test_rows)
    overlap = train_smiles & test_smiles
    if overlap:
        # Should be impossible by hash-range construction, but check anyway.
        raise RuntimeError(f"train/test overlap of {len(overlap)} smiles — bug")
    print(f"==> train={len(train_rows)}  test={len(test_rows)}  "
          f"(disjoint check passed, scan_time={time.time()-t0:.1f}s)")

    import csv
    for name, rows in [("train_baseline", train_rows), ("test", test_rows)]:
        path = os.path.join(args.out_dir, f"{name}.csv")
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["smiles", "logp", "mw", "qed", "sa", "mr"])
            w.writeheader()
            for r in rows:
                w.writerow(r)
        print(f"    wrote {path}")


if __name__ == "__main__":
    main()
