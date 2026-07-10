"""Streaming parquet dataset for the property-augmented safe-gpt shards.

Schema produced by /home/lyt/cagenmolv2/prepare_props_data.py:
  string columns: input, safe, smiles
  float64: mw, logp, qed, sa, tpsa, fraction_csp3, mol_mr
  int32:   hbd, hba, rot_bonds, ring_count, aromatic_rings, formal_charge

We only read the 5 active properties: logp, mw, qed, sa, mol_mr (renamed
to "mr" to match SCALAR_KEYS).
"""

import glob
import os
import random
from typing import List, Optional, Sequence

import torch

# Columns we actually want from the parquet.
_REQUIRED_COLUMNS = ("safe", "logp", "mw", "qed", "sa", "mol_mr")
_PROP_RENAME = {"mol_mr": "mr"}
_PROP_KEYS = ("logp", "mw", "qed", "sa", "mr")


def _resolve_files(pattern_or_dir: str) -> List[str]:
    """Accept either a glob pattern or a directory containing *.parquet."""
    if os.path.isdir(pattern_or_dir):
        files = sorted(glob.glob(os.path.join(pattern_or_dir, "**", "*.parquet"),
                                  recursive=True))
    else:
        files = sorted(glob.glob(pattern_or_dir))
    return files


class ParquetIterableDataset(torch.utils.data.IterableDataset):
    """Stream rows from a directory of parquet shards.

    Multi-worker sharding: each DataLoader worker takes a non-overlapping slice
    of the shard list. Within a worker, shards (and rows inside each shard)
    are shuffled per epoch.
    """

    def __init__(
        self,
        path: str,
        shuffle: bool = True,
        seed: int = 42,
        columns: Optional[Sequence[str]] = None,
    ):
        super().__init__()
        self.path = path
        self.files = _resolve_files(path)
        if not self.files:
            raise FileNotFoundError(f"No parquet files matched: {path}")
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.columns = list(columns) if columns is not None else list(_REQUIRED_COLUMNS)

    def __iter__(self):
        import pyarrow.parquet as pq
        worker = torch.utils.data.get_worker_info()
        if worker is None:
            files = list(self.files)
            wid = 0
        else:
            files = self.files[worker.id::worker.num_workers]
            wid = worker.id
        rng = random.Random(self.seed + wid)
        if self.shuffle:
            rng.shuffle(files)
        for fn in files:
            try:
                tab = pq.read_table(fn, columns=self.columns)
            except Exception:
                continue
            rows = tab.to_pylist()
            if self.shuffle:
                rng.shuffle(rows)
            for row in rows:
                yield _to_example(row)


def _to_example(row: dict) -> dict:
    safe = row.get("safe") or row.get("input")
    if not safe:
        return None  # type: ignore
    props = {}
    for k in _PROP_KEYS:
        src_key = "mol_mr" if k == "mr" else k
        v = row.get(src_key)
        if v is not None:
            try:
                fv = float(v)
                if fv == fv:  # not NaN
                    props[k] = fv
            except (TypeError, ValueError):
                pass
    return {"input": safe, "properties": props}
