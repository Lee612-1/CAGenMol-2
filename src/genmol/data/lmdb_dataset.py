"""LMDB / JSONL datasets for property-augmented SAFE pretraining.

LMDB layout (matches scripts/prepare_props_data.py):
    key   : 10-digit zero-padded ASCII int   (b"0000000123")
    value : JSON {"safe", "smiles", "logp", "mw", "qed"}
    key   : b"__len__"   -> ASCII int (row count)

Sibling stats.json:
    {"logp": {"mean": ..., "std": ...},
     "mw":   {"mean": ..., "std": ...},
     "qed":  {"mean": ..., "std": ...}}
"""

import json
import os
from typing import List, Tuple

import torch
from torch.utils.data import Dataset

PROPERTY_KEYS = ("logp", "mw", "qed")


def load_stats(stats_path: str) -> Tuple[List[float], List[float]]:
    with open(stats_path) as f:
        stats = json.load(f)
    mean = [float(stats[k]["mean"]) for k in PROPERTY_KEYS]
    std = [float(stats[k]["std"]) for k in PROPERTY_KEYS]
    return mean, std


class LmdbDataset(Dataset):
    """Fork-safe LMDB reader.

    The lmdb.Environment is opened lazily per-worker-PID inside __getitem__.
    Opening it in __init__ would let DataLoader workers fork() a shared handle,
    which corrupts reads.
    """

    def __init__(self, path: str):
        self.path = path
        self._env = None
        self._pid = None
        # Read length once with a short-lived env in the main process.
        env = self._open_env()
        try:
            with env.begin(write=False) as txn:
                raw = txn.get(b"__len__")
                if raw is None:
                    raise RuntimeError(f"LMDB at {path} missing b'__len__' key")
                self._length = int(raw.decode("ascii"))
        finally:
            env.close()

    def _open_env(self):
        import lmdb
        return lmdb.open(
            self.path,
            readonly=True,
            lock=False,
            readahead=False,
            meminit=False,
            max_readers=512,
            subdir=os.path.isdir(self.path),
        )

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, idx: int):
        pid = os.getpid()
        if self._env is None or self._pid != pid:
            self._env = self._open_env()
            self._pid = pid
        key = f"{idx:010d}".encode("ascii")
        with self._env.begin(write=False) as txn:
            value = txn.get(key)
        if value is None:
            raise KeyError(f"Missing key {key!r} in LMDB at {self.path}")
        record = json.loads(value.decode("utf-8"))
        return {
            "input": record["safe"],
            "properties": [
                float(record["logp"]),
                float(record["mw"]),
                float(record["qed"]),
            ],
        }


class JsonlDataset(Dataset):
    """In-memory JSONL reader for small files (overfit_smoke, overfit_10k).

    Each line is JSON; fields tried (in order): input_safe, safe, input.
    Properties read from either a 'properties' list or per-key (logp/mw/qed).
    """

    def __init__(self, path: str):
        self.records = []
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                safe = obj.get("input_safe") or obj.get("safe") or obj.get("input")
                if safe is None:
                    continue
                props = obj.get("properties")
                if props is None:
                    if all(k in obj for k in PROPERTY_KEYS):
                        props = [float(obj[k]) for k in PROPERTY_KEYS]
                    else:
                        # Missing properties; fill NaN so collator can flag them.
                        props = [float("nan")] * len(PROPERTY_KEYS)
                self.records.append({"input": safe, "properties": list(map(float, props))})

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        return self.records[idx]


def build_dataset(path: str, seed: int = 42) -> Dataset:
    """Dispatch by suffix:
       .jsonl    -> JsonlDataset (small smoke files)
       .parquet  -> ParquetIterableDataset (streaming)
       directory containing *.parquet -> ParquetIterableDataset
       *.lmdb / other directory       -> LmdbDataset (legacy)

    `seed` is forwarded to streaming iterable datasets so resume-from-ckpt
    can perturb the shuffle order and avoid replaying batches already seen
    before the crash.
    """
    if path.endswith(".jsonl"):
        return JsonlDataset(path)
    if path.endswith(".parquet") or "*.parquet" in path:
        from genmol.data.parquet_dataset import ParquetIterableDataset
        return ParquetIterableDataset(path, seed=seed)
    if os.path.isdir(path):
        try:
            entries = os.listdir(path)
        except OSError:
            entries = []
        if any(e.endswith(".parquet") for e in entries):
            from genmol.data.parquet_dataset import ParquetIterableDataset
            return ParquetIterableDataset(path, seed=seed)
    return LmdbDataset(path)
