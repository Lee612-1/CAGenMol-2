"""Streaming dataset for pocket-conditioned molecule rows.

Two supported parquet schemas for the molecule rows:

  (1) Legacy (Phase 4, used by all current training data):
        safe, logp, mw, qed, sa, mol_mr, [score], pocket_emb (list[128])

  (2) New, for the per-atom 'attn' PocketAdapter:
        safe, logp, mw, qed, sa, mol_mr, [score],
        pocket_id   (string)           — primary key into pocket-atoms lookup
        [pocket_emb (list[128]) optional — kept for back-compat / dual-train]

For the per-atom lookup itself there are TWO modes:

  Mode A — eager parquet (small / smoke):
      pocket_atoms_path = path/glob/dir of parquet(s) with columns
        pocket_id, pocket_atoms_h (list[list[float, 512]]), n_atoms.
      Every (pocket_id, atoms) row is preloaded into a Python dict at worker
      init. Easy but RAM-heavy: 90k pockets * 360 atoms * 512 * 4 bytes ≈
      66 GB raw, ~300 GB after Python object overhead, multiplied by num_workers.

  Mode B — memory-mapped binary (production, ZERO worker RAM duplication):
      pocket_atoms_path = a directory produced by tools/pack_pocket_atoms.py
      containing { atoms.bin, atoms_index.parquet, meta.json }. Each worker
      opens its own np.memmap over atoms.bin; the OS page cache shares the
      underlying pages across workers automatically. Index (~1-2 MB) is the
      only in-memory dict per worker.

The dataset auto-detects which mode to use by checking for atoms.bin /
meta.json in the given path.
"""

import glob
import os
import random
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from .parquet_dataset import _PROP_KEYS, _resolve_files

_REQUIRED_COLUMNS_LEGACY = ("safe", "logp", "mw", "qed", "sa", "mol_mr",
                            "score", "pocket_emb")
_REQUIRED_COLUMNS_ATTN = ("safe", "logp", "mw", "qed", "sa", "mol_mr",
                          "score", "pocket_id", "pocket_emb")


def _is_atoms_mmap_dir(p: Optional[str]) -> bool:
    if not p or not os.path.isdir(p):
        return False
    return (os.path.exists(os.path.join(p, "atoms.bin"))
            and os.path.exists(os.path.join(p, "atoms_index.parquet"))
            and os.path.exists(os.path.join(p, "meta.json")))


class PocketParquetIterableDataset(torch.utils.data.IterableDataset):
    def __init__(self, path: str, shuffle: bool = True, seed: int = 1337,
                 columns: Optional[Sequence[str]] = None,
                 pocket_atoms_path: Optional[str] = None):
        """
        Args:
            path: pattern / dir / single parquet of mol rows
            pocket_atoms_path: optional. Either
                - directory produced by tools/pack_pocket_atoms.py (preferred:
                  uses np.memmap with zero per-worker RAM duplication), OR
                - directory / glob of per-atom parquets (eager mode; legacy).
                When given, rows yielded include `pocket_atoms_h`.
        """
        super().__init__()
        self.path = path
        self.files = _resolve_files(path)
        if not self.files:
            raise FileNotFoundError(f"No parquet files matched: {path}")
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        if columns is not None:
            self.columns = list(columns)
        else:
            self.columns = list(_REQUIRED_COLUMNS_ATTN if pocket_atoms_path
                                else _REQUIRED_COLUMNS_LEGACY)
        self.pocket_atoms_path = pocket_atoms_path
        self._atoms_mmap_mode = _is_atoms_mmap_dir(pocket_atoms_path)
        # All lookup state is lazy-initialized PER WORKER inside __iter__ so
        # spawn-based DataLoader workers each open their own mmap / dict.
        # mmap mode:
        self._atoms_mmap = None                          # np.memmap or None
        self._atoms_index: Optional[Dict[str, Tuple[int, int]]] = None   # pocket_id -> (atom_offset, n_atoms)
        self._atom_dim: int = 0
        # eager mode:
        self._atoms_lookup: Optional[Dict[str, list]] = None

    # ---------------- mmap-mode lazy init ----------------------------------

    def _ensure_atoms_loaded(self):
        if self.pocket_atoms_path is None:
            return
        if self._atoms_mmap is not None or self._atoms_lookup is not None:
            return
        if self._atoms_mmap_mode:
            self._init_atoms_mmap()
        else:
            self._init_atoms_eager()

    def _init_atoms_mmap(self):
        import json
        import numpy as np
        import pyarrow.parquet as pq

        d = self.pocket_atoms_path
        with open(os.path.join(d, "meta.json")) as f:
            meta = json.load(f)
        atom_dim = int(meta["atom_dim"])
        total_atoms = int(meta["total_atoms"])
        dtype_str = meta.get("dtype", "float32")
        np_dtype = np.float32 if dtype_str == "float32" else np.float16
        bin_path = os.path.join(d, meta.get("atoms_bin", "atoms.bin"))
        idx_path = os.path.join(d, meta.get("atoms_index", "atoms_index.parquet"))

        bytes_per_atom = np_dtype().itemsize * atom_dim
        mmap = np.memmap(bin_path, dtype=np_dtype, mode="r",
                         shape=(total_atoms, atom_dim))
        tab = pq.read_table(idx_path).to_pylist()
        index: Dict[str, Tuple[int, int]] = {}
        for row in tab:
            offset_bytes = int(row["offset_bytes"])
            n_atoms = int(row["n_atoms"])
            assert offset_bytes % bytes_per_atom == 0, \
                f"offset {offset_bytes} not aligned to atom stride {bytes_per_atom}"
            index[row["pocket_id"]] = (offset_bytes // bytes_per_atom, n_atoms)

        self._atoms_mmap = mmap
        self._atoms_index = index
        self._atom_dim = atom_dim

    def _init_atoms_eager(self):
        import pyarrow.parquet as pq
        files = _resolve_files(self.pocket_atoms_path)
        lookup: Dict[str, list] = {}
        for fn in files:
            tab = pq.read_table(fn, columns=("pocket_id", "pocket_atoms_h"))
            ids = tab.column("pocket_id").to_pylist()
            hs = tab.column("pocket_atoms_h").to_pylist()
            for pid, h in zip(ids, hs):
                lookup[pid] = h
        self._atoms_lookup = lookup

    def _lookup_atoms(self, pocket_id: Optional[str]):
        if pocket_id is None:
            return None
        if self._atoms_mmap is not None:
            entry = self._atoms_index.get(pocket_id)
            if entry is None:
                return None
            off, n = entry
            # memmap slice is a view; numpy.array() forces a copy onto the
            # heap so downstream torch.as_tensor doesn't pin the mmap region.
            import numpy as np
            return np.array(self._atoms_mmap[off:off + n], copy=True)
        if self._atoms_lookup is not None:
            return self._atoms_lookup.get(pocket_id)
        return None

    def __iter__(self):
        import pyarrow.parquet as pq
        self._ensure_atoms_loaded()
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
                ex = _to_pocket_example(row)
                if ex is None:
                    continue
                if self.pocket_atoms_path is not None:
                    h = self._lookup_atoms(row.get("pocket_id"))
                    if h is not None:
                        ex["pocket_atoms_h"] = h
                yield ex


def _to_pocket_example(row: dict) -> dict:
    safe = row.get("safe") or row.get("input")
    pocket_emb = row.get("pocket_emb")
    if not safe:
        return None  # type: ignore
    props = {}
    for k in _PROP_KEYS:
        src_key = "mol_mr" if k == "mr" else k
        v = row.get(src_key)
        if v is not None:
            try:
                fv = float(v)
                if fv == fv:
                    props[k] = fv
            except (TypeError, ValueError):
                pass
    out: dict = {"input": safe, "properties": props}
    if pocket_emb is not None:
        out["pocket_emb"] = list(map(float, pocket_emb))
    if "pocket_id" in row and row["pocket_id"] is not None:
        out["pocket_id"] = row["pocket_id"]
    if "score" in row and row["score"] is not None:
        try:
            out["score"] = float(row["score"])
        except (TypeError, ValueError):
            pass
    return out
