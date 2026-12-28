# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


import os
from typing import List

import torch
from safe.tokenizer import SAFETokenizer
from rdkit import RDLogger
from genmol.data import build_dataset
from genmol.mixed_sequence import (
    SCALAR_KEYS, NUM_SCALARS, USER_PROP_IDX,
    PREFIX_LEN_MOLONLY, PREFIX_LEN_POCKET, SUFFIX_LEN,
    POCKET_POSITIONS,
    SCALAR_VAL_POSITIONS_MOLONLY, SCALAR_VAL_POSITIONS_POCKET,
    extend_tokenizer, get_special_ids,
    build_mixed_ids_molonly, build_mixed_ids_pocket,
)
RDLogger.DisableLog('rdApp.*')


ROOT_DIR = os.getcwd()
POCKET_DIM = 128
POCKET_ATOM_DIM = 512   # DrugCLIP per-atom encoder hidden dim
POCKET_MAX_ATOMS = 400  # truncation for variable-length per-atom tensor


def get_last_checkpoint(save_dir):
    if os.path.exists(save_dir):
        filenames = os.listdir(save_dir)
        if filenames:
            last_filename = sorted(filenames, key=lambda x: int(x[:-5]))[-1]
            return os.path.join(save_dir, last_filename)


def get_tokenizer():
    local_paths = [
        os.environ.get('CAGENESIS_TOKENIZER_DIR', ''),
        os.environ.get('CAGEN_TOKENIZER_DIR', ''),
        os.path.expanduser('~/.cagenesis/models/tokenizer'),
        os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))), 'ckpt', 'tokenizer'),
    ]
    src = next((p for p in local_paths if p and os.path.isdir(p)), 'datamol-io/safe-gpt')
    tk = SAFETokenizer.from_pretrained(src).get_pretrained()
    extend_tokenizer(tk)
    return tk


class Collator:
    """Mixed-batch collator — rows may be mol-only or pocket.

    Per-row dict shape from dataset:
      mol-only:
        {"input": safe_str, "properties": {logp, mw, qed, sa, mr}}
        OR legacy {"input": safe_str, "properties": [logp, mw, qed]} (back-compat,
        treats first 3 as logp/mw/qed and pads remaining with NaN — TEMPORARY).
      pocket:
        {"input": safe_str, "properties": {logp, mw, qed, sa, mr},
         "pocket_emb": [128-d float list]}

    Output batch:
      input_ids, attention_mask, safe_mask: [B, L_max]
      has_pocket: [B] bool
      pocket_emb: [B, 128]  (zeros for mol-only rows)
      properties:      [B, 6]  in SCALAR_KEYS order, NaN for missing slots
      properties_mask: [B, 6]  Bernoulli(p_keep) on data-present slots; reserved=0
      pocket_positions / scalar_positions_molonly / scalar_positions_pocket:
                                LongTensor constants (same for every batch)
    """

    LEGACY_3PROP_ORDER = ("logp", "mw", "qed")

    def __init__(self, config):
        self.tokenizer = get_tokenizer()
        self.max_length = config.model.max_position_embeddings
        # Reserve room for the longest prefix wrapper (pocket variant).
        self.max_safe_length = self.max_length - PREFIX_LEN_POCKET - SUFFIX_LEN
        self.sp = get_special_ids(self.tokenizer)
        self.bos_id = self.tokenizer.bos_token_id
        self.eos_id = self.tokenizer.eos_token_id
        self.pad_id = self.tokenizer.pad_token_id

        props_cfg = config.get('properties')
        self.p_keep = float(props_cfg.mask.p_keep) if props_cfg is not None else 0.5

        # Position constants (move-once tensors).
        self._pos_pocket_pocket = torch.tensor(POCKET_POSITIONS, dtype=torch.long)
        self._pos_scalar_molonly = torch.tensor(SCALAR_VAL_POSITIONS_MOLONLY, dtype=torch.long)
        self._pos_scalar_pocket = torch.tensor(SCALAR_VAL_POSITIONS_POCKET, dtype=torch.long)

    @staticmethod
    def _parse_row_properties(row: dict, has_pocket: bool):
        """Return (properties: [6], data_present_mask: [6] bool).

        data_present_mask[i] = True iff slot i has a real numeric value in the
        row (used to drive Bernoulli on encoder visibility, not the loss).
        Score is gone — pocket emb alone is the structural condition now.
        """
        props = [float("nan")] * NUM_SCALARS
        present = [False] * NUM_SCALARS
        raw = row.get("properties")
        # Allow legacy list-of-3 form.
        if isinstance(raw, (list, tuple)):
            for name, v in zip(Collator.LEGACY_3PROP_ORDER, raw):
                if name in SCALAR_KEYS:
                    idx = SCALAR_KEYS.index(name)
                    fv = float(v)
                    if fv == fv:  # not NaN
                        props[idx] = fv
                        present[idx] = True
        elif isinstance(raw, dict):
            for name, v in raw.items():
                if name in SCALAR_KEYS:
                    idx = SCALAR_KEYS.index(name)
                    fv = float(v)
                    if fv == fv:
                        props[idx] = fv
                        present[idx] = True
        # has_pocket is no longer used here (no score slot); kept in signature
        # for caller compatibility.
        del has_pocket
        return props, present

    def _sample_mask(self, present_per_row: List[List[bool]]) -> torch.Tensor:
        """Bernoulli(p_keep) on present slots; reserved always 0."""
        B = len(present_per_row)
        keep = torch.zeros(B, NUM_SCALARS)
        for b, present in enumerate(present_per_row):
            for k in range(NUM_SCALARS):
                if k == USER_PROP_IDX:
                    continue  # reserved, always 0 during pretrain
                if present[k] and torch.rand(()).item() < self.p_keep:
                    keep[b, k] = 1.0
        return keep

    def __call__(self, examples: List[dict]):
        # Per-row: tokenize + decide variant + assemble wrapped ids.
        rows_ids: List[List[int]] = []
        rows_has_pocket: List[bool] = []
        rows_pocket_emb: List[List[float]] = []
        rows_pocket_atoms_h: List = []     # variable-length per-atom tensors (or None)
        rows_props: List[List[float]] = []
        rows_present: List[List[bool]] = []
        # Batch-tokenize for speed.
        enc = self.tokenizer(
            [ex["input"] for ex in examples],
            add_special_tokens=False, truncation=True,
            max_length=self.max_safe_length, padding=False,
        )
        for ex, safe_ids in zip(examples, enc["input_ids"]):
            pocket_emb = ex.get("pocket_emb")
            pocket_atoms_h = ex.get("pocket_atoms_h")
            # Row is a pocket-variant row if EITHER input is present.
            has_pocket = (pocket_emb is not None) or (pocket_atoms_h is not None)
            props, present = self._parse_row_properties(ex, has_pocket)
            rows_props.append(props)
            rows_present.append(present)
            rows_has_pocket.append(has_pocket)
            if has_pocket:
                # legacy 128-d
                if pocket_emb is not None:
                    if isinstance(pocket_emb, torch.Tensor):
                        p = pocket_emb.flatten().tolist()
                    else:
                        p = list(map(float, pocket_emb))
                    assert len(p) == POCKET_DIM, f"pocket_emb must be {POCKET_DIM}-d"
                    rows_pocket_emb.append(p)
                else:
                    rows_pocket_emb.append([0.0] * POCKET_DIM)
                # per-atom (variable length)
                if pocket_atoms_h is not None:
                    if isinstance(pocket_atoms_h, torch.Tensor):
                        a = pocket_atoms_h.float()
                    else:
                        # could be list-of-lists or numpy; use torch.as_tensor
                        a = torch.as_tensor(pocket_atoms_h, dtype=torch.float32)
                    # truncate to max
                    if a.shape[0] > POCKET_MAX_ATOMS:
                        a = a[:POCKET_MAX_ATOMS]
                    rows_pocket_atoms_h.append(a)
                else:
                    rows_pocket_atoms_h.append(None)
                rows_ids.append(build_mixed_ids_pocket(safe_ids, self.sp, self.bos_id, self.eos_id))
            else:
                rows_pocket_emb.append([0.0] * POCKET_DIM)
                rows_pocket_atoms_h.append(None)
                rows_ids.append(build_mixed_ids_molonly(safe_ids, self.sp, self.bos_id, self.eos_id))

        B = len(rows_ids)
        L_max = max(len(r) for r in rows_ids)
        input_ids = torch.full((B, L_max), self.pad_id, dtype=torch.long)
        attention_mask = torch.zeros((B, L_max), dtype=torch.long)
        safe_mask = torch.zeros((B, L_max), dtype=torch.long)
        for b, ids in enumerate(rows_ids):
            L = len(ids)
            input_ids[b, :L] = torch.tensor(ids, dtype=torch.long)
            attention_mask[b, :L] = 1
            prefix_len = PREFIX_LEN_POCKET if rows_has_pocket[b] else PREFIX_LEN_MOLONLY
            safe_mask[b, prefix_len:L - SUFFIX_LEN] = 1

        properties = torch.tensor(rows_props, dtype=torch.float32)
        properties_mask = self._sample_mask(rows_present)
        # Sanitize NaN where mask=0 — handled in model.build_prefix already; collator
        # just passes raw values through. We DO ensure user_prop never has a value
        # leak even if data accidentally contains it.
        properties[:, USER_PROP_IDX] = float("nan")
        properties_mask[:, USER_PROP_IDX] = 0.0

        # Pad variable-length per-atom hidden into [B, L_max_atoms, atom_dim]
        # if any row has per-atom input; otherwise emit None.
        atom_tensors = [t for t in rows_pocket_atoms_h if t is not None]
        if atom_tensors:
            L_atoms_max = max(t.shape[0] for t in atom_tensors)
            atom_dim = atom_tensors[0].shape[1]
            pocket_atoms_h = torch.zeros(B, L_atoms_max, atom_dim, dtype=torch.float32)
            pocket_atoms_mask = torch.zeros(B, L_atoms_max, dtype=torch.bool)
            for b, t in enumerate(rows_pocket_atoms_h):
                if t is None:
                    continue
                L_b = t.shape[0]
                pocket_atoms_h[b, :L_b] = t
                pocket_atoms_mask[b, :L_b] = True
        else:
            pocket_atoms_h = None
            pocket_atoms_mask = None

        out = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "safe_mask": safe_mask,
            "has_pocket": torch.tensor(rows_has_pocket, dtype=torch.bool),
            "pocket_emb": torch.tensor(rows_pocket_emb, dtype=torch.float32),
            "properties": properties,
            "properties_mask": properties_mask,
            "pocket_positions": self._pos_pocket_pocket,
            "scalar_positions_molonly": self._pos_scalar_molonly,
            "scalar_positions_pocket": self._pos_scalar_pocket,
        }
        if pocket_atoms_h is not None:
            out["pocket_atoms_h"] = pocket_atoms_h
            out["pocket_atoms_mask"] = pocket_atoms_mask
        return out


def _build_combined_dataset(config):
    """Builds the training dataset.

    Supports:
      - single-source: `config.data` is a path (jsonl / parquet / LMDB dir)
      - mixed:         `config.data` is the mol-only path, `config.pocket_data`
                       is the pocket parquet path; mixed via temperature
                       weighting (`config.mix_alpha`, defaults 0.5).

    `config.data_seed_offset` (default 0) is ADDED to every iterable
    dataset's RNG seed. train.py auto-sets it to the resumed `global_step`
    when picking up from a checkpoint, so the post-resume run uses a
    different shuffle order and doesn't replay the pre-crash batches.
    """
    from genmol.data import (
        ParquetIterableDataset,
        PocketParquetIterableDataset,
        WeightedMixedIterable,
        temperature_weights,
    )

    if config.data == 'safe':
        raise ValueError(
            "config.data='safe' is no longer supported; use a path to a .jsonl, "
            "parquet directory, or LMDB directory."
        )

    seed_offset = int(config.get('data_seed_offset', 0))
    mol_ds = build_dataset(config.data, seed=42 + seed_offset)

    pocket_path = config.get('pocket_data')
    if not pocket_path:
        return mol_ds

    # Per-atom hidden lookup parquet (optional). If set, the dataset attaches
    # `pocket_atoms_h` to every row by joining on `pocket_id`. Required when
    # config.pocket.adapter_type == 'attn'.
    pocket_atoms_path = config.get('pocket_atoms_data', None)
    pkt_ds = PocketParquetIterableDataset(
        pocket_path, pocket_atoms_path=pocket_atoms_path,
        seed=1337 + seed_offset,
    )
    alpha = float(config.get('mix_alpha', 0.5))
    sizes = [
        float(config.get('mol_only_size', 1.0) or 1.0),
        float(config.get('pocket_size', 1.0) or 1.0),
    ]
    weights = temperature_weights(sizes, alpha=alpha)
    return WeightedMixedIterable([mol_ds, pkt_ds], weights,
                                 seed=7 + seed_offset)


def get_dataloader(config):
    dataset = _build_combined_dataset(config)
    is_iterable = isinstance(dataset, torch.utils.data.IterableDataset)
    num_workers = int(config.loader.num_workers)
    prefetch_factor = int(config.loader.get('prefetch_factor', 4)) if num_workers > 0 else None
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=config.loader.batch_size,
        collate_fn=Collator(config),
        num_workers=num_workers,
        pin_memory=config.loader.pin_memory,
        shuffle=False if is_iterable else True,
        persistent_workers=num_workers > 0,
        prefetch_factor=prefetch_factor,
    )
