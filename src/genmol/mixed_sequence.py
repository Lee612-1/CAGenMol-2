"""Wrapped-sequence helpers — two variants in the same batch.

Variant A (mol-only): no pocket prefix.

    <bos> <bop1><val><eop1> <bop2><val><eop2> <bop3><val><eop3>
          <bop4><val><eop4> <bop5><val><eop5> <bop6><val><eop6>
    <bom> safe_ids... <eom> <eos>

Variant B (pocket): pocket prefix prepended to the property block.

    <bos> <bopk><val><val><val><val><eopk>
          <bop1><val><eop1> ... <bop6><val><eop6>
    <bom> safe_ids... <eom> <eos>

Within a single training batch, rows of either variant coexist. The collator
pads to the longest row; the model's CondBert scatters per-row at the right
positions. PropertyHead carries K=6 scalar slots in (logp, mw, qed, sa, mr,
user_prop) order — no score slot any more (we dropped score conditioning /
score prediction; the pocket emb alone is the structural signal).

Note on tokenizer compat: the two unused `<bops>` / `<eops>` tokens stay in
NEW_SPECIAL_TOKENS so the tokenizer vocab size matches old checkpoints; they
just aren't used in any layout.
"""

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import torch

# ---- Special tokens ---------------------------------------------------------

# Existing 9 + 10 new = 19 markers. `<val>` is reused at every value position.
NEW_SPECIAL_TOKENS = [
    "<bop1>", "<eop1>",
    "<bop2>", "<eop2>",
    "<bop3>", "<eop3>",
    "<bop4>", "<eop4>",         # new (sa)
    "<bop5>", "<eop5>",         # new (mr)
    "<bop6>", "<eop6>",         # new (reserved / user_prop)
    "<bom>",  "<eom>",
    "<val>",
    "<bopk>", "<eopk>",         # new (pocket block)
    "<bops>", "<eops>",         # DEPRECATED but kept in vocab for ckpt compat
]

PROPERTY_KEYS = ("logp", "mw", "qed", "sa", "mr")
NUM_PROPERTIES = len(PROPERTY_KEYS)

# Scalar slot order shared by all components (PropertyHead, sampler decode).
# Score slot removed 2026-06-16: we no longer condition on or predict the
# DrugCLIP cosine score. Pocket emb alone is the structural condition.
SCALAR_KEYS = ("logp", "mw", "qed", "sa", "mr", "user_prop")
NUM_SCALARS = len(SCALAR_KEYS)
USER_PROP_IDX = SCALAR_KEYS.index("user_prop")


# ---- Layout descriptors -----------------------------------------------------

@dataclass(frozen=True)
class LayoutBlock:
    """One block in the wrapped prefix.

    For scalar blocks `n_val == 1`. For the pocket block `n_val == 4`.
    The `key` is the name from SCALAR_KEYS (or "pocket").
    """
    key: str
    begin_tok: str
    end_tok: str
    n_val: int


# Mol-only layout — 6 scalar blocks (no pocket, no score).
PREFIX_BLOCKS_MOLONLY: Tuple[LayoutBlock, ...] = (
    LayoutBlock("logp",      "<bop1>", "<eop1>", 1),
    LayoutBlock("mw",        "<bop2>", "<eop2>", 1),
    LayoutBlock("qed",       "<bop3>", "<eop3>", 1),
    LayoutBlock("sa",        "<bop4>", "<eop4>", 1),
    LayoutBlock("mr",        "<bop5>", "<eop5>", 1),
    LayoutBlock("user_prop", "<bop6>", "<eop6>", 1),
)

# Pocket layout — pocket(4) + 6 scalar blocks. No score block any more.
PREFIX_BLOCKS_POCKET: Tuple[LayoutBlock, ...] = (
    LayoutBlock("pocket", "<bopk>", "<eopk>", 4),
    *PREFIX_BLOCKS_MOLONLY,
)


def _derive_positions(blocks: Sequence[LayoutBlock]) -> Tuple[int, Dict[str, Tuple[int, ...]]]:
    """Return (prefix_len_including_bom, per-block-key -> (val_position, ...)).

    Position 0 is <bos>. After all blocks comes <bom>. PREFIX_LEN counts up to
    and including <bom>, so safe_ids start at PREFIX_LEN.
    """
    pos = 1  # after <bos>
    positions: Dict[str, Tuple[int, ...]] = {}
    for blk in blocks:
        pos += 1  # begin_tok
        positions[blk.key] = tuple(pos + i for i in range(blk.n_val))
        pos += blk.n_val
        pos += 1  # end_tok
    # next position is <bom>
    prefix_len = pos + 1
    return prefix_len, positions


PREFIX_LEN_MOLONLY, _POS_MOLONLY = _derive_positions(PREFIX_BLOCKS_MOLONLY)
PREFIX_LEN_POCKET, _POS_POCKET = _derive_positions(PREFIX_BLOCKS_POCKET)
SUFFIX_LEN = 2  # <eom> <eos>

# Convenience tuples for fast lookup elsewhere.
SCALAR_VAL_POSITIONS_MOLONLY: Tuple[int, ...] = tuple(
    _POS_MOLONLY[k][0] for k in SCALAR_KEYS if k in _POS_MOLONLY
)
SCALAR_VAL_POSITIONS_POCKET: Tuple[int, ...] = tuple(
    _POS_POCKET[k][0] for k in SCALAR_KEYS if k in _POS_POCKET
)
POCKET_POSITIONS: Tuple[int, ...] = _POS_POCKET["pocket"]


# Sanity: both layouts now have the same 6 scalar slots (logp..user_prop).
assert len(SCALAR_VAL_POSITIONS_MOLONLY) == NUM_SCALARS
assert len(SCALAR_VAL_POSITIONS_POCKET) == NUM_SCALARS
assert len(POCKET_POSITIONS) == 4


# ---- Tokenizer extension ----------------------------------------------------

def extend_tokenizer(tokenizer) -> Tuple[Dict[str, int], int]:
    """Idempotently add the 19 marker tokens. Returns (id_map, n_added)."""
    n_added = tokenizer.add_tokens(NEW_SPECIAL_TOKENS, special_tokens=True)
    id_map = {tok: tokenizer.convert_tokens_to_ids(tok) for tok in NEW_SPECIAL_TOKENS}
    return id_map, n_added


def get_special_ids(tokenizer) -> Dict[str, int]:
    return {tok: tokenizer.convert_tokens_to_ids(tok) for tok in NEW_SPECIAL_TOKENS}


# ---- Row assembly -----------------------------------------------------------

def _build_row(safe_ids: Sequence[int], sp: Dict[str, int], bos_id: int, eos_id: int,
               blocks: Sequence[LayoutBlock]) -> List[int]:
    ids: List[int] = [bos_id]
    val_id = sp["<val>"]
    for blk in blocks:
        ids.append(sp[blk.begin_tok])
        ids.extend([val_id] * blk.n_val)
        ids.append(sp[blk.end_tok])
    ids.append(sp["<bom>"])
    ids.extend(int(t) for t in safe_ids)
    ids.append(sp["<eom>"])
    ids.append(eos_id)
    return ids


def build_mixed_ids_molonly(safe_ids: Sequence[int], sp: Dict[str, int],
                            bos_id: int, eos_id: int) -> List[int]:
    return _build_row(safe_ids, sp, bos_id, eos_id, PREFIX_BLOCKS_MOLONLY)


def build_mixed_ids_pocket(safe_ids: Sequence[int], sp: Dict[str, int],
                           bos_id: int, eos_id: int) -> List[int]:
    return _build_row(safe_ids, sp, bos_id, eos_id, PREFIX_BLOCKS_POCKET)


def special_token_set(sp: Dict[str, int], bos_id: int, eos_id: int, pad_id: int) -> set:
    return set(sp.values()) | {bos_id, eos_id, pad_id}
