"""Attention pool head — shared between TDC ADMET and MoleculeNet evals.

Architecture: a single learnable query attends over the frozen BERT
sequence via one MultiheadAttention layer, followed by an MLP whose
shape matches `MLPHead` in the eval scripts so the comparison is
purely about pooling strategy (learned-attention vs fixed-mean).

Param count: query (768) + LN + MHA (4·768·768 + biases) + MLP
(768→256, 256→256, 256→T) ≈ 2.4M params. Trains in seconds on the
small ADMET datasets.

Usage:
    head = AttnPoolHead(d_in=768, d_hidden=256, n_out=1)
    # seqs [B, L, 768] fp32, lens [B] int (number of valid tokens)
    key_padding_mask = make_key_padding_mask(lens, L)   # [B, L] bool, True=pad
    logits = head(seqs, key_padding_mask)               # [B, n_out]
"""

import torch
import torch.nn as nn


def make_key_padding_mask(lens: torch.Tensor, L: int) -> torch.Tensor:
    """Convert per-row valid lengths into a `key_padding_mask` for
    `nn.MultiheadAttention`. Returns a `[B, L]` bool tensor where True
    means IGNORE (i.e., position >= length)."""
    device = lens.device
    arange = torch.arange(L, device=device).unsqueeze(0)   # [1, L]
    # mask True where index >= len (i.e., padding positions)
    return arange >= lens.unsqueeze(1)


class AttnPoolHead(nn.Module):
    def __init__(self, d_in: int = 768, d_hidden: int = 256, n_out: int = 1,
                 n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, d_in) * 0.02)
        self.kv_norm = nn.LayerNorm(d_in)
        self.attn = nn.MultiheadAttention(d_in, n_heads,
                                           batch_first=True,
                                           dropout=dropout)
        self.mlp = nn.Sequential(
            nn.Linear(d_in, d_hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_hidden, d_hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_hidden, n_out),
        )

    def forward(self, x: torch.Tensor,
                key_padding_mask: torch.Tensor) -> torch.Tensor:
        """x: [B, L, d_in] fp32. key_padding_mask: [B, L] bool, True=ignore."""
        B = x.shape[0]
        q = self.query.expand(B, -1, -1)
        kv = self.kv_norm(x)
        # Edge case: rows where every position is masked (invalid SMILES
        # zeroed at extraction time, lens=0). Force position 0 to be
        # attendable so MultiheadAttention doesn't produce NaN.
        all_masked = key_padding_mask.all(dim=1)
        if all_masked.any():
            key_padding_mask = key_padding_mask.clone()
            key_padding_mask[all_masked, 0] = False
        pooled, _ = self.attn(q, kv, kv,
                               key_padding_mask=key_padding_mask,
                               need_weights=False)
        return self.mlp(pooled.squeeze(1))
