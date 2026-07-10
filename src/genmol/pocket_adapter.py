"""PocketAdapter — DrugCLIP pocket emb → 4 BERT-hidden tokens.

Used by CondBert to overwrite the 4 pocket value positions (`<bopk> <val><val>
<val><val> <eopk>`). The pocket is conditioning-only: no decoder, no loss.

Two adapter variants:

* `PocketAdapter` (legacy 'linear'):
      pocket_emb [B, 128] -> Linear -> [B, 4*H] -> reshape [B, 4, H]
  Used with the DrugCLIP CLIP-aligned 128-d output. Cheap and works, but loses
  per-atom spatial structure (the 128-d is the L2-normalized projection of the
  CLS-token of the Uni-Mol encoder, after a 512→128 squeeze for CLIP alignment).

* `PocketAdapterAttn` (new 'attn'):
      pocket_atoms_h [B, L, atom_dim] -> Linear -> [B, L, H]
      K learnable query tokens cross-attend over the atom embeddings (with the
      pocket_atoms_mask used as key_padding_mask) -> [B, K, H].
  Keeps per-atom spatial information; backed by the raw Uni-Mol encoder
  output (512-d before CLS pooling + CLIP projection), which is much richer.

UNK rows (pocket_mask=0) get K learnable `unk_emb[i]` vectors regardless of
which adapter is used — same semantics as before.

Both adapters are invoked unconditionally; the scatter at the model level only
overwrites tokens on rows where `has_pocket=True`.
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class PocketAdapter(nn.Module):
    """Legacy 128-d → 4 token adapter. Kept for backward compat with the
    100000.ckpt and all earlier checkpoints."""

    def __init__(self, pocket_dim: int = 128, hidden_size: int = 768, n_tokens: int = 4):
        super().__init__()
        self.pocket_dim = pocket_dim
        self.hidden_size = hidden_size
        self.n_tokens = n_tokens
        self.proj = nn.Linear(pocket_dim, n_tokens * hidden_size)
        self.unk_emb = nn.Parameter(torch.randn(n_tokens, hidden_size) * 0.02)

    def forward(self, pocket_emb: torch.Tensor,
                pocket_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B = pocket_emb.shape[0]
        proj = self.proj(pocket_emb.float()).view(B, self.n_tokens, self.hidden_size)
        unk = self.unk_emb.unsqueeze(0).expand(B, -1, -1)
        if pocket_mask is None:
            return proj
        m = pocket_mask.float().view(B, 1, 1)
        return m * proj + (1.0 - m) * unk


class PocketAdapterAttn(nn.Module):
    """Per-atom cross-attention pool adapter (NEW).

    Inputs:
        pocket_atoms_h:    [B, L, atom_dim]  per-atom DrugCLIP encoder output
                                              (pre-CLS-pool, pre-projection)
        pocket_atoms_mask: [B, L] bool       True = real atom, False = padding
        pocket_mask:       [B] (1=given, 0=UNK)
    Output:
        [B, n_tokens, hidden_size]

    Architecture:
        atoms_h -> Linear(atom_dim -> hidden) -> kv tokens
        K learnable queries (shape [K, hidden])
        MultiheadAttention(q=K, kv=atoms_kv, key_padding_mask=~atoms_mask)
        residual = LayerNorm(K + attn_out)
        FFN(residual) + residual -> output [B, K, hidden]
        rows with pocket_mask=0 -> unk_emb[K, hidden] (per-slot)
    """

    def __init__(
        self,
        atom_dim: int = 512,
        hidden_size: int = 768,
        n_tokens: int = 4,
        n_heads: int = 8,
        ffn_mult: int = 2,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.atom_dim = atom_dim
        self.hidden_size = hidden_size
        self.n_tokens = n_tokens

        self.input_proj = nn.Linear(atom_dim, hidden_size)
        self.queries = nn.Parameter(torch.randn(n_tokens, hidden_size) * 0.02)
        self.q_norm = nn.LayerNorm(hidden_size)
        self.kv_norm = nn.LayerNorm(hidden_size)
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_size, num_heads=n_heads,
            dropout=dropout, batch_first=True,
        )
        self.out_norm = nn.LayerNorm(hidden_size)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_size, ffn_mult * hidden_size),
            nn.GELU(),
            nn.Linear(ffn_mult * hidden_size, hidden_size),
        )
        self.ffn_norm = nn.LayerNorm(hidden_size)
        self.unk_emb = nn.Parameter(torch.randn(n_tokens, hidden_size) * 0.02)

    def forward(
        self,
        pocket_atoms_h: torch.Tensor,                    # [B, L, atom_dim]
        pocket_atoms_mask: torch.Tensor,                 # [B, L] bool
        pocket_mask: Optional[torch.Tensor] = None,      # [B]
    ) -> torch.Tensor:
        B, L, _ = pocket_atoms_h.shape
        kv = self.kv_norm(self.input_proj(pocket_atoms_h.float()))     # [B, L, H]
        q = self.q_norm(self.queries).unsqueeze(0).expand(B, -1, -1)   # [B, K, H]

        # key_padding_mask: True = pad position (excluded from attn)
        kpm = ~pocket_atoms_mask.bool() if pocket_atoms_mask is not None else None

        attn_out, _ = self.attn(q, kv, kv, key_padding_mask=kpm, need_weights=False)
        x = self.out_norm(q + attn_out)
        x = self.ffn_norm(x + self.ffn(x))                              # [B, K, H]

        if pocket_mask is None:
            return x
        m = pocket_mask.float().view(B, 1, 1)
        unk = self.unk_emb.unsqueeze(0).expand(B, -1, -1)
        return m * x + (1.0 - m) * unk


def build_pocket_adapter(adapter_type: str, **kwargs) -> nn.Module:
    """Factory: 'linear' -> PocketAdapter (legacy 128-d),
                'attn'   -> PocketAdapterAttn (per-atom cross-attn pool)."""
    t = adapter_type.lower()
    if t == "linear":
        # accept hidden_size, n_tokens, pocket_dim (+ silently drop others)
        return PocketAdapter(
            pocket_dim=kwargs.get("pocket_dim", 128),
            hidden_size=kwargs["hidden_size"],
            n_tokens=kwargs.get("n_tokens", 4),
        )
    if t == "attn":
        return PocketAdapterAttn(
            atom_dim=kwargs.get("atom_dim", 512),
            hidden_size=kwargs["hidden_size"],
            n_tokens=kwargs.get("n_tokens", 4),
            n_heads=kwargs.get("n_heads", 8),
            ffn_mult=kwargs.get("ffn_mult", 2),
            dropout=kwargs.get("dropout", 0.0),
        )
    raise ValueError(f"unknown adapter_type {adapter_type!r}; "
                     "expected 'linear' or 'attn'")
