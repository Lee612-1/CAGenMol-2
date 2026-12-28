"""Scalar head for K continuous slots — HL-Gauss (regression-as-classification).

K slots: (logp, mw, qed, sa, mr, user_prop). Each slot z-normalizes its own
data via per-slot mean/std.

Why HL-Gauss instead of the previous FoNE+Huber head:
  - A plain MSE/Huber head on z-normalized targets has its optimal *constant*
    solution at 0 (= the normalized mean); under weak supervision the head
    collapses there and predictions become molecule-independent. (Observed.)
  - FoNE multi-period cos/sin was designed for integer/decimal-digit encoding;
    applied to a z-normalized scalar in ~[-3,3] the small periods alias into
    noise and the repr-MSE term dominates the gradient, corrupting learning.
  - HL-Gauss (Imani & White, ICML 2018; Farebrother et al. "Stop Regressing",
    ICML 2024) bins the target, predicts a categorical distribution, trains
    with cross-entropy against a Gaussian-smoothed soft label. Its prediction
    bias is bounded by half the bin width (no pull to the global mean), and the
    cross-entropy objective yields more expressive, non-collapsing
    representations. Decode = expected value of the predicted histogram.

Encoding (for conditioning generation) uses a simple value-scaling MLP
(xVal-style): the z-normalized scalar goes through a 2-layer MLP to a hidden
vector. No Fourier features.

The bins live in *normalized* space. With z-normalized targets, values mostly
fall in [-4, 4]; we place K bins over [-bin_range, bin_range] (default 4.0),
padded by 3*sigma on each side via clamping of soft labels.
"""

import math
from typing import Iterable, Mapping, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def _to_tensor(seq: Sequence[float]) -> torch.Tensor:
    return torch.tensor(list(seq), dtype=torch.float32)


class PropertyHead(nn.Module):
    """Per-slot value-scaling encoder + HL-Gauss classification decoder.

    Args:
        hidden_size: BERT hidden dim.
        scalar_keys: ordered slot names; defines K and slot order.
        means/stds:  per-slot normalization dicts (missing -> 0.0/1.0).
        pretrain_active: slot names whose loss is active during pretrain.
        n_bins: number of HL-Gauss bins.
        bin_range: bins span [-bin_range, bin_range] in normalized space.
        hl_sigma_bins: Gaussian soft-label std, in units of bin width.
        mlp_hidden: encoder/decoder MLP width (default hidden_size).
    """

    def __init__(
        self,
        hidden_size: int,
        scalar_keys: Sequence[str],
        means: Optional[Mapping[str, float]] = None,
        stds: Optional[Mapping[str, float]] = None,
        pretrain_active: Optional[Sequence[str]] = None,
        # decoder type switch ------------------------------------------------
        head_type: str = "hl_gauss",   # "hl_gauss" | "continuous"
        # encoder: improved-FoNE sinusoidal features in z-space + raw value --
        # 4 periods x (sin,cos) + raw = 9-d feature -> MLP -> hidden_size.
        # 1->H direct linear had too thin an input bottleneck. Old FoNE
        # (periods 10/100/1000 + value_scale=1000) aliased badly on
        # z-normalized targets; we keep the sinusoidal idea but pick periods
        # IN z-space so [-4, 4] is covered by multiple frequencies without
        # aliasing.
        encoder_periods: Sequence[float] = (0.5, 1.0, 2.0, 4.0),
        # hl_gauss params ----------------------------------------------------
        n_bins: int = 100,
        bin_range: float = 4.0,
        hl_sigma_bins: float = 2.0,
        # continuous (Huber + rank + Gaussian-NLL uncertainty) params -------
        huber_delta: float = 1.0,
        rank_loss_weight: float = 0.2,
        rank_margin: float = 0.1,
        nll_loss_weight: float = 1.0,
        log_var_min: float = -10.0,
        log_var_max: float = 4.0,
        # common -------------------------------------------------------------
        mlp_hidden: Optional[int] = None,
        # accepted-but-ignored legacy kwargs (old FoNE config keys)
        fone_periods: Optional[Iterable[float]] = None,
        value_scale: Optional[float] = None,
        value_shift: Optional[float] = None,
        repr_weight: Optional[float] = None,
        num_weight: Optional[float] = None,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.scalar_keys = tuple(scalar_keys)
        self.n_scalars = len(self.scalar_keys)
        self.head_type = str(head_type).lower()
        assert self.head_type in ("hl_gauss", "continuous"), \
            f"head_type must be hl_gauss|continuous, got {head_type}"
        self.n_bins = int(n_bins)
        self.bin_range = float(bin_range)
        self.hl_sigma_bins = float(hl_sigma_bins)
        self.huber_delta = float(huber_delta)
        self.rank_loss_weight = float(rank_loss_weight)
        self.rank_margin = float(rank_margin)
        self.nll_loss_weight = float(nll_loss_weight)
        self.log_var_min = float(log_var_min)
        self.log_var_max = float(log_var_max)

        mlp_h = mlp_hidden or hidden_size

        # ---- encoder: improved FoNE sinusoidal features in z-space ---------
        periods = torch.tensor(list(encoder_periods), dtype=torch.float32)
        assert periods.numel() > 0, "encoder_periods must be non-empty"
        self.register_buffer("enc_periods", periods)
        self.encoder_in_dim = 2 * len(encoder_periods) + 1   # sin+cos per period + raw
        self.encoder_mlp = nn.Sequential(
            nn.Linear(self.encoder_in_dim, mlp_h),
            nn.GELU(),
            nn.Linear(mlp_h, hidden_size),
        )

        # ---- decoder (one of two) ------------------------------------------
        if self.head_type == "hl_gauss":
            # hidden -> n_bins logits (HL-Gauss classification).
            # Confidence at inference comes from the distributional std (no
            # extra parameters); see decode().
            self.decoder_mlp = nn.Sequential(
                nn.Linear(hidden_size, mlp_h),
                nn.GELU(),
                nn.Linear(mlp_h, self.n_bins),
            )
            self.decoder_continuous = None
        else:
            # Continuous regression head with explicit (mu, log_var) outputs:
            #   loss = nll * NLL + Huber(mu, target) + rank * ranking
            #   - Gaussian NLL provides the variance head and itself an
            #     uncertainty-aware fit.
            #   - Huber on mu adds a robust point-loss anchor.
            #   - Ranking on mu forbids molecule-independent constant mu.
            # LayerNorm + WD=0 on decoder (NRC arXiv:2409.04180).
            self.decoder_continuous = nn.Sequential(
                nn.LayerNorm(hidden_size),
                nn.Linear(hidden_size, mlp_h),
                nn.GELU(),
                nn.Linear(mlp_h, 2),       # (mu, log_var) per slot
            )
            self.decoder_mlp = None

        self.type_emb = nn.Parameter(torch.zeros(self.n_scalars, hidden_size))
        self.unk_emb = nn.Parameter(torch.randn(self.n_scalars, hidden_size) * 0.02)

        # ---- normalization buffers ----
        means_dict = dict(means) if means is not None else {}
        stds_dict = dict(stds) if stds is not None else {}
        mean_vec = [float(means_dict.get(k, 0.0)) for k in self.scalar_keys]
        std_vec = [max(float(stds_dict.get(k, 1.0)), 1e-6) for k in self.scalar_keys]
        self.register_buffer("mean", _to_tensor(mean_vec))
        self.register_buffer("std", _to_tensor(std_vec))

        active = set(pretrain_active) if pretrain_active is not None else set(self.scalar_keys)
        active_vec = [1.0 if k in active else 0.0 for k in self.scalar_keys]
        self.register_buffer("loss_active_mask", _to_tensor(active_vec))

        # ---- HL-Gauss bin centers (normalized space) ----
        # Always built; cheap, lets us switch types without re-init buffers.
        edges = torch.linspace(-self.bin_range, self.bin_range, self.n_bins + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
        self.bin_width = float(edges[1] - edges[0])
        self.register_buffer("bin_edges", edges)
        self.register_buffer("bin_centers", centers)

    # ---------------- normalization ----------------------------------------

    def normalize(self, properties: torch.Tensor) -> torch.Tensor:
        return (properties - self.mean) / self.std

    def denormalize(self, props_norm: torch.Tensor) -> torch.Tensor:
        return props_norm * self.std + self.mean

    # ---------------- encoder ----------------------------------------------

    def _encode_features(self, v_norm: torch.Tensor) -> torch.Tensor:
        """[B, K] -> [B, K, encoder_in_dim] sinusoidal + raw features.

        For each period T_i (defined IN z-space, no pre-scaling):
            sin(2π z / T_i), cos(2π z / T_i)
        Plus the raw value z itself. Periods chosen so [-4, 4] is covered by
        multiple frequencies without aliasing (the FoNE failure mode came
        from picking T_i in shifted/scaled space, not z-space).
        """
        args = 2.0 * math.pi * v_norm.unsqueeze(-1) / self.enc_periods  # [B,K,F]
        sin_p = torch.sin(args)
        cos_p = torch.cos(args)
        sincos = torch.stack([sin_p, cos_p], dim=-1).flatten(-2, -1)    # [B,K,2F]
        return torch.cat([sincos, v_norm.unsqueeze(-1)], dim=-1)        # [B,K,2F+1]

    def encode_prefix(
        self,
        properties_norm: torch.Tensor,
        properties_mask: torch.Tensor,
    ) -> torch.Tensor:
        """[B, K] norm values + [B, K] mask -> [B, K, H]."""
        B, K = properties_norm.shape
        assert K == self.n_scalars, f"expected K={self.n_scalars}, got {K}"
        v_safe = torch.where(
            properties_mask.bool(),
            properties_norm,
            torch.zeros_like(properties_norm),
        )
        feats = self._encode_features(v_safe)                  # [B, K, encoder_in_dim]
        value_tok = self.encoder_mlp(feats)                    # [B, K, H]
        unk_tok = self.unk_emb.unsqueeze(0).expand(B, -1, -1)
        m = properties_mask.bool().unsqueeze(-1)
        out = torch.where(m, value_tok, unk_tok)
        out = out + self.type_emb.unsqueeze(0)
        return out

    # ---------------- HL-Gauss soft labels ---------------------------------

    def _soft_labels(self, target_norm: torch.Tensor) -> torch.Tensor:
        """[B, K] normalized targets -> [B, K, n_bins] Gaussian soft labels.

        Uses the HL-Gauss CDF formulation: probability mass in each bin is the
        integral of N(target, sigma^2) over [edge_i, edge_{i+1}].
        """
        sigma = self.hl_sigma_bins * self.bin_width
        t = target_norm.clamp(-self.bin_range, self.bin_range).unsqueeze(-1)  # [B,K,1]
        edges = self.bin_edges.view(1, 1, -1)                                  # [1,1,n_bins+1]
        # CDF of N(t, sigma) at each edge
        cdf = 0.5 * (1.0 + torch.erf((edges - t) / (sigma * math.sqrt(2.0))))
        probs = cdf[..., 1:] - cdf[..., :-1]                                   # [B,K,n_bins]
        probs = probs.clamp_min(0.0)
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        return probs

    # ---------------- decoder + loss ---------------------------------------

    def _decode_logits(self, val_hidden: torch.Tensor) -> torch.Tensor:
        """[B, K, H] -> [B, K, n_bins] logits (hl_gauss only)."""
        return self.decoder_mlp(val_hidden)

    def _decode_continuous_norm(self, val_hidden: torch.Tensor):
        """[B, K, H] -> (mu [B,K], log_var [B,K]) in normalized space."""
        out = self.decoder_continuous(val_hidden)              # [B, K, 2]
        mu = out[..., 0]
        log_var = out[..., 1].clamp(self.log_var_min, self.log_var_max)
        return mu, log_var

    def _sanitize_target(self, target_norm: torch.Tensor, predict_mask: torch.Tensor):
        """Zero out target on inactive slots and scrub NaN to keep loss finite."""
        target_safe = torch.where(
            predict_mask.bool(),
            target_norm,
            torch.zeros_like(target_norm),
        )
        return torch.nan_to_num(target_safe, nan=0.0, posinf=0.0, neginf=0.0)

    @staticmethod
    def _masked_dist_moments(probs: torch.Tensor, bin_centers: torch.Tensor):
        """probs [B,K,n_bins], bin_centers [n_bins]
        -> (mean [B,K], var [B,K]) in normalized space.
        """
        bc = bin_centers.view(1, 1, -1)
        mean = (probs * bc).sum(dim=-1)
        var = (probs * bc.pow(2)).sum(dim=-1) - mean.pow(2)
        return mean, var.clamp_min(0.0)

    # ---- HL-Gauss path ----------------------------------------------------

    def _loss_hl_gauss(self, val_hidden, target_safe, predict_mask):
        logits = self._decode_logits(val_hidden)               # [B,K,n_bins]
        soft = self._soft_labels(target_safe)                  # [B,K,n_bins]
        logp = F.log_softmax(logits, dim=-1)
        ce_per_slot = -(soft * logp).sum(dim=-1)               # [B,K]

        m = predict_mask.float()
        denom = m.sum().clamp_min(1.0)
        ce = (ce_per_slot * m).sum() / denom

        with torch.no_grad():
            probs = logp.exp()
            exp_val, _ = self._masked_dist_moments(probs, self.bin_centers)
            mae = ((exp_val - target_safe).abs() * m).sum() / denom

        return {"total": ce, "ce": ce.detach(), "mae": mae}

    # ---- Continuous (Huber + ranking + Gaussian NLL) path ----------------

    def _loss_continuous(self, val_hidden, target_safe, predict_mask):
        mu, raw_log_var = self._decode_continuous_norm(val_hidden)  # [B,K], [B,K]

        m = predict_mask.float()
        denom = m.sum().clamp_min(1.0)

        # 允许模型学习较小 uncertainty，但防止无限 variance collapse
        log_var_min = -5.0
        log_var_max = 5.0
        log_var = raw_log_var.clamp(min=log_var_min, max=log_var_max)

        sq_err = (mu - target_safe).pow(2)
        inv_var = torch.exp(-log_var)

        # 原始完整 Gaussian NLL
        raw_nll_per_slot = 0.5 * (
            math.log(2 * math.pi) + log_var + sq_err * inv_var
        )

        # 常数平移，让理论最小值为 0
        # 当 sq_err=0 且 log_var=log_var_min 时，raw_nll 最小
        nll_offset = -0.5 * (math.log(2 * math.pi) + log_var_min)

        nll_per_slot = raw_nll_per_slot + nll_offset
        nll_loss = (nll_per_slot * m).sum() / denom

        # Huber on mu
        huber = F.huber_loss(
            mu, target_safe, reduction="none", delta=self.huber_delta,
        )
        huber_loss = (huber * m).sum() / denom

        # Pairwise margin ranking on mu
        if self.rank_loss_weight > 0:
            B = mu.shape[0]

            pred_diff = mu.unsqueeze(0) - mu.unsqueeze(1)
            tgt_diff = target_safe.unsqueeze(0) - target_safe.unsqueeze(1)

            sign = torch.sign(tgt_diff)
            pair_loss = F.relu(self.rank_margin - sign * pred_diff)

            pair_mask = m.unsqueeze(0) * m.unsqueeze(1)

            eye = torch.eye(
                B,
                device=mu.device,
                dtype=pair_mask.dtype,
            ).unsqueeze(-1)

            pair_mask = pair_mask * (1.0 - eye)

            denom_p = pair_mask.sum().clamp_min(1.0)
            rank_loss = (pair_loss * pair_mask).sum() / denom_p
        else:
            rank_loss = torch.zeros((), device=mu.device, dtype=mu.dtype)

        total = (
            huber_loss
            + self.rank_loss_weight * rank_loss
            + self.nll_loss_weight * nll_loss
        )

        with torch.no_grad():
            mae = ((mu - target_safe).abs() * m).sum() / denom
            std = torch.exp(0.5 * log_var)
            std_mean = (std * m).sum() / denom
            log_var_mean = (log_var * m).sum() / denom

        return {
            "total": total,
            "loss_cont": total.detach(),
            "mae": mae.detach(),
            "ce": total.detach(),
            "huber": huber_loss.detach(),
            "rank": rank_loss.detach(),
            "nll": nll_loss.detach(),
            "std": std_mean.detach(),
            "log_var_mean": log_var_mean.detach(),
        }

    # ---- public loss / decode dispatch ------------------------------------

    def loss(
        self,
        val_hidden: torch.Tensor,
        target_norm: torch.Tensor,
        predict_mask: torch.Tensor,
    ):
        """Dispatch on head_type. Returns dict(total, ce, mae [, huber, rank])."""
        target_safe = self._sanitize_target(target_norm, predict_mask)
        if self.head_type == "hl_gauss":
            return self._loss_hl_gauss(val_hidden, target_safe, predict_mask)
        return self._loss_continuous(val_hidden, target_safe, predict_mask)

    @torch.no_grad()
    def decode(self, val_hidden: torch.Tensor):
        """[B, K, H] -> (pred [B, K], std [B, K], confidence [B, K]).

        pred / std are in DENORMALIZED units (physical scale of each slot).
        confidence is in [0, 1], higher = more certain:
          - hl_gauss  : 1 − H(p) / log(n_bins)   (1=peaked, 0=uniform)
          - continuous: exp(−std_norm)            (1=σ=0,   0=σ→∞)

        Both signals decrease monotonically as predictive uncertainty grows
        but are NOT directly comparable across heads — they measure different
        quantities (entropy vs. Gaussian std). Calibrate per-head if you need
        a single number with consistent semantics.
        """
        if self.head_type == "hl_gauss":
            logits = self._decode_logits(val_hidden)
            probs = F.softmax(logits, dim=-1)
            mean_norm, var_norm = self._masked_dist_moments(probs, self.bin_centers)
            pred = self.denormalize(mean_norm)
            std_norm = var_norm.sqrt()                              # [B, K]
            std = std_norm * self.std                               # physical units
            # Entropy-based confidence: H(p) ∈ [0, log(n_bins)],
            # confidence = 1 − H / log(n_bins). Use log-softmax for numerical
            # stability (avoids log(0) when a bin's prob is near zero).
            logp = F.log_softmax(logits, dim=-1)
            entropy = -(probs * logp).sum(dim=-1)                   # [B, K]
            max_entropy = math.log(self.n_bins)
            confidence = (1.0 - entropy / max_entropy).clamp(0.0, 1.0)
            return pred, std, confidence
        # continuous
        mu, log_var = self._decode_continuous_norm(val_hidden)
        pred = self.denormalize(mu)
        std_norm = torch.exp(0.5 * log_var)                         # [B, K]
        std = std_norm * self.std
        # Confidence from Gaussian σ: exp(−σ_norm) ∈ (0, 1]. At σ_norm=0 → 1
        # (perfectly certain); at σ_norm=1 → ~0.37; at σ_norm=3 → ~0.05.
        confidence = torch.exp(-std_norm).clamp(0.0, 1.0)
        return pred, std, confidence

    # ---- optimizer plumbing -----------------------------------------------

    def no_weight_decay_params(self):
        """Names of params that should NOT receive weight decay.

        For the continuous head, NRC (arXiv:2409.04180) shows weight decay on
        the regression decoder is a collapse driver. Disable WD only on the
        actual decoder weights; type/unk/encoder still get standard WD via
        the optimizer's default group.
        """
        if self.head_type != "continuous":
            return []
        return [n for n, _ in self.decoder_continuous.named_parameters()]
