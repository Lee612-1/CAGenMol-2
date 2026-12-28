# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


import itertools
import os
from typing import Optional

import hydra.utils
import lightning as L
import torch
from transformers.models.bert.configuration_bert import BertConfig
from bionemo.moco.interpolants import MDLM
from bionemo.moco.distributions.time import UniformTimeDistribution
from genmol.utils.utils_moco import AntitheticUniformTimeDistribution
from bionemo.moco.schedules.noise.continuous_noise_transforms import LogLinearExpNoiseTransform
from bionemo.moco.distributions.prior import DiscreteMaskedPrior

from genmol.utils.ema import ExponentialMovingAverage
from genmol.utils.utils_data import get_tokenizer
from genmol.utils.utils_save import clean_checkpoint, fast_forward_info
from genmol.condbert import CondBertForMaskedLM
from genmol.property_head import PropertyHead
from genmol.pocket_adapter import PocketAdapter, build_pocket_adapter
from genmol.data import load_stats
from genmol.mixed_sequence import (
    SCALAR_KEYS, NUM_SCALARS, USER_PROP_IDX,
    POCKET_POSITIONS, SCALAR_VAL_POSITIONS_MOLONLY, SCALAR_VAL_POSITIONS_POCKET,
    PREFIX_LEN_MOLONLY, PREFIX_LEN_POCKET, SUFFIX_LEN,
    get_special_ids,
)


class GenMol(L.LightningModule):
    def __init__(self, config):
        super().__init__()
        self.save_hyperparameters()
        self.config = config

        # Tokenizer + special-token indices.
        self.tokenizer = get_tokenizer()
        self.mask_index = self.tokenizer.mask_token_id
        self.bos_index = self.tokenizer.bos_token_id
        self.eos_index = self.tokenizer.eos_token_id
        self.pad_index = self.tokenizer.pad_token_id
        self.special_ids = get_special_ids(self.tokenizer)
        self.bom_index = self.special_ids["<bom>"]
        self.eom_index = self.special_ids["<eom>"]
        self.val_index = self.special_ids["<val>"]
        self._noisable_special_ids = (
            list(self.special_ids.values())
            + [self.bos_index, self.eos_index, self.pad_index]
        )
        # Position buffers
        self.register_buffer("pocket_positions",
                             torch.tensor(POCKET_POSITIONS, dtype=torch.long), persistent=False)
        self.register_buffer("scalar_positions_molonly",
                             torch.tensor(SCALAR_VAL_POSITIONS_MOLONLY, dtype=torch.long),
                             persistent=False)
        self.register_buffer("scalar_positions_pocket",
                             torch.tensor(SCALAR_VAL_POSITIONS_POCKET, dtype=torch.long),
                             persistent=False)

        # Backbone.
        self.backbone = CondBertForMaskedLM(BertConfig.from_dict(dict(self.config.model)))

        # MDLM.
        if self.config.training.antithetic_sampling:
            time_distribution = AntitheticUniformTimeDistribution(
                sampling_eps=self.config.training.sampling_eps)
        else:
            time_distribution = UniformTimeDistribution()
        prior = DiscreteMaskedPrior(num_classes=self.tokenizer.vocab_size,
                                    mask_dim=self.mask_index)
        noise_schedule = LogLinearExpNoiseTransform()
        self.mdlm = MDLM(time_distribution=time_distribution,
                        prior_distribution=prior,
                        noise_schedule=noise_schedule)

        # Pocket adapter — switchable between legacy 128-d ('linear') and the
        # per-atom cross-attention pool ('attn').
        pocket_cfg = config.get('pocket', {})
        self.pocket_dim = int(pocket_cfg.get('dim', 128)) if pocket_cfg else 128
        self.pocket_atom_dim = int(pocket_cfg.get('atom_dim', 512)) if pocket_cfg else 512
        self.pocket_n_tokens = int(pocket_cfg.get('n_tokens', 4)) if pocket_cfg else 4
        self.pocket_adapter_type = (
            str(pocket_cfg.get('adapter_type', 'linear')).lower()
            if pocket_cfg else 'linear'
        )
        self.pocket_max_atoms = int(pocket_cfg.get('max_atoms', 400)) if pocket_cfg else 400
        self.pocket = build_pocket_adapter(
            adapter_type=self.pocket_adapter_type,
            pocket_dim=self.pocket_dim,
            atom_dim=self.pocket_atom_dim,
            hidden_size=config.model.hidden_size,
            n_tokens=self.pocket_n_tokens,
            n_heads=int(pocket_cfg.get('n_heads', 8)) if pocket_cfg else 8,
            ffn_mult=int(pocket_cfg.get('ffn_mult', 2)) if pocket_cfg else 2,
            dropout=float(pocket_cfg.get('dropout', 0.0)) if pocket_cfg else 0.0,
        )

        # Mol-only training: no pocket data, so PocketAdapter is unused.
        # Freeze it to avoid DDP unused-parameter error.
        self.train_pocket = bool(config.get("pocket_data", None))
        if not self.train_pocket:
            for p in self.pocket.parameters():
                p.requires_grad = False

        # Property head (K=7).
        props_cfg = config.properties
        self.n_scalars = NUM_SCALARS
        means = dict(props_cfg.means) if props_cfg.get('means') else {}
        stds = dict(props_cfg.stds) if props_cfg.get('stds') else {}
        # Optional override from a stats_path on disk.
        stats_path = config.get('stats_path')
        if stats_path and os.path.exists(stats_path):
            try:
                m_disk, s_disk = load_stats(stats_path)
                # load_stats currently returns (logp, mw, qed) lists; fold into dict.
                for name, mm, ss in zip(("logp", "mw", "qed"), m_disk, s_disk):
                    means.setdefault(name, mm)
                    stds.setdefault(name, ss)
            except Exception:
                pass
        pretrain_active = list(props_cfg.get('pretrain_active', [k for k in SCALAR_KEYS if k != "user_prop"]))
        head_cfg = props_cfg.head
        self.prop_head = PropertyHead(
            hidden_size=config.model.hidden_size,
            scalar_keys=SCALAR_KEYS,
            means=means, stds=stds,
            pretrain_active=pretrain_active,
            head_type=str(head_cfg.get('type', 'hl_gauss')),
            encoder_periods=tuple(
                head_cfg.get('encoder_periods') or (0.5, 1.0, 2.0, 4.0)
            ),
            n_bins=int(head_cfg.get('n_bins', 100)),
            bin_range=float(head_cfg.get('bin_range', 4.0)),
            hl_sigma_bins=float(head_cfg.get('hl_sigma_bins', 2.0)),
            huber_delta=float(head_cfg.get('huber_delta', 1.0)),
            rank_loss_weight=float(head_cfg.get('rank_loss_weight', 0.2)),
            rank_margin=float(head_cfg.get('rank_margin', 0.1)),
            nll_loss_weight=float(head_cfg.get('nll_loss_weight', 1.0)),
            log_var_min=float(head_cfg.get('log_var_min', -10.0)),
            log_var_max=float(head_cfg.get('log_var_max', 4.0)),
            mlp_hidden=int(head_cfg.get('mlp_hidden') or config.model.hidden_size)
                if head_cfg.get('mlp_hidden') else None,
        )
        self.loss_weight = float(props_cfg.loss_weight)
        self.exclude_special_from_mdlm = bool(
            props_cfg.mask.get('exclude_special_from_mdlm_loss', True)
        )
        # CFG: probability of dropping the whole condition (pocket+props) to
        # UNK during training, so the model also learns an unconditional path.
        self.cfg_uncond_prob = float(props_cfg.train.get('cfg_uncond_prob', 0.1))
        # 方案 A: prop_loss warmup (linear ramp of prop_loss_weight from 0 -> 1).
        # The encoder path trains via MDLM from step 0; this only delays the
        # CE-on-val_hidden path so the head doesn't lock onto garbage early-step
        # BERT features.
        self.prop_warmup_start = int(props_cfg.train.get('prop_loss_warmup_start', 0))
        self.prop_warmup_end = int(props_cfg.train.get('prop_loss_warmup_end', 0))

        if self.config.training.ema > 0:
            self.ema = ExponentialMovingAverage(
                list(self._ema_parameters()),
                decay=self.config.training.ema,
            )
        else:
            self.ema = None

    # ---- helpers ----------------------------------------------------------

    def _ema_parameters(self):
        modules = [self.backbone, self.prop_head]
        if self.train_pocket:
            modules.append(self.pocket)

        return itertools.chain.from_iterable(
            m.parameters() for m in modules
        )

    def _build_special_mask(self, input_ids: torch.Tensor) -> torch.Tensor:
        special = torch.zeros_like(input_ids, dtype=torch.bool)
        for sid in self._noisable_special_ids:
            special |= (input_ids == sid)
        return special

    def _gather_scalar_hidden(
        self,
        sequence_output: torch.Tensor,
        has_pocket: torch.Tensor,
    ) -> torch.Tensor:
        """Per-row gather of the 6 scalar slots' BERT hiddens. Both variants
        carry the same 6 slots (logp, mw, qed, sa, mr, user_prop) — only the
        absolute positions differ."""
        B, L, H = sequence_output.shape
        device = sequence_output.device
        out = torch.zeros(B, NUM_SCALARS, H, device=device, dtype=sequence_output.dtype)
        pocket_rows = has_pocket.nonzero(as_tuple=True)[0]
        molonly_rows = (~has_pocket).nonzero(as_tuple=True)[0]
        if len(pocket_rows):
            out[pocket_rows] = sequence_output[pocket_rows][:, self.scalar_positions_pocket, :]
        if len(molonly_rows):
            out[molonly_rows] = sequence_output[molonly_rows][:, self.scalar_positions_molonly, :]
        return out

    # ---- Lightning hooks --------------------------------------------------

    def on_load_checkpoint(self, checkpoint):
        # Tolerate missing/incompatible 'ema' (e.g. resuming from a ckpt whose
        # parameter shapes have since changed): fall back to a fresh EMA built
        # off the current parameters.
        if self.ema:
            ema_sd = checkpoint.get('ema')
            if ema_sd is not None:
                try:
                    self.ema.load_state_dict(ema_sd)
                except (RuntimeError, ValueError):
                    pass
        self.fast_forward_epochs, self.fast_forward_batches = fast_forward_info(checkpoint)

    def on_save_checkpoint(self, checkpoint):
        if self.ema:
            checkpoint['ema'] = self.ema.state_dict()
        clean_checkpoint(checkpoint, self.trainer.accumulate_grad_batches)
        if 'sampler' not in checkpoint.keys():
            checkpoint['sampler'] = {}
        if hasattr(self.trainer.train_dataloader.sampler, 'state_dict'):
            sd = self.trainer.train_dataloader.sampler.state_dict()
            checkpoint['sampler']['random_state'] = sd.get('random_state', None)
        else:
            checkpoint['sampler']['random_state'] = None

    def configure_optimizers(self):
        # Split out prop_head decoder params that NRC (arXiv:2409.04180)
        # flags as collapse-prone under weight decay, so the continuous head
        # can train them with weight_decay=0 while keeping standard WD on
        # backbone + encoder + pocket. HL-Gauss head returns [] here, so this
        # is a no-op in the default config.
        no_wd_names = set(
            "prop_head." + n
            for n in self.prop_head.no_weight_decay_params()
        )
        default_group, no_wd_group = [], []
        seen = set()
        for name, p in self.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            if name in no_wd_names:
                no_wd_group.append(p)
            else:
                default_group.append(p)

        param_groups = [
            {"params": default_group, "weight_decay": self.config.optim.weight_decay},
        ]
        if no_wd_group:
            param_groups.append({"params": no_wd_group, "weight_decay": 0.0})

        optimizer = torch.optim.AdamW(
            param_groups,
            lr=self.config.optim.lr,
            betas=(self.config.optim.beta1, self.config.optim.beta2),
            eps=self.config.optim.eps,
        )
        scheduler = hydra.utils.instantiate(
            {'_target_': 'transformers.get_constant_schedule_with_warmup',
             'num_warmup_steps': 2500},
            optimizer=optimizer,
        )
        return [optimizer], [{'scheduler': scheduler, 'interval': 'step', 'name': 'lr'}]

    def on_train_start(self):
        self.backbone.train()
        if self.ema:
            self.ema.move_shadow_params_to_device(self.device)

    def optimizer_step(self, *args, **kwargs):
        super().optimizer_step(*args, **kwargs)
        if self.ema:
            self.ema.update(self._ema_parameters())

    # ---- forward / prefix construction ------------------------------------

    def build_prefix(
        self,
        properties: torch.Tensor,           # [B, K_scalar] raw values
        properties_mask: torch.Tensor,      # [B, K_scalar] 1=given, 0=UNK
        has_pocket: torch.Tensor,           # [B] bool
        pocket_emb: torch.Tensor,           # [B, pocket_dim]   (legacy 'linear' adapter)
        pocket_mask: Optional[torch.Tensor] = None,         # [B] bool; defaults to has_pocket
        pocket_atoms_h: Optional[torch.Tensor] = None,      # [B, L, atom_dim] (new 'attn')
        pocket_atoms_mask: Optional[torch.Tensor] = None,   # [B, L] bool
    ):
        """Returns (pocket_cond [B, n_tokens, H], scalar_cond [B, K_scalar, H]).

        Routes to the correct PocketAdapter forward based on `adapter_type`:
          - 'linear': uses `pocket_emb [B, 128]`
          - 'attn':   uses `pocket_atoms_h [B, L, 512]` + `pocket_atoms_mask`
                      (falls back to all-UNK pocket if atoms are absent)
        """
        device = next(self.parameters()).device
        properties = properties.to(device).float()
        properties_mask = properties_mask.to(device).float()
        has_pocket = has_pocket.to(device).bool()
        if pocket_mask is None:
            pocket_mask = has_pocket
        else:
            pocket_mask = pocket_mask.to(device).bool() & has_pocket

        if self.pocket_adapter_type == "attn":
            # Per-atom adapter. If the caller didn't supply atom tensors, build
            # an empty placeholder so unk_emb is used for every pocket row.
            if pocket_atoms_h is None:
                B = properties.shape[0]
                pocket_atoms_h = torch.zeros(B, 1, self.pocket_atom_dim, device=device)
                pocket_atoms_mask = torch.zeros(B, 1, dtype=torch.bool, device=device)
                # Force-UNK these rows so unk_emb is used.
                pocket_mask = torch.zeros_like(pocket_mask)
            else:
                pocket_atoms_h = pocket_atoms_h.to(device).float()
                pocket_atoms_mask = pocket_atoms_mask.to(device).bool()
            pocket_cond = self.pocket(
                pocket_atoms_h, pocket_atoms_mask, pocket_mask.float(),
            )
        else:
            pocket_emb = pocket_emb.to(device).float()
            pocket_cond = self.pocket(pocket_emb, pocket_mask.float())

        props_norm = self.prop_head.normalize(properties)
        # Sanitize NaN -> 0 where masked
        props_norm = torch.where(properties_mask.bool(),
                                 props_norm, torch.zeros_like(props_norm))
        scalar_cond = self.prop_head.encode_prefix(props_norm, properties_mask)
        return pocket_cond, scalar_cond

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor = None,
                pocket_cond: Optional[torch.Tensor] = None,
                scalar_cond: Optional[torch.Tensor] = None,
                has_pocket: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Returns full-sequence logits [B, L, V]."""
        with torch.amp.autocast('cuda', dtype=torch.float32):
            out = self.backbone(
                x, attention_mask=attention_mask,
                pocket_cond=pocket_cond, scalar_cond=scalar_cond,
                has_pocket=has_pocket,
                pocket_positions=self.pocket_positions,
                scalar_positions_molonly=self.scalar_positions_molonly,
                scalar_positions_pocket=self.scalar_positions_pocket,
            )
        return out['logits']

    # ---- training step ----------------------------------------------------

    def training_step(self, batch, batch_idx):
        input_ids = batch['input_ids']
        attention_mask = batch['attention_mask']
        safe_mask = batch['safe_mask'].bool()
        properties = batch['properties']
        properties_mask = batch['properties_mask']
        has_pocket = batch['has_pocket']
        pocket_emb = batch['pocket_emb']
        # Optional per-atom pocket inputs (new 'attn' adapter). Absent for
        # mol-only rows; absent for legacy ('linear') pocket data.
        pocket_atoms_h = batch.get('pocket_atoms_h', None)
        pocket_atoms_mask = batch.get('pocket_atoms_mask', None)
        B, L = input_ids.shape
        device = input_ids.device

        # ---- Time sampling + mask override ----
        eps = float(self.config.training.sampling_eps)
        train_cfg = self.config.properties.train
        p_clean = float(train_cfg.p_clean)
        clean_t_max = float(train_cfg.clean_t_max)
        t_random = self.mdlm.sample_time(B).to(device)
        clean_sel = (torch.rand(B, device=device) < p_clean)
        t_low = eps + torch.rand(B, device=device) * max(clean_t_max - eps, 0.0)
        t = torch.where(clean_sel, t_low, t_random)

        # Mask rule per row:
        #   clean rows -> ALL properties UNK (forces the prediction path to
        #                 use the molecule alone, matching the eval
        #                 distribution and killing the prop→prop chemistry
        #                 shortcut)
        #   noisy rows -> Bernoulli-per-slot from the collator (cond-gen
        #                 training)
        # Score slot is GONE; pocket is conditioned via pocket_emb only.
        has_pocket = has_pocket.to(device)
        properties_mask = properties_mask.to(device).clone()
        properties_mask[clean_sel] = 0.0

        # ---- CFG condition dropout ----
        # With prob cfg_uncond_prob, drop the WHOLE condition (pocket + all
        # properties) to UNK so the model also learns an unconditional path
        # usable for classifier-free guidance at inference.
        cfg_drop = torch.rand(B, device=device) < self.cfg_uncond_prob
        pocket_mask = has_pocket.clone()
        if cfg_drop.any():
            pocket_mask[cfg_drop] = False
            properties_mask[cfg_drop] = 0.0

        # ---- Build prefix ----
        pocket_cond, scalar_cond = self.build_prefix(
            properties, properties_mask, has_pocket, pocket_emb,
            pocket_mask=pocket_mask,
            pocket_atoms_h=pocket_atoms_h,
            pocket_atoms_mask=pocket_atoms_mask,
        )

        # ---- MDLM noising on SAFE region only ----
        xt_full = self.mdlm.forward_process(input_ids, t)
        xt = torch.where(safe_mask, xt_full, input_ids)

        with torch.amp.autocast('cuda', dtype=torch.float32):
            out = self.backbone(
                xt, attention_mask=attention_mask,
                pocket_cond=pocket_cond, scalar_cond=scalar_cond,
                has_pocket=has_pocket,
                pocket_positions=self.pocket_positions,
                scalar_positions_molonly=self.scalar_positions_molonly,
                scalar_positions_pocket=self.scalar_positions_pocket,
            )
        logits = out['logits']
        sequence_output = out['sequence_output']

        # ---- MDLM token loss (all rows) ----
        mdlm_mask = attention_mask.bool() & safe_mask
        if self.config.training.global_mean_loss:
            mdlm_loss = self.mdlm.loss(logits, input_ids, xt, t,
                                       mask=mdlm_mask, global_mean=True)
        else:
            mdlm_loss = self.mdlm.loss(logits, input_ids, xt, t,
                                       mask=mdlm_mask).mean()

        # ---- Property head loss ----
        # IMPORTANT: do NOT zero `props_norm` by `properties_mask` here. That
        # would zero the very slots we ask the head to predict (UNK + clean
        # rows have properties_mask=0 but predict_mask=1 — those are the
        # targets!). `_sanitize_target` inside prop_head.loss handles the
        # masking off correctly by gating on `predict_mask` instead.
        # Earlier versions had a `where(mask, props_norm, 0)` here, which
        # silently trained the head to output 0 = the dataset mean → the
        # train-MAE-looks-low / inference-collapses-to-mean bug.
        props_norm = self.prop_head.normalize(properties.to(device).float())
        # predict_mask: only on UNK slots × clean samples × loss-active slots.
        predict_mask = (1.0 - properties_mask) * clean_sel.float().unsqueeze(-1)
        predict_mask = predict_mask * self.prop_head.loss_active_mask.unsqueeze(0)

        scalar_hidden = self._gather_scalar_hidden(sequence_output, has_pocket.to(device))
        # Decoder-only finetune: stop gradient at val_hidden so prop_loss
        # only updates prop_head weights and never backprops into the BERT
        # backbone. The encoder path inside build_prefix is still trained
        # via MDLM token loss every step, so condition injection still works.
        prop_losses = self.prop_head.loss(scalar_hidden, props_norm, predict_mask)

        # 方案 A warmup factor: 0 below start, linear 0->1 in [start, end), 1 after end.
        if self.prop_warmup_end > self.prop_warmup_start:
            step = float(self.global_step)
            if step < self.prop_warmup_start:
                warmup_factor = 0.0
            elif step >= self.prop_warmup_end:
                warmup_factor = 1.0
            else:
                warmup_factor = (step - self.prop_warmup_start) / float(
                    self.prop_warmup_end - self.prop_warmup_start
                )
        else:
            warmup_factor = 1.0

        total = mdlm_loss + warmup_factor * self.loss_weight * prop_losses['total']

        self.log('train_token_loss', mdlm_loss.detach(),
                 on_step=True, on_epoch=False, prog_bar=True, sync_dist=True)
        self.log('train_prop_total', prop_losses['total'].detach(),
                 on_step=True, on_epoch=False, prog_bar=True, sync_dist=True)
        # HL-Gauss reports CE (trainable) and MAE (no-grad, in normalized units).
        self.log('train_prop_ce', prop_losses['ce'].detach(),
                 on_step=True, on_epoch=False, prog_bar=False, sync_dist=True)
        self.log('train_prop_mae', prop_losses['mae'].detach(),
                 on_step=True, on_epoch=False, prog_bar=True, sync_dist=True)
        self.log('train_cfg_drop_frac', cfg_drop.float().mean(),
                 on_step=True, on_epoch=False, prog_bar=False, sync_dist=True)
        self.log('train_prop_warmup', warmup_factor,
                 on_step=True, on_epoch=False, prog_bar=False, sync_dist=True)
        self.log('train_loss', total.detach(),
                 on_step=True, on_epoch=False, prog_bar=True, sync_dist=True)
        self.log('train_clean_frac', clean_sel.float().mean(),
                 on_step=True, on_epoch=False, prog_bar=False, sync_dist=True)
        self.log('train_pocket_frac', has_pocket.float().mean(),
                 on_step=True, on_epoch=False, prog_bar=False, sync_dist=True)
        return total

    # ---- inference helpers -----------------------------------------------

    @torch.no_grad()
    def predict_continuous(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pocket_emb: Optional[torch.Tensor] = None,
        pocket_mask: Optional[torch.Tensor] = None,
        known_scalars: Optional[torch.Tensor] = None,
        known_mask: Optional[torch.Tensor] = None,
        pocket_atoms_h: Optional[torch.Tensor] = None,
        pocket_atoms_mask: Optional[torch.Tensor] = None,
    ) -> dict:
        """Predict scalars from a wrapped sequence (any variant)."""
        device = next(self.parameters()).device
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        B = input_ids.shape[0]

        has_pocket_given = (pocket_emb is not None) or (pocket_atoms_h is not None)
        if not has_pocket_given:
            has_pocket = torch.zeros(B, dtype=torch.bool, device=device)
            pocket_emb = torch.zeros(B, self.pocket_dim, device=device)
        else:
            if pocket_emb is None:
                pocket_emb = torch.zeros(B, self.pocket_dim, device=device)
            else:
                pocket_emb = pocket_emb.to(device).float()
                if pocket_emb.dim() == 1:
                    pocket_emb = pocket_emb.unsqueeze(0).expand(B, -1).contiguous()
            has_pocket = torch.ones(B, dtype=torch.bool, device=device)
            if pocket_mask is not None:
                has_pocket = pocket_mask.to(device).bool()
            if pocket_atoms_h is not None:
                pocket_atoms_h = pocket_atoms_h.to(device).float()
                if pocket_atoms_h.dim() == 2:
                    pocket_atoms_h = pocket_atoms_h.unsqueeze(0).expand(B, -1, -1).contiguous()
                if pocket_atoms_mask is None:
                    pocket_atoms_mask = torch.ones(
                        pocket_atoms_h.shape[:2], dtype=torch.bool, device=device,
                    )
                else:
                    pocket_atoms_mask = pocket_atoms_mask.to(device).bool()
                    if pocket_atoms_mask.dim() == 1:
                        pocket_atoms_mask = pocket_atoms_mask.unsqueeze(0).expand(B, -1).contiguous()

        if known_scalars is None or known_mask is None:
            props = torch.zeros(B, self.n_scalars, device=device)
            mask = torch.zeros(B, self.n_scalars, device=device)
        else:
            props = known_scalars.to(device).float()
            mask = known_mask.to(device).float()

        pocket_cond, scalar_cond = self.build_prefix(
            props, mask, has_pocket, pocket_emb,
            pocket_atoms_h=pocket_atoms_h,
            pocket_atoms_mask=pocket_atoms_mask,
        )
        with torch.amp.autocast('cuda', dtype=torch.float32):
            out = self.backbone(
                input_ids, attention_mask=attention_mask,
                pocket_cond=pocket_cond, scalar_cond=scalar_cond,
                has_pocket=has_pocket,
                pocket_positions=self.pocket_positions,
                scalar_positions_molonly=self.scalar_positions_molonly,
                scalar_positions_pocket=self.scalar_positions_pocket,
            )
        scalar_hidden = self._gather_scalar_hidden(out['sequence_output'], has_pocket)
        # decode returns (pred [B,K], std [B,K], confidence [B,K]):
        #   pred / std are in PHYSICAL units;
        #   confidence is in [0, 1], higher = more certain (entropy-based for
        #   hl_gauss, exp(-σ_norm) for continuous).
        values, stds, confs = self.prop_head.decode(scalar_hidden)
        result = {}
        for i, name in enumerate(SCALAR_KEYS):
            result[name] = values[:, i].detach().cpu()
            result[name + "_std"]  = stds[:, i].detach().cpu()
            result[name + "_conf"] = confs[:, i].detach().cpu()
        return result

    def build_condition_tokens(self, condition: dict, has_pocket_default: bool = False) -> tuple:
        """Helper for sampler — sparse dict -> (pocket_cond, scalar_cond, has_pocket).

        Supports keys:
          - 'pocket_emb'        np/torch [128]   (legacy linear adapter)
          - 'pocket_atoms_h'    np/torch [L, atom_dim] (new attn adapter)
          - 'logp', 'mw', 'qed', 'sa', 'mr', 'user_prop'
        Missing scalars -> UNK; missing pocket inputs -> UNK pocket.
        Batch size = 1.
        """
        device = next(self.parameters()).device
        B = 1
        has_pkt_input = (condition.get('pocket_emb') is not None
                         or condition.get('pocket_atoms_h') is not None
                         or has_pocket_default)
        has_pocket = torch.tensor([has_pkt_input], device=device, dtype=torch.bool)

        if condition.get('pocket_emb') is not None:
            v = condition['pocket_emb']
            if not torch.is_tensor(v):
                v = torch.tensor(v, dtype=torch.float32)
            pocket_emb = v.float().to(device).view(1, -1)
        else:
            pocket_emb = torch.zeros(1, self.pocket_dim, device=device)

        pocket_atoms_h = None
        pocket_atoms_mask = None
        if condition.get('pocket_atoms_h') is not None:
            v = condition['pocket_atoms_h']
            if not torch.is_tensor(v):
                v = torch.tensor(v, dtype=torch.float32)
            pocket_atoms_h = v.float().to(device)
            if pocket_atoms_h.dim() == 2:
                pocket_atoms_h = pocket_atoms_h.unsqueeze(0)            # [1, L, D]
            am = condition.get('pocket_atoms_mask')
            if am is None:
                pocket_atoms_mask = torch.ones(
                    pocket_atoms_h.shape[:2], dtype=torch.bool, device=device,
                )
            else:
                if not torch.is_tensor(am):
                    am = torch.tensor(am, dtype=torch.bool)
                pocket_atoms_mask = am.bool().to(device)
                if pocket_atoms_mask.dim() == 1:
                    pocket_atoms_mask = pocket_atoms_mask.unsqueeze(0)

        props = torch.zeros(B, self.n_scalars, device=device)
        mask = torch.zeros(B, self.n_scalars, device=device)
        for i, name in enumerate(SCALAR_KEYS):
            if name in condition:
                v = condition[name]
                if torch.is_tensor(v):
                    v = float(v.flatten()[0].item())
                props[0, i] = float(v)
                mask[0, i] = 1.0
        pocket_cond, scalar_cond = self.build_prefix(
            props, mask, has_pocket, pocket_emb,
            pocket_atoms_h=pocket_atoms_h,
            pocket_atoms_mask=pocket_atoms_mask,
        )
        return pocket_cond, scalar_cond, has_pocket
