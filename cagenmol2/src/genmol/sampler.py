# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


import os
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

import warnings
warnings.filterwarnings('ignore')

import pickle
import random
from typing import List, Optional, Tuple, Union

import torch
import safe as sf

from genmol.utils.utils_chem import (
    safe_to_smiles, filter_by_substructure, mix_sequences, Slicer,
)
from genmol.utils.bracket_safe_converter import BracketSAFEConverter, bracketsafe2safe
from genmol.model import GenMol
from genmol.mixed_sequence import (
    SCALAR_KEYS, NUM_SCALARS,
    PREFIX_LEN_MOLONLY, PREFIX_LEN_POCKET, SUFFIX_LEN,
    build_mixed_ids_molonly, build_mixed_ids_pocket, get_special_ids,
)


ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))

# Property names the head predicts. `user_prop` is a reserved finetune slot
# with no pretrain loss; score is gone.
_PRED_KEYS = tuple(k for k in SCALAR_KEYS if k != "user_prop")


def load_model_from_path(path):
    model = GenMol.load_from_checkpoint(path)
    model.backbone.eval()
    model.prop_head.eval()
    model.pocket.eval()
    if model.ema:
        params = list(model._ema_parameters())
        model.ema.store(params)
        model.ema.copy_to(params)
    return model


class Sampler:
    """Task entry points + CFG-guided generation + batched prediction.

    Mol-only variant:
      1) de_novo_generation()
      2) conditional_generation({prop: v, ...}, cfg_scale=, return_predicted_props=)
      3) predict_continuous(smiles_or_list, known=None)
    Pocket variant:
      4) pocket_conditional_generation(pocket_emb, condition=None, cfg_scale=)
      5) pocket_conditional_generation(pocket_emb, condition={'qed': 0.8, ...})

    Both PropertyHead types (hl_gauss / continuous) are supported transparently
    through `model.prop_head.decode()` dispatch.
    """

    def __init__(self, path, mol_filter=None):
        """`mol_filter`: optional object with a `.filter(list[str]) -> list[str]`
        method (e.g. `genmol.chem_filters.MedChemFilter`). When set, every batch
        produced by `generate()` is passed through it, so de-novo / conditional /
        pocket-conditional generation and the EFO seed/mutate loops all inherit
        the medicinal-chemistry filtering. Default None = legacy behavior."""
        self.model = load_model_from_path(path)
        self.slicer = Slicer()
        self.tokenizer = self.model.tokenizer
        self.dot_index = self.tokenizer('.')['input_ids'][1]
        self.pad_index = self.tokenizer.pad_token_id
        self.sp = get_special_ids(self.tokenizer)
        self.mdlm = self.model.mdlm
        self.mdlm.to_device(self.model.device)
        self.mol_filter = mol_filter

    # ---- low-level wrap helpers -------------------------------------------

    def _wrap_molonly(self, safe_ids):
        return build_mixed_ids_molonly(safe_ids, self.sp,
                                       self.model.bos_index, self.model.eos_index)

    def _wrap_pocket(self, safe_ids):
        return build_mixed_ids_pocket(safe_ids, self.sp,
                                      self.model.bos_index, self.model.eos_index)

    def _encode_safe(self, smi: str, is_safe: bool) -> str:
        if is_safe:
            return smi
        if self.model.config.training.get('use_bracket_safe'):
            return BracketSAFEConverter(slicer=None).encoder(smi, allow_empty=True)
        return sf.SAFEConverter(slicer=None, ignore_stereo=True).encoder(smi, allow_empty=True)

    def _tokenize_and_wrap(
        self, smiles_list: List[str], layout: str, is_safe: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode SAFE, wrap with the layout's prefix, pad to a batch tensor."""
        prefix_len = PREFIX_LEN_POCKET if layout == "pocket" else PREFIX_LEN_MOLONLY
        max_safe_len = (
            self.model.config.model.max_position_embeddings - prefix_len - SUFFIX_LEN
        )
        rows = []
        for smi in smiles_list:
            encoded = self._encode_safe(smi, is_safe)
            ids = self.tokenizer(
                encoded, add_special_tokens=False, truncation=True,
                max_length=max_safe_len,
            )['input_ids']
            wrap = self._wrap_pocket(ids) if layout == "pocket" else self._wrap_molonly(ids)
            rows.append(wrap)
        B = len(rows)
        L = max(len(r) for r in rows)
        input_ids = torch.full((B, L), self.pad_index, dtype=torch.long)
        attention_mask = torch.zeros((B, L), dtype=torch.long)
        for i, r in enumerate(rows):
            input_ids[i, :len(r)] = torch.tensor(r, dtype=torch.long)
            attention_mask[i, :len(r)] = 1
        return input_ids, attention_mask

    def _make_batch_for_generation(self, num_samples, min_add_len=40, layout="molonly"):
        with open(os.path.join(ROOT_DIR, 'data/len.pk'), 'rb') as f:
            seq_len_list = pickle.load(f)
        rows = []
        for _ in range(num_samples):
            n_safe = max(random.choice(seq_len_list), min_add_len)
            safe_ids = [self.model.mask_index] * n_safe
            rows.append(
                self._wrap_pocket(safe_ids) if layout == "pocket"
                else self._wrap_molonly(safe_ids)
            )
        max_len = max(len(r) for r in rows)
        out = torch.full((num_samples, max_len), self.pad_index, dtype=torch.long)
        for b, r in enumerate(rows):
            out[b, :len(r)] = torch.tensor(r, dtype=torch.long)
        return out

    # ---- unconditional prefix (for CFG) -----------------------------------

    @torch.no_grad()
    def _build_uncond_prefix(self, B: int, layout: str):
        """All-UNK scalar prefix + UNK pocket; keeps `has_pocket` aligned with
        the sequence layout so CondBert scatters into the right slot positions.

        For pocket layout: has_pocket=True (so the 4 pocket val slots get
        overwritten by PocketAdapter), but pocket_mask=0 so PocketAdapter emits
        its unk_emb. Scalar mask=0 so prop_head encodes its unk_emb everywhere.
        Net effect: model sees the same sequence shape but every condition is
        "unknown" — the classic CFG unconditional pass.
        """
        device = self.model.device
        pocket_emb = torch.zeros(B, self.model.pocket_dim, device=device)
        props = torch.zeros(B, self.model.n_scalars, device=device)
        mask = torch.zeros(B, self.model.n_scalars, device=device)
        if layout == "pocket":
            has_pocket = torch.ones(B, dtype=torch.bool, device=device)
        else:
            has_pocket = torch.zeros(B, dtype=torch.bool, device=device)
        pocket_mask = torch.zeros(B, device=device)
        # For the attn adapter we also need a placeholder atom tensor so the
        # forward path is shape-consistent. build_prefix will route to unk_emb
        # because pocket_mask=0 in the row.
        kwargs = {}
        if getattr(self.model, "pocket_adapter_type", "linear") == "attn":
            kwargs["pocket_atoms_h"] = torch.zeros(
                B, 1, self.model.pocket_atom_dim, device=device,
            )
            kwargs["pocket_atoms_mask"] = torch.zeros(
                B, 1, dtype=torch.bool, device=device,
            )
        pocket_cond, scalar_cond = self.model.build_prefix(
            props, mask, has_pocket, pocket_emb, pocket_mask=pocket_mask, **kwargs,
        )
        return pocket_cond, scalar_cond, has_pocket

    @staticmethod
    def _cfg_gamma(step_i: int, num_steps: int, cfg_scale: float,
                   cfg_schedule: str) -> float:
        """γ at step i. Schedules per Rojas 2025 for masked diffusion:
            - "constant": γ ≡ cfg_scale
            - "linear_up": 1.0 → cfg_scale (low early when most masked, high late)
            - "linear_down": cfg_scale → 1.0
        """
        if cfg_schedule == "constant" or num_steps <= 1:
            return float(cfg_scale)
        frac = step_i / max(num_steps - 1, 1)
        if cfg_schedule == "linear_up":
            return 1.0 + (cfg_scale - 1.0) * frac
        if cfg_schedule == "linear_down":
            return cfg_scale - (cfg_scale - 1.0) * frac
        return float(cfg_scale)

    # ---- core generate loop -----------------------------------------------

    @staticmethod
    def _apply_top_p(logits: torch.Tensor, top_p: float) -> torch.Tensor:
        """Nucleus truncation over the vocab dim: keep the smallest set of tokens
        whose softmax mass reaches `top_p`, mask the rest to -inf. Re-softmax
        happens downstream in `step_confidence`. top_p>=1.0 is a no-op.

        This is the only per-token diversity control besides temperature; it
        widens the chemistry the MDLM explores without the runaway low-quality
        tail that a high `softmax_temp` alone produces.
        """
        if top_p is None or top_p >= 1.0:
            return logits
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        probs = torch.softmax(sorted_logits, dim=-1)
        cum = torch.cumsum(probs, dim=-1)
        # remove tokens once cumulative prob exceeds top_p, but always keep the top-1
        remove = cum - probs > top_p
        remove[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        return sorted_logits.scatter(-1, sorted_idx, sorted_logits)

    @torch.no_grad()
    def generate(self, x, layout: str = "molonly", softmax_temp=1.2, randomness=2,
                 fix=True,
                 pocket_cond=None, scalar_cond=None, has_pocket=None,
                 cfg_scale: float = 1.0,
                 cfg_schedule: str = "linear_up",
                 top_p: float = 1.0,
                 **kwargs):
        """MDLM unmask loop with optional classifier-free guidance.

        cfg_scale=1.0 disables CFG (single forward per step). cfg_scale>1.0
        runs two forwards per step (cond + uncond) and mixes their logits.
        cfg_schedule controls γ over the unmask trajectory.
        top_p<1.0 applies nucleus truncation to each step's logits for diversity.
        """
        x = x.to(self.model.device)
        num_steps = max(self.mdlm.get_num_steps_confidence(x), 2)
        attention_mask = x != self.pad_index
        B = x.shape[0]

        def _expand(t, B):
            if t is None or t.shape[0] == B:
                return t
            return t.expand(B, *t.shape[1:]).contiguous()

        pocket_cond = _expand(pocket_cond, B)
        scalar_cond = _expand(scalar_cond, B)
        has_pocket = _expand(has_pocket, B)

        use_cfg = (cfg_scale is not None) and (float(cfg_scale) != 1.0)
        if use_cfg:
            pc_uncond, sc_uncond, hp_uncond = self._build_uncond_prefix(B, layout)
        else:
            pc_uncond = sc_uncond = hp_uncond = None

        for i in range(num_steps):
            logits = self.model(
                x, attention_mask, pocket_cond=pocket_cond,
                scalar_cond=scalar_cond, has_pocket=has_pocket,
            )
            if use_cfg:
                logits_uncond = self.model(
                    x, attention_mask, pocket_cond=pc_uncond,
                    scalar_cond=sc_uncond, has_pocket=hp_uncond,
                )
                gamma = self._cfg_gamma(i, num_steps, float(cfg_scale), cfg_schedule)
                # logit-space classifier-free guidance, re-softmax happens inside
                # step_confidence (Ho & Salimans 2022; Schiff 2024 for D-CFG).
                logits = logits_uncond + gamma * (logits - logits_uncond)
            if top_p is not None and top_p < 1.0:
                logits = self._apply_top_p(logits, top_p)
            x = self.mdlm.step_confidence(logits, x, i, num_steps, softmax_temp, randomness)

        samples = self.tokenizer.batch_decode(x, skip_special_tokens=True)
        if self.model.config.training.get('use_bracket_safe'):
            samples = [safe_to_smiles(bracketsafe2safe(s), fix=fix) for s in samples]
        else:
            samples = [safe_to_smiles(s, fix=fix) for s in samples]
        samples = [sorted(s.split('.'), key=len)[-1] for s in samples if s]
        # medicinal-chemistry filter (hydrazine/PAINS/Brenk/reactive + optional
        # property gates) — applied to every generation path via this chokepoint.
        # `apply_filter=False` opts a caller out (e.g. property prediction).
        if self.mol_filter is not None and kwargs.get("apply_filter", True):
            samples = self.mol_filter.filter(samples)
        return samples

    # ---- task entry points (mol-only variant) -----------------------------

    @torch.no_grad()
    def de_novo_generation(self, num_samples=1, softmax_temp=0.8, randomness=0.5,
                           min_add_len=40, cfg_scale: float = 1.0,
                           cfg_schedule: str = "linear_up", **kwargs):
        x = self._make_batch_for_generation(num_samples, min_add_len, layout="molonly")
        pocket_cond, scalar_cond, has_pocket = self.model.build_condition_tokens({})
        return self.generate(
            x, layout="molonly", softmax_temp=softmax_temp, randomness=randomness,
            pocket_cond=pocket_cond, scalar_cond=scalar_cond, has_pocket=has_pocket,
            cfg_scale=cfg_scale, cfg_schedule=cfg_schedule, **kwargs,
        )

    @torch.no_grad()
    def conditional_generation(
        self, condition: dict, num_samples: int = 1,
        softmax_temp: float = 0.8, randomness: float = 0.5,
        min_add_len: int = 40,
        cfg_scale: float = 1.0, cfg_schedule: str = "linear_up",
        return_predicted_props: bool = False,
        **kwargs,
    ):
        """Generate molecules conditioned on a subset of properties.

        condition: dict of {prop_name: value}, e.g. {'logp': 2.5, 'qed': 0.8}.
        cfg_scale > 1.0 amplifies the condition's influence (classifier-free).
        return_predicted_props=True: also re-predict the realized properties
        of the generated molecules (with all-UNK condition) and return
        `(samples, predicted)` where predicted is a dict of per-mol lists.
        """
        cond = {k: v for k, v in condition.items()
                if k in SCALAR_KEYS and k != "user_prop"}
        x = self._make_batch_for_generation(num_samples, min_add_len, layout="molonly")
        pocket_cond, scalar_cond, has_pocket = self.model.build_condition_tokens(cond)
        samples = self.generate(
            x, layout="molonly", softmax_temp=softmax_temp, randomness=randomness,
            pocket_cond=pocket_cond, scalar_cond=scalar_cond, has_pocket=has_pocket,
            cfg_scale=cfg_scale, cfg_schedule=cfg_schedule, **kwargs,
        )
        if not return_predicted_props:
            return samples
        if not samples:
            return samples, {k: [] for k in _PRED_KEYS}
        # Re-predict on generated mols with ALL slots UNK — the prop_head must
        # infer from molecule alone, giving the "realized" property estimate.
        predicted = self.predict_continuous(samples)
        return samples, predicted

    @torch.no_grad()
    def predict_continuous(
        self,
        smiles_or_list: Union[str, List[str]],
        known: Optional[dict] = None,
        is_safe: bool = False,
    ) -> dict:
        """Batch predict molecule properties.

        smiles_or_list: a single SMILES (or SAFE string if is_safe=True), or a
            list of such strings.
        known: optional dict {prop_name: value} treated as conditions (same
            value applied to every row in the batch).
        Returns dict mapping prop name -> list[float], one per input molecule.
        Works for both prop_head types (decoder dispatch is inside the head).
        """
        single = isinstance(smiles_or_list, str)
        smiles_list = [smiles_or_list] if single else list(smiles_or_list)
        if not smiles_list:
            return {k: [] for k in _PRED_KEYS}

        input_ids, attention_mask = self._tokenize_and_wrap(
            smiles_list, layout="molonly", is_safe=is_safe,
        )
        B = input_ids.shape[0]

        if known is None or not known:
            pred = self.model.predict_continuous(input_ids, attention_mask)
        else:
            known_scalars = torch.zeros(B, NUM_SCALARS)
            known_mask = torch.zeros(B, NUM_SCALARS)
            for i, name in enumerate(SCALAR_KEYS):
                if name in known:
                    v = known[name]
                    if torch.is_tensor(v):
                        v = float(v.flatten()[0].item())
                    known_scalars[:, i] = float(v)
                    known_mask[:, i] = 1.0
            pred = self.model.predict_continuous(
                input_ids, attention_mask,
                known_scalars=known_scalars, known_mask=known_mask,
            )
        out = {k: v.numpy().tolist() for k, v in pred.items()}
        # Echo any given value back unchanged (head's output on a given slot is
        # meaningless because the encoder already injected the value there).
        # The corresponding *_std stays as the model output (degenerate but
        # useful sanity check that confidence is high on injected values).
        if known:
            for name, v in known.items():
                if name in out:
                    if torch.is_tensor(v):
                        v = float(v.flatten()[0].item())
                    out[name] = [float(v)] * len(out[name])
        # Drop reserved slot.
        out.pop("user_prop", None)
        out.pop("user_prop_std", None)
        out.pop("user_prop_conf", None)
        return out

    # ---- task entry points (pocket variant) -------------------------------

    @torch.no_grad()
    def pocket_conditional_generation(
        self,
        pocket_emb=None,
        pocket_atoms_h=None,
        pocket_atoms_mask=None,
        condition: Optional[dict] = None,
        num_samples: int = 1,
        softmax_temp: float = 0.8, randomness: float = 0.5,
        min_add_len: int = 40,
        cfg_scale: float = 1.0, cfg_schedule: str = "linear_up",
        return_predicted_props: bool = False,
        **kwargs,
    ):
        """Generate molecules conditioned on a pocket (and optional props).

        Pocket inputs (pass whichever matches the model's adapter_type):
          - pocket_emb [128]                          (legacy 'linear' adapter)
          - pocket_atoms_h [L, atom_dim] (+ mask [L]) (new 'attn' adapter)

        Returns:
          samples                       if return_predicted_props=False
          (samples, predicted_props)    if return_predicted_props=True
        """
        cond = dict(condition) if condition else {}
        if pocket_emb is not None:
            if not torch.is_tensor(pocket_emb):
                pocket_emb = torch.tensor(pocket_emb, dtype=torch.float32)
            cond.setdefault('pocket_emb', pocket_emb.flatten())
        if pocket_atoms_h is not None:
            if not torch.is_tensor(pocket_atoms_h):
                pocket_atoms_h = torch.tensor(pocket_atoms_h, dtype=torch.float32)
            cond.setdefault('pocket_atoms_h', pocket_atoms_h)
            if pocket_atoms_mask is not None:
                if not torch.is_tensor(pocket_atoms_mask):
                    pocket_atoms_mask = torch.tensor(pocket_atoms_mask, dtype=torch.bool)
                cond.setdefault('pocket_atoms_mask', pocket_atoms_mask)
        x = self._make_batch_for_generation(num_samples, min_add_len, layout="pocket")
        pocket_cond, scalar_cond, has_pocket = self.model.build_condition_tokens(cond)
        samples = self.generate(
            x, layout="pocket", softmax_temp=softmax_temp, randomness=randomness,
            pocket_cond=pocket_cond, scalar_cond=scalar_cond, has_pocket=has_pocket,
            cfg_scale=cfg_scale, cfg_schedule=cfg_schedule, **kwargs,
        )

        if not return_predicted_props:
            return samples
        predicted = (self.predict_continuous(samples) if samples
                     else {k: [] for k in _PRED_KEYS})
        return samples, predicted

    # ---- legacy fragment / mask helpers -----------------------------------

    def _insert_mask(self, *a, **kw):
        raise NotImplementedError("Legacy; needs port to new wrapped layouts.")

    def fragment_linking_onestep(self, *a, **kw):
        raise NotImplementedError("Legacy; needs port.")

    def fragment_linking(self, *a, **kw):
        raise NotImplementedError("Legacy; needs port.")

    def fragment_completion(self, *a, **kw):
        raise NotImplementedError("Legacy; needs port.")

    def mask_modification(self, *a, **kw):
        raise NotImplementedError("Legacy; needs port.")

    def addmask(self, *a, **kw):
        raise NotImplementedError("Legacy; needs port.")

    def remask(self, *a, **kw):
        raise NotImplementedError("Legacy; needs port.")
