"""CAGenMol-2 Unified Masked-Inference Engine for CAGenesis v2 (strictly on GPU 3).

Exposes five deterministic, preflight-validated masked-inference operators over a single
frozen CAGenMol-2 checkpoint:
  1. pocket_generate: 3D pocket + multi-property Fourier-conditioned diffusion sampling.
  2. adafo_evolve:    Pocket + property-conditioned annealed contiguous-span mutation (AdaFO).
  3. cp_llr_edit:     Single-pass B=2 contrastive Pure LLR edit-site localization with HARD
                      Core-Mask Projection onto the admissible non-core SAFE subspace.
  4. scaffold_hop:    Complementary Murcko-masking bidirectional diffusion infilling (masks
                      scaffold core while anchoring peripheral substituents, with length jitter).
  5. predict_native:  Millisecond heteroscedastic descriptor readout + calibrated confidence c(x).
"""
from __future__ import annotations

import re
import os
import random
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from rdkit import Chem

from .chemistry import canonicalize, safe_alert_token_flags, safe_core_token_flags
from .config import (
    CAGENMOL_CKPT,
    CAGENMOL_SRC,
    CAGENMOL_TOKENIZER,
    EMPIRICAL_PROP_STD,
    NATIVE_SCALAR_KEYS,
)


class CAGenMolEngine:
    """Thread-safe wrapper around one frozen CAGenMol-2 checkpoint on a single GPU."""

    def __init__(
        self,
        ckpt_path: str = CAGENMOL_CKPT,
        tokenizer_dir: str = CAGENMOL_TOKENIZER,
        src_dir: str = CAGENMOL_SRC,
        gpu_lock: Optional[threading.Lock] = None,
    ):
        os.environ["CAGEN_TOKENIZER_DIR"] = tokenizer_dir
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        if src_dir not in sys.path:
            sys.path.insert(0, src_dir)

        from genmol.mixed_sequence import (
            NUM_SCALARS,
            PREFIX_LEN_MOLONLY,
            PREFIX_LEN_POCKET,
            SCALAR_KEYS,
            SUFFIX_LEN,
        )
        from genmol.sampler import Sampler

        self._NUM_SCALARS = NUM_SCALARS
        self._SCALAR_KEYS = SCALAR_KEYS
        self._PREFIX_MOL = PREFIX_LEN_MOLONLY
        self._PREFIX_PKT = PREFIX_LEN_POCKET
        self._SUFFIX = SUFFIX_LEN

        self._lock = gpu_lock or threading.Lock()
        t0 = time.monotonic()
        self.sampler = Sampler(ckpt_path)
        self.model = self.sampler.model
        self.device = self.model.device
        self.load_seconds = time.monotonic() - t0

    # ---- condition & pocket helpers -----------------------------------------

    @staticmethod
    def _clean_props(target_props: Optional[Dict[str, float]]) -> Dict[str, float]:
        if not target_props:
            return {}
        out: Dict[str, float] = {}
        bounds = {
            "logp": (-3.0, 7.5),
            "mw": (120.0, 650.0),
            "qed": (0.15, 0.98),
            "sa": (1.2, 6.5),
            "mr": (35.0, 175.0),
        }
        for k, v in target_props.items():
            kl = str(k).lower().strip()
            if kl in NATIVE_SCALAR_KEYS and v is not None:
                try:
                    fv = float(v)
                    if np.isfinite(fv):
                        lo, hi = bounds[kl]
                        out[kl] = float(np.clip(fv, lo, hi))
                except (TypeError, ValueError):
                    pass
        return out

    def _build_prefix_tensors(
        self,
        B: int,
        target_props: Optional[Dict[str, float]],
        pocket_rec: Optional[Dict[str, Any]],
        use_pocket: bool = True,
    ):
        """Construct (pocket_cond, scalar_cond, has_pocket, layout) matching CAGenMol-2's adapter."""
        device = self.device
        clean = self._clean_props(target_props)
        props = torch.zeros(B, self._NUM_SCALARS, device=device)
        pmask = torch.zeros(B, self._NUM_SCALARS, device=device)
        for k, v in clean.items():
            idx = self._SCALAR_KEYS.index(k)
            props[:, idx] = v
            pmask[:, idx] = 1.0

        active_pocket = bool(use_pocket and pocket_rec is not None)
        if active_pocket:
            layout = "pocket"
            has_pocket = torch.ones(B, dtype=torch.bool, device=device)
            p_emb = pocket_rec.get("pocket_emb")
            if p_emb is not None:
                p_emb_t = torch.as_tensor(p_emb, dtype=torch.float32, device=device).flatten().unsqueeze(0).expand(B, -1).contiguous()
            else:
                p_emb_t = torch.zeros(B, self.model.pocket_dim, device=device)

            kwargs: Dict[str, Any] = {}
            if getattr(self.model, "pocket_adapter_type", "linear") == "attn":
                atoms_h = pocket_rec.get("pocket_atoms_h")
                if atoms_h is not None:
                    h_arr = np.asarray(atoms_h, dtype=np.float32)[:400]
                    h_t = torch.from_numpy(h_arr).to(device).unsqueeze(0).expand(B, -1, -1).contiguous()
                    m_arr = pocket_rec.get("pocket_atoms_mask")
                    if m_arr is not None:
                        m_t = torch.as_tensor(np.asarray(m_arr, dtype=bool)[: len(h_arr)], device=device).unsqueeze(0).expand(B, -1).contiguous()
                    else:
                        m_t = torch.ones(B, h_t.shape[1], dtype=torch.bool, device=device)
                    kwargs["pocket_atoms_h"] = h_t
                    kwargs["pocket_atoms_mask"] = m_t
            pocket_cond, scalar_cond = self.model.build_prefix(
                props, pmask, has_pocket, p_emb_t, pocket_mask=has_pocket, **kwargs
            )
            return pocket_cond, scalar_cond, has_pocket, layout

        layout = "molonly"
        has_pocket = torch.zeros(B, dtype=torch.bool, device=device)
        p_emb_t = torch.zeros(B, self.model.pocket_dim, device=device)
        pocket_cond, scalar_cond = self.model.build_prefix(props, pmask, has_pocket, p_emb_t)
        return pocket_cond, scalar_cond, has_pocket, layout

    @staticmethod
    def _is_drug_sized(smi: str, min_heavy: int = 8) -> bool:
        mol = Chem.MolFromSmiles(smi)
        return mol is not None and mol.GetNumHeavyAtoms() >= min_heavy

    @classmethod
    def _post_clean(cls, raw_samples: Sequence[str], min_heavy: int = 8) -> List[str]:
        seen = set()
        out: List[str] = []
        for s in raw_samples:
            can = canonicalize(s, largest_frag=False, uncharge=False)
            if can and can not in seen and cls._is_drug_sized(can, min_heavy=min_heavy):
                seen.add(can)
                out.append(can)
        return out

    @classmethod
    def _post_clean_pairs(
        cls,
        raw_samples: Sequence[str],
        parents_expanded: Sequence[str],
        exclude_parents: set,
        min_heavy: int = 8,
    ) -> Tuple[List[str], List[Tuple[str, str]]]:
        seen = set()
        smis: List[str] = []
        pairs: List[Tuple[str, str]] = []
        for s, p in zip(raw_samples, parents_expanded):
            can = canonicalize(s, largest_frag=False, uncharge=False)
            if can and can not in seen and can not in exclude_parents and cls._is_drug_sized(can, min_heavy=min_heavy):
                seen.add(can)
                smis.append(can)
                pairs.append((can, p))
        return smis, pairs

    @staticmethod
    def _is_balanced_safe_span(tok_strs: Sequence[str], st: int, en: int) -> bool:
        """Verify syntactic closure of SAFE span [st:en): balanced () and [], no dot straddling,
        and no unpaired ring-closure digits whose partner lies outside the span."""
        sub = tok_strs[st:en]
        if not sub:
            return False
        # Do not straddle fragment boundary dots
        if any("." in t for t in sub):
            return False
        p_depth = 0
        b_depth = 0
        ring_counts: Dict[str, int] = {}
        for t in sub:
            # Strip bracketed atoms before checking ring digits (avoid isotope/H digits inside [...])
            i = 0
            while i < len(t):
                ch = t[i]
                if ch == "[":
                    b_depth += 1
                    i += 1
                elif ch == "]":
                    b_depth -= 1
                    if b_depth < 0:
                        return False
                    i += 1
                elif b_depth == 0:
                    if ch == "(":
                        p_depth += 1
                        i += 1
                    elif ch == ")":
                        p_depth -= 1
                        if p_depth < 0:
                            return False
                        i += 1
                    elif ch == "%" and i + 2 < len(t) and t[i + 1:i + 3].isdigit():
                        tok_d = t[i:i + 3]
                        ring_counts[tok_d] = ring_counts.get(tok_d, 0) + 1
                        i += 3
                    elif ch.isdigit():
                        ring_counts[ch] = ring_counts.get(ch, 0) + 1
                        i += 1
                    else:
                        i += 1
                else:
                    i += 1
        if p_depth != 0 or b_depth != 0:
            return False
        # Every ring-closure digit inside the span must close inside the span (even count)
        if any((cnt % 2) != 0 for cnt in ring_counts.values()):
            return False
        # Must contain at least one chemical atom character (not just bond symbols like '=')
        joined = "".join(sub)
        if not re.search(r"[A-Za-z]", joined):
            return False
        return True

    # ---- Operator 1: Pocket + Property Conditional Generation ---------------

    @torch.no_grad()
    def pocket_generate(
        self,
        pocket_rec: Optional[Dict[str, Any]] = None,
        target_props: Optional[Dict[str, float]] = None,
        num_samples: int = 48,
        cfg_scale: float = 1.5,
        softmax_temp: float = 0.95,
        randomness: float = 1.4,
        min_add_len: int = 40,
        use_pocket: bool = True,
        seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        """De novo 3D pocket + Fourier continuous multi-property diffusion sampling (chunked <=80 for constant VRAM)."""
        num_samples = int(np.clip(num_samples, 1, 128))
        cfg_scale = float(np.clip(cfg_scale, 1.0, 3.0))
        softmax_temp = float(np.clip(softmax_temp, 0.4, 1.4))
        randomness = float(np.clip(randomness, 0.3, 5.0))
        clean_props = self._clean_props(target_props)
        # Scale initial SAFE mask canvas to balanced 320-400 Da polycyclic sweet spot (supports both S1 and deep S3 pockets)
        eff_min_len = int(min_add_len)
        if "mw" in clean_props:
            eff_min_len = max(eff_min_len, int(np.clip(round(clean_props["mw"] / 7.0), 40, 60)))
        t0 = time.monotonic()
        raw: List[str] = []
        chunk_max = 80
        with self._lock:
            rem = num_samples
            c_idx = 0
            while rem > 0:
                b_cur = min(chunk_max, rem)
                if seed is not None:
                    torch.manual_seed(seed + c_idx * 997)
                    random.seed(seed + c_idx * 997)
                pocket_cond, scalar_cond, has_pocket, layout = self._build_prefix_tensors(
                    b_cur, clean_props, pocket_rec, use_pocket=use_pocket
                )
                x = self.sampler._make_batch_for_generation(b_cur, min_add_len=eff_min_len, layout=layout)
                raw.extend(
                    self.sampler.generate(
                        x, layout=layout,
                        softmax_temp=softmax_temp, randomness=randomness,
                        pocket_cond=pocket_cond, scalar_cond=scalar_cond, has_pocket=has_pocket,
                        cfg_scale=cfg_scale, cfg_schedule="linear_up",
                    )
                )
                rem -= b_cur
                c_idx += 1
        unique_valid = self._post_clean(raw)
        return {
            "operator": "pocket_generate" if (use_pocket and pocket_rec) else "conditional_generate",
            "requested_draws": num_samples,
            "valid_unique": unique_valid,
            "target_props": clean_props,
            "cfg_scale": cfg_scale,
            "seconds": round(time.monotonic() - t0, 3),
        }

    # ---- Operator 2: AdaFO Masked-Fragment Evolution ------------------------

    @torch.no_grad()
    def adafo_evolve(
        self,
        parents: Sequence[str],
        pocket_rec: Optional[Dict[str, Any]] = None,
        target_props: Optional[Dict[str, float]] = None,
        n_per_parent: int = 8,
        mask_frac_lo: float = 0.12,
        mask_frac_hi: float = 0.36,
        cfg_scale: float = 1.4,
        softmax_temp: float = 0.95,
        randomness: float = 1.4,
        use_pocket: bool = True,
        seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Adaptive Fragment Optimization (AdaFO) masked contiguous-span refill around elite parents."""
        valid_parents = [p for p in parents if canonicalize(p)]
        if not valid_parents:
            return {"operator": "adafo_evolve", "requested_draws": 0, "valid_unique": [], "error": "no_valid_parents"}
        mask_frac_lo = float(np.clip(mask_frac_lo, 0.05, 0.45))
        mask_frac_hi = float(np.clip(mask_frac_hi, mask_frac_lo + 0.02, 0.55))
        n_per_parent = int(np.clip(n_per_parent, 1, 24))
        expanded = [p for p in valid_parents for _ in range(n_per_parent)]
        B = len(expanded)
        rng = random.Random(seed if seed is not None else int(time.time() * 1000) % (2**31))
        t0 = time.monotonic()

        with self._lock:
            if seed is not None:
                torch.manual_seed(seed)
            active_pocket = bool(use_pocket and pocket_rec is not None)
            layout = "pocket" if active_pocket else "molonly"
            prefix_len = self._PREFIX_PKT if active_pocket else self._PREFIX_MOL
            input_ids, attn = self.sampler._tokenize_and_wrap(expanded, layout=layout, is_safe=False)
            input_ids = input_ids.to(self.device)
            for b in range(B):
                L_valid = int(attn[b].sum().item())
                safe_start = prefix_len
                safe_end = L_valid - self._SUFFIX
                safe_len = safe_end - safe_start
                if safe_len < 4:
                    continue
                frac = rng.uniform(mask_frac_lo, mask_frac_hi)
                ml = max(1, min(safe_len - 1, int(round(safe_len * frac))))
                s = rng.randint(safe_start, safe_end - ml)
                input_ids[b, s:s + ml] = self.model.mask_index

            pocket_cond, scalar_cond, has_pocket, layout = self._build_prefix_tensors(
                B, target_props, pocket_rec, use_pocket=use_pocket
            )
            raw = self.sampler.generate(
                input_ids, layout=layout,
                softmax_temp=float(np.clip(softmax_temp, 0.3, 1.3)),
                randomness=float(np.clip(randomness, 0.2, 4.0)),
                pocket_cond=pocket_cond, scalar_cond=scalar_cond, has_pocket=has_pocket,
                cfg_scale=float(np.clip(cfg_scale, 1.0, 2.5)), cfg_schedule="linear_up",
            )
        parent_set = set(valid_parents)
        unique_valid, valid_pairs = self._post_clean_pairs(raw, expanded, parent_set)
        return {
            "operator": "adafo_evolve",
            "requested_draws": B,
            "valid_unique": unique_valid,
            "valid_pairs": valid_pairs,
            "target_props": self._clean_props(target_props),
            "mask_range": [mask_frac_lo, mask_frac_hi],
            "seconds": round(time.monotonic() - t0, 3),
        }

    # ---- Operator 3: Core-Projected Single-Pass Pure LLR Editing (CP-LLR) ---

    @staticmethod
    def _build_safe_attachment_strings(smi: str, max_sites: int = 3) -> List[Tuple[str, str]]:
        """Generate SAFE dot-attachment tuples `(base_with_dot, ring_lbl)` at valid open heavy-atom sites.

        In SAFE/SMILES syntax, ring-closure digits follow an atom (e.g. `...cc19.C9(=O)N`), so templates
        insert `[MASK]` immediately before `ring_lbl` followed by additional `[MASK]` tokens for frozen
        CAGenMol-2 bidirectional infilling without breaking the protected core.
        """
        from rdkit import Chem
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return []
        # Find chemically valid open CH/NH attachment sites (avoid bridgeheads/charged atoms)
        sites: List[Tuple[int, int]] = []
        ring_info = mol.GetRingInfo()
        for a in mol.GetAtoms():
            sym = a.GetSymbol()
            if sym not in ("C", "N") or a.GetFormalCharge() != 0:
                continue
            if a.GetTotalNumHs() < 1:
                continue
            n_rings = ring_info.NumAtomRings(a.GetIdx())
            if n_rings >= 2:
                continue  # skip ring-fusion / bridgehead atoms
            # Prefer aromatic CH (prio 0), then aliphatic ring CH (1), then acyclic CH (2)
            prio = 0 if a.GetIsAromatic() else (1 if n_rings == 1 else 2)
            sites.append((prio, a.GetIdx()))
        if not sites:
            return []
        sites.sort(key=lambda x: (x[0], x[1]))
        # Spread selection across distinct sites
        chosen = [idx for _, idx in sites[: max_sites * 2]]
        random.shuffle(chosen)
        chosen = chosen[:max_sites]

        out: List[str] = []
        for a_idx in chosen:
            try:
                rw = Chem.RWMol(mol)
                dummy = Chem.Atom(0)
                dummy.SetIsotope(999)
                d_idx = rw.AddAtom(dummy)
                rw.AddBond(a_idx, d_idx, Chem.BondType.SINGLE)
                m2 = rw.GetMol()
                Chem.SanitizeMol(m2)
                # Root SMILES at an atom other than d_idx so [999*] is NEVER at string index 0
                root_idx = 0 if a_idx != 0 else (1 if mol.GetNumAtoms() > 1 else 0)
                s_dum = Chem.MolToSmiles(m2, canonical=True, isomericSmiles=True, rootedAtAtom=root_idx)
                # Pick an unused ring-closure label
                used_digits = set(re.findall(r"%\d\d|\d", s_dum.replace("[999*]", "")))
                ring_lbl = None
                for cand in ("9", "8", "7", "%10", "%11", "%12"):
                    if cand not in used_digits:
                        ring_lbl = cand
                        break
                if ring_lbl is None:
                    continue
                if "([999*])" in s_dum:
                    s_base = s_dum.replace("([999*])", ring_lbl, 1)
                elif "[999*]" in s_dum and not s_dum.startswith("[999*]"):
                    s_base = s_dum.replace("[999*]", ring_lbl, 1)
                else:
                    continue
                # Quick RDKit sanity check: attaching a single C via SAFE dot-closure must parse cleanly
                test_smi = f"{s_base}.C{ring_lbl}"
                if Chem.MolFromSmiles(test_smi) is not None:
                    out.append((f"{s_base}.", ring_lbl))
            except Exception:
                continue
        return out

    @torch.no_grad()
    def cp_llr_edit(
        self,
        parents: Sequence[str],
        target_props: Dict[str, float],
        pocket_rec: Optional[Dict[str, Any]] = None,
        protect_core_mode: str = "murcko",   # "murcko" | "smarts" | "both" | "none"
        core_smarts: Optional[str] = None,
        n_windows: int = 4,
        n_refills_per_window: int = 6,
        length_deltas: Sequence[int] = (-1, 0, 1, 2, 3, -2),
        cfg_scale: float = 1.50,
        softmax_temp: float = 1.02,
        randomness: float = 1.85,
        use_pocket: bool = True,
        seed: Optional[int] = None,
        max_total_draws: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Single-pass B=2 contrastive Pure LLR edit-site localization with HARD core-mask projection.

        For each parent x:
          1. Run ONE B=2 batched forward pass stacking (unconditional, pocket+target_props) on clean x.
          2. Extract native readout (y_hat, conf) from row 0 for confidence-adaptive width ml = round(alpha * L).
          3. Compute per-token contrastive Pure LLR:
                 Delta_i^{LLR} = log q_theta(x_i | x, uncond) - log q_theta(x_i | x, pocket, target_props)
          4. Project onto the admissible non-core SAFE subspace via atom-identity-verified alignment:
                 any window intersecting protected core tokens M_core is masked to -inf.
          5. Select top-M separated admissible windows, refill (including optional +/- length changes
             via SAFE span splicing!) in one batched diffusion run under (pocket, target_props).
        """
        valid_parents = [p for p in parents if canonicalize(p)]
        clean_props = self._clean_props(target_props)
        if not valid_parents:
            return {"operator": "cp_llr_edit", "requested_draws": 0, "valid_unique": [], "error": "no_valid_parents"}

        n_windows = int(np.clip(n_windows, 1, 5))
        n_refills_per_window = int(np.clip(n_refills_per_window, 1, 8))
        t0 = time.monotonic()

        batch_rows: List[List[int]] = []
        batch_parents: List[str] = []
        saliency_diagnostics: List[Dict[str, Any]] = []

        with self._lock:
            if seed is not None:
                torch.manual_seed(seed)
                random.seed(seed)
            active_pocket = bool(use_pocket and pocket_rec is not None)
            layout = "pocket" if active_pocket else "molonly"
            prefix_len = self._PREFIX_PKT if active_pocket else self._PREFIX_MOL
            max_safe_len = self.model.config.model.max_position_embeddings - prefix_len - self._SUFFIX

            # Build B=2 prefix once for unconditional (row 0) and conditioned (row 1)
            pc_u, sc_u, hp_u = self.sampler._build_uncond_prefix(1, layout)
            pc_c, sc_c, hp_c, _ = self._build_prefix_tensors(1, clean_props, pocket_rec, use_pocket=use_pocket)
            pc2 = torch.cat([pc_u, pc_c], dim=0)
            sc2 = torch.cat([sc_u, sc_c], dim=0)
            hp2 = torch.cat([hp_u, hp_c], dim=0)

            for smi in valid_parents:
                safe_str = self.sampler._encode_safe(smi, is_safe=False)
                safe_ids = self.sampler.tokenizer(
                    safe_str, add_special_tokens=False, truncation=True, max_length=max_safe_len
                )["input_ids"]
                if len(safe_ids) < 4:
                    continue
                wrapped = (
                    self.sampler._wrap_pocket(safe_ids)
                    if active_pocket
                    else self.sampler._wrap_molonly(safe_ids)
                )
                ids_row = torch.tensor(wrapped, dtype=torch.long, device=self.device)
                attn_row = torch.ones_like(ids_row)
                ids2 = ids_row.unsqueeze(0).expand(2, -1)
                attn2 = attn_row.unsqueeze(0).expand(2, -1)

                with torch.amp.autocast("cuda", dtype=torch.float32):
                    out2 = self.model.backbone(
                        ids2, attention_mask=attn2,
                        pocket_cond=pc2, scalar_cond=sc2, has_pocket=hp2,
                        pocket_positions=self.model.pocket_positions,
                        scalar_positions_molonly=self.model.scalar_positions_molonly,
                        scalar_positions_pocket=self.model.scalar_positions_pocket,
                    )

                safe_start = prefix_len
                safe_end = prefix_len + len(safe_ids)
                n_tok = len(safe_ids)
                orig = ids_row[safe_start:safe_end]
                idx_t = torch.arange(n_tok, device=self.device)

                # Native readout from Row 0 -> adaptive width ml
                sh0 = self.model._gather_scalar_hidden(out2["sequence_output"][:1], hp2[:1])
                vals0, _, confs0 = self.model.prop_head.decode(sh0)
                if clean_props:
                    u_terms = []
                    for pk, pv in clean_props.items():
                        j = self._SCALAR_KEYS.index(pk)
                        y_hat = float(vals0[0, j].item())
                        c_hat = float(np.clip(confs0[0, j].item(), 0.0, 1.0))
                        u_terms.append(min(abs(y_hat - pv) / EMPIRICAL_PROP_STD[pk], 3.0) + (1.0 - c_hat))
                    u = float(np.mean(u_terms))
                else:
                    u = 1.5
                alpha = 0.08 + (u / 4.0) * (0.25 - 0.08)
                ml_base = max(1, min(n_tok - 1, int(round(alpha * n_tok))))

                # Pure LLR contrastive saliency (Row 0 uncond - Row 1 cond)
                lp_u = torch.log_softmax(out2["logits"][0, safe_start:safe_end].float(), dim=-1)
                lp_c = torch.log_softmax(out2["logits"][1, safe_start:safe_end].float(), dim=-1)
                llr = (lp_u[idx_t, orig] - lp_c[idx_t, orig]).detach().cpu().numpy()

                # Core-Mask Projection via atom-identity-verified SAFE alignment on the exact tokenized SAFE string
                tok_strs = self.sampler.tokenizer.convert_ids_to_tokens(safe_ids)
                safe_str_eff = "".join(tok_strs)
                if protect_core_mode != "none":
                    core_flags, align_ok = safe_core_token_flags(
                        safe_str_eff, tok_strs, core_mode=protect_core_mode, core_smarts=core_smarts
                    )
                    if not align_ok:
                        # Fail closed on protected core editing rather than silently unprotecting core atoms
                        saliency_diagnostics.append({
                            "parent": smi, "align_ok": False, "core_tokens": 0,
                            "total_tokens": n_tok, "mode": "alignment_failed_skipped",
                        })
                        continue
                else:
                    core_flags = np.zeros(n_tok, dtype=bool)
                    align_ok = True

                # Pick top-M separated windows STRICTLY disjoint from core_flags (shrinking ml if needed)
                chosen_windows: List[Tuple[int, int, float]] = []  # (start, width, score)
                non_core_positions = [i for i in range(n_tok) if not core_flags[i]]

                if protect_core_mode != "none" and align_ok and len(non_core_positions) == 0:
                    att_specs = self._build_safe_attachment_strings(smi, max_sites=n_windows)
                    if att_specs:
                        # Allow tail_len 1..3 on fully-core scaffolds (e.g. S2_10) so QED/MW-improving polar substituents can grow
                        tail_choices = (1, 2, 3)
                        for base_dot, rlbl in att_specs:
                            b_ids = self.sampler.tokenizer(
                                base_dot, add_special_tokens=False, truncation=True, max_length=max_safe_len - 6
                            )["input_ids"]
                            r_ids = self.sampler.tokenizer(rlbl, add_special_tokens=False)["input_ids"]
                            for ri in range(n_refills_per_window):
                                tail_len = tail_choices[ri % len(tail_choices)]
                                new_safe = list(b_ids) + [self.model.mask_index] + list(r_ids) + [self.model.mask_index] * tail_len
                                if len(new_safe) <= max_safe_len:
                                    w_row = self.sampler._wrap_pocket(new_safe) if active_pocket else self.sampler._wrap_molonly(new_safe)
                                    batch_rows.append(w_row)
                                    batch_parents.append(smi)
                        mode_lbl = "safe_attachment_decoration"
                    else:
                        for delta in (2, 3, 4)[:n_windows]:
                            new_safe = list(safe_ids) + [self.model.mask_index] * delta
                            if len(new_safe) <= max_safe_len:
                                w_row = self.sampler._wrap_pocket(new_safe) if active_pocket else self.sampler._wrap_molonly(new_safe)
                                for _ in range(n_refills_per_window):
                                    batch_rows.append(w_row)
                                    batch_parents.append(smi)
                        mode_lbl = "append_substituent"
                    saliency_diagnostics.append({
                        "parent": smi, "align_ok": align_ok, "core_tokens": int(core_flags.sum()),
                        "total_tokens": n_tok, "mode": mode_lbl,
                    })
                    continue

                # Alert-Guided Priority: detect non-core MedChem/reactive/PAINS alert tokens (e.g. gem-dihalide/OCF3)
                # so CP-LLR prioritizes repairing any alert-bearing substituent before general peripheral edits!
                alert_flags, alert_ok = safe_alert_token_flags(safe_str_eff, tok_strs)
                has_noncore_alert = bool(alert_ok and np.any(alert_flags & (~core_flags)))

                # Enumerate admissible non-core, syntactically balanced SAFE spans (surgical 1..max_span_w tokens)
                # Admissible set A(x; M_core): disjoint from core_flags AND balanced () / [] / closed ring digits.
                max_span_w = max(ml_base + 2, min(10, len(non_core_positions)))
                candidate_wins: List[Tuple[float, int, int]] = []
                for st in range(n_tok):
                    if protect_core_mode != "none" and core_flags[st]:
                        continue
                    for en in range(st + 1, min(n_tok, st + max_span_w) + 1):
                        if protect_core_mode != "none" and core_flags[en - 1]:
                            break
                        if not self._is_balanced_safe_span(tok_strs, st, en):
                            continue
                        w_len = en - st
                        # Pure LLR mean saliency with mild preference for compact surgical spans (2-5 tokens)
                        w_pref = 0.05 if 1 <= w_len <= 5 else -0.05 * (w_len - 5)
                        alert_bonus = 0.0
                        if has_noncore_alert:
                            n_alert_in = int(alert_flags[st:en].sum())
                            n_alert_tot = int((alert_flags & (~core_flags)).sum())
                            if n_alert_in > 0:
                                # Strongly prioritize minimal spans covering all offending non-core alert tokens
                                cov = n_alert_in / max(n_alert_tot, 1)
                                alert_bonus = 10.0 * cov + 2.0 * (n_alert_in / w_len)
                        sc = float(np.mean(llr[st:en])) + w_pref + alert_bonus
                        candidate_wins.append((sc, st, w_len))

                # Fallback if no multi-token balanced span exists: allow single non-core atom tokens
                if not candidate_wins:
                    for st in non_core_positions:
                        if self._is_balanced_safe_span(tok_strs, st, st + 1):
                            candidate_wins.append((float(llr[st]), st, 1))

                if not candidate_wins:
                    att_specs = self._build_safe_attachment_strings(smi, max_sites=n_windows) if protect_core_mode != "none" else []
                    if att_specs:
                        tail_choices = (1, 2, 3)
                        for base_dot, rlbl in att_specs:
                            b_ids = self.sampler.tokenizer(
                                base_dot, add_special_tokens=False, truncation=True, max_length=max_safe_len - 6
                            )["input_ids"]
                            r_ids = self.sampler.tokenizer(rlbl, add_special_tokens=False)["input_ids"]
                            for ri in range(n_refills_per_window):
                                tail_len = tail_choices[ri % len(tail_choices)]
                                new_safe = list(b_ids) + [self.model.mask_index] + list(r_ids) + [self.model.mask_index] * tail_len
                                if len(new_safe) <= max_safe_len:
                                    w_row = self.sampler._wrap_pocket(new_safe) if active_pocket else self.sampler._wrap_molonly(new_safe)
                                    batch_rows.append(w_row)
                                    batch_parents.append(smi)
                        saliency_diagnostics.append({
                            "parent": smi, "align_ok": align_ok, "core_tokens": int(core_flags.sum()),
                            "total_tokens": n_tok, "mode": "safe_attachment_fallback",
                        })
                        continue
                    saliency_diagnostics.append({
                        "parent": smi, "align_ok": align_ok, "core_tokens": int(core_flags.sum()),
                        "total_tokens": n_tok, "mode": "no_admissible_noncore_window",
                    })
                    continue

                candidate_wins.sort(key=lambda x: -x[0])
                for sc, st, ml_w in candidate_wins:
                    if len(chosen_windows) >= n_windows:
                        break
                    # Avoid near-duplicate windows (require low IoU overlap with already chosen spans)
                    too_close = False
                    for cs, cw, _ in chosen_windows:
                        ov = max(0, min(st + ml_w, cs + cw) - max(st, cs))
                        union = max(1, (st + ml_w - st) + cw - ov)
                        if ov / union > 0.45:
                            too_close = True
                            break
                    if not too_close:
                        chosen_windows.append((st, ml_w, sc))

                # Check if SCT is pushing toward smaller/more polar/higher-QED analogs (enable clean branch trimming!)
                wants_trim = bool(
                    (clean_props.get("qed", 0.0) >= 0.55)
                    or (clean_props.get("mw") is not None and clean_props["mw"] < 420.0)
                    or (clean_props.get("logp") is not None and clean_props["logp"] < 3.0)
                )
                for w_idx, (st, ml_w, sc) in enumerate(chosen_windows):
                    # Keep outer '(' and ')' intact if span is an entire parenthesized branch like '(CC(=O)O)'!
                    is_full_branch = (
                        ml_w >= 3
                        and tok_strs[st] == "("
                        and tok_strs[st + ml_w - 1] == ")"
                        and self._is_balanced_safe_span(tok_strs, st + 1, st + ml_w - 1)
                    )
                    inner_st, inner_en = (st + 1, st + ml_w - 1) if is_full_branch else (st, st + ml_w)
                    eff_w = inner_en - inner_st
                    is_alert_win = bool(has_noncore_alert and alert_flags[st:st + ml_w].any())
                    for ri in range(n_refills_per_window):
                        # When repairing a bulky reactive alert (e.g. 9-token -OC(F)(F)F), test compact bioisostere lengths!
                        if is_alert_win and eff_w >= 5:
                            compact_lens = (1, 2, 3, 4, 5, max(2, eff_w - 3))
                            new_mask_len = compact_lens[ri % len(compact_lens)]
                            new_safe = list(safe_ids[:inner_st]) + [self.model.mask_index] * new_mask_len + list(safe_ids[inner_en:])
                        # When trimming bulky branches (e.g. QED up / logP down / alert repair), dedicate slots to
                        # compact 1-token polar swap AND clean branch excision (0-length splice) while keeping core intact!
                        elif is_full_branch and wants_trim and ri == n_refills_per_window - 1 and eff_w >= 2:
                            new_mask_len = 1
                            new_safe = list(safe_ids[:inner_st]) + [self.model.mask_index] * new_mask_len + list(safe_ids[inner_en:])
                        elif is_full_branch and wants_trim and n_refills_per_window >= 4 and ri == n_refills_per_window - 2 and st > 0 and eff_w >= 2:
                            # Clean branch trimming (length_delta = -ml_w) when stripping a bulky lipophilic tail!
                            new_safe = list(safe_ids[:st]) + list(safe_ids[st + ml_w:])
                        else:
                            dl = length_deltas[ri % len(length_deltas)] if length_deltas else 0
                            new_mask_len = max(1, eff_w + int(dl))
                            new_safe = list(safe_ids[:inner_st]) + [self.model.mask_index] * new_mask_len + list(safe_ids[inner_en:])
                        if len(new_safe) <= max_safe_len:
                            w_row = self.sampler._wrap_pocket(new_safe) if active_pocket else self.sampler._wrap_molonly(new_safe)
                            batch_rows.append(w_row)
                            batch_parents.append(smi)

                # Joint 2-Site Core-Projected Masking: simultaneously mask 2 strictly disjoint core-safe peripheral spans
                # so frozen CAGenMol-2 can resolve coupled liabilities (e.g. hERG + DILI) in one bidirectional pass!
                if protect_core_mode != "none" and align_ok and len(chosen_windows) >= 2 and n_refills_per_window >= 2:
                    disjoint_pairs: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
                    for i1 in range(len(chosen_windows)):
                        s1, w1, _ = chosen_windows[i1]
                        e1 = s1 + w1
                        for i2 in range(i1 + 1, len(chosen_windows)):
                            s2, w2, _ = chosen_windows[i2]
                            e2 = s2 + w2
                            if e1 <= s2 or e2 <= s1:
                                p_lo, p_hi = ((s1, e1), (s2, e2)) if s1 < s2 else ((s2, e2), (s1, e1))
                                disjoint_pairs.append((p_lo, p_hi))
                    for (s1, e1), (s2, e2) in disjoint_pairs[:2]:
                        # Keep outer () intact on full parenthesized branches
                        if (e1 - s1) >= 3 and tok_strs[s1] == "(" and tok_strs[e1 - 1] == ")" and self._is_balanced_safe_span(tok_strs, s1 + 1, e1 - 1):
                            s1, e1 = s1 + 1, e1 - 1
                        if (e2 - s2) >= 3 and tok_strs[s2] == "(" and tok_strs[e2 - 1] == ")" and self._is_balanced_safe_span(tok_strs, s2 + 1, e2 - 1):
                            s2, e2 = s2 + 1, e2 - 1
                        for ri in range(max(1, n_refills_per_window // 2)):
                            dl = (0, 1, -1)[ri % 3]
                            m1 = max(1, (e1 - s1) + dl)
                            m2 = max(1, (e2 - s2) + dl)
                            new_safe = (
                                list(safe_ids[:s1])
                                + [self.model.mask_index] * m1
                                + list(safe_ids[e1:s2])
                                + [self.model.mask_index] * m2
                                + list(safe_ids[e2:])
                            )
                            if len(new_safe) <= max_safe_len:
                                w_row = self.sampler._wrap_pocket(new_safe) if active_pocket else self.sampler._wrap_molonly(new_safe)
                                batch_rows.append(w_row)
                                batch_parents.append(smi)

                # Complement Pure LLR peripheral replacement with SAFE dot-attachment core decoration:
                # - under `both` mode (scaffold-anchored pocket growth under CoreSMARTS, e.g. S4 binding_priority): tail_len 1..3
                # - under escalated `murcko` mode (cfg_scale>=1.70, hard fused-ring S2 leads like S2_01): strictly acyclic tail_len=1
                #   (2 new tokens total — mathematically impossible to form a new Murcko-breaking ring!)
                if protect_core_mode == "both" and align_ok and n_refills_per_window >= 2:
                    att_specs = self._build_safe_attachment_strings(smi, max_sites=3)
                    n_att_per = max(2, n_refills_per_window // 2)
                    for base_dot, rlbl in att_specs:
                        b_ids = self.sampler.tokenizer(
                            base_dot, add_special_tokens=False, truncation=True, max_length=max_safe_len - 6
                        )["input_ids"]
                        r_ids = self.sampler.tokenizer(rlbl, add_special_tokens=False)["input_ids"]
                        for ri in range(n_att_per):
                            tail_len = 1 + (ri % 3)
                            new_safe = list(b_ids) + [self.model.mask_index] + list(r_ids) + [self.model.mask_index] * tail_len
                            if len(new_safe) <= max_safe_len:
                                w_row = self.sampler._wrap_pocket(new_safe) if active_pocket else self.sampler._wrap_molonly(new_safe)
                                batch_rows.append(w_row)
                                batch_parents.append(smi)
                elif protect_core_mode == "murcko" and align_ok and cfg_scale >= 1.70 and len(chosen_windows) <= 2:
                    att_specs = self._build_safe_attachment_strings(smi, max_sites=2)
                    for base_dot, rlbl in att_specs:
                        b_ids = self.sampler.tokenizer(
                            base_dot, add_special_tokens=False, truncation=True, max_length=max_safe_len - 6
                        )["input_ids"]
                        r_ids = self.sampler.tokenizer(rlbl, add_special_tokens=False)["input_ids"]
                        for _ in range(2):
                            new_safe = list(b_ids) + [self.model.mask_index] + list(r_ids) + [self.model.mask_index]
                            if len(new_safe) <= max_safe_len:
                                w_row = self.sampler._wrap_pocket(new_safe) if active_pocket else self.sampler._wrap_molonly(new_safe)
                                batch_rows.append(w_row)
                                batch_parents.append(smi)

                saliency_diagnostics.append({
                    "parent": smi,
                    "align_ok": align_ok,
                    "core_tokens": int(core_flags.sum()),
                    "total_tokens": n_tok,
                    "ml_base": ml_base,
                    "top_windows": [
                        {"span": [st, st + mw], "tokens": tok_strs[st:st + mw], "llr": round(sc, 3)}
                        for st, mw, sc in chosen_windows
                    ],
                })

            if not batch_rows:
                return {"operator": "cp_llr_edit", "requested_draws": 0, "valid_unique": [], "diagnostics": saliency_diagnostics}

            if max_total_draws is not None and len(batch_rows) > max_total_draws:
                idxs = np.linspace(0, len(batch_rows) - 1, max_total_draws, dtype=int).tolist()
                batch_rows = [batch_rows[i] for i in idxs]
                batch_parents = [batch_parents[i] for i in idxs]

            B_tot = len(batch_rows)
            L_max = max(len(r) for r in batch_rows)
            x_batch = torch.full((B_tot, L_max), self.sampler.pad_index, dtype=torch.long, device=self.device)
            for b, r in enumerate(batch_rows):
                x_batch[b, :len(r)] = torch.tensor(r, dtype=torch.long, device=self.device)

            pocket_cond, scalar_cond, has_pocket, layout = self._build_prefix_tensors(
                B_tot, clean_props, pocket_rec, use_pocket=use_pocket
            )
            raw = self.sampler.generate(
                x_batch, layout=layout,
                softmax_temp=float(np.clip(softmax_temp, 0.3, 1.3)),
                randomness=float(np.clip(randomness, 0.2, 4.0)),
                pocket_cond=pocket_cond, scalar_cond=scalar_cond, has_pocket=has_pocket,
                cfg_scale=float(np.clip(cfg_scale, 1.0, 2.5)), cfg_schedule="linear_up",
            )

        parent_set = set(valid_parents)
        unique_valid, valid_pairs = self._post_clean_pairs(raw, batch_parents, parent_set)
        return {
            "operator": "cp_llr_edit",
            "requested_draws": len(batch_rows),
            "valid_unique": unique_valid,
            "valid_pairs": valid_pairs,
            "target_props": clean_props,
            "protect_core_mode": protect_core_mode,
            "diagnostics": saliency_diagnostics,
            "seconds": round(time.monotonic() - t0, 3),
        }

    # ---- Operator 4: Complementary Murcko-Masking Scaffold Hopping ----------

    @torch.no_grad()
    def scaffold_hop(
        self,
        parents: Sequence[str],
        pocket_rec: Optional[Dict[str, Any]] = None,
        target_props: Optional[Dict[str, float]] = None,
        n_per_parent: int = 16,
        cfg_scale: float = 1.5,
        softmax_temp: float = 1.0,
        randomness: float = 1.6,
        use_pocket: bool = True,
        seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Complementary SAFE masking: masks Murcko scaffold tokens while preserving peripheral
        pharmacophore substituents, letting CAGenMol-2 infill novel bioisosteric cores in-context."""
        valid_parents = [p for p in parents if canonicalize(p)]
        if not valid_parents:
            return {"operator": "scaffold_hop", "requested_draws": 0, "valid_unique": [], "error": "no_valid_parents"}

        n_per_parent = int(np.clip(n_per_parent, 1, 32))
        clean_props = self._clean_props(target_props)
        rng = random.Random(seed if seed is not None else int(time.time() * 1000) % (2**31))
        t0 = time.monotonic()

        batch_rows: List[List[int]] = []
        batch_parents: List[str] = []
        with self._lock:
            if seed is not None:
                torch.manual_seed(seed)
            active_pocket = bool(use_pocket and pocket_rec is not None)
            layout = "pocket" if active_pocket else "molonly"
            prefix_len = self._PREFIX_PKT if active_pocket else self._PREFIX_MOL
            max_safe_len = self.model.config.model.max_position_embeddings - prefix_len - self._SUFFIX

            for smi in valid_parents:
                safe_str = self.sampler._encode_safe(smi, is_safe=False)
                safe_ids = self.sampler.tokenizer(
                    safe_str, add_special_tokens=False, truncation=True, max_length=max_safe_len
                )["input_ids"]
                n_tok = len(safe_ids)
                if n_tok < 6:
                    continue
                tok_strs = self.sampler.tokenizer.convert_ids_to_tokens(safe_ids)
                safe_str_eff = "".join(tok_strs)
                core_flags, align_ok = safe_core_token_flags(safe_str_eff, tok_strs, core_mode="murcko")

                # Check whether parent itself is MedChem-clean; if it has exotic crystal alerts, rebuild from scratch-sized mask!
                from .chemistry import compute_rdkit_profile as _crp
                p_prof = _crp(smi)
                p_clean = bool(p_prof and p_prof.get("medchem_clean", False))
                # Identify core token positions; use complementary SAFE masking ONLY when parent is MedChem-clean
                # AND has meaningful peripheral groups (>=28% non-core tokens) so refilled cores stay drug-sized and clean.
                core_indices = [i for i in range(n_tok) if core_flags[i]]
                use_complementary = p_clean and align_ok and (6 <= len(core_indices) <= int(0.72 * n_tok))

                target_min_tok = max(44, int(np.clip(round(clean_props.get("mw", 370.0) / 6.8), 44, 72)))
                for k in range(n_per_parent):
                    if use_complementary:
                        # Group contiguous core runs and expand to ensure full drug-sized novel bioisosteric rings
                        new_safe: List[int] = []
                        i = 0
                        while i < n_tok:
                            if core_flags[i]:
                                j = i
                                while j < n_tok and core_flags[j]:
                                    j += 1
                                run_len = j - i
                                dl = rng.choice([0, 1, 2, 3, 4, 5]) if run_len >= 4 else rng.choice([1, 2, 3])
                                new_len = max(5, run_len + dl)
                                new_safe.extend([self.model.mask_index] * new_len)
                                i = j
                            else:
                                new_safe.append(safe_ids[i])
                                i += 1
                    elif p_clean and n_tok >= 18:
                        # Single-core clean drug parent: replace 65%-82% central span with length expansion
                        ml = max(10, int(round(n_tok * rng.uniform(0.65, 0.82))))
                        st = rng.randint(0, max(0, n_tok - ml))
                        pad_extra = max(0, target_min_tok - n_tok)
                        dl = rng.choice([2, 4, 6]) + pad_extra
                        new_safe = list(safe_ids[:st]) + [self.model.mask_index] * max(12, ml + dl) + list(safe_ids[st + ml:])
                    else:
                        # Exotic/non-clean crystal parent (e.g. cofactor/reactive tail): full pocket-conditioned bioisosteric rebuild
                        n_gen = rng.randint(target_min_tok, min(max_safe_len, target_min_tok + 16))
                        new_safe = [self.model.mask_index] * n_gen

                    if len(new_safe) <= max_safe_len:
                        w_row = self.sampler._wrap_pocket(new_safe) if active_pocket else self.sampler._wrap_molonly(new_safe)
                        batch_rows.append(w_row)
                        batch_parents.append(smi)

            if not batch_rows:
                return {"operator": "scaffold_hop", "requested_draws": 0, "valid_unique": []}

            B_tot = len(batch_rows)
            L_max = max(len(r) for r in batch_rows)
            x_batch = torch.full((B_tot, L_max), self.sampler.pad_index, dtype=torch.long, device=self.device)
            for b, r in enumerate(batch_rows):
                x_batch[b, :len(r)] = torch.tensor(r, dtype=torch.long, device=self.device)

            pocket_cond, scalar_cond, has_pocket, layout = self._build_prefix_tensors(
                B_tot, clean_props, pocket_rec, use_pocket=use_pocket
            )
            raw = self.sampler.generate(
                x_batch, layout=layout,
                softmax_temp=float(np.clip(softmax_temp, 0.3, 1.3)),
                randomness=float(np.clip(randomness, 0.2, 4.0)),
                pocket_cond=pocket_cond, scalar_cond=scalar_cond, has_pocket=has_pocket,
                cfg_scale=float(np.clip(cfg_scale, 1.0, 2.5)), cfg_schedule="linear_up",
            )

        parent_set = set(valid_parents)
        unique_valid, valid_pairs = self._post_clean_pairs(raw, batch_parents, parent_set)
        return {
            "operator": "scaffold_hop",
            "requested_draws": len(batch_rows),
            "valid_unique": unique_valid,
            "valid_pairs": valid_pairs,
            "target_props": clean_props,
            "seconds": round(time.monotonic() - t0, 3),
        }

    # ---- Operator 5: Native Heteroscedastic Confidence Readout --------------

    @torch.no_grad()
    def predict_native(self, smiles_list: Sequence[str]) -> Dict[str, Dict[str, float]]:
        """Millisecond native continuous property + calibrated confidence c(x)=exp(-sigma_norm) readout."""
        valid = [s for s in smiles_list if s]
        if not valid:
            return {}
        with self._lock:
            pred = self.sampler.predict_continuous(valid)
        out: Dict[str, Dict[str, float]] = {}
        for i, s in enumerate(valid):
            confs = [float(pred[f"{k}_conf"][i]) for k in NATIVE_SCALAR_KEYS if f"{k}_conf" in pred]
            row = {k: round(float(pred[k][i]), 4) for k in NATIVE_SCALAR_KEYS if k in pred}
            row["mean_conf"] = round(float(np.mean(confs)), 4) if confs else 0.5
            row["min_conf"] = round(float(np.min(confs)), 4) if confs else 0.5
            out[s] = row
        return out
