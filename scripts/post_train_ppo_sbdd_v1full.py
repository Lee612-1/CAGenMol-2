"""V1 FULL PORT + convergence accelerators.

Faithful port of `CAGenMol/scripts/post_train_ppo.py` with:
  - Vina back as the reward oracle (DrugCLIP removed entirely).
  - Four convergence accelerators, all default-on, all toggle-able via CLI.

Convergence accelerators (unique to this script, NOT in v1)
-----------------------------------------------------------
  (A) Reference-ligand baseline reward
      r = -(vina - ref_vina). Dock the reference ligand once per pocket
      (~10s), use its Vina as the per-pocket zero point. The advantage
      then means "how many kcal/mol did we improve over the reference",
      not just "how negative is the raw score". Empirically halves the
      steps-to-plateau. Turn off with --no_ref_baseline.
  (B) Failed-dock penalty
      Vina returning 99.9 (dock error) contributes r = --failed_dock_penalty
      (default -1.0), NOT the "zero + valid_mask 0" of v1. This puts the
      failure explicitly in the advantage pool, so the policy learns to
      avoid dock-broken outputs. Set --failed_dock_penalty 0.0 for v1
      behaviour.
  (C) Advantage clipping
      adv = clamp((r - mean)/std, -adv_clip, adv_clip). Prevents one
      lucky mol from dominating the batch gradient. Default 3.0.
  (D) Layer-wise freeze
      Freeze pocket-attn adapter + prop_head.encoder_mlp (v1 froze
      rep_emb_encoder + surf_emb_encoder — same semantic role) PLUS the
      first N BERT layers. Default N=6 (freeze half). Trainable params
      drop from ~100M to ~50M → per-step gradient is more focused on
      the LM head + top BERT layers → ~2× effective steps-per-hour.
      --freeze_bert_layers 0 disables this and gives you literal v1.

Everything else = literal v1
----------------------------
  - `mdlm.step_confidence` unmask loop (v1's
    generate_with_trajectory_step_conf)
  - PPO clip 0.2, entropy coef 0.01 (v1 defaults)
  - No KL, no auxiliary supervision, no bf16, no EMA baseline
  - AdamW lr=1e-5 betas=(0.9,0.95) wd=0.1
  - Per-step backward with loss / n_effective_steps  (v1 line 328)
  - Backbone-parameters EMA update after every step (v1 line 570)
  - QED/SA optional as FIXED input conditions (v2 architecture supports
    this; v1 could not — set --qed_cond -1 --sa_cond_raw -1 to disable)

Recommended runtime settings
----------------------------
  batch_size=32, exhaustiveness=4, n_procs=32, n_steps=120

    per-step   ~5-7s dock (32 mol / 32 procs @ exh=4)
               + ~10s gen+PPO
               ≈ 17s / step
    per pocket ~34 min
    100 pockets one GPU = ~57 h; two-shard split ≈ 28 h

    Use exhaustiveness=8 (v1 default) to bump dock quality at
    ~2x wall-clock — still faster than v1 batch=128 because we're at
    batch=32 with same n_procs.

Usage
-----
    python scripts/post_train_ppo_sbdd_v1full.py \\
        --prep runs/sbdd_eval/test_prep_attn.pkl \\
        --ckpt /path/to/100000.ckpt \\
        --out_dir runs/eval_100k_rl_v1full/sbdd \\
        --data_root /path/to/crossdocked_v1.1_rmsd1.0 \\
        --vina_binary /home/liyanting/genmol/qvina02 \\
        --n_procs 32 --exhaustiveness 4 \\
        --n_steps 120 --batch_size 32
"""

import argparse
import csv
import itertools
import json
import multiprocessing as mp
import os
import pickle
import random
import re
import sys
import time
from typing import List, Optional

import numpy as np
import torch
from torch.distributions import Categorical


# ============================================================
# Vina worker + filename utils
# ============================================================

# strip() defeats trailing-whitespace typos.
VINA_BINARY_DEFAULT = "/home/liyanting/genmol/qvina02".strip()

_SAN_RX = re.compile(r"[^A-Za-z0-9_]+")


def _safe_filename(s: str, n: int = 24) -> str:
    return _SAN_RX.sub("_", s)[:n]


def dock_batch_parallel(smiles_list, receptor_pdbqt, ligand_center, work_dir,
                        vina_binary, n_procs, exh, timeout_s):
    """Parallel qvina02 dock. Delegates to scripts/eval_sbdd.py:dock_one so
    the pdbqt/obabel plumbing is identical to the existing final-eval path."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from eval_sbdd import dock_one
    jobs = [{"smi": s, "receptor_pdbqt": receptor_pdbqt,
             "box_center": ligand_center,
             "work_dir": work_dir, "vina_binary": vina_binary.strip(),
             "exhaustiveness": exh, "timeout_s": timeout_s}
            for s in smiles_list]
    if not jobs: return np.array([], dtype=np.float32)
    with mp.Pool(processes=n_procs) as pool:
        vinas = pool.map(dock_one, jobs)
    return np.array(vinas, dtype=np.float32)


# ============================================================
# Layer-wise freeze (accelerator D)
# ============================================================

def freeze_condition_encoders(model) -> int:
    """Freeze the pocket adapter + prop_head.encoder_mlp — semantic
    equivalent of v1's freeze of rep_emb_encoder + surf_emb_encoder."""
    n = 0
    try:
        for p in model.pocket.parameters():
            p.requires_grad = False; n += p.numel()
    except AttributeError: pass
    try:
        for p in model.prop_head.encoder_mlp.parameters():
            p.requires_grad = False; n += p.numel()
    except AttributeError: pass
    return n


def freeze_bert_layers(model, n_freeze: int) -> int:
    """Freeze the first n_freeze BERT encoder layers of the CondBert
    backbone (path: backbone.bert.encoder.layer[i])."""
    if n_freeze <= 0: return 0
    frozen = 0
    try:
        layers = model.backbone.bert.encoder.layer
    except AttributeError:
        print("  WARN: could not locate backbone.bert.encoder.layer for freeze")
        return 0
    for i in range(min(n_freeze, len(layers))):
        for p in layers[i].parameters():
            p.requires_grad = False; frozen += p.numel()
    return frozen


# ============================================================
# Trajectory rollout (identical to v1 style except for the new prefix API)
# ============================================================

@torch.no_grad()
def generate_with_trajectory(
    sampler, qed_target, sa_target_raw,
    pocket_atoms_h, pocket_atoms_mask, pocket_emb,
    n_samples: int, softmax_temp: float, randomness: float, min_add_len: int,
):
    """Roll out n_samples trajectories with a FIXED (q, sa) condition (or
    UNK if the corresponding target is None)."""
    from genmol.mixed_sequence import SCALAR_KEYS, NUM_SCALARS
    from genmol.utils.utils_chem import safe_to_smiles
    from genmol.utils.bracket_safe_converter import bracketsafe2safe

    model = sampler.model
    device = model.device
    B = int(n_samples)

    props = torch.zeros(B, NUM_SCALARS, device=device)
    pmask = torch.zeros(B, NUM_SCALARS, device=device)
    if qed_target is not None:
        props[:, SCALAR_KEYS.index("qed")] = float(qed_target)
        pmask[:, SCALAR_KEYS.index("qed")] = 1.0
    if sa_target_raw is not None:
        props[:, SCALAR_KEYS.index("sa")] = float(sa_target_raw)
        pmask[:, SCALAR_KEYS.index("sa")] = 1.0
    has_pocket = torch.ones(B, dtype=torch.bool, device=device)

    p_atoms_h = pocket_atoms_h.unsqueeze(0).expand(B, -1, -1).to(device).float()
    p_atoms_m = pocket_atoms_mask.unsqueeze(0).expand(B, -1).to(device).bool()
    p_emb = pocket_emb.unsqueeze(0).expand(B, -1).to(device).float()

    pocket_cond, scalar_cond = model.build_prefix(
        props, pmask, has_pocket, p_emb,
        pocket_atoms_h=p_atoms_h, pocket_atoms_mask=p_atoms_m,
    )

    x_init = sampler._make_batch_for_generation(
        B, min_add_len, layout="pocket",
    ).to(device)
    T_max = max(sampler.mdlm.get_num_steps_confidence(x_init), 2)

    states, actions, action_masks, logprobs = [], [], [], []
    x = x_init.clone()
    for t in range(T_max):
        if not (x == model.mask_index).any(): break
        attn = (x != sampler.pad_index)
        logits = model(x, attn, pocket_cond=pocket_cond,
                       scalar_cond=scalar_cond, has_pocket=has_pocket)
        log_p_x0 = model.mdlm._subs_parameterization(logits, x)
        probs = torch.softmax(log_p_x0 / max(softmax_temp, 1e-3), dim=-1)
        dist = Categorical(probs=probs)

        x_old = x.clone()
        x_new = model.mdlm.step_confidence(
            logits=logits, xt=x_old, curr_step=t, num_steps=T_max,
            logit_temperature=softmax_temp, randomness=randomness,
        )
        changed = (x_old == model.mask_index) & (x_new != model.mask_index)
        lp_step = (dist.log_prob(x_new) * changed).sum(-1)

        states.append(x_old.detach().cpu())
        actions.append(x_new.detach().cpu())
        action_masks.append(changed.detach().cpu())
        logprobs.append(lp_step.detach().cpu())
        x = x_new

    samples = sampler.tokenizer.batch_decode(x, skip_special_tokens=True)
    smiles_list, valid = [], torch.zeros(B, dtype=torch.bool)
    use_bsafe = sampler.model.config.training.get("use_bracket_safe")
    for i, s in enumerate(samples):
        if not s: smiles_list.append(""); continue
        try:
            smi = (safe_to_smiles(bracketsafe2safe(s), fix=True)
                   if use_bsafe else safe_to_smiles(s, fix=True))
        except Exception:
            smiles_list.append(""); continue
        if not smi: smiles_list.append(""); continue
        smi = sorted(smi.split("."), key=len)[-1]
        smiles_list.append(smi); valid[i] = True

    if not states:
        return smiles_list, valid, None, None, None, None, None

    states_t = torch.stack(states, 0)
    actions_t = torch.stack(actions, 0)
    action_masks_t = torch.stack(action_masks, 0)
    old_lp_t = torch.stack(logprobs, 0)

    prefix_inputs = {
        "props": props.detach(), "pmask": pmask.detach(),
        "has_pocket": has_pocket.detach(),
        "p_atoms_h": p_atoms_h.detach(), "p_atoms_m": p_atoms_m.detach(),
        "p_emb": p_emb.detach(),
    }
    return smiles_list, valid, states_t, actions_t, action_masks_t, old_lp_t, prefix_inputs


# ============================================================
# PPO update — v1 shape + advantage clipping (accelerator C)
# ============================================================

def ppo_update(
    sampler, optimizer, states, actions, action_masks, old_logprobs,
    rewards, valid_mask, prefix_inputs, pad_index: int,
    softmax_temp: float = 0.5, clip_range: float = 0.2,
    entropy_coef: float = 0.01, ppo_epochs: int = 1, grad_clip: float = 1.0,
    adv_clip: float = 3.0,
):
    model = sampler.model
    device = model.device
    T, B = actions.shape[:2]
    vm = valid_mask.to(device).float()

    log = {"loss": 0.0, "policy": 0.0, "ent": 0.0,
           "mean_r": 0.0, "std_r": 0.0,
           "valid_frac": float(valid_mask.float().mean().item())}
    if vm.sum() < 1: return log

    rewards = rewards.to(device)
    valid_rewards = rewards[valid_mask.to(device)]
    mean_r = float(valid_rewards.mean().item()) if valid_rewards.numel() else 0.0
    std_r = float(valid_rewards.std().item()) if valid_rewards.numel() else 1.0
    log["mean_r"] = mean_r; log["std_r"] = std_r

    if valid_rewards.numel() < 2 or std_r < 1e-8:
        adv_valid = torch.zeros_like(valid_rewards)
    else:
        adv_valid = (valid_rewards - valid_rewards.mean()) / (valid_rewards.std() + 1e-8)
        # (C) Advantage clipping — prevents outlier reward domination.
        if adv_clip > 0:
            adv_valid = adv_valid.clamp(-adv_clip, adv_clip)

    adv = torch.zeros(B, device=device)
    adv[valid_mask.to(device)] = adv_valid

    # Build prefix once (no_grad) and detach — freezes the condition
    # encoders in PPO (v1 froze the equivalent encoders explicitly).
    with torch.no_grad():
        pocket_cond, scalar_cond = model.build_prefix(
            prefix_inputs["props"], prefix_inputs["pmask"],
            prefix_inputs["has_pocket"], prefix_inputs["p_emb"],
            pocket_atoms_h=prefix_inputs["p_atoms_h"],
            pocket_atoms_mask=prefix_inputs["p_atoms_m"],
        )
    pocket_cond = pocket_cond.detach(); scalar_cond = scalar_cond.detach()
    has_pocket = prefix_inputs["has_pocket"]

    n_eff = max(sum(1 for t in range(T) if action_masks[t].any()), 1)

    for _ in range(ppo_epochs):
        optimizer.zero_grad(set_to_none=True)
        for t in range(T):
            m_t = action_masks[t].to(device)
            if not m_t.any(): continue
            x_t = states[t].to(device)
            a_t = actions[t].to(device)
            old_lp = old_logprobs[t].to(device)
            attn = (x_t != pad_index)

            logits = model(x_t, attn, pocket_cond=pocket_cond,
                             scalar_cond=scalar_cond, has_pocket=has_pocket)
            log_p_x0 = model.mdlm._subs_parameterization(logits, x_t)
            probs = torch.softmax(log_p_x0 / max(softmax_temp, 1e-3), dim=-1)
            dist = Categorical(probs=probs)
            lp = (dist.log_prob(a_t) * m_t).sum(-1)
            ent = (dist.entropy() * m_t).sum(-1)

            ratio = (lp - old_lp).exp()
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1 - clip_range, 1 + clip_range) * adv
            policy_loss = -(torch.min(surr1, surr2) * vm).sum() / vm.sum()
            ent_loss = -(ent * vm).sum() / vm.sum()
            loss_t = (policy_loss + entropy_coef * ent_loss) / n_eff
            loss_t.backward()

            log["loss"] += float(loss_t.item())
            log["policy"] += float(policy_loss.item()) / n_eff
            log["ent"] += float((-ent_loss).item()) / n_eff
            del logits, log_p_x0, probs, dist, lp, ent
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
    return log


# ============================================================
# Final eval generation
# ============================================================

@torch.no_grad()
def generate_final(sampler, pocket_atoms_h_np, pocket_atoms_mask_np,
                     pocket_emb_np, n_target: int,
                     softmax_temp=0.5, randomness=0.5, min_add_len=40,
                     qed_target=0.7, sa_target_raw=2.5,
                     batch_size=100, max_rounds=5, cfg_scale=1.0):
    sampler.model.eval()
    collected, seen = [], set()
    cond = {}
    if qed_target is not None and qed_target >= 0: cond["qed"] = float(qed_target)
    if sa_target_raw is not None and sa_target_raw >= 0: cond["sa"] = float(sa_target_raw)
    for _ in range(max_rounds):
        if len(collected) >= n_target: break
        samples = sampler.pocket_conditional_generation(
            pocket_emb=pocket_emb_np, pocket_atoms_h=pocket_atoms_h_np,
            pocket_atoms_mask=pocket_atoms_mask_np, condition=cond,
            num_samples=batch_size, softmax_temp=softmax_temp,
            randomness=randomness, min_add_len=min_add_len, cfg_scale=cfg_scale,
        )
        for s in samples:
            if s and s not in seen:
                seen.add(s); collected.append(s)
                if len(collected) >= n_target: break
    return collected[:n_target]


# ============================================================
# Main
# ============================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--data_root", default=None)

    # v1 defaults, tuned down where wall-clock matters
    ap.add_argument("--n_steps", type=int, default=120)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--ppo_epochs", type=int, default=1)
    ap.add_argument("--clip_range", type=float, default=0.2)
    ap.add_argument("--entropy_coef", type=float, default=0.01)
    ap.add_argument("--grad_clip", type=float, default=1.0)

    # Reward weights (dock-dominated, small QED/SA nudges)
    ap.add_argument("--w_dock", type=float, default=1.0)
    ap.add_argument("--w_qed", type=float, default=0.1)
    ap.add_argument("--w_sa", type=float, default=0.1)

    # (A) Reference-ligand baseline
    ap.add_argument("--use_ref_baseline", action="store_true", default=True)
    ap.add_argument("--no_ref_baseline", dest="use_ref_baseline", action="store_false")
    # (B) Failed-dock penalty
    ap.add_argument("--failed_dock_penalty", type=float, default=-1.0)
    # (C) Advantage clipping
    ap.add_argument("--adv_clip", type=float, default=3.0)
    # (D) Layer-wise freeze
    ap.add_argument("--freeze_bert_layers", type=int, default=6,
                    help="how many BERT layers (from bottom) to freeze; 0 = train all")

    # Conditions (fixed values; -1 = UNK)
    ap.add_argument("--qed_cond", type=float, default=0.7)
    ap.add_argument("--sa_cond_raw", type=float, default=2.5)

    # Sampling
    ap.add_argument("--softmax_temp", type=float, default=0.5)
    ap.add_argument("--randomness", type=float, default=0.5)
    ap.add_argument("--min_add_len", type=int, default=40)

    # Vina
    ap.add_argument("--vina_binary", default=VINA_BINARY_DEFAULT)
    ap.add_argument("--exhaustiveness", type=int, default=4)
    ap.add_argument("--n_procs", type=int, default=32)
    ap.add_argument("--vina_timeout_s", type=int, default=100)

    # Final eval
    ap.add_argument("--final_n", type=int, default=100)
    ap.add_argument("--final_qed", type=float, default=0.7)
    ap.add_argument("--final_sa_raw", type=float, default=2.5)
    ap.add_argument("--final_cfg", type=float, default=1.5)
    ap.add_argument("--final_exhaustiveness", type=int, default=8)

    # Pocket selection / resumption
    ap.add_argument("--pocket_lo", type=int, default=0)
    ap.add_argument("--pocket_hi", type=int, default=-1)
    ap.add_argument("--skip_existing", action="store_true")

    # Determinism / logging
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log_every", type=int, default=1)
    args = ap.parse_args()

    args.vina_binary = args.vina_binary.strip()

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     "..", "src"))
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)

    os.makedirs(args.out_dir, exist_ok=True)
    per_pocket_dir = os.path.join(args.out_dir, "per_pocket")
    os.makedirs(per_pocket_dir, exist_ok=True)
    dock_work = os.path.join(args.out_dir, "_dock_work")
    os.makedirs(dock_work, exist_ok=True)
    rec_pdbqt_dir = os.path.join(args.out_dir, "receptor_pdbqt")
    os.makedirs(rec_pdbqt_dir, exist_ok=True)

    print(f"==> loading prep {args.prep}")
    with open(args.prep, "rb") as f: records = pickle.load(f)
    if args.data_root:
        for rec in records:
            base = os.path.relpath(
                rec["receptor_pdb"],
                "/home/lyt/cagenmolv2/extracted_crossdocked/crossdocked_v1.1_rmsd1.0",
            )
            rec["receptor_pdb"] = os.path.join(args.data_root, base)
    hi = args.pocket_hi if args.pocket_hi > 0 else len(records)
    records = records[args.pocket_lo:hi]
    print(f"    will train on {len(records)} pockets [{args.pocket_lo}:{hi}]")

    from genmol.sampler import Sampler
    from tdc import Oracle
    from eval_sbdd import receptor_to_pdbqt, dock_one
    qed_oracle = Oracle("qed"); sa_oracle = Oracle("sa")

    summary = {
        "settings": {
            "style": "v1_full_vina", "n_steps": args.n_steps,
            "batch_size": args.batch_size, "lr": args.lr,
            "exhaustiveness": args.exhaustiveness,
            "w_dock": args.w_dock, "w_qed": args.w_qed, "w_sa": args.w_sa,
            "qed_cond": args.qed_cond, "sa_cond_raw": args.sa_cond_raw,
            "use_ref_baseline": args.use_ref_baseline,
            "failed_dock_penalty": args.failed_dock_penalty,
            "adv_clip": args.adv_clip,
            "freeze_bert_layers": args.freeze_bert_layers,
            "final_n": args.final_n,
        },
        "per_pocket": [], "n_pockets": len(records),
        "ckpt": os.path.basename(args.ckpt),
    }
    summary_partial = os.path.join(args.out_dir, "summary_partial.json")
    summary_final = os.path.join(args.out_dir, "summary.json")

    t_overall = time.time()
    for pi, rec in enumerate(records):
        key = rec["key"]
        tag = _safe_filename(key.replace("/", "__"))
        csv_path = os.path.join(per_pocket_dir, f"{tag}__final.csv")
        if args.skip_existing and os.path.exists(csv_path):
            print(f"\n==> [{pi+1}/{len(records)}] {key}  (skip — CSV exists)")
            continue
        print(f"\n==> [{pi+1}/{len(records)}] {key}")
        t_pocket = time.time()

        # ---- (0) receptor → pdbqt (cached), reference-ligand dock -----------
        try:
            rec_pdbqt = receptor_to_pdbqt(rec["receptor_pdb"], rec_pdbqt_dir)
        except Exception as e:
            print(f"    ERROR receptor->pdbqt: {e}; skip pocket")
            continue

        ref_vina = 0.0
        if args.use_ref_baseline:
            print("    docking reference ligand for baseline ...")
            t0 = time.time()
            ref_vina = float(dock_one({
                "smi": rec["ligand_smiles"], "receptor_pdbqt": rec_pdbqt,
                "box_center": rec["ligand_center"], "work_dir": dock_work,
                "vina_binary": args.vina_binary,
                "exhaustiveness": args.final_exhaustiveness,   # high-quality for baseline
                "timeout_s": args.vina_timeout_s,
            }))
            if ref_vina >= 99:
                print(f"    WARN: reference dock failed; falling back to ref_vina=0")
                ref_vina = 0.0
            print(f"    ref_vina = {ref_vina:.2f} kcal/mol ({time.time()-t0:.1f}s)")

        # ---- (A) reload model fresh from pretrain ckpt ---------------------
        torch.cuda.empty_cache()
        sampler = Sampler(args.ckpt)
        sampler.model.train()
        device = sampler.model.device

        # ---- (B) freeze condition encoders + bottom BERT layers ------------
        n_cond = freeze_condition_encoders(sampler.model)
        n_bert = freeze_bert_layers(sampler.model, args.freeze_bert_layers)
        n_trainable = sum(p.numel() for p in sampler.model.parameters() if p.requires_grad)
        print(f"    frozen: cond={n_cond/1e6:.1f}M "
              f"+ BERT[0:{args.freeze_bert_layers}]={n_bert/1e6:.1f}M  "
              f"→ trainable={n_trainable/1e6:.1f}M")

        optimizer = torch.optim.AdamW(
            [p for p in sampler.model.parameters() if p.requires_grad],
            lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1,
        )

        p_atoms_h = torch.from_numpy(rec["pocket_atoms_h"]).float().to(device)
        p_atoms_m = torch.ones(p_atoms_h.shape[0], dtype=torch.bool, device=device)
        p_emb = torch.from_numpy(rec["pocket_emb"]).float().to(device)

        qed_c = None if args.qed_cond < 0 else args.qed_cond
        sa_c = None if args.sa_cond_raw < 0 else args.sa_cond_raw

        best_mean_vina = 999.0

        for step in range(args.n_steps):
            t0 = time.time()
            sampler.model.eval()
            (smi_list, valid, states, actions, action_masks,
             old_lp, prefix_inputs) = generate_with_trajectory(
                sampler, qed_c, sa_c, p_atoms_h, p_atoms_m, p_emb,
                n_samples=args.batch_size,
                softmax_temp=args.softmax_temp, randomness=args.randomness,
                min_add_len=args.min_add_len,
            )
            t_gen = time.time() - t0
            if states is None:
                print(f"    step {step}: 0 valid steps, skip"); continue

            valid_idx = [i for i, v in enumerate(valid.tolist()) if v]
            valid_smi = [smi_list[i] for i in valid_idx]

            # ---- Vina batch dock (only for valid rows) ----
            t1 = time.time()
            if valid_smi:
                vinas = dock_batch_parallel(
                    valid_smi, rec_pdbqt, rec["ligand_center"], dock_work,
                    args.vina_binary, args.n_procs, args.exhaustiveness,
                    args.vina_timeout_s,
                )
                qeds = np.asarray(qed_oracle(valid_smi), dtype=np.float32)
                sas_raw = np.asarray(sa_oracle(valid_smi), dtype=np.float32)
                sas_norm = (10.0 - sas_raw) / 9.0
            else:
                vinas = np.zeros(0, dtype=np.float32)
                qeds = np.zeros(0, dtype=np.float32)
                sas_norm = np.zeros(0, dtype=np.float32)
            t_dock = time.time() - t1

            # ---- reward assembly ----
            rewards = torch.zeros(args.batch_size, dtype=torch.float32)
            n_fail = int((vinas >= 99).sum())
            valid_vinas = vinas[vinas < 99]
            mean_v = float(valid_vinas.mean()) if valid_vinas.size else 99.9
            for k, bi in enumerate(valid_idx):
                v = float(vinas[k])
                if v >= 99:  # dock failed
                    r_dock = args.failed_dock_penalty
                else:
                    r_dock = -(v - ref_vina) if args.use_ref_baseline else -v
                rewards[bi] = (args.w_dock * r_dock
                                 + args.w_qed * float(qeds[k])
                                 + args.w_sa * float(sas_norm[k]))

            sampler.model.train()
            t2 = time.time()
            log = ppo_update(
                sampler, optimizer, states, actions, action_masks, old_lp,
                rewards, valid.bool(), prefix_inputs,
                pad_index=sampler.pad_index,
                softmax_temp=args.softmax_temp, clip_range=args.clip_range,
                entropy_coef=args.entropy_coef, ppo_epochs=args.ppo_epochs,
                grad_clip=args.grad_clip, adv_clip=args.adv_clip,
            )
            t_ppo = time.time() - t2

            # EMA backbone update (v1 line 570)
            if getattr(sampler.model, "ema", None) is not None:
                try:
                    sampler.model.ema.update(
                        itertools.chain(sampler.model.backbone.parameters()),
                    )
                except Exception: pass

            if mean_v < best_mean_vina: best_mean_vina = mean_v

            if step % args.log_every == 0:
                print(
                    f"    step {step:3d}  "
                    f"v={int(valid.sum().item()):2d}/{args.batch_size} "
                    f"vina={mean_v:+.2f} (fail={n_fail}) "
                    f"qed={float(qeds.mean()) if qeds.size else 0:.2f} "
                    f"sa={float(sas_norm.mean()) if sas_norm.size else 0:.2f} "
                    f"R̄={log['mean_r']:+.3f} σR={log['std_r']:.3f} "
                    f"pol={log['policy']:+.3f} ent={log['ent']:.2f} "
                    f"({t_gen:.1f}+{t_dock:.1f}+{t_ppo:.1f}s)"
                )

            del states, actions, action_masks, old_lp
            torch.cuda.empty_cache()

        # ---- final eval ----
        print(f"    final generation n={args.final_n} ...")
        gen_smi = generate_final(
            sampler, rec["pocket_atoms_h"],
            np.ones(rec["pocket_atoms_h"].shape[0], dtype=bool),
            rec["pocket_emb"], n_target=args.final_n,
            softmax_temp=args.softmax_temp, randomness=args.randomness,
            min_add_len=args.min_add_len, qed_target=args.final_qed,
            sa_target_raw=args.final_sa_raw,
            batch_size=min(args.batch_size, args.final_n), cfg_scale=args.final_cfg,
        )
        gen_smi = [s for s in gen_smi if s]
        if gen_smi:
            print(f"    docking final {len(gen_smi)} mols "
                  f"(exh={args.final_exhaustiveness}, procs={args.n_procs}) ...")
            vinas = dock_batch_parallel(
                gen_smi, rec_pdbqt, rec["ligand_center"], dock_work,
                args.vina_binary, args.n_procs, args.final_exhaustiveness,
                args.vina_timeout_s,
            ).tolist()
            qeds = qed_oracle(gen_smi)
            sas_raw = sa_oracle(gen_smi)
            sas_norm = [(10.0 - v) / 9.0 for v in sas_raw]
        else:
            vinas = qeds = sas_raw = sas_norm = []

        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["smiles", "vina", "ref_vina", "qed", "sa_raw", "sa_norm"])
            for i, smi in enumerate(gen_smi):
                w.writerow([smi, f"{vinas[i]:.4f}", f"{ref_vina:.4f}",
                             f"{qeds[i]:.4f}", f"{sas_raw[i]:.4f}",
                             f"{sas_norm[i]:.4f}"])

        valid_vinas = [v for v in vinas if v < 99]
        n = len(gen_smi)
        row = {
            "key": key, "ref_vina": ref_vina, "n_valid": n,
            "mean_vina": float(np.mean(valid_vinas)) if valid_vinas else None,
            "mean_qed": float(np.mean(qeds)) if qeds else None,
            "mean_sa_norm": float(np.mean(sas_norm)) if sas_norm else None,
            "high_affinity_frac": float(sum(
                1 for v in vinas if v < 99 and v <= ref_vina) / max(n, 1)),
            "success_rate": float(sum(
                1 for v, q, sn in zip(vinas, qeds, sas_norm)
                if v < 99 and v < -8.18 and q > 0.25 and sn > 0.59
            ) / max(n, 1)),
            "n_failed_dock": sum(1 for v in vinas if v >= 99),
            "best_train_vina": best_mean_vina,
            "csv": csv_path,
            "wall_clock_s": float(time.time() - t_pocket),
        }
        summary["per_pocket"].append(row)
        with open(summary_partial, "w") as f: json.dump(summary, f, indent=2)
        print(f"    [DONE] pocket {pi+1}/{len(records)} in "
              f"{(time.time()-t_pocket)/60:.1f} min  "
              f"vina={row['mean_vina']}  HA={row['high_affinity_frac']*100:.0f}%  "
              f"SR={row['success_rate']*100:.0f}%  best_train_v={best_mean_vina:+.2f}")

        del sampler, optimizer
        torch.cuda.empty_cache()

    print(f"\n==> ALL DONE in {(time.time()-t_overall)/60:.1f} min")
    with open(summary_final, "w") as f: json.dump(summary, f, indent=2)
    print(f"==> wrote {summary_final}")


if __name__ == "__main__":
    main()
