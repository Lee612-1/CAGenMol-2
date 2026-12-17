"""Non-agentic CAGenMol-2 baselines under strictly matched oracle budgets & exh=8 terminal verification.

Implements three strong, fair non-agentic baselines:
  1. zeroshot_filter: CAGenMol-2 3D pocket + static (QED=0.70, SA=2.50) generate-and-screen.
  2. fixed_adafo:     CAGenMol-2 paper's published AdaFO (annealed random-span mutation optimizing
                      Vina + 0.7*QED + 0.7*SA_norm, blind to ADMET during search; ADMET at end).
  3. mo_adafo:        Strong oracle-aware Multi-Objective Evolutionary AdaFO evaluating BOTH ADMET-AI
                      and Docking/Boltz-2 in-loop using exact task-contract composite fitness + MMR
                      diversity, with static prefix (QED=0.70, SA=2.50) and NO LLM diagnostic steering.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import numpy as np

from .archive import EpisodeArchive
from .cagenmol_engine import CAGenMolEngine
from .chemistry import mmr_select
from .config import SUITE_BUDGETS
from .contracts import score_nominated_portfolio
from .oracles import ADMETService, Boltz2Service, DockingService


def _finalize_baseline(
    method_name: str,
    task: Dict[str, Any],
    archive: EpisodeArchive,
    docking: DockingService,
    admet: ADMETService,
    boltz2: Optional[Boltz2Service],
    seed: int,
) -> Dict[str, Any]:
    suite = task["suite"]
    budget = SUITE_BUDGETS[suite]

    search_wall_seconds = round(time.monotonic() - archive.start_time, 2)
    # Pick verified diverse portfolio first, then fill with highest-composite evaluated candidates
    chosen = archive.current_verified_portfolio()
    if len(chosen) < budget.portfolio_k:
        rest = sorted(
            [r for r in archive.eligible_candidates() if r.cid not in {x.cid for x in chosen}],
            key=lambda r: -r.eval_state.get("composite_score", -999.0),
        )
        chosen = (chosen + rest)[: budget.portfolio_k]
    nom_smiles = [r.smiles for r in chosen]

    admet_verify: Dict[str, Dict[str, float]] = {}
    vina_verify: Dict[str, Optional[float]] = {}
    boltz_verify: Dict[str, Dict[str, Any]] = {}
    term_admet_calls = 0
    term_dock_calls = 0
    term_boltz_calls = 0

    if nom_smiles:
        need_a = [s for s in nom_smiles if archive.by_cid[archive.smi_to_cid[s]].admet is None]
        if need_a:
            a_new = admet.predict_batch(need_a)
            term_admet_calls += len(need_a)
            for s in need_a:
                archive.update_admet(archive.smi_to_cid[s], a_new[s])
        for s in nom_smiles:
            r = archive.by_cid[archive.smi_to_cid[s]]
            if r.admet is not None:
                admet_verify[s] = r.admet

        if suite in ("S1", "S2", "S3"):
            d_ver = docking.dock_batch(
                nom_smiles, task["pocket_id"], task["receptor_pdbqt"], task["center"], exh=budget.dock_verify_exh
            )
            term_dock_calls += len(nom_smiles)
            for s in nom_smiles:
                vina_verify[s] = d_ver[s]["vina"]
                archive.update_vina(archive.smi_to_cid[s], d_ver[s]["vina"], verified=True)
        elif suite == "S4" and boltz2 is not None:
            need_b = [s for s in nom_smiles[:1] if not archive.by_cid[archive.smi_to_cid[s]].boltz_attempted]
            if need_b:
                b_new = boltz2.predict_batch(
                    need_b, target_id=task["target_id"], sequence=task["sequence"],
                    msa_path=task["msa_path"], pocket_contacts=task["pocket_contacts"],
                    max_distance=float(task.get("max_distance", 6.0)),
                )
                term_boltz_calls += len(need_b)
                for s in need_b:
                    archive.update_boltz2(archive.smi_to_cid[s], b_new[s])
            for s in nom_smiles:
                r = archive.by_cid[archive.smi_to_cid[s]]
                if r.boltz2 is not None:
                    boltz_verify[s] = r.boltz2

    primary_score = score_nominated_portfolio(task, nom_smiles, admet_verify, vina_verify, boltz_verify)
    return {
        "task_id": task["task_id"],
        "suite": suite,
        "subtype": task["subtype"],
        "cluster_id": task["cluster_id"],
        "method": method_name,
        "model": "none",
        "seed": seed,
        "nomination_mode": "deterministic_archive_top",
        "termination_reason": "wall_timeout" if archive.is_time_exceeded() else "completed",
        "explicit_nominated": len(nom_smiles) > 0,
        "search_wall_seconds": search_wall_seconds,
        "wall_seconds": round(time.monotonic() - archive.start_time, 2),
        "costs": {
            "llm_turns": 0,
            "dock_calls": archive.used_dock_calls,
            "admet_calls": archive.used_admet_calls,
            "boltz_calls": archive.used_boltz_calls,
            "gen_draws": archive.used_gen_draws,
            "terminal_dock_calls": term_dock_calls,
            "terminal_admet_calls": term_admet_calls,
            "terminal_boltz_calls": term_boltz_calls,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "archive_size": len(archive.eligible_candidates()),
        },
        "primary": primary_score,
        "archive_best_diagnostic": primary_score,
        "steering_history": [],
        "anytime_trace": archive.anytime_trace,
        "llm_logs": [],
        "tool_logs": [],
    }


def run_zeroshot_filter(
    task: Dict[str, Any],
    pocket_rec: Optional[Dict[str, Any]],
    engine: CAGenMolEngine,
    docking: DockingService,
    admet: ADMETService,
    boltz2: Optional[Boltz2Service],
    seed: int = 0,
) -> Dict[str, Any]:
    """Generate-and-screen baseline: sample with static (QED=0.70, SA=2.50), RDKit filter -> ADMET -> Dock/Boltz-2."""
    suite = task["suite"]
    budget = SUITE_BUDGETS[suite]
    archive = EpisodeArchive(task, budget)
    static_props = {"qed": 0.70, "sa": 2.50}

    # Spend draw budget in clean batches (for S2/S4 mutate around x0 since zero-shot cannot match x0's core!)
    draws_left = budget.max_gen_draws
    step = 0
    while draws_left > 0:
        step += 1
        n_batch = min(64, draws_left)
        if suite in ("S2", "S4") and task.get("ref_smiles"):
            out = engine.adafo_evolve(
                parents=[task["ref_smiles"]], pocket_rec=pocket_rec, target_props=static_props,
                n_per_parent=min(24, n_batch), mask_frac_lo=0.08, mask_frac_hi=0.25,
                cfg_scale=1.2, seed=seed * 997 + step * 31,
            )
        else:
            out = engine.pocket_generate(
                pocket_rec=pocket_rec, target_props=static_props, num_samples=n_batch,
                cfg_scale=1.2, seed=seed * 997 + step * 31,
            )
        used = int(out.get("requested_draws", 0))
        if used <= 0:
            break
        archive.used_gen_draws += used
        draws_left -= used
        archive.register_batch(out.get("valid_unique", []), source="zeroshot", parent_cid=archive.ref_cid, step=step)

    # Filter by 2D graph/MedChem gates, MMR-select for ADMET up to budget
    cands = [r for r in archive.eligible_candidates() if r.eval_state.get("graph_pass")]
    if len(cands) < min(16, budget.max_admet_calls):
        # Pad with best near-graph-passing if pool is tight
        extra = sorted(
            [r for r in archive.eligible_candidates() if not r.eval_state.get("graph_pass")],
            key=lambda r: -r.eval_state.get("composite_score", -999.0),
        )
        cands = cands + extra

    mmr_pool = mmr_select([(r.smiles, r.rdkit["qed"] - 0.2 * r.rdkit["sa"]) for r in cands], k=budget.max_admet_calls, lambda_div=0.30)
    admet_cids = [archive.smi_to_cid[s] for s, _ in mmr_pool]
    if admet_cids:
        a_res = admet.predict_batch([archive.by_cid[c].smiles for c in admet_cids])
        archive.used_admet_calls += len(admet_cids)
        for c in admet_cids:
            archive.update_admet(c, a_res[archive.by_cid[c].smiles])
        archive.record_anytime_point("zs_admet")

    # Spend docking or Boltz-2 budget on top ADMET-ranked candidates (chunked for clean anytime curve!)
    ranked_for_3d = sorted(
        [archive.by_cid[c] for c in admet_cids],
        key=lambda r: -r.eval_state.get("composite_score", -999.0),
    )
    if suite in ("S1", "S2", "S3") and budget.max_dock_calls > 0:
        to_dock = ranked_for_3d[: budget.max_dock_calls]
        chunk = max(12, budget.max_dock_calls // 4)
        for i in range(0, len(to_dock), chunk):
            sub = to_dock[i:i + chunk]
            d_res = docking.dock_batch(
                [r.smiles for r in sub], task["pocket_id"], task["receptor_pdbqt"], task["center"], exh=budget.dock_search_exh
            )
            archive.used_dock_calls += len(sub)
            for r in sub:
                archive.update_vina(r.cid, d_res[r.smiles]["vina"], verified=False)
            archive.record_anytime_point(f"zs_dock_{i+len(sub)}")
    elif suite == "S4" and boltz2 is not None and budget.max_boltz_calls > 0:
        to_bz = ranked_for_3d[: budget.max_boltz_calls]
        for i in range(0, len(to_bz), 3):
            sub = to_bz[i:i + 3]
            b_res = boltz2.predict_batch(
                [r.smiles for r in sub], target_id=task["target_id"], sequence=task["sequence"],
                msa_path=task["msa_path"], pocket_contacts=task["pocket_contacts"],
                max_distance=float(task.get("max_distance", 6.0)),
            )
            archive.used_boltz_calls += len(sub)
            for r in sub:
                archive.update_boltz2(r.cid, b_res[r.smiles])
            archive.record_anytime_point(f"zs_boltz_{i+len(sub)}")

    return _finalize_baseline("zeroshot_filter", task, archive, docking, admet, boltz2, seed)


def run_fixed_adafo(
    task: Dict[str, Any],
    pocket_rec: Optional[Dict[str, Any]],
    engine: CAGenMolEngine,
    docking: DockingService,
    admet: ADMETService,
    boltz2: Optional[Boltz2Service],
    seed: int = 0,
) -> Dict[str, Any]:
    """Published CAGenMol-2 AdaFO: annealed random-span fragment evolution optimizing Vina + 0.7*QED + 0.7*SA_norm
    (blind to non-native ADMET during search; evaluates ADMET-AI only on final docked pool)."""
    suite = task["suite"]
    budget = SUITE_BUDGETS[suite]
    archive = EpisodeArchive(task, budget)
    static_props = {"qed": 0.70, "sa": 2.50}
    n_iters = 4

    def _adafo_reward(r) -> float:
        sa_norm = (10.0 - float(r.rdkit["sa"])) / 9.0 if np.isfinite(r.rdkit["sa"]) else 0.5
        if r.vina_search is not None:
            bind = -float(r.vina_search)
        elif r.boltz2 and r.boltz2.get("status") == "ok" and r.boltz2.get("affinity_pred_value") is not None:
            bind = 6.0 - float(r.boltz2["affinity_pred_value"])
        else:
            bind = -5.0
        g_pen = 0.0 if r.eval_state.get("graph_pass") else -8.0
        return bind + 0.7 * float(r.rdkit["qed"]) + 0.7 * sa_norm + g_pen

    # Initial seed pool
    init_draws = min(64, budget.max_gen_draws // 3)
    if suite in ("S2", "S4") and task.get("ref_smiles"):
        out = engine.adafo_evolve(
            parents=[task["ref_smiles"]], pocket_rec=pocket_rec, target_props=static_props,
            n_per_parent=min(24, init_draws), mask_frac_lo=0.08, mask_frac_hi=0.28,
            cfg_scale=1.2, seed=seed * 1009 + 1,
        )
    else:
        out = engine.pocket_generate(
            pocket_rec=pocket_rec, target_props=static_props, num_samples=init_draws,
            cfg_scale=1.2, seed=seed * 1009 + 1,
        )
    archive.used_gen_draws += int(out.get("requested_draws", 0))
    archive.register_batch(out.get("valid_unique", []), source="adafo_init", parent_cid=archive.ref_cid, step=0)

    # Iterative annealed mutation optimizing Vina/Boltz + QED + SA (blind to ADMET!)
    dock_per_round = max(4, budget.max_dock_calls // (n_iters + 1)) if suite != "S4" else 0
    boltz_per_round = max(2, budget.max_boltz_calls // 3) if suite == "S4" else 0

    for it in range(n_iters + 1):
        if archive.is_time_exceeded():
            break
        # Evaluate unmeasured candidates on 3D binding oracle
        unm = [
            r for r in archive.eligible_candidates()
            if (not r.dock_search_attempted if suite != "S4" else not r.boltz_attempted)
        ]
        # Prefer graph-passing candidates first
        unm.sort(key=lambda r: (int(r.eval_state.get("graph_pass")), r.rdkit["qed"] - 0.2 * r.rdkit["sa"]), reverse=True)

        if suite in ("S1", "S2", "S3"):
            rem_d = budget.max_dock_calls - archive.used_dock_calls
            take = min(dock_per_round if it < n_iters else rem_d, rem_d, len(unm))
            if take > 0:
                sub = unm[:take]
                d_res = docking.dock_batch(
                    [r.smiles for r in sub], task["pocket_id"], task["receptor_pdbqt"], task["center"], exh=budget.dock_search_exh
                )
                archive.used_dock_calls += len(sub)
                for r in sub:
                    archive.update_vina(r.cid, d_res[r.smiles]["vina"], verified=False)
                archive.record_anytime_point(f"adafo_iter{it}_dock")
        elif suite == "S4" and boltz2 is not None and it in (0, 2, n_iters):
            rem_b = budget.max_boltz_calls - archive.used_boltz_calls
            take = min(boltz_per_round, rem_b, len(unm))
            if take > 0:
                sub = unm[:take]
                b_res = boltz2.predict_batch(
                    [r.smiles for r in sub], target_id=task["target_id"], sequence=task["sequence"],
                    msa_path=task["msa_path"], pocket_contacts=task["pocket_contacts"],
                    max_distance=float(task.get("max_distance", 6.0)),
                )
                archive.used_boltz_calls += len(sub)
                for r in sub:
                    archive.update_boltz2(r.cid, b_res[r.smiles])
                archive.record_anytime_point(f"adafo_iter{it}_boltz")

        if it == n_iters:
            break
        rem_draws = budget.max_gen_draws - archive.used_gen_draws
        if rem_draws <= 0:
            break

        # MMR top parents by Vina+QED+SA (strict pre-dispatch draw cap!)
        pool = [(r.smiles, _adafo_reward(r)) for r in archive.eligible_candidates()]
        if not pool:
            break
        top_parents = [s for s, _ in mmr_select(pool, k=min(8, rem_draws), lambda_div=0.30)]
        hi = 0.40 - (0.40 - 0.12) * (it / max(n_iters - 1, 1))
        lo = 0.06
        round_budget = max(1, rem_draws // max(n_iters - it, 1))
        top_parents = top_parents[: min(len(top_parents), round_budget)]
        n_pp = min(round_budget // len(top_parents), 12)
        out = engine.adafo_evolve(
            parents=top_parents, pocket_rec=pocket_rec, target_props=static_props,
            n_per_parent=n_pp, mask_frac_lo=lo, mask_frac_hi=max(lo + 0.04, hi),
            cfg_scale=1.2, seed=seed * 1009 + (it + 2) * 37,
        )
        archive.used_gen_draws += int(out.get("requested_draws", 0))
        archive.register_pairs(out.get("valid_pairs", []), source="adafo_mut", step=it + 1)

    # Post-hoc ADMET evaluation on top-ranked docked pool up to max_admet_calls
    ranked_end = sorted(
        [r for r in archive.eligible_candidates() if r.admet is None],
        key=lambda r: -_adafo_reward(r),
    )[: budget.max_admet_calls]
    if ranked_end:
        a_res = admet.predict_batch([r.smiles for r in ranked_end])
        archive.used_admet_calls += len(ranked_end)
        for r in ranked_end:
            archive.update_admet(r.cid, a_res[r.smiles])
        archive.record_anytime_point("adafo_post_admet")

    return _finalize_baseline("fixed_adafo", task, archive, docking, admet, boltz2, seed)


def run_mo_adafo(
    task: Dict[str, Any],
    pocket_rec: Optional[Dict[str, Any]],
    engine: CAGenMolEngine,
    docking: DockingService,
    admet: ADMETService,
    boltz2: Optional[Boltz2Service],
    seed: int = 0,
) -> Dict[str, Any]:
    """Strong Oracle-Aware Multi-Objective Evolutionary AdaFO baseline:
    Uses exact in-loop ADMET-AI + Docking/Boltz-2 composite task-contract fitness + MMR diversity
    + annealed random-span mutation, with static prefix (QED=0.70, SA=2.50) and NO LLM steering."""
    suite = task["suite"]
    budget = SUITE_BUDGETS[suite]
    archive = EpisodeArchive(task, budget)
    static_props = {"qed": 0.70, "sa": 2.50}
    n_iters = 4

    # Initial seed pool
    init_draws = min(64, budget.max_gen_draws // 3)
    if suite in ("S2", "S4") and task.get("ref_smiles"):
        out = engine.adafo_evolve(
            parents=[task["ref_smiles"]], pocket_rec=pocket_rec, target_props=static_props,
            n_per_parent=min(24, init_draws), mask_frac_lo=0.08, mask_frac_hi=0.25,
            cfg_scale=1.2, seed=seed * 1013 + 1,
        )
    else:
        out = engine.pocket_generate(
            pocket_rec=pocket_rec, target_props=static_props, num_samples=init_draws,
            cfg_scale=1.2, seed=seed * 1013 + 1,
        )
    archive.used_gen_draws += int(out.get("requested_draws", 0))
    archive.register_batch(out.get("valid_unique", []), source="moadafo_init", parent_cid=archive.ref_cid, step=0)

    admet_per_round = max(6, budget.max_admet_calls // (n_iters + 1))
    dock_per_round = max(4, budget.max_dock_calls // (n_iters + 1)) if suite != "S4" else 0
    boltz_per_round = max(2, budget.max_boltz_calls // 3) if suite == "S4" else 0

    for it in range(n_iters + 1):
        if archive.is_time_exceeded():
            break
        # Stage 1: Screen unmeasured graph-passing candidates on ADMET-AI FIRST!
        rem_a = budget.max_admet_calls - archive.used_admet_calls
        if rem_a > 0:
            unm_a = [r for r in archive.eligible_candidates() if r.admet is None]
            unm_a.sort(key=lambda r: (int(r.eval_state.get("graph_pass")), r.rdkit["qed"] - 0.2 * r.rdkit["sa"]), reverse=True)
            take_a = min(admet_per_round if it < n_iters else rem_a, rem_a, len(unm_a))
            if take_a > 0:
                sub_a = [archive.by_cid[archive.smi_to_cid[s]] for s, _ in mmr_select(
                    [(r.smiles, (5.0 if r.eval_state.get("graph_pass") else 0.0) + r.rdkit["qed"] - 0.2 * r.rdkit["sa"]) for r in unm_a[: take_a * 3]],
                    k=take_a, lambda_div=0.30,
                )]
                a_res = admet.predict_batch([r.smiles for r in sub_a])
                archive.used_admet_calls += len(sub_a)
                for r in sub_a:
                    archive.update_admet(r.cid, a_res[r.smiles])
                archive.record_anytime_point(f"moadafo_iter{it}_admet")

        # Stage 2: Evaluate top ADMET-passing / lowest-penalty candidates on 3D Docking or Boltz-2!
        if suite in ("S1", "S2", "S3"):
            rem_d = budget.max_dock_calls - archive.used_dock_calls
            if rem_d > 0:
                unm_d = [r for r in archive.eligible_candidates() if not r.dock_search_attempted and r.admet is not None]
                if not unm_d:
                    unm_d = [r for r in archive.eligible_candidates() if not r.dock_search_attempted]
                unm_d.sort(key=lambda r: -r.eval_state.get("composite_score", -999.0))
                take_d = min(dock_per_round if it < n_iters else rem_d, rem_d, len(unm_d))
                if take_d > 0:
                    sub_d = unm_d[:take_d]
                    d_res = docking.dock_batch(
                        [r.smiles for r in sub_d], task["pocket_id"], task["receptor_pdbqt"], task["center"], exh=budget.dock_search_exh
                    )
                    archive.used_dock_calls += len(sub_d)
                    for r in sub_d:
                        archive.update_vina(r.cid, d_res[r.smiles]["vina"], verified=False)
                    archive.record_anytime_point(f"moadafo_iter{it}_dock")
        elif suite == "S4" and boltz2 is not None and it in (0, 2, n_iters):
            rem_b = budget.max_boltz_calls - archive.used_boltz_calls
            if rem_b > 0:
                unm_b = [r for r in archive.eligible_candidates() if not r.boltz_attempted and r.admet is not None]
                unm_b.sort(key=lambda r: -r.eval_state.get("composite_score", -999.0))
                take_b = min(boltz_per_round, rem_b, len(unm_b))
                if take_b > 0:
                    sub_b = unm_b[:take_b]
                    b_res = boltz2.predict_batch(
                        [r.smiles for r in sub_b], target_id=task["target_id"], sequence=task["sequence"],
                        msa_path=task["msa_path"], pocket_contacts=task["pocket_contacts"],
                        max_distance=float(task.get("max_distance", 6.0)),
                    )
                    archive.used_boltz_calls += len(sub_b)
                    for r in sub_b:
                        archive.update_boltz2(r.cid, b_res[r.smiles])
                    archive.record_anytime_point(f"moadafo_iter{it}_boltz")

        if it == n_iters:
            break
        rem_draws = budget.max_gen_draws - archive.used_gen_draws
        if rem_draws <= 0:
            break

        # Select MMR-diverse elite parents by FULL multi-objective task composite fitness (strict pre-dispatch draw cap!)
        pool = [(r.smiles, float(r.eval_state.get("composite_score", -999.0))) for r in archive.eligible_candidates()]
        if not pool:
            break
        round_budget = max(1, rem_draws // max(n_iters - it, 1))
        top_parents = [s for s, _ in mmr_select(pool, k=min(8, round_budget), lambda_div=0.35)]
        hi = 0.36 - (0.36 - 0.12) * (it / max(n_iters - 1, 1))
        lo = 0.06
        top_parents = top_parents[: min(len(top_parents), round_budget)]
        n_pp = min(round_budget // len(top_parents), 12)
        out = engine.adafo_evolve(
            parents=top_parents, pocket_rec=pocket_rec, target_props=static_props,
            n_per_parent=n_pp, mask_frac_lo=lo, mask_frac_hi=max(lo + 0.04, hi),
            cfg_scale=1.2, seed=seed * 1013 + (it + 2) * 41,
        )
        archive.used_gen_draws += int(out.get("requested_draws", 0))
        archive.register_pairs(out.get("valid_pairs", []), source="moadafo_mut", step=it + 1)

    return _finalize_baseline("mo_adafo", task, archive, docking, admet, boltz2, seed)
