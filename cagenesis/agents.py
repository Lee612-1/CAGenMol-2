"""Agentic controllers for MolDesign-MC: CAGenesis (full + 4 ablations), ReAct+CAGenMol-2, ReAct+DirectSMILES."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .archive import EpisodeArchive
from .cagenmol_engine import CAGenMolEngine
from .chemistry import canonicalize, select_diverse_portfolio
from .config import SUITE_BUDGETS, SuiteBudget
from .contracts import score_nominated_portfolio
from .llm_client import LLMClient
from .oracles import ADMETService, Boltz2Service, DockingService


@dataclass
class AgentConfig:
    method_name: str
    use_generator: bool = True
    enable_state_view: bool = True
    enable_sct: bool = True         # Pillar 1: Failure-Contrast diagnostics + adaptive Fourier target_props
    enable_cp_mic: bool = True      # Pillar 2: Core-Projected Pure LLR + Complementary Scaffold Hopping
    enable_triage: bool = True      # Pillar 3: Native confidence scoring + Pareto/MMR unmeasured triage
    enable_pocket: bool = True      # 3D pocket cross-attention inside CAGenMol-2
    allow_direct_smiles: bool = False  # Only True for ReAct+DirectSMILES


METHOD_CONFIGS: Dict[str, AgentConfig] = {
    "cagenesis": AgentConfig(
        method_name="cagenesis", use_generator=True, enable_state_view=True,
        enable_sct=True, enable_cp_mic=True, enable_triage=True, enable_pocket=True, allow_direct_smiles=False,
    ),
    "cagenesis_no_sct": AgentConfig(
        method_name="cagenesis_no_sct", use_generator=True, enable_state_view=True,
        enable_sct=False, enable_cp_mic=True, enable_triage=True, enable_pocket=True, allow_direct_smiles=False,
    ),
    "cagenesis_random_mask": AgentConfig(
        method_name="cagenesis_random_mask", use_generator=True, enable_state_view=True,
        enable_sct=True, enable_cp_mic=False, enable_triage=True, enable_pocket=True, allow_direct_smiles=False,
    ),
    "cagenesis_no_triage": AgentConfig(
        method_name="cagenesis_no_triage", use_generator=True, enable_state_view=True,
        enable_sct=True, enable_cp_mic=True, enable_triage=False, enable_pocket=True, allow_direct_smiles=False,
    ),
    "cagenesis_no_pocket": AgentConfig(
        method_name="cagenesis_no_pocket", use_generator=True, enable_state_view=True,
        enable_sct=True, enable_cp_mic=True, enable_triage=True, enable_pocket=False, allow_direct_smiles=False,
    ),
    "react_cagenmol": AgentConfig(
        method_name="react_cagenmol", use_generator=True, enable_state_view=False,
        enable_sct=False, enable_cp_mic=False, enable_triage=False, enable_pocket=True, allow_direct_smiles=False,
    ),
    "react_direct": AgentConfig(
        method_name="react_direct", use_generator=False, enable_state_view=False,
        enable_sct=False, enable_cp_mic=False, enable_triage=False, enable_pocket=False, allow_direct_smiles=True,
    ),
}


def _build_tool_schemas(cfg: AgentConfig, suite: str) -> List[Dict[str, Any]]:
    tools: List[Dict[str, Any]] = []
    props_schema = {
        "type": "object",
        "description": "Native CAGenMol-2 continuous Fourier target conditions (subset of logp, mw, qed, sa, mr).",
        "properties": {
            "logp": {"type": "number"},
            "mw": {"type": "number"},
            "qed": {"type": "number"},
            "sa": {"type": "number"},
            "mr": {"type": "number"},
        },
    }

    if cfg.use_generator:
        gen_props: Dict[str, Any] = {
            "num_samples": {"type": "integer", "description": "Number of molecules to generate (48-120; 112-120 waves maximize online-surrogate ADMET triage selectivity without latency!)."},
            "cfg_scale": {"type": "number", "description": "Classifier-free guidance strength (1.2-2.2)."},
            "softmax_temp": {"type": "number", "description": "Sampling temperature (0.7-1.2, default 0.95)."},
        }
        if cfg.enable_sct or cfg.method_name == "react_cagenmol":
            gen_props["target_props"] = props_schema
        tools.append({
            "type": "function",
            "function": {
                "name": "pocket_generate",
                "description": "Generate diverse drug-like molecules conditioned on the 3D protein pocket and optional continuous physicochemical properties via CAGenMol-2 masked diffusion. Automatically computes RDKit descriptors & graph/MedChem checks.",
                "parameters": {"type": "object", "properties": gen_props, "required": ["num_samples"]},
            },
        })

        evolve_props: Dict[str, Any] = {
            "parent_ids": {"type": "array", "items": {"type": "string"}, "description": "Archive candidate IDs (e.g. ['c001', 'c004']) to mutate."},
            "n_per_parent": {"type": "integer", "description": "Mutants per parent (4-16)."},
            "mask_frac_lo": {"type": "number", "description": "Min mask span fraction (0.08-0.30)."},
            "mask_frac_hi": {"type": "number", "description": "Max mask span fraction (0.15-0.45)."},
            "cfg_scale": {"type": "number", "description": "CFG guidance strength (1.0-2.0)."},
        }
        if cfg.enable_sct or cfg.method_name == "react_cagenmol":
            evolve_props["target_props"] = props_schema
        tools.append({
            "type": "function",
            "function": {
                "name": "adafo_evolve",
                "description": "Pocket- and property-conditioned Adaptive Fragment Optimization (AdaFO): masks and refills contiguous SAFE spans around elite parent candidates.",
                "parameters": {"type": "object", "properties": evolve_props, "required": ["parent_ids", "n_per_parent"]},
            },
        })

        if cfg.enable_cp_mic:
            llr_props: Dict[str, Any] = {
                "parent_ids": {"type": "array", "items": {"type": "string"}, "description": "Archive candidate IDs (e.g. ['c001']) to edit surgically."},
                "protect_core_mode": {"type": "string", "enum": ["murcko", "smarts", "both", "none"], "description": "Hard core-mask protection mode: blocks Pure LLR from editing protected core atoms."},
                "n_windows": {"type": "integer", "description": "Top separated high-LLR non-core edit windows per parent (1-5)."},
                "n_refills_per_window": {"type": "integer", "description": "Refills per window (2-6)."},
                "cfg_scale": {"type": "number"},
            }
            if cfg.enable_sct:
                llr_props["target_props"] = props_schema
            tools.append({
                "type": "function",
                "function": {
                    "name": "cp_llr_edit",
                    "description": "Core-Projected Single-Pass Pure LLR Saliency Editing: locates the non-core tokens most conflicting with target_props and pocket in one B=2 pass and refills them while preserving the protected core scaffold/SMARTS.",
                    "parameters": {"type": "object", "properties": llr_props, "required": ["parent_ids", "protect_core_mode"]},
                },
            })

            hop_props: Dict[str, Any] = {
                "parent_ids": {"type": "array", "items": {"type": "string"}, "description": "Reference/parent candidate IDs whose Murcko scaffold should be replaced while keeping peripheral pharmacophores."},
                "n_per_parent": {"type": "integer", "description": "Scaffold-hopped proposals per parent (8-24)."},
                "cfg_scale": {"type": "number"},
            }
            if cfg.enable_sct:
                hop_props["target_props"] = props_schema
            tools.append({
                "type": "function",
                "function": {
                    "name": "scaffold_hop",
                    "description": "Complementary Murcko-Masking Scaffold Hopping: masks the Bemis-Murcko core scaffold tokens in SAFE while anchoring peripheral groups, letting CAGenMol-2 infill novel bioisosteric cores inside the 3D pocket.",
                    "parameters": {"type": "object", "properties": hop_props, "required": ["parent_ids", "n_per_parent"]},
                },
            })

    if cfg.allow_direct_smiles:
        tools.append({
            "type": "function",
            "function": {
                "name": "propose_smiles",
                "description": "Propose a batch of novel or edited SMILES strings directly (up to 24 per call). Automatically computes exact RDKit descriptors, scaffolds, similarity, and MedChem checks.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "smiles_list": {"type": "array", "items": {"type": "string"}, "description": "List of valid drug-like SMILES strings."},
                    },
                    "required": ["smiles_list"],
                },
            },
        })

    # Shared scientific evaluation oracles
    tools.append({
        "type": "function",
        "function": {
            "name": "evaluate_admet",
            "description": "Run ADMET-AI on selected archive candidate IDs (up to 36 graph-passing candidates per batch — fast, <0.5s!) to measure hERG, DILI, Solubility, BBB, CYP, Caco2, Clearance, etc.",
            "parameters": {
                "type": "object",
                "properties": {
                    "candidate_ids": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["candidate_ids"],
            },
        },
    })

    if suite in ("S1", "S2", "S3"):
        tools.append({
            "type": "function",
            "function": {
                "name": "dock_candidates",
                "description": "Dock selected archive candidate IDs (up to 24 per batch in parallel) into the 3D target protein pocket using QuickVina 2 (returns binding affinity in kcal/mol; lower/more negative is stronger).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "candidate_ids": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["candidate_ids"],
                },
            },
        })
    elif suite == "S4":
        tools.append({
            "type": "function",
            "function": {
                "name": "evaluate_boltz2",
                "description": "Run high-fidelity Boltz-2 3D co-folding and binding affinity prediction on 1-3 top candidate IDs (returns affinity_pred_value = log10(IC50/uM), lower is stronger). Budget is very scarce — pre-screen with RDKit and ADMET-AI first!",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "candidate_ids": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["candidate_ids"],
                },
            },
        })

    tools.append({
        "type": "function",
        "function": {
            "name": "finish",
            "description": "Explicitly nominate your final verified candidate ID(s) (up to portfolio_k diverse passing candidates) and terminate search for strict terminal verification.",
            "parameters": {
                "type": "object",
                "properties": {
                    "candidate_ids": {"type": "array", "items": {"type": "string"}, "description": "Ordered list of up to K verified candidate IDs."},
                    "rationale": {"type": "string"},
                },
                "required": ["candidate_ids"],
            },
        },
    })
    return tools


def _build_system_prompt(cfg: AgentConfig, task: Dict[str, Any], budget: SuiteBudget) -> str:
    k_req = budget.portfolio_k
    s_req = int(task.get("series_success_k", k_req))
    early_stop_rule = (
        f"IMPORTANT STOPPING RULE: Series success requires >= {s_req} diverse passing hits (and up to K={k_req} maximizes diverse yield). "
        f"Do NOT call finish() early while you have fewer than {k_req} verified diverse passing hits AND still have remaining LLM turns + oracle budget! "
        f"Keep iterating until you fill the portfolio (or have <=1 turn left), then ALWAYS call finish(candidate_ids=[...]) with up to {k_req} non-empty verified passing (or highest-scoring near-passing) archive IDs."
    )
    if cfg.method_name == "react_direct":
        return (
            "You are an expert medicinal chemist agent solving a multi-constraint molecular design task. "
            "Use propose_smiles to propose batches of diverse, synthetically accessible, MedChem-clean drug-like SMILES "
            "(12-24 per call), then screen the best graph-passing candidates in full batches with evaluate_admet and "
            f"{'evaluate_boltz2' if task['suite']=='S4' else 'dock_candidates'}. "
            "Every hard constraint must be satisfied jointly. " + early_stop_rule
        )
    if cfg.method_name == "react_cagenmol":
        return (
            "You are a scientific molecular design agent equipped with the CAGenMol-2 molecular generator and external oracles. "
            "Use pocket_generate (48-80 samples) and adafo_evolve to generate and optimize candidates, evaluate promising candidates in full batches with "
            f"evaluate_admet and {'evaluate_boltz2' if task['suite']=='S4' else 'dock_candidates'}. "
            "You may call multiple tools in one turn or iterate step-by-step. " + early_stop_rule
        )

    # Full CAGenesis (and its controlled ablations)
    principles = [
        "You are CAGenesis, a state-grounded inference-time controller steering the frozen CAGenMol-2 masked molecular diffusion model.",
        f"Goal: deliver up to {k_req} verified diverse candidate ID(s) satisfying EVERY predicate in the immutable Hard Contract.",
        "EFFICIENCY RULE: Maximize triage selectivity by generating substantial candidate pools (pocket_generate 112-120 on S1/S3 -> ~70 graph-passing molecules per wave!) BEFORE spending ADMET calls, then batch-screen ONLY the top 24-32 triaged candidates (~top 30% of pool!) on ADMET and dock the top 14-20 ADMET-clean scaffolds!",
    ]
    if cfg.enable_sct:
        principles.append(
            "1. JOINT SURROGATE CONDITION TRANSLATION (SCT): CAGenMol-2 natively controls 5 continuous Fourier slots (logp, mw, qed, sa, mr) "
            "plus 3D pocket geometry. Read [FAILURE-CONTRAST DIAGNOSTICS] carefully! Translate external ADMET + binding bottlenecks into JOINT target_props:\n"
            "   - Crucial 3D+ADMET trade-off: Lowering logp (e.g. 1.4-2.4) reduces hERG/DILI/CYP3A4 and boosts Solubility, BUT shrinking MW below 320 kills 3D Vina affinity! "
            "Therefore, when Vina is active AND ADMET fails, steer to LOWER logp (1.4-2.4) WHILE KEEPING/RAISING MW (360-430) & MR (98-115) — this forces CAGenMol-2 toward polar, sp3-rich, pocket-filling scaffolds!\n"
            "   - For CNS/BBB tasks, balance moderate logp (2.0-3.0) with MW 340-410 & high QED (0.78)."
        )
    if cfg.enable_cp_mic:
        principles.append(
            "2. OPERATOR DISPATCH (CP-MIC): Choose the right CAGenMol-2 masked-inference operator for the task:\n"
            "   - S1 (Hit Series): Use 3-4 high-selectivity waves across your 480 gen_draws: Wave 1 pocket_generate(num_samples=120) with balanced SCT target_props (MW 335-385, logP 1.3-2.3, QED 0.78-0.84, SA 2.6-3.0; for CNS_Safe keep logP 1.8-2.6) -> screen top 28 from [TRIAGED UNMEASURED FOR ADMET] -> dock top 16 ADMET-clean; Wave 2-3 pocket_generate(num_samples=120) anchored at SCT + [VERIFIED-HIT 5D SWEET SPOT] -> screen top 32 (guided by the 8D online surrogate!) -> dock top 16-20; finish with pocket_generate/adafo_evolve on [TOP UNSOLVED-SCAFFOLD NEAR-FEASIBLE PARENTS]!\n"
            "   - S2 (Core-Preserving Lead Rescue): Use cp_llr_edit(protect_core_mode='murcko') with strong SCT target_props (push logp down 1.0-2.0 units below x0 for hERG/DILI/Sol!). Start Round 1-2 with cfg_scale=1.45 (high core-intact validity), then escalate cfg_scale=1.80 if ADMET still fails! Chain 3-4 diverse ADMET-improving parents per turn (n_windows=4, n_refills_per_window=6) from [TOP NEAR-FEASIBLE PARENTS] (or [NEAR-GRAPH-PASS CORE-INTACT PARENTS] if QED/MW is off), batch-screen 16-24 triaged children on ADMET per hop so the full 64 ADMET budget is actively explored, and dock every ADMET-clean candidate immediately!\n"
            "   - S4 (Boltz-2 Core-Preserving Lead Opt): cp_llr_edit automatically prioritizes repairing any MedChem reactive alert on x0 and adds core dot-attachment under 'both' mode. For binding_priority start with protect_core_mode='both' (keeping/slightly raising MW & MR while protecting Sol_prot) then relax to 'smarts' if affinity plateaus; for solubility_priority use protect_core_mode='smarts' (and gentle adafo_evolve mask_frac_lo=0.10, mask_frac_hi=0.22) so lipophilic rings outside the SMARTS warhead become soluble heterocycles. Spend Boltz-2 calls in 3 sequential rounds of 2, always chaining cp_llr_edit off your BEST Boltz-2 improver from [TOP NEAR-FEASIBLE PARENTS]!\n"
            "   - S3 (Scaffold Hopping): Combine scaffold_hop(n_per_parent=24) on x0 + high-selectivity waves of SCT-steered pocket_generate(num_samples=112-120, anchored at [VERIFIED-HIT 5D SWEET SPOT] once >=1 hit exists!) so Q_ADMET selects top novel generic Murcko scaffolds (Tanimoto<=0.40) and Q_3D docks the strongest polycyclic binders."
        )
    if cfg.enable_triage:
        principles.append(
            "3. CONFIDENCE-GATED ONLINE SURROGATE TRIAGE: Never waste docking/Boltz-2 calls on 2D-invalid, duplicate-scaffold, or multi-ADMET-failing molecules! "
            "Batch-screen [TRIAGED UNMEASURED FOR ADMET] (ranked by native confidence, online archive-surrogate p_ok, portfolio-exclusion, and MMR — all 20-32 at once!), then dock [TRIAGED UNMEASURED FOR DOCKING]. "
            "For S4 (ONLY 6 Boltz-2 calls!), ALWAYS verify core + similarity + ADMET-AI BEFORE spending a Boltz-2 call; spend Boltz-2 calls in 3 sequential rounds of 2 (eval 2 -> chain cp_llr_edit on the best Boltz-2 improver -> eval 2 -> chain -> eval 2) so partial binding gains compound past the threshold, and use remaining Boltz-2 calls on top ADMET-clean candidates before finishing!"
        )
    principles.append(
        f"4. EXPLICIT VERIFIED NOMINATION: Terminal verification redocks nominated molecules at exh=8, so prefer candidates with >=0.2 kcal/mol binding margin when available. "
        + early_stop_rule
    )
    return "\n".join(principles)


def run_agent_episode(
    cfg: AgentConfig,
    task: Dict[str, Any],
    pocket_rec: Optional[Dict[str, Any]],
    llm: LLMClient,
    engine: Optional[CAGenMolEngine],
    docking: DockingService,
    admet: ADMETService,
    boltz2: Optional[Boltz2Service],
    seed: int = 0,
) -> Dict[str, Any]:
    """Execute one complete, budgeted, audited agent episode and perform strict terminal verification."""
    suite = task["suite"]
    budget = SUITE_BUDGETS[suite]
    archive = EpisodeArchive(task, budget)
    tools = _build_tool_schemas(cfg, suite)
    sys_prompt = _build_system_prompt(cfg, task, budget)

    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": archive.format_contract_specification() + "\n\nBegin designing and verifying candidates."},
    ]

    llm_logs: List[Dict[str, Any]] = []
    tool_logs: List[Dict[str, Any]] = []
    nominated_cids: Optional[List[str]] = None
    termination_reason = "budget_exhausted"
    call_counter = 0

    def _exec_tool(name: str, args: Dict[str, Any], step: int) -> Dict[str, Any]:
        nonlocal nominated_cids, call_counter
        call_counter += 1
        rem = archive.remaining_budget()

        if name == "finish":
            raw_ids = args.get("candidate_ids") or []
            valid_ids = [cid for cid in raw_ids if cid in archive.by_cid and archive.by_cid[cid].source != "reference"]
            if not valid_ids:
                return {"accepted": False, "error": "No valid non-reference candidate_ids found in archive. Nominate valid IDs (e.g. c002)."}
            # Anti-premature-exit guard for CAGenesis when portfolio is incomplete and substantial budget/turns remain
            if cfg.enable_state_view and rem["llm_turns_left"] >= 2:
                cur_port = archive.current_verified_portfolio()
                if suite == "S4" and len(cur_port) == 0 and rem["boltz_calls_left"] >= 2:
                    q_bz = archive.triage_unmeasured_candidates("boltz2", top_n=4, use_confidence=cfg.enable_triage)
                    if q_bz:
                        return {
                            "accepted": False,
                            "error": (
                                f"Premature finish rejected: 0 verified hits so far, {rem['boltz_calls_left']} Boltz-2 calls left, "
                                f"and {len(q_bz)} ADMET-clean candidates ready ({[r.cid for r in q_bz]}). "
                                "Call evaluate_boltz2 before finishing!"
                            ),
                        }
                elif suite == "S2" and len(cur_port) == 0 and rem["admet_calls_left"] >= 8 and rem["gen_draws_left"] >= 24:
                    return {
                        "accepted": False,
                        "error": (
                            f"Premature finish rejected: 0 verified passing rescues so far while {rem['llm_turns_left']} turns, "
                            f"{rem['admet_calls_left']} ADMET, and {rem['dock_calls_left']} docking calls remain. "
                            "Chain cp_llr_edit on [TOP NEAR-FEASIBLE PARENTS] and screen before finishing!"
                        ),
                    }
                elif suite in ("S1", "S3") and len(cur_port) < budget.portfolio_k and rem["dock_calls_left"] >= 10 and rem["admet_calls_left"] >= 12 and rem["gen_draws_left"] >= 32:
                    return {
                        "accepted": False,
                        "error": (
                            f"Premature finish rejected: portfolio has only {len(cur_port)}/{budget.portfolio_k} diverse verified hits "
                            f"while {rem['llm_turns_left']} turns, {rem['admet_calls_left']} ADMET, and {rem['dock_calls_left']} docking calls remain. "
                            "Keep generating/screening distinct scaffolds until portfolio is full or budget/turns run low!"
                        ),
                    }
                elif suite in ("S1", "S3") and len(cur_port) >= budget.portfolio_k and rem["dock_calls_left"] >= 8 and rem["llm_turns_left"] >= 3:
                    # Guard against finishing with borderline exh=4 hits (<0.20 kcal/mol margin) when cheap backup docking remains!
                    borderline = [
                        r.cid for r in cur_port
                        if any(x["id"] == "Vina" and x.get("margin") is not None and float(x["margin"]) < 0.20 for x in r.eval_state.get("predicates", []))
                    ]
                    q_bk = archive.triage_unmeasured_candidates("dock", top_n=8, use_confidence=cfg.enable_triage) if borderline else []
                    if borderline and q_bk:
                        return {
                            "accepted": False,
                            "error": (
                                f"Borderline exh=4 margin (<0.20 kcal/mol) on {borderline} while {rem['dock_calls_left']} dock calls remain! "
                                f"Dock backup ADMET-clean distinct scaffolds ({[r.cid for r in q_bk[:6]]}) so terminal exh=8 verification stays safe."
                            ),
                        }
            nominated_cids = valid_ids[: budget.portfolio_k]
            return {"accepted": True, "nominated_ids": nominated_cids, "count": len(nominated_cids)}

        if name == "propose_smiles":
            if not cfg.allow_direct_smiles:
                return {"error": "propose_smiles is disabled in this arm."}
            smis = args.get("smiles_list") or []
            if rem["gen_draws_left"] <= 0:
                return {"error": "gen_draws budget exhausted."}
            smis = [str(s) for s in smis[: min(24, rem["gen_draws_left"])]]
            archive.used_gen_draws += len(smis)
            recs = archive.register_batch(smis, source="direct_smiles", parent_cid=None, step=step)
            graph_ok = [r for r in recs if r.eval_state.get("graph_pass")]
            return {
                "proposed": len(smis),
                "valid_unique": len(recs),
                "graph_passing": len(graph_ok),
                "candidates": [
                    {
                        "cid": r.cid, "smiles": r.smiles, "graph_pass": r.eval_state["graph_pass"],
                        "logp": round(r.rdkit["logp"], 2), "mw": round(r.rdkit["mw"], 1),
                        "qed": round(r.rdkit["qed"], 2), "sa": round(r.rdkit["sa"], 2),
                        "scaf": r.rdkit["murcko_scaffold"][:32],
                        "failed_2d": [p["id"] for p in r.eval_state["predicates"] if p["status"] == "fail"],
                    }
                    for r in (graph_ok[:12] if graph_ok else recs[:10])
                ],
                "remaining_budget": archive.remaining_budget(),
            }

        if name in ("pocket_generate", "adafo_evolve", "cp_llr_edit", "scaffold_hop"):
            if not cfg.use_generator or engine is None:
                return {"error": f"Generator operator `{name}` is disabled in this arm."}
            if name in ("cp_llr_edit", "scaffold_hop") and not cfg.enable_cp_mic:
                return {"error": f"Operator `{name}` is disabled when CP-MIC is off."}
            if rem["gen_draws_left"] <= 0:
                return {"error": "gen_draws budget exhausted."}
            # Determine target_props according to SCT toggle!
            if cfg.enable_sct or cfg.method_name == "react_cagenmol":
                t_props = args.get("target_props") or {}
            else:
                # No-SCT ablation: static fixed prefix (no closed-loop translation!)
                t_props = {"qed": 0.70, "sa": 2.50}

            if t_props:
                archive.current_target_props = dict(t_props)
                archive.steering_history.append({
                    "step": step, "operator": name, "target_props": dict(t_props),
                    "cfg_scale": float(args.get("cfg_scale", 1.3)),
                })

            op_seed = seed * 10007 + step * 97 + call_counter
            draws_avail = int(rem["gen_draws_left"])
            if name == "pocket_generate":
                cap_n = 120 if cfg.enable_state_view else 80
                n_req = min(int(args.get("num_samples", 120 if cfg.enable_state_view else 64)), draws_avail, cap_n)
                out = engine.pocket_generate(
                    pocket_rec=pocket_rec, target_props=t_props, num_samples=n_req,
                    cfg_scale=float(args.get("cfg_scale", 1.5)),
                    softmax_temp=float(args.get("softmax_temp", 0.95)),
                    use_pocket=cfg.enable_pocket, seed=op_seed,
                )
            elif name == "adafo_evolve":
                pids = [cid for cid in (args.get("parent_ids") or []) if cid in archive.by_cid][:6]
                if not pids:
                    return {"error": "No valid parent_ids in archive."}
                # Strictly enforce len(pids) * n_pp <= draws_avail (zero overshoot!)
                pids = pids[: min(len(pids), draws_avail)]
                n_pp = min(int(args.get("n_per_parent", 12)), draws_avail // len(pids), 20)
                out = engine.adafo_evolve(
                    parents=[archive.by_cid[c].smiles for c in pids],
                    pocket_rec=pocket_rec, target_props=t_props, n_per_parent=n_pp,
                    mask_frac_lo=float(args.get("mask_frac_lo", 0.12)),
                    mask_frac_hi=float(args.get("mask_frac_hi", 0.36)),
                    cfg_scale=float(args.get("cfg_scale", 1.4)),
                    use_pocket=cfg.enable_pocket, seed=op_seed,
                )
            elif name == "cp_llr_edit":
                pids = [cid for cid in (args.get("parent_ids") or []) if cid in archive.by_cid][:4]
                if not pids:
                    return {"error": "No valid parent_ids in archive."}
                pids = pids[: min(len(pids), draws_avail)]
                max_per_p = draws_avail // len(pids)
                n_w = min(int(args.get("n_windows", 4)), 5, max_per_p)
                n_rw = min(int(args.get("n_refills_per_window", 6)), max_per_p // max(n_w, 1), 8)
                # Ensure target_props has at least one property for Pure LLR contrast!
                llr_props = dict(t_props) if t_props else {"qed": 0.75, "logp": 2.2}
                # Adaptive CFG escalation on S2: preserve v2.1's high-validity 1.45 early (<30 ADMET calls),
                # then escalate to 1.80 + acyclic dot-attachment when extreme leads still have 0 hits!
                s2_default_cfg = 1.80 if (suite == "S2" and archive.used_admet_calls >= 30 and len(archive.current_verified_portfolio()) == 0) else (1.45 if suite == "S2" else 1.65)
                cfg_req = float(args.get("cfg_scale", s2_default_cfg))
                if suite == "S2" and archive.used_admet_calls >= 32 and len(archive.current_verified_portfolio()) == 0:
                    cfg_req = max(cfg_req, 1.78)
                out = engine.cp_llr_edit(
                    parents=[archive.by_cid[c].smiles for c in pids],
                    target_props=llr_props, pocket_rec=pocket_rec,
                    protect_core_mode=str(args.get("protect_core_mode", "murcko")),
                    core_smarts=task.get("core_smarts"),
                    n_windows=n_w, n_refills_per_window=n_rw,
                    cfg_scale=cfg_req,
                    softmax_temp=1.05 if suite == "S4" else 1.02,
                    randomness=2.10 if suite == "S4" else 1.85,
                    use_pocket=cfg.enable_pocket, seed=op_seed,
                    max_total_draws=draws_avail,
                )
            else:  # scaffold_hop
                pids = [cid for cid in (args.get("parent_ids") or []) if cid in archive.by_cid][:4]
                if not pids:
                    return {"error": "No valid parent_ids in archive."}
                pids = pids[: min(len(pids), draws_avail)]
                n_pp = min(int(args.get("n_per_parent", 16)), draws_avail // len(pids), 24)
                out = engine.scaffold_hop(
                    parents=[archive.by_cid[c].smiles for c in pids],
                    pocket_rec=pocket_rec, target_props=t_props, n_per_parent=n_pp,
                    cfg_scale=float(args.get("cfg_scale", 1.5)),
                    use_pocket=cfg.enable_pocket, seed=op_seed,
                )

            archive.used_gen_draws += int(out.get("requested_draws", 0))
            valid_smis = out.get("valid_unique", [])
            # Millisecond native confidence readout when triage is enabled
            nat_preds = engine.predict_native(valid_smis) if (cfg.enable_triage and valid_smis) else None
            if "valid_pairs" in out:
                recs = archive.register_pairs(out["valid_pairs"], source=name, step=step, native_preds=nat_preds)
            else:
                recs = archive.register_batch(valid_smis, source=name, parent_cid=None, step=step, native_preds=nat_preds)
            graph_ok = [r for r in recs if r.eval_state.get("graph_pass")]
            # Rank returned preview candidates using the same triage ordering (native confidence + online surrogate + diversity)
            if cfg.enable_triage and graph_ok:
                tri_order = {r.cid: idx for idx, r in enumerate(archive.triage_unmeasured_candidates("admet", top_n=48, use_confidence=True))}
                shown = sorted(graph_ok, key=lambda r: (tri_order.get(r.cid, 999), -(r.native_pred["mean_conf"] if r.native_pred else 0.5)))[:16]
            else:
                has_vina_g = any(p["type"] == "vina" for p in task["predicates"])
                def _show_key(r):
                    sc = r.native_pred["mean_conf"] if r.native_pred else r.rdkit["qed"]
                    if has_vina_g:
                        sc -= 0.25 * min(abs(r.rdkit["mw"] - 375.0) / 100.0, 2.0)
                    return -sc
                shown = sorted(graph_ok, key=_show_key)[:16] if graph_ok else recs[:6]
            resp = {
                "operator": name,
                "draws_used": out.get("requested_draws", 0),
                "valid_unique": len(recs),
                "graph_passing": len(graph_ok),
                "target_props_applied": out.get("target_props", {}),
                "top_candidates": [
                    {
                        "cid": r.cid, "graph_pass": r.eval_state["graph_pass"],
                        "logp": round(r.rdkit["logp"], 2), "mw": round(r.rdkit["mw"], 1),
                        "qed": round(r.rdkit["qed"], 2), "sa": round(r.rdkit["sa"], 2),
                        "conf": r.native_pred["mean_conf"] if r.native_pred else None,
                        "failed_2d": [p["id"] for p in r.eval_state["predicates"] if p["status"] == "fail"],
                    }
                    for r in shown
                ],
                "remaining_budget": archive.remaining_budget(),
            }
            if "diagnostics" in out:
                resp["saliency_summary"] = out["diagnostics"][:2]
            return resp

        if name == "evaluate_admet":
            raw_ids = [cid for cid in (args.get("candidate_ids") or []) if cid in archive.by_cid]
            if not raw_ids:
                return {"error": "No valid candidate_ids."}
            new_ids = [cid for cid in dict.fromkeys(raw_ids) if archive.by_cid[cid].admet is None][:36]
            if len(new_ids) > rem["admet_calls_left"]:
                new_ids = new_ids[: rem["admet_calls_left"]]
            if new_ids:
                smis = [archive.by_cid[c].smiles for c in new_ids]
                preds = admet.predict_batch(smis)
                archive.used_admet_calls += len(new_ids)
                for c in new_ids:
                    archive.update_admet(c, preds[archive.by_cid[c].smiles])
                archive.record_anytime_point(f"admet_{len(new_ids)}")
            # Return concise per-candidate ADMET summary on task-relevant endpoints
            rel_keys = [p["name"] for p in task["predicates"] if p["type"] == "admet"]
            rows = []
            for c in dict.fromkeys(raw_ids):
                r = archive.by_cid[c]
                if r.admet is None:
                    continue
                rows.append({
                    "cid": c,
                    "all_pass": r.eval_state["all_pass"],
                    "admet": {k: round(r.admet[k], 3) for k in rel_keys if k in r.admet},
                    "failed": [p["id"] for p in r.eval_state["predicates"] if p["status"] == "fail"],
                    "unknown": [p["id"] for p in r.eval_state["predicates"] if p["status"] == "unknown"],
                })
            return {"newly_evaluated": len(new_ids), "results": rows, "remaining_budget": archive.remaining_budget()}

        if name == "dock_candidates":
            if suite not in ("S1", "S2", "S3"):
                return {"error": "dock_candidates is only for suites S1-S3."}
            raw_ids = [cid for cid in (args.get("candidate_ids") or []) if cid in archive.by_cid]
            if not raw_ids:
                return {"error": "No valid candidate_ids."}
            new_ids = [cid for cid in dict.fromkeys(raw_ids) if not archive.by_cid[cid].dock_search_attempted][:24]
            if len(new_ids) > rem["dock_calls_left"]:
                new_ids = new_ids[: rem["dock_calls_left"]]
            if new_ids:
                smis = [archive.by_cid[c].smiles for c in new_ids]
                d_res = docking.dock_batch(
                    smis, task["pocket_id"], task["receptor_pdbqt"], task["center"], exh=budget.dock_search_exh
                )
                archive.used_dock_calls += len(new_ids)
                for c in new_ids:
                    archive.update_vina(c, d_res[archive.by_cid[c].smiles]["vina"], verified=False)
                archive.record_anytime_point(f"dock_{len(new_ids)}")
            rows = []
            for c in dict.fromkeys(raw_ids):
                r = archive.by_cid[c]
                rows.append({
                    "cid": c,
                    "vina_kcal_mol": r.vina_search,
                    "all_pass": r.eval_state["all_pass"],
                    "failed": [p["id"] for p in r.eval_state["predicates"] if p["status"] == "fail"],
                    "unknown": [p["id"] for p in r.eval_state["predicates"] if p["status"] == "unknown"],
                })
            rows.sort(key=lambda x: (x["vina_kcal_mol"] if x["vina_kcal_mol"] is not None else 99.0))
            return {"newly_docked": len(new_ids), "results": rows, "remaining_budget": archive.remaining_budget()}

        if name == "evaluate_boltz2":
            if suite != "S4" or boltz2 is None:
                return {"error": "evaluate_boltz2 is only for suite S4."}
            raw_ids = [cid for cid in (args.get("candidate_ids") or []) if cid in archive.by_cid]
            if not raw_ids:
                return {"error": "No valid candidate_ids."}
            new_ids = [cid for cid in dict.fromkeys(raw_ids) if not archive.by_cid[cid].boltz_attempted]
            if len(new_ids) > rem["boltz_calls_left"]:
                new_ids = new_ids[: rem["boltz_calls_left"]]
            if new_ids:
                smis = [archive.by_cid[c].smiles for c in new_ids]
                b_res = boltz2.predict_batch(
                    smis, target_id=task["target_id"], sequence=task["sequence"],
                    msa_path=task["msa_path"], pocket_contacts=task["pocket_contacts"],
                    max_distance=float(task.get("max_distance", 6.0)),
                )
                archive.used_boltz_calls += len(new_ids)
                for c in new_ids:
                    archive.update_boltz2(c, b_res[archive.by_cid[c].smiles])
                archive.record_anytime_point(f"boltz2_{len(new_ids)}")
            rows = []
            for c in dict.fromkeys(raw_ids):
                r = archive.by_cid[c]
                b = r.boltz2 or {}
                rows.append({
                    "cid": c,
                    "status": b.get("status"),
                    "affinity_pred_value": b.get("affinity_pred_value"),
                    "affinity_probability_binary": b.get("affinity_probability_binary"),
                    "all_pass": r.eval_state["all_pass"],
                    "failed": [p["id"] for p in r.eval_state["predicates"] if p["status"] == "fail"],
                })
            return {"newly_evaluated": len(new_ids), "results": rows, "remaining_budget": archive.remaining_budget()}

        return {"error": f"Unknown tool: {name}"}

    # ---- Main Agent Decision Loop -------------------------------------------
    for step in range(1, budget.max_llm_turns + 1):
        if archive.is_time_exceeded():
            termination_reason = "wall_timeout"
            break

        # Build step-injected context (state view h_t for CAGenesis; minimal final-turn notice uniformly for ALL arms!)
        turns_left = budget.max_llm_turns - archive.used_llm_turns
        rem_now = archive.remaining_budget()
        step_notes: List[str] = []
        if cfg.enable_state_view:
            step_notes.append(archive.format_state_view(enable_sct=cfg.enable_sct, enable_triage=cfg.enable_triage))
        if turns_left == 1 or rem_now["wall_seconds_left"] <= 120.0:
            step_notes.append(
                f"FINAL TURN / LOW-TIME WARNING: Call finish(candidate_ids=[...]) right now "
                f"with your best up to {budget.portfolio_k} verified diverse archive candidate ID(s)!"
            )

        # Keep conversation context bounded while injecting fresh h_t cleanly
        call_messages = list(messages)
        if step_notes:
            call_messages.append({"role": "user", "content": "\n\n".join(step_notes)})

        archive.used_llm_turns += 1
        resp = llm.chat(call_messages, tools=tools, max_tokens=1600)
        llm_logs.append({
            "step": step,
            "ok": resp["ok"],
            "requested_model": resp.get("requested_model"),
            "returned_model": resp.get("returned_model"),
            "seconds": resp.get("seconds"),
            "usage": resp.get("usage"),
            "finish_reason": resp.get("finish_reason"),
            "error": resp.get("error"),
        })
        if not resp["ok"]:
            termination_reason = f"llm_error:{resp.get('error','')[:120]}"
            break

        msg = resp["message"]
        tool_calls = msg.get("tool_calls") or []
        assistant_entry: Dict[str, Any] = {"role": "assistant", "content": msg.get("content") or ""}
        if tool_calls:
            assistant_entry["tool_calls"] = tool_calls
        messages.append(assistant_entry)

        if not tool_calls:
            # Uniform gentle continuation if turns remain (identical across all arms — never unfairly drop ReAct!)
            if archive.used_llm_turns < budget.max_llm_turns:
                messages.append({
                    "role": "user",
                    "content": "Continue using tools to generate/evaluate candidates, or call finish(candidate_ids=[...]) when ready.",
                })
                continue
            termination_reason = "no_tool_exit"
            break

        for tc in tool_calls:
            fn = tc["function"]["name"]
            raw_arg = tc["function"].get("arguments") or "{}"
            try:
                parsed_arg = json.loads(raw_arg) if isinstance(raw_arg, str) else dict(raw_arg)
            except json.JSONDecodeError:
                parsed_arg = {}
            t_t0 = time.monotonic()
            tool_out = _exec_tool(fn, parsed_arg, step)
            tool_logs.append({
                "step": step, "tool": fn, "args": parsed_arg,
                "seconds": round(time.monotonic() - t_t0, 3),
                "summary": {k: v for k, v in tool_out.items() if k != "saliency_summary"},
            })
            messages.append({
                "role": "tool",
                "tool_call_id": tc["id"],
                "content": json.dumps(tool_out, ensure_ascii=False),
            })
            if nominated_cids is not None:
                termination_reason = "explicit_finish"
                break
        if nominated_cids is not None:
            break

    # ---- Strict Terminal Verification (exh=8 Redocking / Missing ADMET / Boltz-2) ----
    # Record search_wall_seconds BEFORE terminal verification & diagnostic fallback scoring!
    search_wall_seconds = round(time.monotonic() - archive.start_time, 2)
    explicit_nominated = nominated_cids is not None and len(nominated_cids) > 0
    nom_smiles = [archive.by_cid[c].smiles for c in nominated_cids] if explicit_nominated else []

    admet_verify: Dict[str, Dict[str, float]] = {}
    vina_verify: Dict[str, Optional[float]] = {}
    boltz_verify: Dict[str, Dict[str, Any]] = {}
    term_admet_calls = 0
    term_dock_calls = 0
    term_boltz_calls = 0

    if nom_smiles:
        need_admet = [s for s in nom_smiles if archive.by_cid[archive.smi_to_cid[s]].admet is None]
        if need_admet:
            a_new = admet.predict_batch(need_admet)
            term_admet_calls += len(need_admet)
            for s in need_admet:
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
            # Explicit terminal verification budget B_term = 1 Boltz-2 call if unmeasured (logged in terminal_costs!)
            need_bz = [s for s in nom_smiles[:1] if not archive.by_cid[archive.smi_to_cid[s]].boltz_attempted]
            if need_bz:
                b_new = boltz2.predict_batch(
                    need_bz, target_id=task["target_id"], sequence=task["sequence"],
                    msa_path=task["msa_path"], pocket_contacts=task["pocket_contacts"],
                    max_distance=float(task.get("max_distance", 6.0)),
                )
                term_boltz_calls += len(need_bz)
                for s in need_bz:
                    archive.update_boltz2(archive.smi_to_cid[s], b_new[s])
            for s in nom_smiles:
                r = archive.by_cid[archive.smi_to_cid[s]]
                if r.boltz2 is not None:
                    boltz_verify[s] = r.boltz2

    primary_wall_seconds = round(time.monotonic() - archive.start_time, 2)
    primary_score = score_nominated_portfolio(task, nom_smiles, admet_verify, vina_verify, boltz_verify)

    # Separate post-hoc archive-best diagnostic (NOT included in primary_wall_seconds or terminal_costs!)
    fallback_cands = archive.current_verified_portfolio()
    if len(fallback_cands) < budget.portfolio_k:
        rest = sorted(
            [r for r in archive.eligible_candidates() if r.cid not in {x.cid for x in fallback_cands}],
            key=lambda r: -r.eval_state.get("composite_score", -999.0),
        )
        fallback_cands = (fallback_cands + rest)[: budget.portfolio_k]
    fallback_smiles = [r.smiles for r in fallback_cands]
    extra_fb = [s for s in fallback_smiles if s not in nom_smiles]
    if extra_fb:
        need_a_fb = [s for s in extra_fb if archive.by_cid[archive.smi_to_cid[s]].admet is None]
        if need_a_fb:
            a_fb = admet.predict_batch(need_a_fb)
            for s in need_a_fb:
                admet_verify[s] = a_fb[s]
        for s in extra_fb:
            r = archive.by_cid[archive.smi_to_cid[s]]
            if s not in admet_verify and r.admet is not None:
                admet_verify[s] = r.admet
        if suite in ("S1", "S2", "S3"):
            d_fb = docking.dock_batch(
                extra_fb, task["pocket_id"], task["receptor_pdbqt"], task["center"], exh=budget.dock_verify_exh
            )
            for s in extra_fb:
                vina_verify[s] = d_fb[s]["vina"]
        elif suite == "S4":
            for s in extra_fb:
                r = archive.by_cid[archive.smi_to_cid[s]]
                if r.boltz2 is not None:
                    boltz_verify[s] = r.boltz2
    fallback_score = score_nominated_portfolio(task, fallback_smiles, admet_verify, vina_verify, boltz_verify)

    tot_prompt_tok = sum((x["usage"].get("prompt_tokens") or 0) for x in llm_logs)
    tot_comp_tok = sum((x["usage"].get("completion_tokens") or 0) for x in llm_logs)
    tot_tokens = sum((x["usage"].get("total_tokens") or 0) for x in llm_logs)

    return {
        "task_id": task["task_id"],
        "suite": suite,
        "subtype": task["subtype"],
        "cluster_id": task["cluster_id"],
        "method": cfg.method_name,
        "model": llm.model,
        "seed": seed,
        "nomination_mode": "explicit_finish",
        "termination_reason": termination_reason,
        "explicit_nominated": explicit_nominated,
        "search_wall_seconds": search_wall_seconds,
        "wall_seconds": primary_wall_seconds,
        "costs": {
            "llm_turns": archive.used_llm_turns,
            "dock_calls": archive.used_dock_calls,
            "admet_calls": archive.used_admet_calls,
            "boltz_calls": archive.used_boltz_calls,
            "gen_draws": archive.used_gen_draws,
            "terminal_dock_calls": term_dock_calls,
            "terminal_admet_calls": term_admet_calls,
            "terminal_boltz_calls": term_boltz_calls,
            "prompt_tokens": tot_prompt_tok,
            "completion_tokens": tot_comp_tok,
            "total_tokens": tot_tokens,
            "archive_size": len(archive.eligible_candidates()),
        },
        "primary": primary_score,
        "archive_best_diagnostic": fallback_score,
        "steering_history": archive.steering_history,
        "anytime_trace": archive.anytime_trace,
        "llm_logs": llm_logs,
        "tool_logs": tool_logs,
    }
