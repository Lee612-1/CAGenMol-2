"""Exact conjunctive multi-constraint task contracts & deterministic terminal scorer for MolDesign-MC."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .chemistry import (
    canonicalize,
    compute_rdkit_profile,
    has_smarts,
    murcko_scaffold,
    select_diverse_portfolio,
    tanimoto,
)
from .config import ALLOWED_ELEMENTS


def check_predicate(
    pred: Dict[str, Any],
    rdkit_prof: Dict[str, Any],
    admet_vals: Optional[Dict[str, float]],
    vina_val: Optional[float],
    boltz_vals: Optional[Dict[str, Any]],
    ref_smiles: Optional[str] = None,
    ref_scaffold: Optional[str] = None,
    ref_generic_scaffold: Optional[str] = None,
    ref_graph_sig: Optional[str] = None,
    crystal_smiles: Optional[str] = None,
) -> Dict[str, Any]:
    """Evaluate ONE predicate in a task contract with strict ternary status: pass | fail | unknown.

    Returns dict(id, name, status, value, margin, threshold_text).
    Positive margin >= 0 means satisfied with that margin; negative margin < 0 means violated.
    """
    ptype = pred["type"]
    name = pred["name"]
    pid = pred.get("id", name)

    # 1. RDKit descriptor bounds (always known once RDKit profile exists)
    if ptype == "rdkit":
        val = rdkit_prof.get(name)
        if val is None or (isinstance(val, float) and not np.isfinite(val)):
            return {"id": pid, "name": name, "status": "unknown", "value": None, "margin": None, "rule": pred}
        fv = float(val)
        margins = []
        if "min" in pred:
            margins.append(fv - float(pred["min"]))
        if "max" in pred:
            margins.append(float(pred["max"]) - fv)
        m = min(margins) if margins else 0.0
        return {"id": pid, "name": name, "status": "pass" if m >= 0.0 else "fail", "value": round(fv, 4), "margin": round(m, 4)}

    # 2. MedChem hygiene (PAINS=0, reactive=0, allowed elements, |charge|<=1)
    if ptype == "medchem":
        ok = bool(rdkit_prof.get("medchem_clean", False))
        if pred.get("no_brenk", False) and rdkit_prof.get("brenk", 0) > 0:
            ok = False
        return {"id": pid, "name": name, "status": "pass" if ok else "fail", "value": int(ok), "margin": 1.0 if ok else -1.0}

    # 3. Structural / anchor predicates
    if ptype == "core_murcko":
        ok = bool(ref_scaffold) and (rdkit_prof.get("murcko_scaffold", "") == ref_scaffold)
        return {"id": pid, "name": name, "status": "pass" if ok else "fail", "value": int(ok), "margin": 1.0 if ok else -1.0}

    if ptype == "core_smarts":
        ok = has_smarts(rdkit_prof["smiles"], pred["smarts"])
        return {"id": pid, "name": name, "status": "pass" if ok else "fail", "value": int(ok), "margin": 1.0 if ok else -1.0}

    if ptype == "scaffold_hop":
        sc = rdkit_prof.get("murcko_scaffold", "")
        gsc = rdkit_prof.get("generic_scaffold", "")
        ok = bool(sc) and (sc != ref_scaffold) and (gsc != ref_generic_scaffold)
        return {"id": pid, "name": name, "status": "pass" if ok else "fail", "value": int(ok), "margin": 1.0 if ok else -1.0}

    if ptype == "changed_from_ref":
        ok = bool(ref_graph_sig) and (rdkit_prof.get("graph_sig", "") != ref_graph_sig)
        return {"id": pid, "name": name, "status": "pass" if ok else "fail", "value": int(ok), "margin": 1.0 if ok else -1.0}

    if ptype == "sim_to_ref":
        if not ref_smiles:
            return {"id": pid, "name": name, "status": "unknown", "value": None, "margin": None}
        sim = tanimoto(rdkit_prof["smiles"], ref_smiles)
        margins = []
        if "min" in pred:
            margins.append(sim - float(pred["min"]))
        if "max" in pred:
            margins.append(float(pred["max"]) - sim)
        m = min(margins) if margins else 0.0
        return {"id": pid, "name": name, "status": "pass" if m >= 0.0 else "fail", "value": round(sim, 4), "margin": round(m, 4)}

    if ptype == "novel_vs_crystal":
        if not crystal_smiles or canonicalize(crystal_smiles) is None:
            return {"id": pid, "name": name, "status": "unknown", "value": None, "margin": None}
        sim = tanimoto(rdkit_prof["smiles"], crystal_smiles)
        thr = float(pred.get("max", 0.50))
        m = thr - sim
        return {"id": pid, "name": name, "status": "pass" if m >= 0.0 else "fail", "value": round(sim, 4), "margin": round(m, 4)}

    # 4. External ADMET-AI endpoint
    if ptype == "admet":
        if admet_vals is None or name not in admet_vals or admet_vals[name] is None:
            return {"id": pid, "name": name, "status": "unknown", "value": None, "margin": None}
        fv = float(admet_vals[name])
        margins = []
        if "min" in pred:
            margins.append(fv - float(pred["min"]))
        if "max" in pred:
            margins.append(float(pred["max"]) - fv)
        m = min(margins) if margins else 0.0
        return {"id": pid, "name": name, "status": "pass" if m >= 0.0 else "fail", "value": round(fv, 4), "margin": round(m, 4)}

    # 5. External 3D QuickVina 2 docking affinity (kcal/mol; lower = stronger!)
    if ptype == "vina":
        if vina_val is None or not np.isfinite(vina_val):
            return {"id": pid, "name": name, "status": "unknown", "value": None, "margin": None}
        fv = float(vina_val)
        thr = float(pred["max"])
        m = thr - fv  # positive when fv <= thr (stronger binding)
        return {"id": pid, "name": name, "status": "pass" if m >= 0.0 else "fail", "value": round(fv, 3), "margin": round(m, 3)}

    # 6. External Boltz-2 binding affinity (log10(IC50/uM); lower = stronger!)
    if ptype == "boltz2":
        if boltz_vals is None or boltz_vals.get("status") != "ok":
            return {"id": pid, "name": name, "status": "unknown", "value": None, "margin": None}
        val = boltz_vals.get(name)
        if val is None or not np.isfinite(float(val)):
            return {"id": pid, "name": name, "status": "unknown", "value": None, "margin": None}
        fv = float(val)
        margins = []
        if "min" in pred:
            margins.append(fv - float(pred["min"]))
        if "max" in pred:
            margins.append(float(pred["max"]) - fv)
        m = min(margins) if margins else 0.0
        return {"id": pid, "name": name, "status": "pass" if m >= 0.0 else "fail", "value": round(fv, 4), "margin": round(m, 4)}

    raise ValueError(f"Unknown predicate type: {ptype}")


def evaluate_candidate(
    task: Dict[str, Any],
    smiles: str,
    rdkit_prof: Optional[Dict[str, Any]] = None,
    admet_vals: Optional[Dict[str, float]] = None,
    vina_val: Optional[float] = None,
    boltz_vals: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Evaluate a single candidate against all predicates in task['predicates']."""
    can = canonicalize(smiles, largest_frag=False, uncharge=False)
    if can is None:
        return {
            "valid": False, "all_pass": False, "graph_pass": False,
            "n_pass": 0, "n_fail": len(task["predicates"]), "n_unknown": 0,
            "predicates": [], "composite_score": -100.0,
        }
    prof = rdkit_prof or compute_rdkit_profile(can, allowed_elements=ALLOWED_ELEMENTS)
    if prof is None:
        return {
            "valid": False, "all_pass": False, "graph_pass": False,
            "n_pass": 0, "n_fail": len(task["predicates"]), "n_unknown": 0,
            "predicates": [], "composite_score": -100.0,
        }

    ref_smi = task.get("ref_smiles")
    ref_scaf = task.get("ref_murcko")
    ref_gscaf = task.get("ref_generic_murcko")
    ref_gsig = task.get("ref_graph_sig")
    cryst_smi = task.get("crystal_smiles")

    results = []
    graph_pass = True
    n_pass = n_fail = n_unk = 0
    penalty = 0.0

    for pred in task["predicates"]:
        r = check_predicate(
            pred, prof, admet_vals, vina_val, boltz_vals,
            ref_smiles=ref_smi, ref_scaffold=ref_scaf,
            ref_generic_scaffold=ref_gscaf, ref_graph_sig=ref_gsig,
            crystal_smiles=cryst_smi,
        )
        results.append(r)
        st = r["status"]
        if st == "pass":
            n_pass += 1
        elif st == "fail":
            n_fail += 1
            if pred["type"] in ("rdkit", "medchem", "core_murcko", "core_smarts", "scaffold_hop", "changed_from_ref", "sim_to_ref", "novel_vs_crystal"):
                graph_pass = False
            scale = float(pred.get("scale", 1.0))
            m = r["margin"] if r["margin"] is not None else -1.0
            penalty += abs(min(0.0, m)) / max(scale, 1e-6)
        else:
            n_unk += 1

    all_pass = (n_fail == 0 and n_unk == 0)

    # Continuous quality score (higher = better) for Pareto ranking & portfolio selection
    # Rewards passing all predicates, then stronger 3D binding + higher QED + lower SA
    bind_bonus = 0.0
    if vina_val is not None and np.isfinite(vina_val):
        bind_bonus = -float(vina_val)  # e.g., +9.0 for -9.0 kcal/mol
    elif boltz_vals and boltz_vals.get("status") == "ok" and boltz_vals.get("affinity_pred_value") is not None:
        bind_bonus = 6.0 - float(boltz_vals["affinity_pred_value"])  # pIC50 scale

    sa_norm = (10.0 - float(prof["sa"])) / 9.0 if np.isfinite(prof["sa"]) else 0.5
    composite = (
        (20.0 if all_pass else 0.0)
        + 2.0 * n_pass
        - 3.0 * n_fail
        - 1.5 * penalty
        - 0.5 * n_unk
        + 0.8 * bind_bonus
        + 1.0 * float(prof["qed"])
        + 0.8 * sa_norm
    )

    return {
        "valid": True,
        "smiles": can,
        "murcko_scaffold": prof["murcko_scaffold"],
        "all_pass": all_pass,
        "graph_pass": graph_pass,
        "n_pass": n_pass,
        "n_fail": n_fail,
        "n_unknown": n_unk,
        "penalty": round(penalty, 4),
        "composite_score": round(composite, 4),
        "vina": vina_val,
        "boltz_affinity": boltz_vals.get("affinity_pred_value") if (boltz_vals and boltz_vals.get("status") == "ok") else None,
        "predicates": results,
    }


def score_nominated_portfolio(
    task: Dict[str, Any],
    nominated_smiles: Sequence[str],
    admet_map: Dict[str, Dict[str, float]],
    vina_verify_map: Dict[str, Optional[float]],
    boltz_verify_map: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Strict terminal scoring of nominated molecule(s) using exh=8 verified docking / Boltz-2 / ADMET-AI."""
    k_req = int(task["portfolio_k"])
    max_pair_sim = float(task.get("diversity_max_tanimoto", 0.55))
    require_distinct = bool(k_req > 1)

    dedup: List[str] = []
    seen = set()
    for s in nominated_smiles[: max(k_req, 1)]:
        can = canonicalize(s, largest_frag=False, uncharge=False)
        if can and can not in seen:
            seen.add(can)
            dedup.append(can)

    per_cand = []
    passing_tuples: List[Tuple[str, float, str]] = []
    for can in dedup:
        ev = evaluate_candidate(
            task, can,
            admet_vals=admet_map.get(can),
            vina_val=vina_verify_map.get(can),
            boltz_vals=boltz_verify_map.get(can),
        )
        per_cand.append(ev)
        if ev["all_pass"]:
            # Rank passing hits by 3D binding strength first, then QED
            if ev["vina"] is not None:
                rank_sc = -float(ev["vina"])
            elif ev["boltz_affinity"] is not None:
                rank_sc = -float(ev["boltz_affinity"])
            else:
                rank_sc = ev["composite_score"]
            passing_tuples.append((can, rank_sc, ev["murcko_scaffold"]))

    diverse_hits = select_diverse_portfolio(
        passing_tuples, k=k_req,
        max_tanimoto=max_pair_sim,
        require_distinct_scaffold=require_distinct,
    )
    diverse_yield = len(diverse_hits)
    hit1_success = int(diverse_yield >= 1)
    series_target = int(task.get("series_success_k", k_req))
    series_success = int(diverse_yield >= series_target)

    # Best and mean qualified binding affinity among verified diverse hits
    hit_smis = [h[0] for h in diverse_hits]
    hit_vinas = [vina_verify_map[s] for s in hit_smis if vina_verify_map.get(s) is not None]
    hit_boltz = [
        boltz_verify_map[s]["affinity_pred_value"]
        for s in hit_smis
        if boltz_verify_map.get(s) and boltz_verify_map[s].get("status") == "ok" and boltz_verify_map[s].get("affinity_pred_value") is not None
    ]

    best_qual_vina = float(min(hit_vinas)) if hit_vinas else None
    mean_qual_vina = float(np.mean(hit_vinas)) if hit_vinas else None
    best_qual_boltz = float(min(hit_boltz)) if hit_boltz else None

    # Best overall candidate composite (even when task not fully solved)
    best_composite = max((c["composite_score"] for c in per_cand), default=-100.0)
    best_pass_frac = max(((c["n_pass"] / max(len(task["predicates"]), 1)) for c in per_cand), default=0.0)

    return {
        "nominated_count": len(dedup),
        "raw_passing_count": len(passing_tuples),
        "diverse_yield": diverse_yield,
        "portfolio_k": k_req,
        "yield_fraction": round(diverse_yield / max(k_req, 1), 4),
        "hit1_success": hit1_success,
        "series_success": series_success,
        "best_qual_vina": round(best_qual_vina, 3) if best_qual_vina is not None else None,
        "mean_qual_vina": round(mean_qual_vina, 3) if mean_qual_vina is not None else None,
        "best_qual_boltz": round(best_qual_boltz, 4) if best_qual_boltz is not None else None,
        "best_composite": round(best_composite, 4),
        "best_pass_frac": round(best_pass_frac, 4),
        "diverse_hit_smiles": hit_smis,
        "candidates": per_cand,
    }
