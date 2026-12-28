"""CAGenesis Closed-Loop Control Compiler (SCT + Dual-Queue Triage).

Pure Python/RDKit/NumPy module running safely inside the web process:
  - Pillar 1 (SCT): Computes endpoint-specific empirical descriptor contrasts
    strictly over finite measured observations (never treating missing values
    as passing), falling back to signed-margin tertiles per constraint,
    clamping targets inside user-defined property ranges, and separating
    recommended vs applied 5D Fourier targets.
  - Pillar 3 (Dual-Queue Triage): Combines CAGenMol-2's native heteroscedastic
    confidence c(x) with an episode-local 8D Ridge + Morgan Tanimoto-kNN
    surrogate trained on signed constraint margins, plus MMR diversity and
    independent ADMET / Docking / Boltz-2 eligibility tracking.
"""
from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdMolDescriptors

from .config import PROP_BOUNDS, SCALAR_SLOTS
from .studio_chem import canonical, descriptors, morgan_fp


def _native_conf(row: Dict[str, Any]) -> Tuple[Optional[float], bool]:
    pred = row.get("predicted") or {}
    confs = [
        float(v["confidence"])
        for v in pred.values()
        if isinstance(v, dict) and v.get("confidence") is not None and not v.get("observed") and math.isfinite(float(v["confidence"]))
    ]
    if not confs:
        return None, False
    return float(np.clip(np.mean(confs), 0.0, 1.0)), True


def _feature_vec(smi: str, computed: Dict[str, Any]) -> Optional[np.ndarray]:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    n_rings = rdMolDescriptors.CalcNumRings(mol)
    n_arom = rdMolDescriptors.CalcNumAromaticRings(mol)
    n_aliph = max(0, n_rings - n_arom)
    tpsa = float(computed.get("tpsa", rdMolDescriptors.CalcTPSA(mol)))
    fsp3 = float(rdMolDescriptors.CalcFractionCSP3(mol))
    return np.array(
        [
            float(computed.get("logp", 2.0)),
            float(computed.get("mw", 350.0)),
            tpsa,
            float(computed.get("qed", 0.5)),
            float(computed.get("sa", 3.5)),
            float(n_aliph),
            float(n_arom),
            fsp3,
        ],
        dtype=np.float64,
    )


def _signed_margin(value: float, bound) -> float:
    """Positive when comfortably inside bound, negative by violation magnitude when outside."""
    margins: List[float] = []
    if bound.lo is not None:
        margins.append(float(value) - float(bound.lo))
    if bound.hi is not None:
        margins.append(float(bound.hi) - float(value))
    return min(margins) if margins else 0.0


def _mmr_rank(items: List[Dict[str, Any]], k: int = 8, lambda_div: float = 0.30) -> List[Dict[str, Any]]:
    if len(items) <= k:
        return sorted(items, key=lambda x: -x["priority"])
    valid = [(it, morgan_fp(it["smiles"])) for it in items]
    valid = [(it, fp) for it, fp in valid if fp is not None]
    if len(valid) <= k:
        return [it for it, _ in sorted(valid, key=lambda x: -x[0]["priority"])]
    scores = np.array([it["priority"] for it, _ in valid], dtype=np.float64)
    std = float(np.std(scores))
    norm = (scores - float(np.mean(scores))) / (std + 1e-8)

    chosen = [int(np.argmax(norm))]
    rem = set(range(len(valid))) - set(chosen)
    while len(chosen) < k and rem:
        best_i, best_v = -1, -1e18
        chosen_fps = [valid[j][1] for j in chosen]
        for i in rem:
            ms = max(DataStructs.BulkTanimotoSimilarity(valid[i][1], chosen_fps))
            v = (1.0 - lambda_div) * norm[i] - lambda_div * ms
            if v > best_v:
                best_v, best_i = v, i
        chosen.append(best_i)
        rem.remove(best_i)
    return [valid[i][0] for i in chosen]


def _extract_applied_5d(req: Dict[str, Any]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k, target in (req.get("properties") or {}).items():
        if k not in SCALAR_SLOTS or not isinstance(target, dict):
            continue
        if target.get("mode") == "fixed" and target.get("value") is not None:
            out[k] = round(float(target["value"]), 2)
        elif target.get("lo") is not None and target.get("hi") is not None:
            out[k] = round(0.5 * (float(target["lo"]) + float(target["hi"])), 2)
    if req.get("task") == "edit" and req.get("edit_property") in SCALAR_SLOTS and req.get("target") is not None:
        out[req["edit_property"]] = round(float(req["target"]), 2)
    return out


def _collect_session_archive(s: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]], Dict[str, float]]:
    """Gather deduplicated candidates across current plan source jobs, latest saliency, and latest applied 5D targets."""
    from .studio_api import get_job, result_public

    plan = s.get("workflow") or {}
    job_ids = list(dict.fromkeys(plan.get("source_jobs") or []))[-16:]
    archive: Dict[str, Dict[str, Any]] = {}
    latest_saliency: Optional[Dict[str, Any]] = None
    latest_applied: Dict[str, float] = {}

    admet_ledger = s.get("admet_evidence") or {}
    binding_ledger = s.get("binding_evidence") or {}

    for jid in job_ids:
        try:
            job = get_job(jid)
            res = result_public(job)
        except Exception:
            continue
        applied = _extract_applied_5d(res.get("request") or {})
        if applied:
            latest_applied = applied
        for step in res.get("trajectory") or []:
            if isinstance(step, dict) and step.get("token_saliency"):
                latest_saliency = {
                    "job_id": jid,
                    "operator": step.get("operator"),
                    "parent_smiles": step.get("parent_smiles"),
                    "parent_scaffold": step.get("parent_scaffold"),
                    "protect_core_mode": step.get("protect_core_mode"),
                    "target_props": step.get("target_props") or {},
                    "top_windows": step.get("top_windows") or [],
                    "token_saliency": step.get("token_saliency") or [],
                    "saliency_svg": step.get("saliency_svg") or "",
                    "core_preserved": step.get("core_preserved", 0),
                    "accepted_unique": step.get("accepted_unique", 0),
                }
        for row in res.get("candidates") or []:
            try:
                smi = canonical(row["smiles"])
            except Exception:
                continue
            comp = dict(row.get("computed") or descriptors(smi))
            prev = archive.get(smi)
            conf_val, conf_known = _native_conf(row)
            entry = {
                "smiles": smi,
                "source_job_id": jid,
                "source_rank": row.get("rank", 1),
                "computed": comp,
                "predicted": row.get("predicted") or {},
                "confidence": conf_val,
                "confidence_known": conf_known,
                "docking": row.get("docking") or (prev or {}).get("docking"),
                "admet": admet_ledger.get(smi) or (prev or {}).get("admet"),
                "binding": binding_ledger.get(smi) or (prev or {}).get("binding"),
                "scaffold": comp.get("scaffold", ""),
            }
            if prev is None or (entry["docking"] and not prev.get("docking")):
                archive[smi] = entry

    return list(archive.values()), latest_saliency, latest_applied


def compile_control_state(s: Dict[str, Any]) -> Dict[str, Any]:
    """Compile SCT 5D steering diagnostics, recommended vs applied targets, and Dual-Queue Triage."""
    from .studio_schema import MolecularConstraints
    from .agent_workflow import checks as rdkit_checks
    from .agent_admet import evaluate as admet_eval
    from .agent_binding import evaluate as binding_eval

    plan = s.get("workflow") or {}
    constraints_raw = plan.get("constraints") or {}
    rules = MolecularConstraints.model_validate(constraints_raw)

    entries, latest_saliency, latest_applied = _collect_session_archive(s)
    admet_ledger = s.get("admet_evidence") or {}
    binding_ledger = s.get("binding_evidence") or {}

    evaluated: List[Dict[str, Any]] = []
    for ent in entries:
        smi = ent["smiles"]
        try:
            _, comp, _, fails, sim = rdkit_checks(smi, rules)
        except Exception:
            continue
        admet_fails, admet_info = admet_eval(smi, rules.admet_ranges, admet_ledger)
        bind_fails, bind_info = binding_eval(smi, rules.binding, binding_ledger) if rules.binding else ([], {})
        all_fails = list(fails) + list(admet_fails) + list(bind_fails)
        ent["computed"].update(comp)
        ent["failures"] = all_fails
        ent["rdkit_pass"] = not fails
        ent["admet_values"] = dict((admet_info or {}).get("values") or {})
        ent["admet_missing_any"] = any(f.startswith("admet_missing:") for f in admet_fails)
        ent["admet_complete"] = (not rules.admet_ranges) or (not ent["admet_missing_any"])
        ent["admet_pass"] = not admet_fails
        ent["binding_values"] = dict((bind_info or {}).get("values") or {})
        ent["binding_measured"] = bool(ent["binding_values"])
        ent["binding_pass"] = not bind_fails
        ent["all_pass"] = not all_fails
        ent["similarity"] = sim
        evaluated.append(ent)

    # --- Pillar 1: Endpoint-Specific Finite-Observation SCT Diagnostics ------
    sct_diagnostics: List[Dict[str, Any]] = []
    target_votes: Dict[str, List[float]] = {k: [] for k in SCALAR_SLOTS}

    # Anchor explicit user RDKit bounds inside valid intervals
    for k in SCALAR_SLOTS:
        b = rules.property_ranges.get(k)
        if b is not None:
            lo = b.lo if b.lo is not None else PROP_BOUNDS[k][0]
            hi = b.hi if b.hi is not None else PROP_BOUNDS[k][1]
            target_votes[k].append(0.5 * (lo + hi))

    # Build endpoint-specific measured populations with exact signed margins
    predicate_series: List[Tuple[str, List[Tuple[Dict[str, Any], bool, float]]]] = []

    for ep, bound in rules.admet_ranges.items():
        obs: List[Tuple[Dict[str, Any], bool, float]] = []
        for e in evaluated:
            raw_v = e["admet_values"].get(ep)
            if raw_v is None or not math.isfinite(float(raw_v)):
                continue
            v = float(raw_v)
            obs.append((e, bound.contains(v), _signed_margin(v, bound)))
        if len(obs) >= 3:
            predicate_series.append((ep, obs))

    for key, bound in rules.property_ranges.items():
        obs = []
        for e in evaluated:
            raw_v = e["computed"].get(key)
            if raw_v is None or not math.isfinite(float(raw_v)):
                continue
            v = float(raw_v)
            obs.append((e, bound.contains(v), _signed_margin(v, bound)))
        if len(obs) >= 3 and any(not ok for _, ok, _ in obs):
            predicate_series.append((f"RDKit:{key}", obs))

    if rules.binding:
        for ep in ("affinity_pred_value", "affinity_probability_binary"):
            bound = getattr(rules.binding, ep, None)
            if bound is None:
                continue
            obs = []
            for e in evaluated:
                raw_v = e["binding_values"].get(ep)
                if raw_v is None or not math.isfinite(float(raw_v)):
                    continue
                v = float(raw_v)
                obs.append((e, bound.contains(v), _signed_margin(v, bound)))
            if len(obs) >= 3:
                predicate_series.append((f"Boltz:{ep}", obs))

    thresh_shift = {"logp": 0.35, "mw": 22.0, "qed": 0.05, "sa": 0.25, "mr": 7.0}
    primary_bottleneck: Optional[Dict[str, Any]] = None

    for name, obs in predicate_series:
        passes = [e for e, ok, _ in obs if ok]
        fails = [e for e, ok, _ in obs if not ok]
        if not fails:
            continue
        if len(passes) >= 2 and len(fails) >= 2:
            g_grp, b_grp, cmode = passes, fails, "pass_vs_fail"
        else:
            # Strict per-predicate signed-margin tertiles (never unrelated QED sorting)
            ordered = sorted(obs, key=lambda x: x[2], reverse=True)
            q = max(1, len(ordered) // 3)
            g_grp = [x[0] for x in ordered[:q]]
            b_grp = [x[0] for x in ordered[-q:]]
            cmode = "signed_margin_tertile"

        deltas: Dict[str, Dict[str, float]] = {}
        shifts: List[str] = []
        for k in SCALAR_SLOTS:
            gv = [e["computed"][k] for e in g_grp if k in e["computed"]]
            bv = [e["computed"][k] for e in b_grp if k in e["computed"]]
            if not gv or not bv:
                continue
            gm, bm = float(np.mean(gv)), float(np.mean(bv))
            diff = gm - bm
            deltas[k] = {"good_mean": round(gm, 2), "bad_mean": round(bm, 2), "delta": round(diff, 2)}
            if abs(diff) >= thresh_shift[k]:
                lo_b, hi_b = PROP_BOUNDS[k]
                rec_val = float(np.clip(gm, lo_b, hi_b))
                target_votes[k].append(rec_val)
                arrow = "↑" if diff > 0 else "↓"
                shifts.append(f"{k.upper()} {arrow} ({bm:.2f}→{gm:.2f})")

        diag = {
            "constraint": name,
            "mode": cmode,
            "n_measured": len(obs),
            "n_pass": len(passes),
            "n_fail": len(fails),
            "pass_rate": round(len(passes) / len(obs), 3),
            "deltas": deltas,
            "shifts": shifts,
        }
        sct_diagnostics.append(diag)
        if primary_bottleneck is None or diag["pass_rate"] < primary_bottleneck["pass_rate"]:
            primary_bottleneck = diag

    # Clamp compiled 5D targets strictly inside any explicit user property_ranges
    recommended_5d: Dict[str, float] = {}
    for k in SCALAR_SLOTS:
        if target_votes[k]:
            lo_b, hi_b = PROP_BOUNDS[k]
            ub = rules.property_ranges.get(k)
            if ub is not None:
                if ub.lo is not None:
                    lo_b = max(lo_b, float(ub.lo))
                if ub.hi is not None:
                    hi_b = min(hi_b, float(ub.hi))
            val = float(np.mean(target_votes[k]))
            if lo_b <= hi_b:
                val = float(np.clip(val, lo_b, hi_b))
            recommended_5d[k] = round(val, 2)

    prev_state = s.get("cagenesis") or {}
    history = list(prev_state.get("steering_trajectory") or [])
    if recommended_5d:
        last_pt = history[-1] if history else None
        if not last_pt or last_pt.get("recommended") != recommended_5d or last_pt.get("applied") != latest_applied:
            history.append(
                {
                    "step": len(history) + 1,
                    "time": round(time.time(), 1),
                    "n_archive": len(evaluated),
                    "n_pass": sum(1 for e in evaluated if e["all_pass"]),
                    "recommended": dict(recommended_5d),
                    "applied": dict(latest_applied),
                }
            )
            history = history[-12:]

    # --- Pillar 3: Margin-Trained Surrogate & Decoupled Dual-Queue Triage ----
    secured_scaffolds = {e["scaffold"] for e in evaluated if e["all_pass"] and e["scaffold"]} if rules.distinct_murcko else set()

    train_x, train_y, train_fps = [], [], []
    for e in evaluated:
        has_signal = e["all_pass"] or (rules.admet_ranges and e["admet_complete"]) or (not e["rdkit_pass"])
        if not has_signal:
            continue
        fv = _feature_vec(e["smiles"], e["computed"])
        fp = morgan_fp(e["smiles"])
        if fv is None or fp is None:
            continue
        # Signed margin-inspired continuous fitness target
        m_terms = []
        for ep, bound in rules.admet_ranges.items():
            v = e["admet_values"].get(ep)
            if v is not None and math.isfinite(float(v)):
                scale = max(0.5, abs(bound.lo or 0.0), abs(bound.hi or 0.0))
                m_terms.append(float(np.clip(_signed_margin(float(v), bound) / scale, -1.5, 1.5)))
        if m_terms:
            y = float(np.mean(m_terms)) + (0.4 if e["all_pass"] else 0.0)
        else:
            y = 1.0 if e["all_pass"] else (0.35 if e["rdkit_pass"] else max(-1.0, -0.35 * len(e["failures"])))
        train_x.append(fv)
        train_y.append(y)
        train_fps.append(fp)

    ridge_w = None
    x_mean = x_std = None
    if len(train_x) >= 12:
        X = np.vstack(train_x)
        Y = np.array(train_y, dtype=np.float64)
        x_mean = X.mean(axis=0)
        x_std = X.std(axis=0) + 1e-6
        Xn = (X - x_mean) / x_std
        ridge_w = np.linalg.solve(Xn.T @ Xn + 18.0 * np.eye(Xn.shape[1]), Xn.T @ Y)

    def surrogate_score(ent: Dict[str, Any]) -> Tuple[float, str]:
        fv = _feature_vec(ent["smiles"], ent["computed"])
        fp = morgan_fp(ent["smiles"])
        pred_r = float(((fv - x_mean) / x_std) @ ridge_w) if (ridge_w is not None and fv is not None) else None
        pred_k = None
        s_max = 0.0
        if len(train_fps) >= 5 and fp is not None:
            sims = np.array(DataStructs.BulkTanimotoSimilarity(fp, train_fps), dtype=np.float64)
            top_idx = np.argsort(sims)[-8:]
            s_max = float(sims[top_idx[-1]])
            w = np.maximum(sims[top_idx], 0.0) ** 3
            if float(w.sum()) > 1e-8:
                pred_k = float(np.dot(w, np.array(train_y)[top_idx]) / w.sum())
        if pred_r is not None and pred_k is not None:
            alpha = min(0.70, s_max / 0.65)
            return float(np.clip(alpha * pred_k + (1.0 - alpha) * pred_r, -1.5, 1.8)), "ridge+knn"
        if pred_k is not None:
            return float(np.clip(min(0.85, s_max / 0.60) * pred_k, -1.5, 1.8)), "knn"
        if pred_r is not None:
            return float(np.clip(pred_r, -1.5, 1.8)), "ridge"
        return round(0.8 * float(ent["computed"].get("qed", 0.5)) - 0.1 * float(ent["computed"].get("sa", 3.5)), 3), "prior"

    q_admet_raw: List[Dict[str, Any]] = []
    q_3d_raw: List[Dict[str, Any]] = []
    for e in evaluated:
        if secured_scaffolds and e["scaffold"] in secured_scaffolds:
            continue
        surr, mode_s = surrogate_score(e)
        conf_eff = float(e["confidence"]) if e["confidence_known"] else 0.5
        prio = round(0.55 * conf_eff + 0.45 * surr + (0.25 if e["rdkit_pass"] else -0.4), 3)
        item = {
            "smiles": e["smiles"],
            "source_job_id": e["source_job_id"],
            "source_rank": e["source_rank"],
            "confidence": round(float(e["confidence"]), 3) if e["confidence_known"] else None,
            "surrogate": round(surr, 3),
            "surrogate_mode": mode_s,
            "priority": prio,
            "qed": round(float(e["computed"].get("qed", 0.0)), 2),
            "logp": round(float(e["computed"].get("logp", 0.0)), 2),
            "mw": round(float(e["computed"].get("mw", 0.0)), 1),
            "scaffold": e["scaffold"],
        }
        # Q_ADMET: chemically eligible candidates missing required ADMET endpoints (or unmeasured when exploring)
        needs_admet = e["admet_missing_any"] if rules.admet_ranges else (not e["admet_values"])
        if e["rdkit_pass"] and needs_admet:
            q_admet_raw.append(item)
        # Q_3D: decoupled docking vs Boltz-2 eligibility!
        # When Boltz-2 binding constraint is active, docked candidates remain eligible until Boltz-2 is measured.
        if e["rdkit_pass"] and (e["admet_pass"] or not rules.admet_ranges):
            if rules.binding:
                if not e["binding_measured"]:
                    q_3d_raw.append(dict(item, target_oracle="boltz2"))
            elif not e.get("docking") and not e["binding_measured"]:
                q_3d_raw.append(dict(item, target_oracle="docking"))

    q_admet = _mmr_rank(q_admet_raw, k=8, lambda_div=0.30)
    q_3d = _mmr_rank(q_3d_raw, k=8, lambda_div=0.20 if rules.binding else 0.30)

    state = {
        "updated_at": round(time.time(), 1),
        "stale": False,
        "error": None,
        "archive_size": len(evaluated),
        "rdkit_pass_count": sum(1 for e in evaluated if e["rdkit_pass"]),
        "admet_pass_count": sum(1 for e in evaluated if e["rdkit_pass"] and e["admet_pass"]),
        "passing_count": sum(1 for e in evaluated if e["all_pass"]),
        "unique_scaffolds": len({e["scaffold"] for e in evaluated if e["scaffold"]}),
        "passing_scaffolds": len({e["scaffold"] for e in evaluated if e["all_pass"] and e["scaffold"]}),
        "primary_bottleneck": primary_bottleneck,
        "sct_diagnostics": sct_diagnostics[:6],
        "recommended_5d": recommended_5d,
        "applied_5d": latest_applied,
        "steering_trajectory": history,
        "triage": {
            "q_admet": q_admet,
            "q_3d": q_3d,
            "advisory": True,
            "surrogate_samples": len(train_x),
            "ridge_active": ridge_w is not None,
        },
        "latest_saliency": latest_saliency,
    }
    s["cagenesis"] = state
    return state
