"""Reproducible statistical audit, mechanistic analysis, and publication figure/table generator."""
from __future__ import annotations

import argparse
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import SUITE_BUDGETS


def load_episodes(run_dirs: Sequence[Path]) -> List[Dict[str, Any]]:
    """Load all unique episode JSON records directly from episodes/*.json and audit budget invariants."""
    seen = {}
    violations = []
    for rd in run_dirs:
        ep_dir = rd / "episodes" if (rd / "episodes").is_dir() else rd
        if not ep_dir.is_dir():
            continue
        for fp in sorted(ep_dir.glob("*.json")):
            try:
                rec = json.loads(fp.read_text())
            except Exception:
                continue
            key = (rec["method"], rec.get("model", "none"), rec["task_id"], int(rec["seed"]))
            seen[key] = rec
            # Audit hard budget compliance!
            b = SUITE_BUDGETS[rec["suite"]]
            c = rec["costs"]
            if c["llm_turns"] > b.max_llm_turns or c["dock_calls"] > b.max_dock_calls or c["admet_calls"] > b.max_admet_calls or c["boltz_calls"] > b.max_boltz_calls or c["gen_draws"] > b.max_gen_draws:
                violations.append({"file": str(fp), "costs": c, "budget": b.__dict__})
    if violations:
        raise RuntimeError(f"BUDGET INVARIANT VIOLATION detected in {len(violations)} episodes: {violations[:3]}")
    return list(seen.values())


def paired_cluster_stats(
    vals_a: Dict[str, List[float]],
    vals_b: Dict[str, List[float]],
    suite_of: Dict[str, str],
    n_boot: int = 10000,
    n_perm: int = 200000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Stratified within-suite cluster-bootstrap 95% CI and two-sided cluster sign-flip permutation p-value.

    vals_a, vals_b: map cluster_id -> list of paired-seed values (averaged per cluster before resampling).
    """
    common = sorted(set(vals_a.keys()) & set(vals_b.keys()))
    if not common:
        return {"n_clusters": 0, "delta": None, "ci_lo": None, "ci_hi": None, "p_value": None}

    by_suite: Dict[str, List[Tuple[str, float, float]]] = defaultdict(list)
    for cid in common:
        ma = float(np.mean(vals_a[cid]))
        mb = float(np.mean(vals_b[cid]))
        by_suite[suite_of[cid]].append((cid, ma, mb))

    suites = sorted(by_suite.keys())
    # Equal-weight macro across included suites
    obs_a = float(np.mean([np.mean([x[1] for x in by_suite[s]]) for s in suites]))
    obs_b = float(np.mean([np.mean([x[2] for x in by_suite[s]]) for s in suites]))
    obs_delta = obs_a - obs_b

    rng = np.random.default_rng(seed)
    boot_deltas = np.empty(n_boot, dtype=np.float64)
    suite_arrays = {
        s: np.array([x[1] - x[2] for x in by_suite[s]], dtype=np.float64)
        for s in suites
    }
    for i in range(n_boot):
        s_means = []
        for s in suites:
            arr = suite_arrays[s]
            idx = rng.integers(0, len(arr), size=len(arr))
            s_means.append(float(np.mean(arr[idx])))
        boot_deltas[i] = float(np.mean(s_means))

    ci_lo, ci_hi = np.percentile(boot_deltas, [2.5, 97.5])

    # Two-sided within-suite cluster sign-flip randomization test
    weights = []
    diffs = []
    for s in suites:
        arr = suite_arrays[s]
        w = 1.0 / (len(suites) * len(arr))
        for d in arr:
            if abs(d) > 1e-12:
                diffs.append(float(d))
                weights.append(w)

    diffs_arr = np.array(diffs, dtype=np.float64)
    weights_arr = np.array(weights, dtype=np.float64)
    k_nz = len(diffs_arr)
    if k_nz == 0:
        p_val = 1.0
    elif k_nz <= 16:
        # Exact 2^K enumeration!
        extreme = 0
        total = 1 << k_nz
        for bits in itertools.product((-1.0, 1.0), repeat=k_nz):
            stat = float(np.dot(weights_arr * diffs_arr, bits))
            if abs(stat) >= abs(obs_delta) - 1e-12:
                extreme += 1
        p_val = extreme / total
    else:
        signs = rng.choice((-1.0, 1.0), size=(n_perm, k_nz))
        stats = np.abs(signs @ (weights_arr * diffs_arr))
        p_val = float((np.sum(stats >= abs(obs_delta) - 1e-12) + 1) / (n_perm + 1))

    return {
        "n_clusters": len(common),
        "n_nonzero_clusters": k_nz,
        "mean_a": round(obs_a, 4),
        "mean_b": round(obs_b, 4),
        "delta": round(obs_delta, 4),
        "ci_lo": round(float(ci_lo), 4),
        "ci_hi": round(float(ci_hi), 4),
        "p_value": float(p_val),
    }


def summarize_suite_table(episodes: List[Dict[str, Any]], model_filter: Optional[str] = None) -> Dict[str, Any]:
    """Compute complete per-method, per-suite metrics with exact denominators."""
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for ep in episodes:
        if model_filter and ep["model"] not in ("none", model_filter):
            continue
        grouped[(ep["method"], ep["suite"])].append(ep)

    methods = sorted({k[0] for k in grouped})
    suites = sorted({k[1] for k in grouped})
    out: Dict[str, Any] = {"methods": {}, "suites": suites}

    for m in methods:
        m_entry: Dict[str, Any] = {"by_suite": {}}
        for s in suites:
            eps = grouped.get((m, s), [])
            if not eps:
                continue
            # Aggregate per-task first (averaging seeds cleanly), then average across tasks
            by_task: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
            for ep in eps:
                by_task[ep["task_id"]].append(ep)

            hit1 = float(np.mean([np.mean([e["primary"]["hit1_success"] for e in lst]) for lst in by_task.values()]))
            series = float(np.mean([np.mean([e["primary"]["series_success"] for e in lst]) for lst in by_task.values()]))
            dyield = float(np.mean([np.mean([e["primary"]["diverse_yield"] for e in lst]) for lst in by_task.values()]))
            yfrac = float(np.mean([np.mean([e["primary"]["yield_fraction"] for e in lst]) for lst in by_task.values()]))
            nom_rate = float(np.mean([int(e["explicit_nominated"]) for e in eps]))
            qual_vinas = [e["primary"]["best_qual_vina"] for e in eps if e["primary"]["best_qual_vina"] is not None]
            qual_boltz = [e["primary"]["best_qual_boltz"] for e in eps if e["primary"]["best_qual_boltz"] is not None]
            comp = float(np.mean([e["primary"]["best_composite"] for e in eps]))

            m_entry["by_suite"][s] = {
                "n_runs": len(eps),
                "n_tasks": len(by_task),
                "hit1_pct": round(100.0 * hit1, 2),
                "series_pct": round(100.0 * series, 2),
                "diverse_yield": round(dyield, 3),
                "yield_frac_pct": round(100.0 * yfrac, 2),
                "explicit_nom_pct": round(100.0 * nom_rate, 2),
                "best_qual_vina_mean": round(float(np.mean(qual_vinas)), 3) if qual_vinas else None,
                "best_qual_vina_n": len(qual_vinas),
                "best_qual_boltz_mean": round(float(np.mean(qual_boltz)), 4) if qual_boltz else None,
                "best_qual_boltz_n": len(qual_boltz),
                "mean_composite": round(comp, 3),
                "mean_turns": round(float(np.mean([e["costs"]["llm_turns"] for e in eps])), 2),
                "mean_dock": round(float(np.mean([e["costs"]["dock_calls"] for e in eps])), 2),
                "mean_admet": round(float(np.mean([e["costs"]["admet_calls"] for e in eps])), 2),
                "mean_boltz": round(float(np.mean([e["costs"]["boltz_calls"] for e in eps])), 2),
                "mean_draws": round(float(np.mean([e["costs"]["gen_draws"] for e in eps])), 2),
                "mean_tokens": round(float(np.mean([e["costs"]["total_tokens"] for e in eps])), 1),
                "mean_wall_s": round(float(np.mean([e["wall_seconds"] for e in eps])), 1),
            }

        # Macro averages across S1-S3 and across all present suites
        s13 = [s for s in ("S1", "S2", "S3") if s in m_entry["by_suite"]]
        if s13:
            m_entry["macro_s1_s3"] = {
                "hit1_pct": round(float(np.mean([m_entry["by_suite"][s]["hit1_pct"] for s in s13])), 2),
                "series_pct": round(float(np.mean([m_entry["by_suite"][s]["series_pct"] for s in s13])), 2),
                "yield_frac_pct": round(float(np.mean([m_entry["by_suite"][s]["yield_frac_pct"] for s in s13])), 2),
            }
        all_s = sorted(m_entry["by_suite"].keys())
        if all_s:
            m_entry["macro_all"] = {
                "suites": all_s,
                "hit1_pct": round(float(np.mean([m_entry["by_suite"][s]["hit1_pct"] for s in all_s])), 2),
                "series_pct": round(float(np.mean([m_entry["by_suite"][s]["series_pct"] for s in all_s])), 2),
                "yield_frac_pct": round(float(np.mean([m_entry["by_suite"][s]["yield_frac_pct"] for s in all_s])), 2),
            }
        out["methods"][m] = m_entry
    return out


def compute_all_paired_contrasts(
    episodes: List[Dict[str, Any]],
    ref_method: str = "cagenesis",
    suites: Sequence[str] = ("S1", "S2", "S3"),
    model_filter: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute paired cluster-bootstrap CIs and sign-flip p-values of ref_method vs every comparator."""
    filtered = [
        e for e in episodes
        if e["suite"] in suites and (not model_filter or e["model"] in ("none", model_filter))
    ]
    by_method = defaultdict(list)
    for e in filtered:
        by_method[e["method"]].append(e)

    if ref_method not in by_method:
        return {}

    contrasts: Dict[str, Any] = {}
    for metric_key, scale in [("yield_frac", 100.0), ("series", 100.0), ("hit1", 100.0)]:
        contrasts[metric_key] = {}
        ref_map: Dict[str, List[float]] = defaultdict(list)
        suite_of: Dict[str, str] = {}
        for e in by_method[ref_method]:
            cid = e["cluster_id"]
            suite_of[cid] = e["suite"]
            val = (
                e["primary"]["yield_fraction"] if metric_key == "yield_frac"
                else (e["primary"]["series_success"] if metric_key == "series" else e["primary"]["hit1_success"])
            )
            ref_map[cid].append(float(val) * scale)

        for m, eps in sorted(by_method.items()):
            if m == ref_method:
                continue
            m_map: Dict[str, List[float]] = defaultdict(list)
            for e in eps:
                cid = e["cluster_id"]
                suite_of[cid] = e["suite"]
                val = (
                    e["primary"]["yield_fraction"] if metric_key == "yield_frac"
                    else (e["primary"]["series_success"] if metric_key == "series" else e["primary"]["hit1_success"])
                )
                m_map[cid].append(float(val) * scale)
            contrasts[metric_key][f"{ref_method}_vs_{m}"] = paired_cluster_stats(ref_map, m_map, suite_of)
    return contrasts


def analyze_sct_trajectories(episodes: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Quantify how CAGenesis dynamically shifts CAGenMol-2's native Fourier slots (logP, MW, QED, SA)
    across turns in response to different non-native ADMET profiles (direct mechanistic proof of Pillar 1)."""
    cag_eps = [e for e in episodes if e["method"] == "cagenesis" and e.get("steering_history")]
    by_subtype: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for e in cag_eps:
        hist = e["steering_history"]
        if len(hist) >= 2:
            first_lp = next((h["target_props"].get("logp") for h in hist if "logp" in h["target_props"]), None)
            last_lp = next((h["target_props"].get("logp") for h in reversed(hist) if "logp" in h["target_props"]), None)
            first_mw = next((h["target_props"].get("mw") for h in hist if "mw" in h["target_props"]), None)
            last_mw = next((h["target_props"].get("mw") for h in reversed(hist) if "mw" in h["target_props"]), None)
            by_subtype[f"{e['suite']}:{e['subtype']}"].append({
                "task_id": e["task_id"],
                "n_steers": len(hist),
                "first_logp": first_lp,
                "last_logp": last_lp,
                "delta_logp": round(last_lp - first_lp, 3) if (first_lp is not None and last_lp is not None) else None,
                "first_mw": first_mw,
                "last_mw": last_mw,
                "delta_mw": round(last_mw - first_mw, 1) if (first_mw is not None and last_mw is not None) else None,
                "ops_used": [h["operator"] for h in hist],
            })
    summary = {}
    for st, rows in sorted(by_subtype.items()):
        lps_last = [r["last_logp"] for r in rows if r["last_logp"] is not None]
        dlps = [r["delta_logp"] for r in rows if r["delta_logp"] is not None]
        mws_last = [r["last_mw"] for r in rows if r["last_mw"] is not None]
        summary[st] = {
            "n_episodes": len(rows),
            "mean_n_steers": round(float(np.mean([r["n_steers"] for r in rows])), 2),
            "mean_final_logp_target": round(float(np.mean(lps_last)), 2) if lps_last else None,
            "mean_delta_logp_target": round(float(np.mean(dlps)), 2) if dlps else None,
            "mean_final_mw_target": round(float(np.mean(mws_last)), 1) if mws_last else None,
        }
    return summary


def compute_anytime_curves(episodes: List[Dict[str, Any]], suite: str = "S1") -> Dict[str, Any]:
    """Compute exact anytime yield_fraction vs fraction of docking/oracle budget (25%, 50%, 75%, 100%)."""
    b = SUITE_BUDGETS[suite]
    budget_key = "boltz_calls" if suite == "S4" else "dock_calls"
    max_b = b.max_boltz_calls if suite == "S4" else b.max_dock_calls
    fracs = [0.25, 0.50, 0.75, 1.00]
    by_method = defaultdict(list)
    for e in episodes:
        if e["suite"] == suite:
            by_method[e["method"]].append(e)

    curves: Dict[str, Any] = {}
    for m, eps in sorted(by_method.items()):
        pts = {}
        for fr in fracs:
            cap = max(1, int(round(fr * max_b)))
            vals = []
            for e in eps:
                best_y = 0
                for tr in e.get("anytime_trace", []):
                    if tr.get(budget_key, 0) <= cap:
                        best_y = max(best_y, int(tr.get("diverse_yield", 0)))
                # At 100% align with search-time trace (terminal exh=8 reported separately in main table)
                vals.append(best_y / max(b.portfolio_k, 1))
            pts[f"{int(fr*100)}%"] = round(100.0 * float(np.mean(vals)), 2)
        curves[m] = pts
    return curves


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dirs", nargs="+", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--model", default=None)
    args = ap.parse_args()

    eps = load_episodes([Path(d) for d in args.run_dirs])
    print(f"Loaded {len(eps)} budget-verified episodes across {len({e['method'] for e in eps})} methods.", flush=True)

    report = {
        "total_episodes": len(eps),
        "summary": summarize_suite_table(eps, model_filter=args.model),
        "contrasts_s1_s3": compute_all_paired_contrasts(eps, ref_method="cagenesis", suites=("S1", "S2", "S3"), model_filter=args.model),
        "contrasts_s1": compute_all_paired_contrasts(eps, ref_method="cagenesis", suites=("S1",), model_filter=args.model),
        "contrasts_s2": compute_all_paired_contrasts(eps, ref_method="cagenesis", suites=("S2",), model_filter=args.model),
        "contrasts_s3": compute_all_paired_contrasts(eps, ref_method="cagenesis", suites=("S3",), model_filter=args.model),
        "contrasts_s4": compute_all_paired_contrasts(eps, ref_method="cagenesis", suites=("S4",), model_filter=args.model),
        "sct_trajectories": analyze_sct_trajectories(eps),
        "anytime_s1": compute_anytime_curves(eps, "S1"),
        "anytime_s2": compute_anytime_curves(eps, "S2"),
        "anytime_s3": compute_anytime_curves(eps, "S3"),
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["summary"]["methods"], indent=2))


if __name__ == "__main__":
    main()
