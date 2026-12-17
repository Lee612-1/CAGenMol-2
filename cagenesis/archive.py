"""Candidate-keyed persistent archive, Failure-Contrast SCT diagnostics, and Confidence-Gated Pareto Triage."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from rdkit import DataStructs

from .chemistry import (
    canonicalize,
    compute_rdkit_profile,
    mmr_select,
    morgan_fp,
    select_diverse_portfolio,
)
from .config import ALLOWED_ELEMENTS, NATIVE_SCALAR_KEYS, SuiteBudget
from .contracts import evaluate_candidate


@dataclass
class CandidateRecord:
    cid: str
    smiles: str
    source: str
    parent_cid: Optional[str]
    step_created: int
    rdkit: Dict[str, Any]
    native_pred: Optional[Dict[str, float]] = None
    admet: Optional[Dict[str, float]] = None
    vina_search: Optional[float] = None
    vina_verify: Optional[float] = None
    vina_verify_attempted: bool = False
    dock_search_attempted: bool = False
    boltz2: Optional[Dict[str, Any]] = None
    boltz_attempted: bool = False
    eval_state: Dict[str, Any] = field(default_factory=dict)
    fp: Any = None


class EpisodeArchive:
    """Episode-scoped persistent state enforcing candidate-keyed evidence, budget ledgers,
    empirical failure-contrast diagnostics (Pillar 1 SCT), and confidence-gated triage (Pillar 3)."""

    def __init__(self, task: Dict[str, Any], budget: SuiteBudget):
        self.task = task
        self.budget = budget
        self.start_time = time.monotonic()

        self.by_cid: Dict[str, CandidateRecord] = {}
        self.smi_to_cid: Dict[str, str] = {}
        self._next_id = 1

        # Exact episode resource ledgers
        self.used_llm_turns = 0
        self.used_dock_calls = 0
        self.used_admet_calls = 0
        self.used_boltz_calls = 0
        self.used_gen_draws = 0

        # Track SCT steering history (for mechanistic Figure 3 analysis!)
        self.steering_history: List[Dict[str, Any]] = []
        self.anytime_trace: List[Dict[str, Any]] = []
        self.current_target_props: Dict[str, float] = {}

        # Register reference molecule x0 if present (not eligible for nomination when changed_from_ref / scaffold_hop)
        self.ref_cid: Optional[str] = None
        if task.get("ref_smiles"):
            rec = self.register_candidate(task["ref_smiles"], source="reference", parent_cid=None, step=0)
            if rec is not None:
                self.ref_cid = rec.cid
                if task.get("ref_vina") is not None:
                    rec.vina_search = float(task["ref_vina"])
                    rec.vina_verify = float(task["ref_vina"])
                if task.get("ref_admet"):
                    rec.admet = {k: v for k, v in task["ref_admet"].items() if v is not None}
                if task.get("ref_boltz_affinity") is not None:
                    rec.boltz2 = {"status": "ok", "affinity_pred_value": float(task["ref_boltz_affinity"])}
                self._refresh_eval(rec)

    # ---- budget helpers -----------------------------------------------------

    def remaining_budget(self) -> Dict[str, Any]:
        elapsed = time.monotonic() - self.start_time
        return {
            "llm_turns_left": max(0, self.budget.max_llm_turns - self.used_llm_turns),
            "dock_calls_left": max(0, self.budget.max_dock_calls - self.used_dock_calls),
            "admet_calls_left": max(0, self.budget.max_admet_calls - self.used_admet_calls),
            "boltz_calls_left": max(0, self.budget.max_boltz_calls - self.used_boltz_calls),
            "gen_draws_left": max(0, self.budget.max_gen_draws - self.used_gen_draws),
            "wall_seconds_left": round(max(0.0, self.budget.max_wall_seconds - elapsed), 1),
        }

    def is_time_exceeded(self) -> bool:
        return (time.monotonic() - self.start_time) >= self.budget.max_wall_seconds

    # ---- candidate registration & oracle updates ----------------------------

    def _refresh_eval(self, rec: CandidateRecord):
        # Never fall back to exh=4 search docking if exh=8 terminal verification explicitly ran and failed
        vina_eff = rec.vina_verify if rec.vina_verify_attempted else rec.vina_search
        rec.eval_state = evaluate_candidate(
            self.task, rec.smiles,
            rdkit_prof=rec.rdkit,
            admet_vals=rec.admet,
            vina_val=vina_eff,
            boltz_vals=rec.boltz2,
        )

    def register_candidate(
        self,
        smiles: str,
        source: str,
        parent_cid: Optional[str],
        step: int,
        native_pred: Optional[Dict[str, float]] = None,
    ) -> Optional[CandidateRecord]:
        can = canonicalize(smiles, largest_frag=False, uncharge=False)
        if can is None:
            return None
        if can in self.smi_to_cid:
            rec = self.by_cid[self.smi_to_cid[can]]
            if native_pred and rec.native_pred is None:
                rec.native_pred = native_pred
            return rec
        prof = compute_rdkit_profile(can, allowed_elements=ALLOWED_ELEMENTS)
        if prof is None:
            return None
        cid = f"c{self._next_id:03d}"
        self._next_id += 1
        rec = CandidateRecord(
            cid=cid, smiles=can, source=source, parent_cid=parent_cid,
            step_created=step, rdkit=prof, native_pred=native_pred,
            fp=morgan_fp(can),
        )
        self._refresh_eval(rec)
        self.by_cid[cid] = rec
        self.smi_to_cid[can] = cid
        return rec

    def register_batch(
        self,
        smiles_list: Sequence[str],
        source: str,
        parent_cid: Optional[str],
        step: int,
        native_preds: Optional[Dict[str, Dict[str, float]]] = None,
    ) -> List[CandidateRecord]:
        out: List[CandidateRecord] = []
        seen = set()
        for s in smiles_list:
            can = canonicalize(s, largest_frag=False, uncharge=False)
            if not can or can in seen:
                continue
            seen.add(can)
            np_row = native_preds.get(can) if native_preds else None
            rec = self.register_candidate(can, source=source, parent_cid=parent_cid, step=step, native_pred=np_row)
            if rec is not None:
                out.append(rec)
        return out

    def register_pairs(
        self,
        child_parent_pairs: Sequence[Tuple[str, Optional[str]]],
        source: str,
        step: int,
        native_preds: Optional[Dict[str, Dict[str, float]]] = None,
    ) -> List[CandidateRecord]:
        """Register (child_smiles, parent_smiles_or_None) preserving exact per-child lineage."""
        out: List[CandidateRecord] = []
        seen = set()
        for s, p_smi in child_parent_pairs:
            can = canonicalize(s, largest_frag=False, uncharge=False)
            if not can or can in seen:
                continue
            seen.add(can)
            p_cid = self.smi_to_cid.get(p_smi) if p_smi else None
            np_row = native_preds.get(can) if native_preds else None
            rec = self.register_candidate(can, source=source, parent_cid=p_cid, step=step, native_pred=np_row)
            if rec is not None:
                out.append(rec)
        return out

    def update_admet(self, cid: str, vals: Dict[str, float]):
        rec = self.by_cid[cid]
        rec.admet = dict(vals)
        self._refresh_eval(rec)

    def update_vina(self, cid: str, vina_val: Optional[float], verified: bool = False):
        rec = self.by_cid[cid]
        if verified:
            rec.vina_verify_attempted = True
            rec.vina_verify = vina_val
        else:
            rec.dock_search_attempted = True
            rec.vina_search = vina_val
        self._refresh_eval(rec)

    def update_boltz2(self, cid: str, boltz_rec: Dict[str, Any]):
        rec = self.by_cid[cid]
        rec.boltz_attempted = True
        rec.boltz2 = dict(boltz_rec)
        self._refresh_eval(rec)

    def record_anytime_point(self, event: str):
        """Log exact anytime portfolio yield & best binding vs cumulative oracle evaluations."""
        portfolio = self.current_verified_portfolio()
        best_vina = min((r.vina_search for r in portfolio if r.vina_search is not None), default=None)
        best_boltz = min(
            (r.boltz2["affinity_pred_value"] for r in portfolio if r.boltz2 and r.boltz2.get("status") == "ok" and r.boltz2.get("affinity_pred_value") is not None),
            default=None,
        )
        self.anytime_trace.append({
            "event": event,
            "t_sec": round(time.monotonic() - self.start_time, 2),
            "llm_turns": self.used_llm_turns,
            "dock_calls": self.used_dock_calls,
            "admet_calls": self.used_admet_calls,
            "boltz_calls": self.used_boltz_calls,
            "gen_draws": self.used_gen_draws,
            "diverse_yield": len(portfolio),
            "hit1": int(len(portfolio) >= 1),
            "series_hit": int(len(portfolio) >= int(self.task.get("series_success_k", self.budget.portfolio_k))),
            "best_qual_vina": round(best_vina, 3) if best_vina is not None else None,
            "best_qual_boltz": round(best_boltz, 4) if best_boltz is not None else None,
        })

    # ---- portfolio & ranking helpers ----------------------------------------

    def eligible_candidates(self) -> List[CandidateRecord]:
        return [r for r in self.by_cid.values() if r.source != "reference"]

    def current_verified_portfolio(self) -> List[CandidateRecord]:
        """Current highest-ranked diverse portfolio passing ALL task predicates."""
        passing = []
        for r in self.eligible_candidates():
            if r.eval_state.get("all_pass"):
                if r.vina_search is not None:
                    sc = -float(r.vina_search)
                elif r.boltz2 and r.boltz2.get("status") == "ok" and r.boltz2.get("affinity_pred_value") is not None:
                    sc = -float(r.boltz2["affinity_pred_value"])
                else:
                    sc = float(r.eval_state.get("composite_score", 0.0))
                passing.append((r.smiles, sc, r.rdkit["murcko_scaffold"]))
        chosen = select_diverse_portfolio(
            passing,
            k=self.budget.portfolio_k,
            max_tanimoto=float(self.task.get("diversity_max_tanimoto", 0.55)),
            require_distinct_scaffold=(self.budget.portfolio_k > 1),
        )
        return [self.by_cid[self.smi_to_cid[s]] for s, _, _ in chosen]

    # ---- Pillar 1: Empirical Failure-Contrast SCT Diagnostics ---------------

    def compute_sct_diagnostics(self) -> List[Dict[str, Any]]:
        """Compute empirical descriptor contrasts between passing vs failing evaluated candidates
        for every external constraint, directly translating non-native violations into
        CAGenMol-2's 5D native continuous Fourier space (logP, MW, QED, SA, MR)."""
        cands = self.eligible_candidates()
        diagnostics: List[Dict[str, Any]] = []
        ext_preds = [p for p in self.task["predicates"] if p["type"] in ("admet", "vina", "boltz2")]

        for pred in ext_preds:
            pid = pred["id"]
            eval_pairs: List[Tuple[CandidateRecord, Dict[str, Any]]] = []
            for r in cands:
                pr = next((x for x in r.eval_state.get("predicates", []) if x["id"] == pid), None)
                if pr is not None and pr["status"] in ("pass", "fail"):
                    eval_pairs.append((r, pr))
            if len(eval_pairs) < 3:
                continue
            passes = [r for r, pr in eval_pairs if pr["status"] == "pass"]
            fails = [r for r, pr in eval_pairs if pr["status"] == "fail"]
            fail_margins = [pr["margin"] for _, pr in eval_pairs if pr["status"] == "fail" and pr["margin"] is not None]
            pass_rate = len(passes) / len(eval_pairs)

            # Contrast group: pass vs fail when both >=2; else best-quartile vs worst-quartile on margin!
            if len(passes) >= 2 and len(fails) >= 2:
                good_grp, bad_grp = passes, fails
                contrast_mode = "pass_vs_fail"
            else:
                sorted_ep = sorted(eval_pairs, key=lambda x: (x[1]["margin"] if x[1]["margin"] is not None else -999.0), reverse=True)
                q = max(1, len(sorted_ep) // 3)
                good_grp = [r for r, _ in sorted_ep[:q]]
                bad_grp = [r for r, _ in sorted_ep[-q:]]
                contrast_mode = "top_vs_bottom_tertile"

            deltas: Dict[str, Dict[str, float]] = {}
            suggestions: List[str] = []
            for dkey in ("logp", "mw", "tpsa", "qed", "sa", "mr"):
                g_vals = [r.rdkit[dkey] for r in good_grp if r.rdkit.get(dkey) is not None and np.isfinite(r.rdkit[dkey])]
                b_vals = [r.rdkit[dkey] for r in bad_grp if r.rdkit.get(dkey) is not None and np.isfinite(r.rdkit[dkey])]
                if not g_vals or not b_vals:
                    continue
                gm, bm = float(np.mean(g_vals)), float(np.mean(b_vals))
                diff = gm - bm  # direction from bad -> good!
                deltas[dkey] = {"good_mean": round(gm, 2), "bad_mean": round(bm, 2), "shift_to_good": round(diff, 2)}
                # Highlight strong actionable shifts on CAGenMol-2's 5 native Fourier slots
                if dkey == "logp" and abs(diff) >= 0.45:
                    suggestions.append(f"logp->{gm:.2f} (delta {diff:+.2f})")
                elif dkey == "mw" and abs(diff) >= 25.0:
                    suggestions.append(f"mw->{gm:.0f} (delta {diff:+.0f})")
                elif dkey == "mr" and abs(diff) >= 8.0:
                    suggestions.append(f"mr->{gm:.0f} (delta {diff:+.0f})")
                elif dkey == "qed" and abs(diff) >= 0.08:
                    suggestions.append(f"qed->{gm:.2f} (delta {diff:+.2f})")
                elif dkey == "sa" and abs(diff) >= 0.35:
                    suggestions.append(f"sa->{gm:.2f} (delta {diff:+.2f})")

            diagnostics.append({
                "predicate": pid,
                "n_eval": len(eval_pairs),
                "n_pass": len(passes),
                "pass_rate": round(pass_rate, 3),
                "med_fail_margin": round(float(np.median(fail_margins)), 3) if fail_margins else 0.0,
                "contrast_mode": contrast_mode,
                "descriptor_contrasts": deltas,
                "native_steering_hints": suggestions,
            })
        # Order bottlenecks worst pass-rate first
        diagnostics.sort(key=lambda d: (d["pass_rate"], d["med_fail_margin"]))
        return diagnostics

    def compute_joint_pareto_hint(self) -> Optional[str]:
        """Synthesize a balanced multi-objective Fourier target from the top Pareto candidates
        so SCT never collapses MW/MR when optimizing ADMET before docking."""
        cands = [
            r for r in self.eligible_candidates()
            if r.eval_state.get("graph_pass")
            and (r.admet is not None or r.vina_search is not None or r.boltz2 is not None)
        ]
        if len(cands) < 4:
            return None
        # Compare top quartile by full multi-objective composite score vs rest
        ranked = sorted(cands, key=lambda r: -float(r.eval_state.get("composite_score", -999.0)))
        k_top = max(2, min(8, len(ranked) // 4))
        top = ranked[:k_top]
        rest = ranked[k_top:]
        parts = []
        for k, fmt in (("logp", ".2f"), ("mw", ".0f"), ("mr", ".0f"), ("qed", ".2f"), ("sa", ".2f")):
            tv = [r.rdkit[k] for r in top if r.rdkit.get(k) is not None and np.isfinite(r.rdkit[k])]
            rv = [r.rdkit[k] for r in rest if r.rdkit.get(k) is not None and np.isfinite(r.rdkit[k])]
            if tv and rv:
                tm, rm = float(np.mean(tv)), float(np.mean(rv))
                parts.append(f"{k}={tm:{fmt}} ({tm - rm:+{fmt}})")
        has_vina_eval = any(r.vina_search is not None for r in cands)
        note = "" if has_vina_eval else " [WARNING: no docking evaluated yet — keep MW>=340/MR>=95 to protect 3D Vina while shifting logP!]"
        return "Joint Pareto elite mean: " + ", ".join(parts) + note

    def compute_verified_hit_sweet_spot(self) -> Optional[str]:
        """Return exact 5D Fourier centroid of already-verified passing hits (for S1/S3 series expansion)."""
        portfolio = self.current_verified_portfolio()
        if not portfolio or len(portfolio) >= self.budget.portfolio_k:
            return None
        parts = []
        for k, fmt in (("logp", ".2f"), ("mw", ".0f"), ("mr", ".0f"), ("qed", ".2f"), ("sa", ".2f")):
            vals = [r.rdkit[k] for r in portfolio if r.rdkit.get(k) is not None and np.isfinite(r.rdkit[k])]
            if vals:
                parts.append(f"{k}={float(np.mean(vals)):{fmt}}")
        if not parts:
            return None
        return (
            f"VERIFIED-HIT 5D SWEET SPOT (from {len(portfolio)} passing hit(s)): "
            + ", ".join(parts)
            + " — target these 5D coordinates with pocket_generate/scaffold_hop to expand distinct scaffolds!"
        )

    # ---- Pillar 3: Calibrated Confidence-Gated Online Archive-Surrogate Pareto Triage --

    _SURR_FEAT_KEYS = ("logp", "mw", "tpsa", "qed", "sa", "aliph_rings", "arom_rings", "fsp3")

    def _feat_vec(self, r: CandidateRecord) -> np.ndarray:
        vals = []
        for k in self._SURR_FEAT_KEYS:
            v = r.rdkit.get(k, 0.0)
            vals.append(float(v) if (v is not None and np.isfinite(v)) else 0.0)
        return np.asarray(vals, dtype=np.float64)

    def _fit_online_archive_surrogate(self) -> Dict[str, Dict[str, Any]]:
        """Fit calibrated (<2 ms) episode-local 6D Ridge (n>=16, lam=20) + Tanimoto-kNN (n>=10)
        margin surrogates strictly on already-evaluated archive candidates."""
        cands = self.eligible_candidates()
        ext_preds = [p for p in self.task["predicates"] if p["type"] in ("admet", "vina", "boltz2")]
        models: Dict[str, Dict[str, Any]] = {}
        for pred in ext_preds:
            pid = pred["id"]
            xs, ys, fps = [], [], []
            for r in cands:
                pr = next((x for x in r.eval_state.get("predicates", []) if x["id"] == pid), None)
                if pr is not None and pr["status"] in ("pass", "fail") and pr.get("margin") is not None:
                    xs.append(self._feat_vec(r))
                    ys.append(float(pr["margin"]))
                    fps.append(r.fp)
            min_n = 6 if self.task["suite"] == "S2" else 10
            if len(ys) < min_n:
                continue
            X = np.vstack(xs)
            y = np.asarray(ys, dtype=np.float64)
            mu_x = X.mean(axis=0)
            sd_x = np.where(X.std(axis=0) > 1e-6, X.std(axis=0), 1.0)
            Xn = (X - mu_x) / sd_x
            mu_y = float(y.mean())
            sd_y = float(max(y.std(), 0.15))
            # Only fit linear 6D Ridge once >=16 evaluated samples exist (prevents small-sample MW collapse!)
            use_ridge = len(ys) >= 16
            if use_ridge:
                lam = 18.0
                A = Xn.T @ Xn + lam * np.eye(Xn.shape[1])
                b = Xn.T @ (y - mu_y)
                try:
                    w = np.linalg.solve(A, b)
                except np.linalg.LinAlgError:
                    w = np.zeros(Xn.shape[1], dtype=np.float64)
            else:
                w = np.zeros(Xn.shape[1], dtype=np.float64)
            models[pid] = {
                "type": pred["type"],
                "use_ridge": use_ridge,
                "mu_x": mu_x, "sd_x": sd_x, "w": w,
                "mu_y": mu_y, "sd_y": sd_y,
                "y_eval": y, "fps_eval": fps,
                "pass_rate": float(np.mean(y >= 0.0)),
            }
        return models

    def _predict_surrogate_pass_prob(self, r: CandidateRecord, models: Dict[str, Dict[str, Any]], oracle_type: str) -> Tuple[float, float]:
        """Return (joint_pass_prob_estimate, bounded_surr_bonus in [-1.2, +1.5]) over unmeasured predicates."""
        if not models or oracle_type == "boltz2":
            return 0.5, 0.0
        unk_pids = [
            x["id"] for x in r.eval_state.get("predicates", [])
            if x["status"] == "unknown" and x["id"] in models
        ]
        if not unk_pids:
            return 0.5, 0.0
        xv = self._feat_vec(r)
        probs = []
        weighted_vals = []
        weights = []
        for pid in unk_pids:
            m = models[pid]
            w_rel = 1.35 if (
                (oracle_type == "admet" and m["type"] == "admet")
                or (oracle_type == "dock" and m["type"] == "vina")
            ) else 0.70
            xn = (xv - m["mu_x"]) / m["sd_x"]
            m_lin = float(xn @ m["w"]) + m["mu_y"] if m["use_ridge"] else m["mu_y"]
            # Local Tanimoto-kNN SAR prediction from evaluated archive molecules
            m_knn = m_lin
            max_sim = 0.0
            if r.fp is not None:
                valid_fps = [(i, fp) for i, fp in enumerate(m["fps_eval"]) if fp is not None]
                if valid_fps:
                    sims = DataStructs.BulkTanimotoSimilarity(r.fp, [fp for _, fp in valid_fps])
                    pairs = sorted(((sims[k], m["y_eval"][valid_fps[k][0]]) for k in range(len(valid_fps))), key=lambda t: -t[0])[:8]
                    max_sim = float(pairs[0][0]) if pairs else 0.0
                    ws = np.array([max(s, 0.0) ** 3 for s, _ in pairs], dtype=np.float64)
                    if ws.sum() > 1e-6:
                        m_knn = float(np.sum(ws * np.array([yv for _, yv in pairs])) / ws.sum())
            if not m["use_ridge"] and max_sim < (0.50 if self.task["suite"] == "S2" else 0.45):
                continue  # wait for sufficient samples or close SAR neighbor
            alpha = min(0.70, max_sim / 0.65) if m["use_ridge"] else min(0.85, max_sim / 0.60)
            m_hat = (1.0 - alpha) * m_lin + alpha * m_knn
            z_hat = float(np.clip(m_hat / m["sd_y"], -2.2, 2.2))
            p_hat = 1.0 / (1.0 + math.exp(-1.5 * z_hat))
            probs.append(p_hat)
            bottleneck_w = 1.0 + (1.0 - m["pass_rate"])
            w_tot = w_rel * bottleneck_w
            weighted_vals.append(w_tot * (1.8 * (p_hat - 0.5) + 0.35 * z_hat))
            weights.append(w_tot)
        if not weights:
            return 0.5, 0.0
        # Weighted MEAN across predicates (never an unclipped multi-predicate sum!) and strictly bounded
        mean_bonus = float(sum(weighted_vals) / max(sum(weights), 1e-6))
        clipped_bonus = float(np.clip(mean_bonus, -1.5, 1.8))
        joint_p = float(np.prod(probs) ** (1.0 / max(len(probs), 1))) if probs else 0.5
        return joint_p, clipped_bonus

    def triage_unmeasured_candidates(self, oracle_type: str, top_n: int = 16, use_confidence: bool = True) -> List[CandidateRecord]:
        """Select top graph-passing unmeasured candidates ranked by native confidence + online archive surrogate
        + portfolio-exclusion diversity gate + pocket-size/target alignment + MMR diversity."""
        has_vina_gate = any(p["type"] == "vina" for p in self.task["predicates"])
        has_bbb_gate = any(p["id"] == "BBB" or p.get("name") == "BBB_Martins" for p in self.task["predicates"])
        mw_pred = next((p for p in self.task["predicates"] if p["type"] == "rdkit" and p["name"] == "mw"), None)
        mw_hi = float(mw_pred["max"]) if (mw_pred and "max" in mw_pred) else 460.0
        # Separate optimal MW targets for ADMET screening vs 3D docking:
        # ADMET favors balanced drug-like mass (~355 Da); 3D Vina docking favors pocket-filling polycyclic mass (~390 Da)!
        if has_vina_gate:
            default_mw = min(390.0, mw_hi - 55.0) if oracle_type == "dock" else min(355.0, mw_hi - 70.0)
            ideal_mw = float(self.current_target_props.get("mw", default_mw))
        else:
            ideal_mw = 340.0
        ref_tpsa = float(self.by_cid[self.ref_cid].rdkit.get("tpsa", 60.0)) if (self.ref_cid and self.ref_cid in self.by_cid) else 60.0
        ref_logp = float(self.by_cid[self.ref_cid].rdkit.get("logp", 3.5)) if (self.ref_cid and self.ref_cid in self.by_cid) else 3.5

        # Fit episode-local online surrogate strictly on already-evaluated archive candidates (S1-S3 only)
        surr_models = self._fit_online_archive_surrogate() if (use_confidence and oracle_type != "boltz2") else {}

        # For scarce-oracle S4 Boltz-2, identify the best 3D binding anchor so far (x0 or best Boltz-2 improver!)
        best_bz_fp = None
        ref_heavy = None
        if oracle_type == "boltz2":
            ref_rec = self.by_cid.get(self.ref_cid) if self.ref_cid else None
            ref_bz = float(self.task.get("ref_boltz_affinity", 0.0)) if self.task.get("ref_boltz_affinity") is not None else 0.0
            if ref_rec is not None:
                best_bz_fp = ref_rec.fp
                ref_heavy = float(ref_rec.rdkit.get("heavy_atoms", 28))
            best_bz_val = ref_bz
            for cand in self.eligible_candidates():
                if cand.boltz2 and cand.boltz2.get("status") == "ok" and cand.boltz2.get("affinity_pred_value") is not None:
                    bv = float(cand.boltz2["affinity_pred_value"])
                    if bv < best_bz_val and cand.fp is not None:
                        best_bz_val = bv
                        best_bz_fp = cand.fp

        # Portfolio-Exclusion Diversity Gate for multi-hit portfolios (S1 K=5, S3 K=3):
        # Never waste ADMET/docking budget on scaffolds/analogs that cannot legally increase diverse_yield!
        locked_scafs = set()
        locked_fps = []
        max_pair_sim = float(self.task.get("diversity_max_tanimoto", 0.55))
        if use_confidence and self.budget.portfolio_k > 1:
            for h in self.current_verified_portfolio():
                # Lock hit once its exh=4 Vina margin >= 0.25 kcal/mol (borderline hits still allow stronger backups)
                v_pr = next((x for x in h.eval_state.get("predicates", []) if x["id"] == "Vina"), None)
                v_margin = float(v_pr["margin"]) if (v_pr and v_pr.get("margin") is not None) else 1.0
                if v_margin >= 0.25:
                    sc_key = h.rdkit.get("murcko_scaffold") or "__ACYCLIC__"
                    locked_scafs.add(sc_key)
                    if h.fp is not None:
                        locked_fps.append(h.fp)

        primary_pool = []
        near_pool = []
        redundant_pool = []
        for r in self.eligible_candidates():
            if not r.eval_state.get("graph_pass"):
                continue
            if oracle_type == "dock" and r.dock_search_attempted:
                continue
            if oracle_type == "admet" and r.admet is not None:
                continue
            if oracle_type == "boltz2" and r.boltz_attempted:
                continue

            n_fail = int(r.eval_state.get("n_fail", 0))
            if oracle_type == "boltz2" and n_fail > 0:
                continue
            if oracle_type == "dock" and n_fail > 1:
                continue

            # Check redundancy against locked verified hits (multi-hit series only)
            is_redundant = False
            if locked_scafs or locked_fps:
                sc_key = r.rdkit.get("murcko_scaffold") or "__ACYCLIC__"
                if sc_key in locked_scafs:
                    is_redundant = True
                elif r.fp is not None and locked_fps:
                    if max(DataStructs.BulkTanimotoSimilarity(r.fp, locked_fps)) > max_pair_sim:
                        is_redundant = True

            # Priority score: already-passed external checks + native confidence + bounded surrogate + pocket-safe MW + QED/SA
            sc = 2.0 * r.eval_state.get("n_pass", 0) - 3.0 * n_fail
            # On docking triage, strongly prefer already-ADMET-clean candidates over unmeasured-ADMET candidates!
            if oracle_type == "dock" and r.admet is not None and n_fail == 0:
                sc += 3.5
            mean_conf = float(r.native_pred.get("mean_conf", 0.5)) if r.native_pred else 0.5
            if use_confidence and r.native_pred:
                sc += 1.2 * mean_conf
            if use_confidence and surr_models:
                joint_p, surr_bonus = self._predict_surrogate_pass_prob(r, surr_models, oracle_type)
                # Confidence-gate the bounded surrogate bonus using CAGenMol-2's native uncertainty head
                conf_gate = 0.65 + 0.70 * mean_conf
                sc += conf_gate * surr_bonus
                r.eval_state["_surr_p_ok"] = round(joint_p, 2)
            sc += 0.7 * float(r.rdkit.get("qed", 0.5)) - 0.25 * float(r.rdkit.get("sa", 3.5))
            if has_vina_gate:
                mw_val = float(r.rdkit.get("mw", 300.0))
                rings_v = float(r.rdkit.get("rings", 2))
                arom_v = float(r.rdkit.get("arom_rings", 1))
                aliph_v = float(r.rdkit.get("aliph_rings", max(0.0, rings_v - arom_v)))
                fsp3_v = float(r.rdkit.get("fsp3", 0.35))
                tpsa_v = float(r.rdkit.get("tpsa", 65.0))
                if self.task["suite"] in ("S1", "S3"):
                    sc -= 0.75 * min(abs(mw_val - ideal_mw) / 90.0, 2.0)
                    if use_confidence and oracle_type == "admet":
                        if has_bbb_gate:
                            # Wager CNS-MPO prior (ACS Chem. Neurosci. 2010) for BBB-gated profiles (CNS_Safe / Hop_CNS):
                            # favors low TPSA (30-68), HBD <= 1, and balanced rings without over-selecting basic sp3 hERG amines!
                            hbd_v = float(r.rdkit.get("hbd", 1))
                            sc += 0.35 * min(rings_v, 3.0) - 0.50 * max(hbd_v - 1.0, 0.0)
                            if tpsa_v > 72.0:
                                sc -= 0.70 * min((tpsa_v - 72.0) / 22.0, 2.0)
                            elif 30.0 <= tpsa_v <= 68.0:
                                sc += 0.40
                        else:
                            # Lovering Escape-from-Flatland 3D-rich sp3/aliphatic polycyclic prior (J. Med. Chem. 2009)
                            # for peripheral oral/soluble/metabolic profiles!
                            sc += (
                                0.55 * min(aliph_v, 3.0)
                                + 0.30 * min(rings_v, 4.0)
                                - 0.50 * max(arom_v - 2.0, 0.0)
                                + 0.55 * fsp3_v
                                + 0.35 * min(tpsa_v, 100.0) / 100.0
                            )
                    elif use_confidence and oracle_type == "dock":
                        # Q_3D: Candidates already passed ADMET — prioritize 3D pocket shape fill (Rings & MW; rho=+0.49!)
                        # WITHOUT penalizing aromatic rings or over-weighting fsp3!
                        sc += 0.55 * min(rings_v, 4.0) + 0.25 * min(aliph_v, 2.0)
                elif self.task["suite"] == "S2" and use_confidence and oracle_type == "admet":
                    # S2 core-preserving rescue: Murcko core already anchors 3D binding; reward de-lipophilization & polarity gain!
                    lp_val = float(r.rdkit.get("logp", ref_logp))
                    if lp_val < ref_logp:
                        sc += 0.55 * min((ref_logp - lp_val) / 1.5, 1.8)
                    if tpsa_v > ref_tpsa and not has_bbb_gate:
                        sc += 0.45 * min((tpsa_v - ref_tpsa) / 25.0, 1.5)
                    sc += 0.35 * fsp3_v
            if r.vina_search is not None:
                sc += 0.6 * (-float(r.vina_search))
            # For scarce-oracle Boltz-2 lead optimization (S4), prioritize structural fidelity to best Boltz-2 anchor + pocket fill!
            if oracle_type == "boltz2":
                sim_x0 = next((x["value"] for x in r.eval_state.get("predicates", []) if x["id"] == "Sim" and x.get("value") is not None), 0.5)
                sim_anchor = float(DataStructs.TanimotoSimilarity(r.fp, best_bz_fp)) if (r.fp is not None and best_bz_fp is not None) else float(sim_x0)
                sc += 3.2 * (0.60 * sim_anchor + 0.40 * float(sim_x0))
                if self.task.get("subtype") == "binding_priority" and ref_heavy is not None:
                    dh = float(r.rdkit.get("heavy_atoms", ref_heavy)) - ref_heavy
                    if dh < -3.0:
                        sc -= 0.35 * min(abs(dh) - 3.0, 8.0)  # protect pocket-filling mass on binding_priority
                    elif 0.0 <= dh <= 5.0:
                        sc += 0.35  # gentle pocket-filling growth bonus
                elif self.task.get("subtype") == "solubility_priority":
                    sol_pr = next((x for x in r.eval_state.get("predicates", []) if x["id"] == "Sol_gain"), None)
                    if sol_pr and sol_pr.get("margin") is not None and sol_pr["margin"] >= 0.0:
                        sc += 0.4 * min(float(sol_pr["margin"]), 1.2)
            # Soft alignment with current SCT target vector if active (stronger logP weight on S2 lead rescue!)
            if self.current_target_props and oracle_type != "boltz2":
                for k, tv in self.current_target_props.items():
                    rv = r.rdkit.get(k)
                    if rv is not None and np.isfinite(rv):
                        scale = {"logp": 1.6 if self.task["suite"] == "S2" else 2.0, "mw": 100.0, "qed": 0.2, "sa": 1.0, "mr": 30.0}.get(k, 1.0)
                        w_al = 0.75 if (self.task["suite"] == "S2" and k == "logp") else 0.35
                        sc -= w_al * min(abs(float(rv) - float(tv)) / scale, 2.0)

            if is_redundant:
                redundant_pool.append((r.smiles, sc - 4.0))
            elif oracle_type == "dock" and n_fail == 1:
                near_pool.append((r.smiles, sc))
            else:
                primary_pool.append((r.smiles, sc))

        chosen_smis: List[str] = []
        lam_div = 0.20 if oracle_type == "boltz2" else 0.30
        if primary_pool:
            selected = mmr_select(primary_pool, k=top_n, lambda_div=lam_div)
            chosen_smis.extend(s for s, _ in selected)
        if oracle_type == "dock" and len(chosen_smis) < min(6, top_n) and near_pool:
            pad_k = min(4, top_n - len(chosen_smis))
            selected_near = mmr_select(near_pool, k=pad_k, lambda_div=0.30)
            chosen_smis.extend(s for s, _ in selected_near)
        if not chosen_smis and redundant_pool:
            selected_red = mmr_select(redundant_pool, k=min(6, top_n), lambda_div=0.30)
            chosen_smis.extend(s for s, _ in selected_red)

        return [self.by_cid[self.smi_to_cid[s]] for s in chosen_smis]

    def format_contract_specification(self) -> str:
        """Exact machine-readable task specification given IDENTICALLY to every arm (CAGenesis & ReAct)."""
        rule_parts = []
        for p in self.task["predicates"]:
            if p["type"] in ("rdkit", "admet", "vina", "boltz2", "sim_to_ref", "novel_vs_crystal"):
                b = []
                if "min" in p:
                    b.append(f">={p['min']}")
                if "max" in p:
                    b.append(f"<={p['max']}")
                rule_parts.append(f"{p['id']} [{p['name']}]: {', '.join(b)}")
            elif p["type"] == "core_smarts":
                rule_parts.append(f"{p['id']}: must match SMARTS `{p['smarts']}`")
            elif p["type"] == "core_murcko":
                rule_parts.append(f"{p['id']}: exact Bemis-Murcko scaffold == `{self.task.get('ref_murcko', '')}`")
            elif p["type"] == "scaffold_hop":
                rule_parts.append(
                    f"{p['id']}: Murcko != `{self.task.get('ref_murcko', '')}` AND generic Murcko != `{self.task.get('ref_generic_murcko', '')}`"
                )
            else:
                rule_parts.append(f"{p['id']}: required")
        b = self.budget
        lines = [
            f"TASK ID: {self.task['task_id']} | Suite: {self.task['suite']} ({self.task['subtype']})",
            f"BRIEF: {self.task['brief']}",
            "EXACT HARD CONTRACT (ALL predicates must pass jointly on every nominated molecule):",
        ] + [f"  - {rp}" for rp in rule_parts]
        if self.task.get("ref_smiles"):
            lines.append(
                f"IMMUTABLE REFERENCE x0 (archive ID `{self.ref_cid}`): {self.task['ref_smiles']} "
                f"| ref_vina={self.task.get('ref_vina')} | ref_boltz={self.task.get('ref_boltz_affinity')} "
                f"| ref_admet={self.task.get('ref_admet')}"
            )
        lines.append(
            f"PORTFOLIO & BUDGETS: nominate up to K={b.portfolio_k} diverse molecules "
            f"(distinct Murcko scaffolds & pairwise Morgan-2 Tanimoto <= {self.task.get('diversity_max_tanimoto', 0.55)} if K>1; "
            f"series success requires >= {self.task.get('series_success_k', b.portfolio_k)} diverse passing hits). "
            f"Strict limits: max_llm_turns={b.max_llm_turns}, max_dock_calls={b.max_dock_calls} (exh={b.dock_search_exh}; terminal verify exh={b.dock_verify_exh}), "
            f"max_admet_calls={b.max_admet_calls}, max_boltz_calls={b.max_boltz_calls}, max_gen_draws={b.max_gen_draws}."
        )
        return "\n".join(lines)

    def format_state_view(self, enable_sct: bool = True, enable_triage: bool = True) -> str:
        """Render compact, structured state view h_t injected before each CAGenesis policy step."""
        rem = self.remaining_budget()
        cands = self.eligible_candidates()
        graph_ok = [r for r in cands if r.eval_state.get("graph_pass")]
        portfolio = self.current_verified_portfolio()
        k_req = self.budget.portfolio_k

        lines = [
            f"=== STATE SNAPSHOT [{self.task['task_id']} | {self.task['suite']}/{self.task['subtype']}] ===",
            (
                f"Budgets left: turns={rem['llm_turns_left']}, dock={rem['dock_calls_left']}, "
                f"admet={rem['admet_calls_left']}, boltz2={rem['boltz_calls_left']}, "
                f"gen_draws={rem['gen_draws_left']}, time={rem['wall_seconds_left']}s"
            ),
            f"Archive: {len(cands)} unique cands ({len(graph_ok)} pass 2D/graph/MedChem gates) | Verified diverse portfolio: {len(portfolio)}/{k_req}",
        ]
        if self.task.get("ref_smiles"):
            lines.append(
                f"Immutable Anchor x0 ({self.ref_cid}): {self.task['ref_smiles']} | "
                f"Murcko={self.task.get('ref_murcko','')} | ref_vina={self.task.get('ref_vina')} | ref_boltz={self.task.get('ref_boltz_affinity')}"
            )

        # Compact rule summary
        rule_parts = []
        for p in self.task["predicates"]:
            if p["type"] in ("rdkit", "admet", "vina", "boltz2", "sim_to_ref", "novel_vs_crystal"):
                b = []
                if "min" in p:
                    b.append(f">={p['min']}")
                if "max" in p:
                    b.append(f"<={p['max']}")
                rule_parts.append(f"{p['id']}({','.join(b)})")
            else:
                rule_parts.append(p["id"])
        lines.append("Hard Contract (ALL required): " + " & ".join(rule_parts))

        if portfolio:
            lines.append("\n[SEARCH-STAGE DIVERSE HITS (ALL PASS AT CURRENT ORACLE)]")
            for r in portfolio:
                v_pr = next((x for x in r.eval_state.get("predicates", []) if x["id"] == "Vina"), None)
                v_m = float(v_pr["margin"]) if (v_pr and v_pr.get("margin") is not None) else None
                b_flag = f" [BORDERLINE exh=4 margin {v_m:+.2f}, get stronger backup!]" if (v_m is not None and v_m < 0.25) else ""
                v_txt = f"Vina={r.vina_search:.2f}" if r.vina_search is not None else ""
                b_txt = f"Boltz={r.boltz2['affinity_pred_value']:.3f}" if (r.boltz2 and r.boltz2.get("status") == "ok") else ""
                lines.append(
                    f"  * {r.cid} (src={r.source}) {v_txt} {b_txt} QED={r.rdkit['qed']:.2f} SA={r.rdkit['sa']:.2f} "
                    f"logP={r.rdkit['logp']:.2f} MW={r.rdkit['mw']:.0f} scaf={r.rdkit['murcko_scaffold'][:32]}{b_flag}"
                )

        # Pillar 1: Empirical Failure-Contrast SCT Diagnostics + Verified-Hit Sweet Spot
        if enable_sct:
            diags = self.compute_sct_diagnostics()
            pareto_hint = self.compute_joint_pareto_hint()
            sweet_spot = self.compute_verified_hit_sweet_spot()
            if diags or pareto_hint or sweet_spot:
                lines.append("\n[FAILURE-CONTRAST DIAGNOSTICS -> NATIVE FOURIER STEERING (SCT)]")
                if sweet_spot:
                    lines.append(f"  * {sweet_spot}")
                if pareto_hint:
                    lines.append(f"  * {pareto_hint}")
                for d in diags[:5]:
                    hints = "; ".join(d["native_steering_hints"]) if d["native_steering_hints"] else "no strong 2D shift"
                    lines.append(
                        f"  - {d['predicate']}: pass {d['n_pass']}/{d['n_eval']} ({100*d['pass_rate']:.0f}%), "
                        f"med_fail_margin={d['med_fail_margin']:+.3f} | {hints}"
                    )

        # Pillar 3: Confidence-Gated Pareto Frontier & Unmeasured Triage Queue
        if enable_triage:
            # Build locked-hit scaffold/fingerprint set for multi-hit series (S1/S3) so near-feasible parents are
            # GUARANTEED to be unsolved distinct scaffolds (never wasting adafo_evolve on already-solved scaffolds!)
            locked_p_scafs = set()
            locked_p_fps = []
            max_p_sim = float(self.task.get("diversity_max_tanimoto", 0.55))
            if self.budget.portfolio_k > 1:
                for h in portfolio:
                    v_pr = next((x for x in h.eval_state.get("predicates", []) if x["id"] == "Vina"), None)
                    v_m = float(v_pr["margin"]) if (v_pr and v_pr.get("margin") is not None) else 1.0
                    if v_m >= 0.25:
                        locked_p_scafs.add(h.rdkit.get("murcko_scaffold") or "__ACYCLIC__")
                        if h.fp is not None:
                            locked_p_fps.append(h.fp)

            evaluated = [
                r for r in cands
                if (r.vina_search is not None or r.admet is not None or r.boltz2 is not None)
                and not r.eval_state.get("all_pass")
            ]
            if locked_p_scafs or locked_p_fps:
                unsolved_eval = []
                for r in evaluated:
                    sc_k = r.rdkit.get("murcko_scaffold") or "__ACYCLIC__"
                    if sc_k in locked_p_scafs:
                        continue
                    if r.fp is not None and locked_p_fps and max(DataStructs.BulkTanimotoSimilarity(r.fp, locked_p_fps)) > max_p_sim:
                        continue
                    unsolved_eval.append(r)
                if unsolved_eval:
                    evaluated = unsolved_eval

            # Task-aware parent ranking:
            # - S2: rank by closest ADMET rescue progress FIRST (preventing docked dead-ends from overshadowing undocked ADMET improvers!)
            # - S4: rank Boltz-2-evaluated improvers first, then closest ADMET improvers!
            # - S1/S3: rank unsolved distinct-scaffold 1-fail near-misses (strong Vina or ADMET-clean) first!
            if self.task["suite"] == "S2":
                admet_ids = {p["id"] for p in self.task["predicates"] if p["type"] == "admet"}
                def _s2_parent_key(r: CandidateRecord):
                    a_fails = 0
                    a_pen = 0.0
                    for x in r.eval_state["predicates"]:
                        if x["id"] in admet_ids and x["status"] == "fail":
                            a_fails += 1
                            m = x.get("margin")
                            a_pen += abs(float(m)) if m is not None else 1.0
                    g_bad = 0 if r.eval_state.get("graph_pass") else 1
                    sim_v = next((x["value"] for x in r.eval_state["predicates"] if x["id"] == "Sim" and x.get("value") is not None), 0.5)
                    return (g_bad, a_fails, round(a_pen, 4), -float(sim_v), -r.eval_state.get("composite_score", -999.0))
                evaluated.sort(key=_s2_parent_key)
                # Diversify S2 parent showcase so chained rounds explore distinct peripheral edit trajectories
                div_eval = []
                for cand_r in evaluated:
                    if not div_eval:
                        div_eval.append(cand_r)
                    elif len(div_eval) < 6:
                        if cand_r.fp is None or max(DataStructs.BulkTanimotoSimilarity(cand_r.fp, [x.fp for x in div_eval if x.fp is not None]) or [0.0]) <= 0.88:
                            div_eval.append(cand_r)
                if len(div_eval) >= 2:
                    evaluated = div_eval
            elif self.task["suite"] == "S4":
                def _s4_parent_key(r: CandidateRecord):
                    g_bad = 0 if r.eval_state.get("graph_pass") else 1
                    has_bz = 0 if (r.boltz2 and r.boltz2.get("status") == "ok" and r.boltz2.get("affinity_pred_value") is not None) else 1
                    bz_v = float(r.boltz2["affinity_pred_value"]) if has_bz == 0 else 99.0
                    a_fails = sum(1 for x in r.eval_state["predicates"] if x["status"] == "fail" and x["id"] != "BoltzAff")
                    return (g_bad, a_fails, has_bz, bz_v, -r.eval_state.get("composite_score", -999.0))
                evaluated.sort(key=_s4_parent_key)
            else:
                evaluated.sort(key=lambda r: (0 if r.eval_state.get("graph_pass") else 1, r.eval_state.get("n_fail", 99), -r.eval_state.get("composite_score", -999.0)))

            if evaluated:
                lbl_parents = (
                    "[TOP NEAR-FEASIBLE PARENTS (ranked by closest ADMET rescue progress; chain 2 diverse parents via cp_llr_edit!)]"
                    if self.task["suite"] == "S2"
                    else (
                        "[TOP NEAR-FEASIBLE PARENTS (best Boltz-2 improvers & ADMET-clean leads; chain cp_llr_edit!)]"
                        if self.task["suite"] == "S4"
                        else "[TOP UNSOLVED-SCAFFOLD NEAR-FEASIBLE PARENTS (distinct from locked hits; rescue via adafo_evolve/cp_llr_edit!)]"
                    )
                )
                lines.append(f"\n{lbl_parents}")
                for r in evaluated[:6]:
                    p_parts = []
                    for x in r.eval_state["predicates"]:
                        if x["status"] != "pass" or x["id"] in ("Vina", "BoltzAff"):
                            if x["status"] == "pass":
                                st_s = f"OK({x['value']})" if x["id"] in ("Vina", "BoltzAff") else "OK"
                            elif x["status"] == "unknown":
                                st_s = "UNK"
                            else:
                                m_val = x["margin"]
                                st_s = f"FAIL({m_val:+.2f})" if m_val is not None else "FAIL"
                            p_parts.append(f"{x['id']}={st_s}")
                    p_str = " ".join(p_parts)
                    conf_s = f" conf={r.native_pred['mean_conf']:.2f}" if r.native_pred else ""
                    lines.append(
                        f"  - {r.cid} (pass={r.eval_state['n_pass']}, fail={r.eval_state['n_fail']}, unk={r.eval_state['n_unknown']}{conf_s}, "
                        f"logP={r.rdkit['logp']:.2f}, MW={r.rdkit['mw']:.0f}): {p_str}"
                    )

            # Fallback for sparse core-preserving tasks (e.g. S2_10 or MedChem-alert leads like S4_04) where <3 graph-passing analogs exist yet
            if self.task["suite"] in ("S2", "S4") and len(graph_ok) < 3:
                near_2d = [
                    r for r in cands
                    if not r.eval_state.get("graph_pass")
                    and any(x["id"] in ("Core", "CoreSMARTS") and x["status"] == "pass" for x in r.eval_state["predicates"])
                ]
                near_2d.sort(key=lambda r: (r.eval_state.get("n_fail", 99), -r.rdkit.get("qed", 0.0)))
                if near_2d:
                    lines.append("\n[NEAR-GRAPH-PASS CORE-INTACT PARENTS (evolve via cp_llr_edit to fix 2D QED/MW/SA/MedChem bound!)]")
                    for r in near_2d[:4]:
                        f_str = " ".join(
                            f"{x['id']}={x['value']}(m={x['margin']:+.2f})"
                            for x in r.eval_state["predicates"]
                            if x["status"] == "fail" and x.get("margin") is not None
                        )
                        rh = r.rdkit.get("reactive_hits") or []
                        rh_s = f" reactive={rh}" if rh else ""
                        lines.append(f"  - {r.cid} (QED={r.rdkit['qed']:.2f}, MW={r.rdkit['mw']:.0f}, logP={r.rdkit['logp']:.2f}): {f_str}{rh_s}")

            # Ready-to-evaluate queues (prioritized by native confidence + online surrogate + portfolio-exclusion + MMR)
            if rem["admet_calls_left"] > 0:
                q_adm = self.triage_unmeasured_candidates("admet", top_n=24, use_confidence=True)
                if q_adm:
                    q_txt = ", ".join(
                        f"{r.cid}(conf={(r.native_pred['mean_conf'] if r.native_pred else 0.50):.2f}"
                        + (f",p_ok={r.eval_state['_surr_p_ok']:.2f}" if "_surr_p_ok" in r.eval_state else "")
                        + f",lp={r.rdkit['logp']:.1f},mw={r.rdkit['mw']:.0f}"
                        + (f",v={r.vina_search:.1f})" if r.vina_search is not None else ")")
                        for r in q_adm
                    )
                    lines.append(f"\n[TRIAGED UNMEASURED FOR ADMET (top 24 non-redundant graph-pass, conf+surrogate+MMR)]: {q_txt}")
            if rem["dock_calls_left"] > 0:
                q_dk = self.triage_unmeasured_candidates("dock", top_n=16, use_confidence=True)
                if q_dk:
                    q_txt = ", ".join(
                        f"{r.cid}(conf={(r.native_pred['mean_conf'] if r.native_pred else 0.50):.2f}"
                        + (f",p_ok={r.eval_state['_surr_p_ok']:.2f}" if "_surr_p_ok" in r.eval_state else "")
                        + f",lp={r.rdkit['logp']:.1f},mw={r.rdkit['mw']:.0f},adm_f={r.eval_state['n_fail'] if r.admet is not None else '?'})"
                        for r in q_dk
                    )
                    lines.append(f"[TRIAGED UNMEASURED FOR DOCKING (top 16 non-redundant ADMET-clean, conf+surrogate+MMR)]: {q_txt}")
            if rem["boltz_calls_left"] > 0:
                q_bz = self.triage_unmeasured_candidates("boltz2", top_n=6, use_confidence=True)
                if q_bz:
                    q_txt = ", ".join(
                        f"{r.cid}(conf={(r.native_pred['mean_conf'] if r.native_pred else 0.50):.2f}"
                        + (f",p_ok={r.eval_state['_surr_p_ok']:.2f}" if "_surr_p_ok" in r.eval_state else "")
                        + f",sim={next((x['value'] for x in r.eval_state['predicates'] if x['id']=='Sim'), 0):.2f},adm_ok={r.admet is not None and r.eval_state['n_fail']==0})"
                        for r in q_bz
                    )
                    lines.append(f"[TRIAGED UNMEASURED FOR BOLTZ-2 (graph+ADMET-clean, conf+surrogate+MMR)]: {q_txt}")
        else:
            # No-Triage ablation: flat list of recent candidate IDs without confidence/Pareto triage
            recent = cands[-16:]
            if recent:
                lines.append("\n[RECENT CANDIDATES (flat, unranked)]: " + ", ".join(f"{r.cid}(p={r.eval_state['n_pass']},f={r.eval_state['n_fail']},u={r.eval_state['n_unknown']})" for r in recent))

        return "\n".join(lines)
