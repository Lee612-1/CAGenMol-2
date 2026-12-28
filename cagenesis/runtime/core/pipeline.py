"""Pipeline orchestration: pocket -> generate -> (EFO) -> (dock) -> rank+diversity.

One entry point, `run_generation`, drives the whole flow for a `GenerateRequest`
and returns a `JobResult`-shaped dict. Runs in the `genmol` env (called from the
job worker thread). Stages emit progress through the callback the job manager
supplies. The two-env boundary is already crossed at pocket-prep time (the record
holds the encoded pocket), so this module never touches the drugclip env.

Modes:
  * docking=none  -> fast property path: generate+filter, rank by closeness to
    the property targets (QED fallback), diversity-select. No docking, ~1-2 min.
  * docking=fast  -> qvina-only consensus over the generated pool, then
    diversity-select + pose export for the delivered set.
  * docking=full  -> if efo.enabled, evolve with the ConsensusDockScore oracle
    first; then 3-engine consensus + diversity + pose/complex export. Background.
"""
from __future__ import annotations

import sys
from typing import Dict, List, Optional

import numpy as np

from .config import settings, PROP_BOUNDS, SCORING_DEFAULTS
from .generation import GenerationEngine, ConditionSampler, REAL_SLOTS
from .docking import DockingEngine

sys.path.insert(0, str(settings.paths.src_dir))
from genmol.diversity import diversity_select, DiversityConfig, functional_class, class_histogram  # noqa: E402
from genmol.chem_filters import MedChemFilter          # noqa: E402


_flt = MedChemFilter()   # for per-molecule flag annotation on delivered set


def _flags(smiles: str) -> dict:
    r = _flt.check(smiles, compute_props=False)
    reasons = r.reasons
    return {
        "passed": r.passed,
        "hydrazine": any("hydraz" in x.lower() for x in reasons),
        "pains_brenk": any("alert" in x.lower() for x in reasons),
        "reactive": bool(r.flags.get("blacklist")) and
                    not any("hydraz" in x.lower() for x in reasons),
        "reasons": reasons,
    }


def _targets(properties: Dict[str, dict]) -> Dict[str, float]:
    """Collapse fixed/range settings into a single target value per slot
    (range -> midpoint) for the fast-path closeness ranking."""
    out = {}
    for slot, s in (properties or {}).items():
        if slot not in REAL_SLOTS:
            continue
        if s.get("mode") == "fixed" and s.get("value") is not None:
            out[slot] = float(s["value"])
        elif s.get("mode") == "range" and s.get("lo") is not None and s.get("hi") is not None:
            out[slot] = 0.5 * (float(s["lo"]) + float(s["hi"]))
    return out


def _scoring(request: dict) -> dict:
    """Merge UI-supplied scoring weights/constraints over SCORING_DEFAULTS."""
    sc = dict(SCORING_DEFAULTS)
    sc.update(request.get("scoring") or {})
    return sc


def _hinge(x: float, lo: float, hi: float) -> float:
    """Distance outside the [lo, hi] window (0 inside)."""
    if x < lo:
        return lo - x
    if x > hi:
        return x - hi
    return 0.0


def _ro5_violations(smiles: str, mw, logp) -> int:
    """Lipinski Rule-of-Five violation count {MW>500, logP>5, HBD>5, HBA>10}."""
    v = int((mw or 0) > 500) + int((logp or 0) > 5)
    try:
        from rdkit import Chem
        from rdkit.Chem import Lipinski
        m = Chem.MolFromSmiles(smiles)
        if m is not None:
            v += int(Lipinski.NumHDonors(m) > 5) + int(Lipinski.NumHAcceptors(m) > 10)
    except Exception:
        pass
    return v


def _closeness_scores(results: List[dict], targets: Dict[str, float],
                      scoring: dict) -> np.ndarray:
    """Fast-path (no docking) ranking score, higher = better.

    Mirrors the multi-objective reward without a binding term: closeness to the
    property targets + QED and SA-ease bonuses, with the same drug-likeness /
    synthesizability constraints as the docking path. Infeasible molecules
    (constraint violation > 0) are pushed below every feasible one ("不达标压到
    最后"); among infeasible, the least-violating ranks higher.
    """
    n = len(results)
    score = np.zeros(n, dtype=np.float32)
    w_qed = float(scoring.get("w_qed", 1.0))
    w_sa = float(scoring.get("w_sa", 1.0))
    sa_target = float(scoring.get("sa_target", 2.5))
    qed_min = float(scoring.get("qed_min", 0.55))
    sa_max = float(scoring.get("sa_max", 3.5))
    ro5_max = int(scoring.get("ro5_max_violations", 1))
    mw_lo, mw_hi = float(scoring.get("mw_lo", 320.0)), float(scoring.get("mw_hi", 500.0))
    logp_lo, logp_hi = float(scoring.get("logp_lo", 0.0)), float(scoring.get("logp_hi", 4.0))
    FEASIBLE_BONUS = 100.0   # dwarfs every objective term so feasible sorts first

    for i, r in enumerate(results):
        qed, sa = r.get("qed"), r.get("sa")
        mw, logp = r.get("mw"), r.get("logp")
        if qed is None:   # invalid molecule
            score[i] = -1e6
            continue
        s = 0.0
        for slot, tgt in targets.items():
            val = r.get(slot)
            if val is None:
                continue
            lo, hi = PROP_BOUNDS.get(slot, (0.0, 1.0))
            span = (hi - lo) or 1.0
            s -= abs(val - tgt) / span
        s += w_qed * float(qed)
        if sa is not None:
            s += w_sa * (sa_target - float(sa)) * 0.2   # scaled to QED range
        # constraint violation (0 == feasible)
        viol = max(0.0, qed_min - float(qed))
        if sa is not None:
            viol += max(0.0, float(sa) - sa_max)
        viol += 0.01 * _hinge(float(mw or 0.0), mw_lo, mw_hi)
        viol += _hinge(float(logp or 0.0), logp_lo, logp_hi)
        viol += max(0, _ro5_violations(r["smiles"], mw, logp) - ro5_max)
        score[i] = (FEASIBLE_BONUS + s) if viol <= 1e-9 else (-viol)
    return score


def run_generation(request: dict, progress_cb=None, pocket_record: Optional[dict] = None,
                   job_dir: Optional[str] = None) -> dict:
    """Execute a generation request. `request` is a GenerateRequest.model_dump().
    `pocket_record` is the loaded pocket dict (None for mol-only). Returns a dict
    with candidates / class_histogram / stats / error."""
    def cb(stage, detail="", cur=0, total=0):
        if progress_cb:
            progress_cb(stage, detail, cur, total)

    properties = request.get("properties", {})
    docking_mode = request.get("docking", "none")
    efo = request.get("efo", {}) or {}
    n_deliver = int(request.get("n_deliver", 50))
    apply_filter = bool(request.get("apply_medchem_filter", True))
    seed = int(request.get("seed", 0))

    gen = GenerationEngine()
    dock = DockingEngine(n_procs=int(request.get("n_procs", 8)))

    # ---- 1. seed pool via generation (filtered) ----
    cb("seed", "generating pool", 0, 1)
    pool_target = max(n_deliver * 3, int(request.get("num_samples", 200)))
    if docking_mode == "none":
        pool_target = int(request.get("num_samples", 200))

    def gen_progress(collected, target, rounds):
        cb("seed", f"round {rounds}", collected, target)

    pool = gen.generate(
        pocket_record=pocket_record,
        properties=properties,
        n_target=pool_target,
        num_samples=32,
        softmax_temp=float(request.get("softmax_temp", 0.7)),
        randomness=float(request.get("randomness", 0.6)),
        top_p=float(request.get("top_p", 0.95)),
        cfg_scale=float(request.get("cfg_scale", 1.0)),
        apply_medchem_filter=apply_filter,
        seed=seed,
        progress_cb=gen_progress,
    )
    if not pool:
        return {"candidates": [], "class_histogram": {}, "stats": {},
                "error": "no molecules survived generation + filtering"}

    # ---- 2. optional EFO evolution (docking-oracle; full mode only) ----
    if efo.get("enabled") and docking_mode == "full" and pocket_record is not None:
        cb("efo", "evolving with docking oracle", 0, int(efo.get("n_iter", 6)))
        pool = _run_efo(gen, pocket_record, properties, efo, request, job_dir, seed, cb)

    # ---- 3. rank ----
    cfg = DiversityConfig(
        max_per_scaffold=(None if int(request.get("max_per_scaffold", 3)) <= 0
                          else int(request.get("max_per_scaffold", 3))),
        max_frac_per_class=(None if float(request.get("max_frac_per_class", 0.35)) <= 0
                            else float(request.get("max_frac_per_class", 0.35))),
        mmr_lambda=float(efo.get("diversity_lambda", 0.5)),
    )

    if docking_mode == "none":
        # fast property path: properties from TDC oracles, closeness rank
        cb("rank", "scoring properties", 0, 1)
        props = dock.properties(pool)
        results = []
        for i, smi in enumerate(pool):
            valid = bool(props["valid"][i])
            results.append({
                "smiles": smi, "scaffold": "",
                "qed": float(props["qed"][i]) if valid else None,
                "sa": float(props["sa"][i]) if valid else None,
                "mw": float(props["mw"][i]) if valid else None,
                "logp": float(props["logp"][i]) if valid else None,
                "consensus": None, "qvina": None, "smina": None,
                "gnina_cnnscore": None, "gnina_cnnaffinity": None,
                "n_hbonds": None, "tanimoto_to_ref": None, "_pose_pdbqt": None,
            })
        scores = _closeness_scores(results, _targets(properties), _scoring(request))
        sel = diversity_select(pool, list(scores), n=n_deliver, config=cfg)
        delivered = [results[i] for i in sel]
    else:
        cb("dock", f"{docking_mode} docking", 0, len(pool))
        results = dock.dock(pool, pocket_record, job_dir, mode=docking_mode,
                            progress_cb=lambda st, d, c, t: cb(st, d, c, t))
        consensus = [r["consensus"] for r in results]
        cb("rank", "diversity selection", 0, 1)
        sel = diversity_select(pool, consensus, n=n_deliver, config=cfg)
        delivered = [results[i] for i in sel]
        dock.export_poses(delivered, pocket_record, job_dir)
        dock.cleanup_poses(results, delivered)

    # ---- 4. annotate + assemble ----
    candidates = []
    for rank_i, r in enumerate(delivered):
        smi = r["smiles"]
        candidates.append({
            "rank": rank_i,
            "smiles": smi,
            "functional_class": functional_class(smi),
            "scaffold": r.get("scaffold") or "",
            "qed": r.get("qed"), "sa": r.get("sa"), "mw": r.get("mw"), "logp": r.get("logp"),
            "consensus": r.get("consensus"), "qvina": r.get("qvina"), "smina": r.get("smina"),
            "gnina_cnnscore": r.get("gnina_cnnscore"),
            "gnina_cnnaffinity": r.get("gnina_cnnaffinity"),
            "n_hbonds": r.get("n_hbonds"),
            "tanimoto_to_ref": r.get("tanimoto_to_ref"),
            "flags": _flags(smi),
            "pose_sdf_url": r.get("pose_sdf"),
            "complex_pdb_url": r.get("complex_pdb"),
        })

    hist = class_histogram([c["smiles"] for c in candidates])
    stats = {
        "n_pool": float(len(pool)),
        "n_delivered": float(len(candidates)),
        "n_unique_scaffolds": float(len({functional_class(c["smiles"]) for c in candidates})),
    }
    if candidates and candidates[0].get("consensus") is not None:
        cons = [c["consensus"] for c in candidates if c["consensus"] is not None]
        stats["consensus_best"] = float(max(cons))
        stats["consensus_mean"] = float(np.mean(cons))
    cb("done", "complete", 1, 1)
    return {"candidates": candidates, "class_histogram": hist, "stats": stats, "error": None}


def _run_efo(gen, pocket_record, properties, efo, request, job_dir, seed, cb) -> List[str]:
    """Multi-objective docking-oracle evolution: NSGA-II over {binding, QED,
    SA-ease} with drug-likeness / synthesizability constraints, + DiverseEFO for
    range conditions. Returns the evolved survivor SMILES pool (binding-primary).
    """
    import os
    sys.path.insert(0, str(settings.paths.scripts_dir))
    import dock_consensus as dc
    from efo_inference import EFO
    from eval_sbdd import receptor_to_pdbqt
    from generate_wetlab_candidates import DiverseEFO

    work = os.path.join(job_dir, "_efo"); os.makedirs(work, exist_ok=True)
    rec_pdbqt = receptor_to_pdbqt(pocket_record["receptor_pdb"],
                                  os.path.join(job_dir, "receptor_pdbqt"))
    center = pocket_record["ligand_center"]
    box_size = tuple(pocket_record["box_size"])

    ref_vina = 0.0
    if pocket_record.get("ligand_smiles"):
        rv = dc.dock_qvina_batch([pocket_record["ligand_smiles"]], rec_pdbqt, center,
                                 work, str(settings.paths.qvina), 1, 8, 120, box_size)[0][0]
        ref_vina = 0.0 if rv >= dc.FAILED else float(rv)

    sc = _scoring(request)
    score_fn = dc.MultiObjectiveDockScore(
        receptor_pdbqt=rec_pdbqt, receptor_pdb=pocket_record["receptor_pdb"],
        box_center=center, work_dir=work, vina_binary=str(settings.paths.qvina),
        n_procs=int(request.get("n_procs", 8)), exh=4, timeout_s=90,
        box_size=box_size, ref_vina=ref_vina,
        w_hbond=float(sc["w_hbond"]), sa_target=float(sc["sa_target"]),
        qed_min=float(sc["qed_min"]), sa_max=float(sc["sa_max"]),
        ro5_max_violations=int(sc["ro5_max_violations"]),
        mw_lo=float(sc["mw_lo"]), mw_hi=float(sc["mw_hi"]),
        logp_lo=float(sc["logp_lo"]), logp_hi=float(sc["logp_hi"]))

    sampler = gen._sampler(None)   # reuse loaded model; EFO seed/mutate inherit filter via sampler.mol_filter
    from genmol.chem_filters import structural_filter
    sampler.mol_filter = structural_filter()

    e = EFO(sampler, pocket_record, score_fn=score_fn,
            mask_frac_lo=float(efo.get("mask_frac_lo", 0.10)),
            mask_frac_hi=float(efo.get("mask_frac_hi", 0.40)),
            softmax_temp=float(request.get("softmax_temp", 0.75)),
            randomness=float(request.get("randomness", 0.65)),
            min_add_len=40, seed=seed,
            diversity_lambda=float(efo.get("diversity_lambda", 0.6)),
            selection="pareto",
            objective_weights=[float(sc["w_binding"]), float(sc["w_qed"]),
                               float(sc["w_sa"])])
    e.top_p = float(request.get("top_p", 0.92))

    # range/fixed conditions -> DiverseEFO per-row draw
    ranges = {}
    for slot, s in (properties or {}).items():
        if slot not in REAL_SLOTS:
            continue
        if s.get("mode") == "range":
            ranges[slot] = (float(s["lo"]), float(s["hi"]))
        elif s.get("mode") == "fixed":
            ranges[slot] = (float(s["value"]), float(s["value"]))
    if ranges:
        DiverseEFO(e, ranges, seed=seed)

    n_iter = int(efo.get("n_iter", 8))

    def efo_progress(it, total, nf, npool):
        cb("efo", f"round {it}/{total} · feasible {nf}/{npool}", it, total)

    pool = e.run(n_iter=n_iter, n_seed=int(efo.get("n_seed", 600)),
                 top_k=int(efo.get("top_k", 128)),
                 n_children_per_parent=int(efo.get("n_children_per_parent", 4)),
                 mutate_batch=64, score_batch=int(request.get("n_procs", 8)) * 4,
                 verbose=False, progress_cb=efo_progress)
    final_pool = int(request.get("final_pool", max(request.get("n_deliver", 50) * 4, 200)))
    return [s for s, _ in pool[:final_pool]]
