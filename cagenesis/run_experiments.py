"""Resumable, crash-safe multi-worker experiment orchestrator for MolDesign-MC (strictly GPU 3)."""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

# Load RDKit before Torch!
import rdkit  # noqa: F401

from .agents import METHOD_CONFIGS, run_agent_episode
from .baselines import run_fixed_adafo, run_mo_adafo, run_zeroshot_filter
from .cagenmol_engine import CAGenMolEngine
from .config import DEFAULT_LLM_BASE_URL, DEFAULT_LLM_MODEL, DEFAULT_REASONING_EFFORT, REMOTE_ROOT
from .llm_client import LLMClient
from .oracles import ADMETService, Boltz2Service, DockingService

NON_AGENT_METHODS = {"zeroshot_filter", "fixed_adafo", "mo_adafo"}


def _load_pocket_features(task: Dict[str, Any], required: bool = False) -> Optional[Dict[str, Any]]:
    npz_path = task.get("features_npz")
    if not npz_path or not os.path.isfile(npz_path):
        if required:
            raise FileNotFoundError(f"Missing required pocket feature file for {task['task_id']}: {npz_path}")
        return None
    arr = np.load(npz_path)
    rec: Dict[str, Any] = {}
    for k in arr.files:
        rec[k] = arr[k]
    return rec


def run_suite_batch(
    tasks_path: Path,
    out_dir: Path,
    methods: Sequence[str],
    suites: Sequence[str],
    seeds: Sequence[int],
    task_ids: Optional[Sequence[str]] = None,
    llm_model: str = DEFAULT_LLM_MODEL,
    llm_base_url: str = DEFAULT_LLM_BASE_URL,
    reasoning_effort: str = DEFAULT_REASONING_EFFORT,
    gpu_id: str = "3",
    workers: int = 4,
    dock_workers: int = 24,
):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    episodes_dir = out_dir / "episodes"
    episodes_dir.mkdir(parents=True, exist_ok=True)
    summary_jsonl = out_dir / "summary.jsonl"

    tasks_sha = hashlib.sha256(tasks_path.read_bytes()).hexdigest()
    all_tasks = [json.loads(line) for line in open(tasks_path)]
    selected_tasks = [
        t for t in all_tasks
        if t["suite"] in suites and (not task_ids or t["task_id"] in task_ids)
    ]
    print(f"[RUNNER] Loaded {len(selected_tasks)} tasks (sha={tasks_sha[:12]}) across suites={list(suites)}, methods={list(methods)}, seeds={list(seeds)}, model={llm_model}, gpu={gpu_id}, workers={workers}", flush=True)

    # Build job list and skip already-completed jobs matching tasks_sha + reasoning_effort (resume-safe!)
    jobs = []
    skipped = 0
    for m in methods:
        for seed in seeds:
            for t in selected_tasks:
                mdl_tag = llm_model if m not in NON_AGENT_METHODS else "none"
                ep_file = episodes_dir / f"{m}__{mdl_tag}__{t['task_id']}__s{seed}.json"
                if ep_file.is_file() and ep_file.stat().st_size > 200:
                    try:
                        prev = json.loads(ep_file.read_text())
                        if (
                            prev.get("tasks_sha256") == tasks_sha
                            and (m in NON_AGENT_METHODS or prev.get("reasoning_effort") == reasoning_effort)
                            and prev.get("termination_reason")
                            and not str(prev["termination_reason"]).startswith("llm_error")
                        ):
                            skipped += 1
                            continue
                    except Exception:
                        pass
                jobs.append((m, seed, t, ep_file))

    print(f"[RUNNER] Pending jobs: {len(jobs)} (already completed & skipped: {skipped})", flush=True)
    if not jobs:
        print("[RUNNER] Nothing to run; all requested jobs already complete.", flush=True)
        return

    needs_gen = any((m in NON_AGENT_METHODS) or METHOD_CONFIGS[m].use_generator for m in methods)
    needs_boltz = any(t["suite"] == "S4" for _, _, t, _ in jobs)

    gpu_lock = threading.Lock()
    engine = CAGenMolEngine(gpu_lock=gpu_lock) if needs_gen else None
    if engine:
        print(f"[RUNNER] Loaded CAGenMol-2 on GPU {gpu_id} in {engine.load_seconds:.2f}s", flush=True)

    docking = DockingService(max_workers=dock_workers)
    admet = ADMETService()
    boltz2 = Boltz2Service(gpu_id=gpu_id, gpu_lock=gpu_lock) if needs_boltz else None

    write_lock = threading.Lock()
    done_cnt = [0]
    t_global = time.monotonic()

    def _run_one(job):
        method, seed, task, ep_file = job
        need_pocket = (method in NON_AGENT_METHODS) or (METHOD_CONFIGS[method].use_generator and METHOD_CONFIGS[method].enable_pocket)
        pocket_rec = _load_pocket_features(task, required=need_pocket)
        if method == "zeroshot_filter":
            assert engine is not None
            rec = run_zeroshot_filter(task, pocket_rec, engine, docking, admet, boltz2, seed=seed)
        elif method == "fixed_adafo":
            assert engine is not None
            rec = run_fixed_adafo(task, pocket_rec, engine, docking, admet, boltz2, seed=seed)
        elif method == "mo_adafo":
            assert engine is not None
            rec = run_mo_adafo(task, pocket_rec, engine, docking, admet, boltz2, seed=seed)
        else:
            cfg = METHOD_CONFIGS[method]
            llm = LLMClient(base_url=llm_base_url, model=llm_model, reasoning_effort=reasoning_effort)
            try:
                rec = run_agent_episode(cfg, task, pocket_rec, llm, engine, docking, admet, boltz2, seed=seed)
            finally:
                llm.close()

        rec["tasks_sha256"] = tasks_sha
        rec["reasoning_effort"] = reasoning_effort if method not in NON_AGENT_METHODS else None

        # Unique per-thread atomic temp file so concurrent writers never collide
        tmp = ep_file.with_name(f"{ep_file.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(rec, ensure_ascii=False, indent=2) + "\n")
        tmp.replace(ep_file)

        summary_row = {
            "task_id": rec["task_id"],
            "suite": rec["suite"],
            "subtype": rec["subtype"],
            "cluster_id": rec["cluster_id"],
            "method": rec["method"],
            "model": rec["model"],
            "seed": rec["seed"],
            "termination_reason": rec["termination_reason"],
            "explicit_nominated": rec["explicit_nominated"],
            "wall_seconds": rec["wall_seconds"],
            "costs": rec["costs"],
            "hit1_success": rec["primary"]["hit1_success"],
            "series_success": rec["primary"]["series_success"],
            "diverse_yield": rec["primary"]["diverse_yield"],
            "portfolio_k": rec["primary"]["portfolio_k"],
            "yield_fraction": rec["primary"]["yield_fraction"],
            "best_qual_vina": rec["primary"]["best_qual_vina"],
            "mean_qual_vina": rec["primary"]["mean_qual_vina"],
            "best_qual_boltz": rec["primary"]["best_qual_boltz"],
            "best_composite": rec["primary"]["best_composite"],
            "best_pass_frac": rec["primary"]["best_pass_frac"],
            "archive_hit1": rec["archive_best_diagnostic"]["hit1_success"],
            "archive_yield": rec["archive_best_diagnostic"]["diverse_yield"],
            "episode_file": str(ep_file),
        }
        with write_lock:
            with open(summary_jsonl, "a") as sf:
                sf.write(json.dumps(summary_row, ensure_ascii=False) + "\n")
            done_cnt[0] += 1
            elapsed = time.monotonic() - t_global
            p = rec["primary"]
            print(
                f"  [{done_cnt[0]:3d}/{len(jobs)}] {method:20s} {task['task_id']} s{seed} | "
                f"hit1={p['hit1_success']} series={p['series_success']} yield={p['diverse_yield']}/{p['portfolio_k']} "
                f"vina={p['best_qual_vina']} bz={p['best_qual_boltz']} | "
                f"turns={rec['costs']['llm_turns']} dk={rec['costs']['dock_calls']} adm={rec['costs']['admet_calls']} "
                f"bz_c={rec['costs']['boltz_calls']} t={rec['wall_seconds']:.1f}s ({rec['termination_reason']}) [tot={elapsed:.0f}s]",
                flush=True,
            )
        return summary_row

    # Keep Boltz-2 suites sequential or low-concurrency on GPU 3, docking suites parallel
    eff_workers = min(workers, 2) if (needs_boltz and set(suites) == {"S4"}) else workers
    try:
        if eff_workers <= 1:
            for job in jobs:
                _run_one(job)
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=eff_workers) as ex:
                futs = [ex.submit(_run_one, j) for j in jobs]
                for fut in concurrent.futures.as_completed(futs):
                    fut.result()
    finally:
        admet.shutdown()
        docking.shutdown()

    print(f"[RUNNER] Completed all {len(jobs)} jobs in {time.monotonic() - t_global:.1f}s!", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default=str(REMOTE_ROOT / "benchmark/tasks.jsonl"))
    ap.add_argument("--out-dir", default=str(REMOTE_ROOT / "runs/main"))
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--suites", nargs="+", default=["S1", "S2", "S3"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--task-ids", nargs="*", default=None)
    ap.add_argument("--model", default=DEFAULT_LLM_MODEL)
    ap.add_argument("--base-url", default=DEFAULT_LLM_BASE_URL)
    ap.add_argument("--reasoning-effort", default=DEFAULT_REASONING_EFFORT)
    ap.add_argument("--gpu", default="3")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dock-workers", type=int, default=24)
    args = ap.parse_args()

    run_suite_batch(
        tasks_path=Path(args.tasks),
        out_dir=Path(args.out_dir),
        methods=args.methods,
        suites=args.suites,
        seeds=args.seeds,
        task_ids=args.task_ids or None,
        llm_model=args.model,
        llm_base_url=args.base_url,
        reasoning_effort=args.reasoning_effort,
        gpu_id=args.gpu,
        workers=args.workers,
        dock_workers=args.dock_workers,
    )


if __name__ == "__main__":
    main()
