"""Docking + consensus ranking for the demo (genmol env).

Wraps `scripts/dock_consensus.py` into two modes:
  * fast — qvina only; a quick per-molecule affinity + H-bonds + properties,
    enough for the interactive UI to rank without the 44-min full pipeline;
  * full — qvina + smina/Vinardo + gnina CNN consensus, poses + complexes
    exported for the 3D viewer, reproducing (and upgrading) the campaign.

Both return a list of structured result dicts (one per input SMILES) that the
pipeline maps into `schemas.Candidate`. Property values come from
`dock_consensus.compute_properties` (TDC oracles), so fast mode still reports
QED/SA/MW/logP even without docking-derived fields.
"""
from __future__ import annotations

import os
import sys
from typing import Dict, List, Optional, Sequence

import numpy as np

from .config import settings

sys.path.insert(0, str(settings.paths.scripts_dir))
sys.path.insert(0, str(settings.paths.src_dir))
import dock_consensus as dc                    # noqa: E402
from eval_sbdd import receptor_to_pdbqt        # noqa: E402


def _z(x: np.ndarray, valid: np.ndarray) -> np.ndarray:
    v = x[valid]
    if v.size < 2:
        return np.zeros_like(x)
    mu, sd = float(v.mean()), float(v.std() + 1e-6)
    return (x - mu) / sd


class DockingEngine:
    def __init__(self, n_procs: int = 8):
        self.n_procs = n_procs
        self.qvina = str(settings.paths.qvina)
        self.smina = str(settings.paths.smina)
        self.gnina = str(settings.paths.gnina)

    def receptor_pdbqt(self, record: dict, job_dir: str) -> str:
        cache = os.path.join(job_dir, "receptor_pdbqt")
        os.makedirs(cache, exist_ok=True)
        return receptor_to_pdbqt(record["receptor_pdb"], cache)

    # ---- properties only (no docking) ---------------------------------------
    def properties(self, smiles: Sequence[str]) -> Dict[str, np.ndarray]:
        return dc.compute_properties(list(smiles))

    # ---- dock -----------------------------------------------------------------
    def dock(
        self,
        smiles: Sequence[str],
        record: dict,
        job_dir: str,
        *,
        mode: str = "fast",            # "fast" | "full"
        exhaustiveness: int = 8,
        vina_timeout_s: int = 120,
        smina_timeout_s: int = 200,
        gnina_timeout_s: int = 180,
        w_disagree: float = 0.5,
        w_cnn: float = 0.5,
        progress_cb=None,
    ) -> List[dict]:
        """Dock + score every molecule. Returns per-molecule dicts in INPUT order
        (not sorted), each carrying `consensus` and an internal `_pose_pdbqt` path
        kept on disk for later export. `mode='fast'` skips smina+gnina."""
        smiles = list(smiles)
        n = len(smiles)
        center = record["ligand_center"]
        box_size = tuple(record["box_size"])
        dock_work = os.path.join(job_dir, "_dock")
        os.makedirs(dock_work, exist_ok=True)
        receptor_pdbqt = self.receptor_pdbqt(record, job_dir)
        receptor_pdb = record["receptor_pdb"]
        ligand_smiles = record.get("ligand_smiles")

        # qvina (always), keep poses
        if progress_cb: progress_cb("dock", "qvina", 0, n)
        qv = dc.dock_qvina_batch(smiles, receptor_pdbqt, center, dock_work,
                                 self.qvina, self.n_procs, exhaustiveness,
                                 vina_timeout_s, box_size, keep_pose=True)
        qvina = np.array([d[0] for d in qv], np.float32)
        qposes = [d[1] for d in qv]

        smina = np.full(n, dc.FAILED, np.float32)
        cnn_score = np.full(n, np.nan, np.float32)
        cnn_aff = np.full(n, np.nan, np.float32)
        have_gnina = False
        if mode == "full":
            if progress_cb: progress_cb("dock", "smina/Vinardo", 0, n)
            sm = dc.dock_smina_batch(smiles, receptor_pdbqt, center, dock_work,
                                     self.smina, self.n_procs, exhaustiveness,
                                     smina_timeout_s, box_size, scoring="vinardo",
                                     keep_pose=False)
            smina = np.array([d[0] for d in sm], np.float32)
            have_gnina = dc.gnina_available(self.gnina)
            if have_gnina:
                if progress_cb: progress_cb("dock", "gnina CNN", 0, n)
                for i, pose in enumerate(qposes):
                    if pose:
                        cs, ca = dc.gnina_rescore(receptor_pdbqt, pose, self.gnina,
                                                  gnina_timeout_s, use_gpu=True)
                        if cs is not None: cnn_score[i] = cs
                        if ca is not None: cnn_aff[i] = ca
                    if progress_cb and (i % 8 == 0 or i == n - 1):
                        progress_cb("dock", "gnina CNN", i + 1, n)

        # H-bonds + properties + reference similarity
        rp = dc.ReceptorPolar(receptor_pdb)
        hbonds = np.array([dc.count_hbonds(rp, p) if p else 0 for p in qposes], np.int32)
        props = dc.compute_properties(smiles)
        sa, mw, logp, qed = props["sa"], props["mw"], props["logp"], props["qed"]
        tani = np.array([dc.tanimoto(s, ligand_smiles) if ligand_smiles else 0.0
                         for s in smiles], np.float32)
        scaf = [dc.scaffold_smiles(s) for s in smiles]

        # consensus (higher = better)
        ok_q = qvina < dc.FAILED
        if mode == "full":
            ok_s = smina < dc.FAILED
            both = ok_q & ok_s
            zq = -_z(qvina, ok_q); zs = -_z(smina, ok_s)
            consensus = np.where(both, 0.5 * (zq + zs),
                                 np.where(ok_q, zq, np.where(ok_s, zs, -5.0)))
            consensus = consensus - w_disagree * np.where(both, np.abs(zq - zs), 0.0)
            if have_gnina:
                ok_c = ~np.isnan(cnn_aff)
                consensus = np.where(ok_c, consensus + w_cnn * _z(np.nan_to_num(cnn_aff), ok_c),
                                     consensus)
        else:
            consensus = np.where(ok_q, -_z(qvina, ok_q), -5.0)

        results = []
        for i in range(n):
            results.append({
                "smiles": smiles[i],
                "scaffold": scaf[i],
                "consensus": float(consensus[i]),
                "qvina": None if not ok_q[i] else float(qvina[i]),
                "smina": None if (mode != "full" or smina[i] >= dc.FAILED) else float(smina[i]),
                "gnina_cnnscore": None if np.isnan(cnn_score[i]) else float(cnn_score[i]),
                "gnina_cnnaffinity": None if np.isnan(cnn_aff[i]) else float(cnn_aff[i]),
                "n_hbonds": int(hbonds[i]),
                "qed": None if not props["valid"][i] else float(qed[i]),
                "sa": None if not props["valid"][i] else float(sa[i]),
                "mw": None if not props["valid"][i] else float(mw[i]),
                "logp": None if not props["valid"][i] else float(logp[i]),
                "tanimoto_to_ref": float(tani[i]),
                "_pose_pdbqt": qposes[i] or None,
            })
        return results

    def export_poses(self, results_subset: List[dict], record: dict,
                     job_dir: str) -> None:
        """Convert kept qvina poses -> sdf + receptor-ligand complex pdb for the
        delivered molecules (in their final delivered order); sets `pose_sdf` /
        `complex_pdb` in place. Removes any pose files not in this subset."""
        poses_dir = os.path.join(job_dir, "poses"); os.makedirs(poses_dir, exist_ok=True)
        comp_dir = os.path.join(job_dir, "complexes"); os.makedirs(comp_dir, exist_ok=True)
        receptor_pdb = record["receptor_pdb"]
        kept = set()
        for rank_i, r in enumerate(results_subset):
            pose = r.get("_pose_pdbqt")
            if not pose or not os.path.exists(pose):
                continue
            kept.add(pose)
            pid = f"{rank_i:03d}"
            pose_sdf = os.path.join(poses_dir, f"{pid}.sdf")
            comp_pdb = os.path.join(comp_dir, f"{pid}.pdb")
            if dc.pose_pdbqt_to_sdf(pose, pose_sdf):
                r["pose_sdf"] = pose_sdf
            if dc.write_complex_pdb(receptor_pdb, pose, comp_pdb):
                r["complex_pdb"] = comp_pdb

    def cleanup_poses(self, all_results: List[dict], keep_subset: List[dict]) -> None:
        keep = {r.get("_pose_pdbqt") for r in keep_subset}
        for r in all_results:
            p = r.get("_pose_pdbqt")
            if p and p not in keep and os.path.exists(p):
                try: os.remove(p)
                except OSError: pass
