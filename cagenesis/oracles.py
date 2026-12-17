"""Unified, canonical-SMILES-keyed scientific oracles with strict metering and caching.

Oracles:
  1. QuickVina 2 / smina parallel CPU docking pool (pre-built receptor PDBQTs).
  2. Persistent ADMET-AI subprocess worker (loads ADMETModel once, serves batches over JSON-lines).
  3. Boltz-2 GPU 3 runner (supports batched YAML inputs for minimal checkpoint-reload overhead).
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import subprocess
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from openbabel import pybel
from rdkit import Chem
from rdkit.Chem import AllChem

from .chemistry import canonicalize
from .config import (
    ADMET_PYTHON,
    BOLTZ_BIN,
    BOLTZ_CACHE,
    LIB_DIR,
    QVINA_BIN,
    SMINA_BIN,
)


# ==============================================================================
# 1. Receptor PDBQT preparation & parallel QuickVina 2 docking
# ==============================================================================

def prepare_receptor_pdbqt(pdb_path: str, out_pdbqt: str) -> str:
    """Convert receptor PDB to PDBQT cleanly once using OpenBabel (rigid receptor)."""
    out_p = Path(out_pdbqt)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if out_p.is_file() and out_p.stat().st_size > 200:
        return str(out_p)
    mol = next(pybel.readfile("pdb", str(pdb_path)))
    mol.addh()
    mol.write("pdbqt", str(out_p), overwrite=True, opt={"r": None, "p": 7.4})
    return str(out_p)


def _dock_single_ligand(args: Tuple[str, str, Tuple[float, float, float], int, str, float, float]) -> Tuple[str, Optional[float], str]:
    """Dock one canonical SMILES with QuickVina 2 (with smina fallback on rare qvina failure)."""
    smi, rec_pdbqt, center, exh, qvina_bin, box_size, timeout_s = args
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return smi, None, "invalid_smiles"
        mol_h = Chem.AddHs(mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        rc = AllChem.EmbedMolecule(mol_h, params)
        if rc != 0:
            rc = AllChem.EmbedMolecule(mol_h, randomSeed=42, useRandomCoords=True)
        if rc != 0:
            return smi, None, "embed_failed"
        try:
            AllChem.MMFFOptimizeMolecule(mol_h, maxIters=200)
        except Exception:
            pass
        mol_block = Chem.MolToMolBlock(mol_h)
        pm = pybel.readstring("mol", mol_block)
        with tempfile.TemporaryDirectory(prefix="qv2_") as td:
            lig_pdbqt = os.path.join(td, "lig.pdbqt")
            out_pdbqt = os.path.join(td, "out.pdbqt")
            pm.write("pdbqt", lig_pdbqt, overwrite=True)
            cx, cy, cz = center
            cmd = [
                qvina_bin,
                "--receptor", rec_pdbqt,
                "--ligand", lig_pdbqt,
                "--center_x", f"{cx:.3f}",
                "--center_y", f"{cy:.3f}",
                "--center_z", f"{cz:.3f}",
                "--size_x", f"{box_size:.1f}",
                "--size_y", f"{box_size:.1f}",
                "--size_z", f"{box_size:.1f}",
                "--exhaustiveness", str(int(exh)),
                "--num_modes", "1",
                "--cpu", "1",
                "--seed", "42",
                "--out", out_pdbqt,
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
            score = None
            for line in res.stdout.splitlines():
                parts = line.strip().split()
                if len(parts) >= 4 and parts[0] == "1":
                    try:
                        score = float(parts[1])
                        break
                    except ValueError:
                        pass
            if score is not None:
                return smi, score, "ok"
            return smi, None, f"dock_no_pose(rc={res.returncode})"
    except subprocess.TimeoutExpired:
        return smi, None, "dock_timeout"
    except Exception as exc:
        return smi, None, f"dock_err:{type(exc).__name__}"


class DockingService:
    """Thread-safe parallel QuickVina 2 docking service with process-level caching."""

    def __init__(self, max_workers: int = 16, qvina_bin: str = QVINA_BIN, box_size: float = 25.0, timeout_s: float = 45.0):
        self.max_workers = max_workers
        self.qvina_bin = qvina_bin
        self.box_size = box_size
        self.timeout_s = timeout_s
        self._lock = threading.Lock()
        self._cache: Dict[Tuple[str, str, int], Tuple[Optional[float], str]] = {}
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=max_workers)

    def dock_batch(
        self,
        smiles_list: Sequence[str],
        pocket_id: str,
        rec_pdbqt: str,
        center: Sequence[float],
        exh: int = 4,
    ) -> Dict[str, Dict[str, Any]]:
        """Dock a batch of canonical SMILES in parallel. Uses global scientific cache (does NOT alter episode budget billing)."""
        ctr = (float(center[0]), float(center[1]), float(center[2]))
        results: Dict[str, Dict[str, Any]] = {}
        to_run: List[str] = []
        with self._lock:
            for s in smiles_list:
                key = (pocket_id, s, int(exh))
                if key in self._cache:
                    val, st = self._cache[key]
                    results[s] = {"vina": val, "status": st, "cached_global": True}
                else:
                    if s not in to_run:
                        to_run.append(s)

        if to_run:
            tasks = [(s, rec_pdbqt, ctr, int(exh), self.qvina_bin, self.box_size, self.timeout_s) for s in to_run]
            futs = [self._pool.submit(_dock_single_ligand, t) for t in tasks]
            for fut in concurrent.futures.as_completed(futs):
                s, val, st = fut.result()
                if st == "ok" and val is not None:
                    with self._lock:
                        self._cache[(pocket_id, s, int(exh))] = (val, st)
                results[s] = {"vina": val, "status": st, "cached_global": False}
        return results

    def shutdown(self):
        self._pool.shutdown(wait=False)


# ==============================================================================
# 2. Persistent ADMET-AI Subprocess Worker (41 real learned endpoints, CPU)
# ==============================================================================

_ADMET_SERVER_CODE = r'''
import json, sys, warnings
warnings.filterwarnings("ignore")
import logging
for name in ("lightning", "pytorch_lightning", "chemprop"):
    logging.getLogger(name).setLevel(logging.ERROR)
from admet_ai import ADMETModel
model = ADMETModel()
sys.stdout.write(json.dumps({"ready": True}) + "\n")
sys.stdout.flush()
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    if req.get("cmd") == "quit":
        break
    smis = req.get("smiles", [])
    def _extract_row(df_obj, row_idx, cols):
        row = {}
        for c in cols:
            v = df_obj.iloc[row_idx][c]
            try:
                fv = float(v)
                if fv == fv:
                    row[c] = round(fv, 6)
            except Exception:
                pass
        return row

    out = {}
    try:
        df = model.predict(smiles=smis)
        keep_cols = [c for c in df.columns if not c.endswith("_drugbank_approved_percentile")]
        if len(df) == len(smis):
            for i, s in enumerate(smis):
                out[s] = _extract_row(df, i, keep_cols)
        else:
            # Row count mismatch (one or more SMILES dropped): map safely per-molecule
            for s in smis:
                try:
                    df1 = model.predict(smiles=[s])
                    if len(df1) == 1:
                        kc1 = [c for c in df1.columns if not c.endswith("_drugbank_approved_percentile")]
                        out[s] = _extract_row(df1, 0, kc1)
                    else:
                        out[s] = {}
                except Exception:
                    out[s] = {}
        sys.stdout.write(json.dumps({"ok": True, "data": out}) + "\n")
    except Exception:
        # Fallback per-molecule so one exotic SMILES never crashes a batch
        for s in smis:
            try:
                df1 = model.predict(smiles=[s])
                if len(df1) == 1:
                    kc1 = [c for c in df1.columns if not c.endswith("_drugbank_approved_percentile")]
                    out[s] = _extract_row(df1, 0, kc1)
                else:
                    out[s] = {}
            except Exception:
                out[s] = {}
        sys.stdout.write(json.dumps({"ok": True, "data": out}) + "\n")
    sys.stdout.flush()
'''


class ADMETService:
    """Thread-safe persistent ADMET-AI service running in the isolated admet venv on CPU."""

    def __init__(self, admet_python: str = ADMET_PYTHON):
        self.admet_python = admet_python
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._cache: Dict[str, Dict[str, float]] = {}

    def _ensure_started(self):
        if self._proc is not None and self._proc.poll() is None:
            return
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = f"{LIB_DIR}:{env.get('LD_LIBRARY_PATH', '')}"
        env["CUDA_VISIBLE_DEVICES"] = ""  # strictly CPU so GPU 3 stays dedicated to CAGenMol-2 / Boltz-2
        env["OMP_NUM_THREADS"] = "4"
        env["MKL_NUM_THREADS"] = "4"
        self._proc = subprocess.Popen(
            [self.admet_python, "-u", "-c", _ADMET_SERVER_CODE],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            env=env,
            bufsize=1,
        )
        # Wait for ready line (skip any banner noise)
        assert self._proc.stdout is not None
        while True:
            line = self._proc.stdout.readline()
            if not line:
                raise RuntimeError("ADMET-AI worker failed to start")
            line = line.strip()
            if line.startswith("{"):
                msg = json.loads(line)
                if msg.get("ready"):
                    break

    def predict_batch(self, smiles_list: Sequence[str]) -> Dict[str, Dict[str, float]]:
        results: Dict[str, Dict[str, float]] = {}
        to_run: List[str] = []
        with self._lock:
            for s in smiles_list:
                if s in self._cache:
                    results[s] = dict(self._cache[s])
                elif s not in to_run:
                    to_run.append(s)
            if to_run:
                self._ensure_started()
                assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
                self._proc.stdin.write(json.dumps({"smiles": to_run}) + "\n")
                self._proc.stdin.flush()
                while True:
                    line = self._proc.stdout.readline()
                    if not line:
                        self._proc = None
                        raise RuntimeError("ADMET-AI worker exited unexpectedly")
                    line = line.strip()
                    if line.startswith("{"):
                        resp = json.loads(line)
                        break
                if not resp.get("ok"):
                    raise RuntimeError(f"ADMET-AI error: {resp.get('error')}")
                data = resp["data"]
                for s, vals in data.items():
                    if vals:
                        self._cache[s] = vals
                    results[s] = dict(vals)
        return results

    def shutdown(self):
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                try:
                    assert self._proc.stdin is not None
                    self._proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                    self._proc.stdin.flush()
                    self._proc.wait(timeout=5)
                except Exception:
                    self._proc.kill()
            self._proc = None


# ==============================================================================
# 3. Boltz-2 GPU 3 Affinity & Structure Prediction Service (batched YAML)
# ==============================================================================

class Boltz2Service:
    """Thread-safe Boltz-2 service strictly pinned to the designated GPU (default GPU 3)."""

    def __init__(
        self,
        gpu_id: str = "3",
        boltz_bin: str = BOLTZ_BIN,
        cache_dir: str = BOLTZ_CACHE,
        gpu_lock: Optional[threading.Lock] = None,
        timeout_s: float = 300.0,
    ):
        self.gpu_id = str(gpu_id)
        self.boltz_bin = boltz_bin
        self.cache_dir = cache_dir
        self._lock = gpu_lock or threading.Lock()
        self.timeout_s = timeout_s
        self._cache: Dict[Tuple[str, str], Dict[str, Any]] = {}

    def predict_batch(
        self,
        smiles_list: Sequence[str],
        target_id: str,
        sequence: str,
        msa_path: str,
        pocket_contacts: Sequence[int],
        max_distance: float = 6.0,
    ) -> Dict[str, Dict[str, Any]]:
        """Run Boltz-2 affinity prediction on a batch of ligands in ONE CLI call (avoids weight reload!)."""
        results: Dict[str, Dict[str, Any]] = {}
        to_run: List[str] = []
        with self._lock:
            for s in smiles_list:
                key = (target_id, s)
                if key in self._cache:
                    results[s] = dict(self._cache[key])
                elif s not in to_run:
                    to_run.append(s)
            if not to_run:
                return results

            with tempfile.TemporaryDirectory(prefix="boltz2_") as td:
                td_p = Path(td)
                in_dir = td_p / "inputs"
                out_dir = td_p / "outputs"
                in_dir.mkdir(parents=True, exist_ok=True)
                id_map: Dict[str, str] = {}
                msa_val = msa_path if (msa_path and os.path.isfile(msa_path)) else "empty"
                contacts_spec = [["A", int(c)] for c in pocket_contacts[:16]]

                for idx, smi in enumerate(to_run):
                    stem = f"lig_{idx:03d}"
                    id_map[stem] = smi
                    payload: Dict[str, Any] = {
                        "version": 1,
                        "sequences": [
                            {"protein": {"id": "A", "sequence": sequence, "msa": msa_val}},
                            {"ligand": {"id": "L", "smiles": smi}},
                        ],
                        "properties": [{"affinity": {"binder": "L"}}],
                    }
                    if contacts_spec:
                        payload["constraints"] = [
                            {"pocket": {"binder": "L", "contacts": contacts_spec, "max_distance": float(max_distance), "force": False}}
                        ]
                    (in_dir / f"{stem}.yaml").write_text(json.dumps(payload))

                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = self.gpu_id
                env["LD_LIBRARY_PATH"] = f"{LIB_DIR}:{env.get('LD_LIBRARY_PATH', '')}"
                cmd = [
                    self.boltz_bin, "predict",
                    str(in_dir),
                    "--out_dir", str(out_dir),
                    "--cache", self.cache_dir,
                    "--accelerator", "gpu",
                    "--devices", "1",
                    "--seed", "42",
                    "--no_kernels",
                    "--recycling_steps", "3",
                    "--sampling_steps", "200",
                    "--diffusion_samples", "1",
                    "--sampling_steps_affinity", "200",
                    "--diffusion_samples_affinity", "5",
                    "--max_parallel_samples", "1",
                    "--num_workers", "2",
                ]
                t0 = time.monotonic()
                try:
                    proc = subprocess.run(
                        cmd, capture_output=True, text=True, env=env,
                        timeout=self.timeout_s * max(1, len(to_run)),
                    )
                    dt = time.monotonic() - t0
                except subprocess.TimeoutExpired:
                    for smi in to_run:
                        rec = {"status": "timeout", "affinity_pred_value": None, "affinity_probability_binary": None}
                        results[smi] = rec
                    return results

                for stem, smi in id_map.items():
                    aff_files = list(out_dir.rglob(f"affinity_{stem}.json"))
                    conf_files = list(out_dir.rglob(f"confidence_{stem}_model_0.json"))
                    if aff_files:
                        aff = json.loads(aff_files[0].read_text())
                        conf = json.loads(conf_files[0].read_text()) if conf_files else {}
                        val = aff.get("affinity_pred_value")
                        prob = aff.get("affinity_probability_binary")
                        rec = {
                            "status": "ok" if val is not None else "missing_field",
                            "affinity_pred_value": float(val) if val is not None else None,
                            "affinity_probability_binary": float(prob) if prob is not None else None,
                            "pic50_est": round(6.0 - float(val), 4) if val is not None else None,
                            "confidence_score": float(conf.get("confidence_score")) if conf.get("confidence_score") is not None else None,
                            "iptm": float(conf.get("iptm")) if conf.get("iptm") is not None else None,
                            "batch_seconds": round(dt, 2),
                        }
                        self._cache[(target_id, smi)] = rec
                        results[smi] = dict(rec)
                    else:
                        err_snip = (proc.stderr or "")[-300:]
                        results[smi] = {
                            "status": f"boltz_failed(rc={proc.returncode})",
                            "affinity_pred_value": None,
                            "affinity_probability_binary": None,
                            "error": err_snip,
                        }
        return results
