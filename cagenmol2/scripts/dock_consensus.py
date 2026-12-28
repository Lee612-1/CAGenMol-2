"""Consensus docking + scoring toolkit for prospective (wet-lab) design.

Three orthogonal binding signals so no single docker's noise dominates:
  * qvina02   -- fast physics dock (inner AdaFO loop + final)
  * smina     -- Vinardo scoring function (different physics; final)
  * gnina     -- CNN scoring (CNNscore / CNNaffinity, ML; final, optional)

Plus pose-level checks the expert asked for:
  * count_hbonds : protein-ligand H-bonds in the docked pose (heavy-atom N/O
                   surrogate) -- hard gate >= 2 on the delivered set.
  * SA / MW / logP drug-likeness -- soft during evolution, SA hard-gated on
                   delivery.

Runs in the **genmol** conda env (needs obabel/pybel + rdkit + tdc). Reuses the
exact obabel/pdbqt plumbing of scripts/eval_sbdd.py:dock_one.

Public surface
--------------
  prepare_ligand_pdbqt(smi, work_dir)                 -> pdbqt path | None
  dock_qvina_batch(smiles, ..., keep_pose=True)       -> list[(score, pose_pdbqt|None)]
  dock_smina(smi, ..., scoring="vinardo")             -> (score, pose_sdf|None)
  gnina_rescore(receptor, pose_file, gnina_bin)       -> (cnn_score, cnn_affinity) | (None,None)
  count_hbonds(receptor_polar, pose_file)             -> int
  ReceptorPolar(receptor_pdb)                          (cached protein N/O coords)
  compute_properties(smiles)                          -> dict of np.ndarray
  ConsensusDockScore(...)                              EFO inner-loop score_fn
  pose_pdbqt_to_sdf / write_complex_pdb                pose export helpers
"""

import os
import re
import shutil
import subprocess
import sys
import warnings
import multiprocessing as mp
from typing import List, Optional, Tuple

import numpy as np

QVINA_DEFAULT = os.environ.get("CAGENESIS_QVINA") or os.environ.get("CAGEN_QVINA") or shutil.which("qvina02") or "qvina02"
SMINA_DEFAULT = os.environ.get("CAGENESIS_SMINA") or os.environ.get("CAGEN_SMINA") or shutil.which("smina") or "smina"
GNINA_DEFAULT = os.environ.get("CAGENESIS_GNINA") or os.environ.get("CAGEN_GNINA") or shutil.which("gnina") or "gnina"
FAILED = 99.9  # qvina/smina failure sentinel

_OBABEL = shutil.which("obabel") or "obabel"


def _rand_tag() -> str:
    return f"{os.getpid()}_{np.random.randint(1 << 30):x}"


# ============================================================ ligand 3D prep
def prepare_ligand_pdbqt(smi: str, work_dir: str,
                         tag: Optional[str] = None) -> Optional[str]:
    """SMILES -> 3D -> pdbqt. Returns path or None on failure."""
    if not smi:
        return None
    os.makedirs(work_dir, exist_ok=True)
    tag = tag or _rand_tag()
    mol_path = os.path.join(work_dir, f"lig_{tag}.mol")
    pdbqt_path = os.path.join(work_dir, f"lig_{tag}.pdbqt")
    try:
        subprocess.run([_OBABEL, f"-:{smi}", "--gen3D", "-O", mol_path],
                       check=True, timeout=40,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from openbabel import pybel
        ms = list(pybel.readfile("mol", mol_path))
        if not ms:
            return None
        ms[0].write("pdbqt", pdbqt_path, overwrite=True)
        return pdbqt_path
    except Exception:
        return None
    finally:
        if os.path.exists(mol_path):
            try: os.remove(mol_path)
            except OSError: pass


def _parse_vina_table(stdout: str) -> float:
    """First numeric affinity row after the '-----+' header (mode #1)."""
    in_table = False
    for line in stdout.split("\n"):
        line = line.strip()
        if line.startswith("-----+"):
            in_table = True; continue
        if not in_table:
            continue
        tok = line.split()
        if not tok or not tok[0].isdigit():
            break
        try:
            return float(tok[1])
        except (IndexError, ValueError):
            break
    return FAILED


# ============================================================ qvina (parallel)
def _qvina_worker(job: dict) -> Tuple[float, str]:
    """Dock one SMILES with qvina02. Returns (score, pose_pdbqt_path|"").
    Keeps the pose file when job['keep_pose'] else deletes it."""
    smi = job["smi"]
    work_dir = job["work_dir"]
    keep = job.get("keep_pose", False)
    tag = _rand_tag()
    lig_pdbqt = prepare_ligand_pdbqt(smi, work_dir, tag)
    if lig_pdbqt is None:
        return FAILED, ""
    out_path = os.path.join(work_dir, f"qvpose_{tag}.pdbqt")
    c = job["box_center"]; s = job.get("box_size", [20, 20, 20])
    cmd = [
        job["vina_binary"], "--receptor", job["receptor_pdbqt"],
        "--ligand", lig_pdbqt, "--out", out_path,
        "--center_x", str(c[0]), "--center_y", str(c[1]), "--center_z", str(c[2]),
        "--size_x", str(s[0]), "--size_y", str(s[1]), "--size_z", str(s[2]),
        "--cpu", "1", "--num_modes", "10",
        "--exhaustiveness", str(job.get("exhaustiveness", 8)),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True,
                             timeout=job.get("timeout_s", 120))
        score = _parse_vina_table(res.stdout)
    except Exception:
        score = FAILED
    finally:
        try: os.remove(lig_pdbqt)
        except OSError: pass
    if score >= FAILED or not keep:
        if os.path.exists(out_path):
            try: os.remove(out_path)
            except OSError: pass
        return score, ""
    return score, out_path


def dock_qvina_batch(smiles: List[str], receptor_pdbqt: str, box_center,
                     work_dir: str, vina_binary: str = QVINA_DEFAULT,
                     n_procs: int = 16, exh: int = 8, timeout_s: int = 120,
                     box_size=(20, 20, 20), keep_pose: bool = False
                     ) -> List[Tuple[float, str]]:
    os.makedirs(work_dir, exist_ok=True)
    jobs = [{"smi": s, "receptor_pdbqt": receptor_pdbqt, "box_center": box_center,
             "box_size": list(box_size), "work_dir": work_dir,
             "vina_binary": vina_binary.strip(), "exhaustiveness": exh,
             "timeout_s": timeout_s, "keep_pose": keep_pose} for s in smiles]
    if not jobs:
        return []
    with mp.Pool(processes=n_procs) as pool:
        return pool.map(_qvina_worker, jobs)


# ============================================================ smina (Vinardo)
def _smina_worker(job: dict) -> Tuple[float, str]:
    smi = job["smi"]; work_dir = job["work_dir"]
    keep = job.get("keep_pose", True)
    tag = _rand_tag()
    lig_pdbqt = prepare_ligand_pdbqt(smi, work_dir, tag)
    if lig_pdbqt is None:
        return FAILED, ""
    out_sdf = os.path.join(work_dir, f"smpose_{tag}.sdf")
    c = job["box_center"]; s = job.get("box_size", [20, 20, 20])
    cmd = [
        job["smina_binary"], "-r", job["receptor_pdbqt"], "-l", lig_pdbqt,
        "-o", out_sdf, "--scoring", job.get("scoring", "vinardo"),
        "--center_x", str(c[0]), "--center_y", str(c[1]), "--center_z", str(c[2]),
        "--size_x", str(s[0]), "--size_y", str(s[1]), "--size_z", str(s[2]),
        "--cpu", "1", "--num_modes", "9",
        "--exhaustiveness", str(job.get("exhaustiveness", 8)),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True,
                             timeout=job.get("timeout_s", 180))
        score = _parse_vina_table(res.stdout)
    except Exception:
        score = FAILED
    finally:
        try: os.remove(lig_pdbqt)
        except OSError: pass
    if score >= FAILED or not keep:
        if os.path.exists(out_sdf):
            try: os.remove(out_sdf)
            except OSError: pass
        return score, ""
    return score, out_sdf


def dock_smina_batch(smiles: List[str], receptor_pdbqt: str, box_center,
                     work_dir: str, smina_binary: str = SMINA_DEFAULT,
                     n_procs: int = 16, exh: int = 8, timeout_s: int = 180,
                     box_size=(20, 20, 20), scoring: str = "vinardo",
                     keep_pose: bool = True) -> List[Tuple[float, str]]:
    os.makedirs(work_dir, exist_ok=True)
    jobs = [{"smi": s, "receptor_pdbqt": receptor_pdbqt, "box_center": box_center,
             "box_size": list(box_size), "work_dir": work_dir,
             "smina_binary": smina_binary.strip(), "exhaustiveness": exh,
             "timeout_s": timeout_s, "scoring": scoring, "keep_pose": keep_pose}
            for s in smiles]
    if not jobs:
        return []
    with mp.Pool(processes=n_procs) as pool:
        return pool.map(_smina_worker, jobs)


# ============================================================ gnina (CNN)
import glob as _glob


def _gnina_env(use_gpu: bool = True) -> dict:
    """gnina's cuda12.8 static binary still dynamically links cuDNN/cuBLAS.
    Point LD_LIBRARY_PATH at the CUDA libs bundled with the genmol torch wheel
    (+ the WSL libcuda stub). We deliberately do NOT add the conda env's own
    lib dir, which would shadow the system libstdc++ with an older GLIBCXX."""
    nv = os.path.join(sys.prefix, "lib")
    libdirs = _glob.glob(os.path.join(nv, "python*", "site-packages",
                                      "nvidia", "*", "lib"))
    libdirs.append("/usr/lib/wsl/lib")
    env = dict(os.environ)
    prev = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = ":".join(libdirs + ([prev] if prev else []))
    if not use_gpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    return env


def gnina_available(gnina_bin: str = GNINA_DEFAULT) -> bool:
    if not (gnina_bin and os.path.exists(gnina_bin) and os.access(gnina_bin, os.X_OK)):
        return False
    try:
        subprocess.run([gnina_bin, "--version"], check=True, timeout=90,
                       env=_gnina_env(), stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)
        return True
    except Exception:
        return False


_GNINA_RX = {
    "cnn_score": re.compile(r"CNNscore:\s*([-\d.eE]+)"),
    "cnn_aff": re.compile(r"CNNaffinity:\s*([-\d.eE]+)"),
}


def gnina_rescore(receptor: str, pose_file: str,
                  gnina_bin: str = GNINA_DEFAULT, timeout_s: int = 180,
                  use_gpu: bool = True) -> Tuple[Optional[float], Optional[float]]:
    """CNN rescore of an existing pose (no re-dock). Returns (cnn_score,
    cnn_affinity) or (None, None) on failure. cnn_score in [0,1] (higher =
    more likely a real binder); cnn_affinity is a predicted pKd (higher = better)."""
    if not pose_file or not os.path.exists(pose_file):
        return None, None
    # gnina's parser rejects qvina's raw pdbqt poses -> feed it an SDF.
    tmp_sdf = None
    lig = pose_file
    if not pose_file.endswith(".sdf"):
        tmp_sdf = pose_file + ".gnina.sdf"
        if not pose_pdbqt_to_sdf(pose_file, tmp_sdf):
            return None, None
        lig = tmp_sdf
    cmd = [gnina_bin, "--score_only", "-r", receptor, "-l", lig]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True,
                             timeout=timeout_s, env=_gnina_env(use_gpu))
        txt = res.stdout + "\n" + res.stderr
        cs = _GNINA_RX["cnn_score"].search(txt)
        ca = _GNINA_RX["cnn_aff"].search(txt)
        cs = float(cs.group(1)) if cs else None
        ca = float(ca.group(1)) if ca else None
        return cs, ca
    except Exception:
        return None, None
    finally:
        if tmp_sdf and os.path.exists(tmp_sdf):
            try: os.remove(tmp_sdf)
            except OSError: pass


# ============================================================ pose parsing / H-bonds
_POLAR = {"N", "O"}


def _first_model_atoms(pdbqt_path: str):
    """Heavy-atom (element, x,y,z) of MODEL 1 in a qvina/AutoDock pdbqt."""
    atoms = []
    started = False
    with open(pdbqt_path) as fh:
        for line in fh:
            if line.startswith("MODEL"):
                if started:      # entering model 2 -> stop
                    break
                started = True
                continue
            if line.startswith("ENDMDL"):
                break
            if line.startswith(("ATOM", "HETATM")):
                # AutoDock atom type is in cols 77-78; take leading letter as element
                el = line[77:79].strip() or line[12:16].strip()
                el = re.sub(r"[^A-Za-z]", "", el)[:2]
                el = el[0].upper() + el[1:].lower() if el else ""
                base = el[0] if el else ""
                try:
                    x = float(line[30:38]); y = float(line[38:46]); z = float(line[46:54])
                except ValueError:
                    continue
                atoms.append((base, x, y, z))
    return atoms


def _sdf_atoms(sdf_path: str):
    """Heavy-atom (element, x,y,z) of the first record of an SDF (V2000)."""
    atoms = []
    try:
        with open(sdf_path) as fh:
            lines = fh.readlines()
        counts = lines[3]
        n_atoms = int(counts[0:3])
        for i in range(4, 4 + n_atoms):
            p = lines[i].split()
            x, y, z, el = float(p[0]), float(p[1]), float(p[2]), p[3]
            atoms.append((el[0].upper(), x, y, z))
    except Exception:
        return []
    return atoms


def _pose_polar_coords(pose_file: str) -> np.ndarray:
    if pose_file.endswith(".sdf"):
        atoms = _sdf_atoms(pose_file)
    else:
        atoms = _first_model_atoms(pose_file)
    pts = [(x, y, z) for (el, x, y, z) in atoms if el in _POLAR]
    return np.asarray(pts, dtype=np.float32) if pts else np.zeros((0, 3), np.float32)


class ReceptorPolar:
    """Cached protein polar heavy-atom (N/O) coordinates from a receptor PDB."""

    def __init__(self, receptor_pdb: str):
        pts = []
        with open(receptor_pdb) as fh:
            for line in fh:
                if not line.startswith(("ATOM", "HETATM")):
                    continue
                name = line[12:16].strip()
                el = (line[76:78].strip() or name[0:1]).upper()
                el = el[0] if el else ""
                if el not in _POLAR:
                    continue
                try:
                    x = float(line[30:38]); y = float(line[38:46]); z = float(line[46:54])
                except ValueError:
                    continue
                pts.append((x, y, z))
        self.coords = np.asarray(pts, dtype=np.float32) if pts else np.zeros((0, 3), np.float32)


def count_hbonds(receptor_polar: ReceptorPolar, pose_file: str,
                 d_min: float = 2.4, d_max: float = 3.5) -> int:
    """Protein-ligand H-bond surrogate: count unique protein-N/O ... ligand-N/O
    heavy-atom pairs with d in [d_min, d_max] A (donor/acceptor geometry is
    approximated by the standard 3.5 A N/O contact criterion, since docked poses
    usually lack explicit hydrogens)."""
    L = _pose_polar_coords(pose_file)
    R = receptor_polar.coords
    if L.shape[0] == 0 or R.shape[0] == 0:
        return 0
    diff = R[:, None, :] - L[None, :, :]
    d = np.sqrt((diff * diff).sum(-1))
    hit = (d >= d_min) & (d <= d_max)
    return int(hit.sum())


# ============================================================ properties
_QED = _SA = None


def _oracles():
    global _QED, _SA
    if _QED is None:
        from tdc import Oracle
        _QED = Oracle("qed"); _SA = Oracle("sa")
    return _QED, _SA


def compute_properties(smiles: List[str]) -> dict:
    """Batch RDKit + TDC properties. Invalid SMILES -> NaN / penalizing values."""
    from rdkit import Chem
    from rdkit.Chem import Descriptors, Crippen
    n = len(smiles)
    mw = np.full(n, np.nan, np.float32); logp = np.full(n, np.nan, np.float32)
    valid = np.zeros(n, bool)
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s) if s else None
        if m is None:
            continue
        valid[i] = True
        mw[i] = Descriptors.MolWt(m)
        logp[i] = Crippen.MolLogP(m)
    qed_o, sa_o = _oracles()
    safe = [s if s else "C" for s in smiles]
    qed = np.asarray(qed_o(safe), np.float32)
    sa = np.asarray(sa_o(safe), np.float32)   # 1 (easy) .. 10 (hard)
    return {"mw": mw, "logp": logp, "qed": qed, "sa": sa, "valid": valid}


def scaffold_smiles(smi: str) -> str:
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(smi)
    except Exception:
        return ""


def tanimoto(smi_a: str, smi_b: str) -> float:
    from rdkit import Chem
    from rdkit.Chem import AllChem, DataStructs
    ma, mb = Chem.MolFromSmiles(smi_a or ""), Chem.MolFromSmiles(smi_b or "")
    if ma is None or mb is None:
        return 0.0
    fa = AllChem.GetMorganFingerprintAsBitVect(ma, 2, 2048)
    fb = AllChem.GetMorganFingerprintAsBitVect(mb, 2, 2048)
    return float(DataStructs.TanimotoSimilarity(fa, fb))


# ============================================================ pose export
def pose_pdbqt_to_sdf(pose_pdbqt: str, out_sdf: str) -> bool:
    """Convert MODEL 1 of a qvina pdbqt pose to a single-record SDF (obabel)."""
    try:
        subprocess.run([_OBABEL, "-ipdbqt", pose_pdbqt, "-osdf", "-O", out_sdf,
                        "-f", "1", "-l", "1"], check=True, timeout=60,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return os.path.exists(out_sdf)
    except Exception:
        return False


def write_complex_pdb(receptor_pdb: str, pose_file: str, out_pdb: str) -> bool:
    """Receptor ATOM records + ligand pose as HETATM, one PDB for MD setup."""
    try:
        lig_pdb = out_pdb + ".lig.pdb"
        subprocess.run([_OBABEL, pose_file, "-opdb", "-O", lig_pdb,
                        "-f", "1", "-l", "1"], check=True, timeout=60,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        with open(out_pdb, "w") as out:
            with open(receptor_pdb) as r:
                for ln in r:
                    if ln.startswith("ATOM"):
                        out.write(ln)
            out.write("TER\n")
            with open(lig_pdb) as l:
                for ln in l:
                    if ln.startswith(("ATOM", "HETATM")):
                        out.write("HETATM" + ln[6:] if ln.startswith("ATOM") else ln)
            out.write("END\n")
        try: os.remove(lig_pdb)
        except OSError: pass
        return True
    except Exception:
        return False


# ============================================================ inner-loop score
def _hinge(x, lo, hi):
    """0 inside [lo,hi], linear penalty outside (in the same units as x)."""
    if x < lo:
        return lo - x
    if x > hi:
        return x - hi
    return 0.0


class ConsensusDockScore:
    """AdaFO inner-loop score_fn (higher = better). Fast: qvina low-exh only,
    plus free pose-level H-bond bonus and soft drug-likeness shaping. smina /
    gnina are reserved for the final delivery stage (consensus_final)."""

    def __init__(self, receptor_pdbqt: str, receptor_pdb: str, box_center,
                 work_dir: str, vina_binary: str = QVINA_DEFAULT,
                 n_procs: int = 16, exh: int = 4, timeout_s: int = 90,
                 box_size=(20, 20, 20), ref_vina: float = 0.0,
                 w_hbond: float = 0.6, w_sa: float = 1.0, w_mw: float = 0.01,
                 w_logp: float = 0.3, sa_soft: float = 4.5,
                 mw_lo: float = 300.0, mw_hi: float = 600.0,
                 logp_lo: float = 0.0, logp_hi: float = 5.0,
                 failed_penalty: float = -6.0):
        self.receptor_pdbqt = receptor_pdbqt
        self.receptor_polar = ReceptorPolar(receptor_pdb)
        self.box_center = box_center; self.box_size = box_size
        self.work_dir = work_dir; self.vina_binary = vina_binary
        self.n_procs = n_procs; self.exh = exh; self.timeout_s = timeout_s
        self.ref_vina = float(ref_vina)
        self.w_hbond = w_hbond; self.w_sa = w_sa; self.w_mw = w_mw
        self.w_logp = w_logp; self.sa_soft = sa_soft
        self.mw_lo = mw_lo; self.mw_hi = mw_hi
        self.logp_lo = logp_lo; self.logp_hi = logp_hi
        self.failed_penalty = failed_penalty
        # last-batch diagnostics
        self.last = {}

    def __call__(self, smiles_list: List[str]) -> np.ndarray:
        n = len(smiles_list)
        if n == 0:
            return np.zeros(0, np.float32)
        docked = dock_qvina_batch(
            smiles_list, self.receptor_pdbqt, self.box_center, self.work_dir,
            self.vina_binary, self.n_procs, self.exh, self.timeout_s,
            self.box_size, keep_pose=True)
        vinas = np.array([d[0] for d in docked], np.float32)
        hb = np.zeros(n, np.float32)
        for i, (sc, pose) in enumerate(docked):
            if pose:
                hb[i] = count_hbonds(self.receptor_polar, pose)
                try: os.remove(pose)
                except OSError: pass
        props = compute_properties(smiles_list)
        sa, mw, logp = props["sa"], props["mw"], props["logp"]

        reward = np.where(vinas >= FAILED, self.failed_penalty,
                          -(vinas - self.ref_vina)).astype(np.float32)
        reward += self.w_hbond * np.minimum(hb, 3.0)
        for i in range(n):
            if not props["valid"][i]:
                reward[i] += self.failed_penalty; continue
            reward[i] -= self.w_sa * max(0.0, sa[i] - self.sa_soft)
            reward[i] -= self.w_mw * _hinge(mw[i], self.mw_lo, self.mw_hi)
            reward[i] -= self.w_logp * _hinge(logp[i], self.logp_lo, self.logp_hi)
        self.last = {"vina": vinas, "hbonds": hb, "sa": sa, "mw": mw, "logp": logp}
        return reward.astype(np.float32)


class MultiObjectiveDockScore:
    """Vector score_fn for NSGA-II EFO (higher = better on every objective).

    Unlike ConsensusDockScore (which collapses everything into one scalar),
    this returns, per molecule, a row of shape (K+1,):

        columns 0..K-1  objectives to MAXIMIZE : [binding, qed, sa_ease]
            binding  = -(vina - ref_vina) + w_hbond * min(hbonds, 3)
                       (failed dock / invalid mol -> failed_binding)
            qed      = QED in [0, 1]
            sa_ease  = sa_target - SA   (higher = easier to synthesize)
        column  K       constraint VIOLATION >= 0 (0.0 == feasible), the sum of
            max(0, qed_min - qed) + max(0, SA - sa_max)
            + 0.01 * hinge(MW, mw_lo, mw_hi) + hinge(logP, logp_lo, logp_hi)
            + max(0, Ro5_violations - ro5_max_violations)

    The EFO NSGA-II selector reads column K to implement constrained
    domination: feasible always beats infeasible; among infeasible the smaller
    violation wins; among feasible, Pareto dominance on the objective columns.

    Binding is the primary objective (column 0); the selector orders survivors
    binding-first so parents/delivery lean toward strong binders while the
    Pareto front still trades off QED and synthesizability.

    Only qvina (fast, low-exhaustiveness) runs here — smina/gnina consensus is
    reserved for the final delivery stage, exactly like ConsensusDockScore.
    """

    N_OBJ = 3   # binding, qed, sa_ease

    def __init__(self, receptor_pdbqt: str, receptor_pdb: str, box_center,
                 work_dir: str, vina_binary: str = QVINA_DEFAULT,
                 n_procs: int = 16, exh: int = 4, timeout_s: int = 90,
                 box_size=(20, 20, 20), ref_vina: float = 0.0,
                 w_hbond: float = 0.6, sa_target: float = 2.5,
                 qed_min: float = 0.55, sa_max: float = 3.5,
                 ro5_max_violations: int = 1,
                 mw_lo: float = 320.0, mw_hi: float = 500.0,
                 logp_lo: float = 0.0, logp_hi: float = 4.0,
                 failed_binding: float = -6.0):
        self.receptor_pdbqt = receptor_pdbqt
        self.receptor_polar = ReceptorPolar(receptor_pdb)
        self.box_center = box_center; self.box_size = box_size
        self.work_dir = work_dir; self.vina_binary = vina_binary
        self.n_procs = n_procs; self.exh = exh; self.timeout_s = timeout_s
        self.ref_vina = float(ref_vina)
        self.w_hbond = w_hbond; self.sa_target = sa_target
        self.qed_min = qed_min; self.sa_max = sa_max
        self.ro5_max_violations = int(ro5_max_violations)
        self.mw_lo = mw_lo; self.mw_hi = mw_hi
        self.logp_lo = logp_lo; self.logp_hi = logp_hi
        self.failed_binding = failed_binding
        self.last = {}   # last-batch per-objective diagnostics

    @staticmethod
    def _lipinski(smiles_list):
        from rdkit import Chem
        from rdkit.Chem import Lipinski
        n = len(smiles_list)
        hbd = np.zeros(n, np.float32); hba = np.zeros(n, np.float32)
        for i, s in enumerate(smiles_list):
            m = Chem.MolFromSmiles(s) if s else None
            if m is None:
                continue
            hbd[i] = Lipinski.NumHDonors(m)
            hba[i] = Lipinski.NumHAcceptors(m)
        return hbd, hba

    def __call__(self, smiles_list: List[str]) -> np.ndarray:
        n = len(smiles_list)
        if n == 0:
            return np.zeros((0, self.N_OBJ + 1), np.float32)
        docked = dock_qvina_batch(
            smiles_list, self.receptor_pdbqt, self.box_center, self.work_dir,
            self.vina_binary, self.n_procs, self.exh, self.timeout_s,
            self.box_size, keep_pose=True)
        vinas = np.array([d[0] for d in docked], np.float32)
        hb = np.zeros(n, np.float32)
        for i, (sc, pose) in enumerate(docked):
            if pose:
                hb[i] = count_hbonds(self.receptor_polar, pose)
                try: os.remove(pose)
                except OSError: pass
        props = compute_properties(smiles_list)
        sa, mw, logp, qed = props["sa"], props["mw"], props["logp"], props["qed"]
        valid = props["valid"]
        hbd, hba = self._lipinski(smiles_list)

        binding = np.where(vinas >= FAILED, self.failed_binding,
                           -(vinas - self.ref_vina)).astype(np.float32)
        binding = binding + self.w_hbond * np.minimum(hb, 3.0)
        sa_ease = (self.sa_target - sa).astype(np.float32)
        obj = np.stack([binding, qed.astype(np.float32), sa_ease], axis=1)
        viol = np.zeros(n, np.float32)
        for i in range(n):
            if not valid[i]:
                obj[i, :] = self.failed_binding
                viol[i] = 1e3
                continue
            v = 0.0
            v += max(0.0, self.qed_min - float(qed[i]))
            v += max(0.0, float(sa[i]) - self.sa_max)
            v += 0.01 * _hinge(float(mw[i]), self.mw_lo, self.mw_hi)
            v += _hinge(float(logp[i]), self.logp_lo, self.logp_hi)
            ro5 = (int(mw[i] > 500) + int(logp[i] > 5) +
                   int(hbd[i] > 5) + int(hba[i] > 10))
            v += max(0, ro5 - self.ro5_max_violations)
            viol[i] = v
        out = np.concatenate([obj, viol[:, None]], axis=1).astype(np.float32)
        self.last = {"vina": vinas, "hbonds": hb, "binding": binding,
                     "qed": qed, "sa": sa, "mw": mw, "logp": logp, "viol": viol}
        return out


# ============================================================ quick self-test
def _selftest():
    import argparse
    ap = argparse.ArgumentParser(description="dock a single SMILES with all engines")
    ap.add_argument("--receptor_pdbqt", required=True)
    ap.add_argument("--receptor_pdb", required=True)
    ap.add_argument("--center", nargs=3, type=float, required=True)
    ap.add_argument("--smi", default="c1ccccc1CC(=O)Nc1ccccc1")
    ap.add_argument("--qvina", default=QVINA_DEFAULT)
    ap.add_argument("--smina", default=SMINA_DEFAULT)
    ap.add_argument("--gnina", default=GNINA_DEFAULT)
    ap.add_argument("--work_dir", default="/tmp/dock_selftest")
    a = ap.parse_args()
    os.makedirs(a.work_dir, exist_ok=True)
    rp = ReceptorPolar(a.receptor_pdb)
    print("obabel:", _OBABEL)
    qv = dock_qvina_batch([a.smi], a.receptor_pdbqt, a.center, a.work_dir,
                          a.qvina, 1, 4, 120, keep_pose=True)[0]
    print("qvina:", qv[0], "hbonds:", count_hbonds(rp, qv[1]) if qv[1] else "n/a")
    sm = dock_smina_batch([a.smi], a.receptor_pdbqt, a.center, a.work_dir,
                          a.smina, 1, 4, 180)[0]
    print("smina/vinardo:", sm[0])
    print("gnina available:", gnina_available(a.gnina))
    if gnina_available(a.gnina) and qv[1]:
        print("gnina rescore:", gnina_rescore(a.receptor_pdbqt, qv[1], a.gnina))


if __name__ == "__main__":
    _selftest()
