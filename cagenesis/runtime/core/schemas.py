"""Pydantic request/response models for the demo API.

These are the typed contract between the React frontend and the FastAPI backend.
Kept free of torch/rdkit so they import cheaply anywhere. The property model
encodes the fixed / range / unset trichotomy the plan requires; the pocket model
encodes the four input modes (PDB-ID / upload PDB / upload CIF / manual box).
"""
from __future__ import annotations

from enum import Enum
from typing import Dict, List, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, model_validator


# --- pocket input -------------------------------------------------------------
class PocketMode(str, Enum):
    pdb_id = "pdb_id"          # fetch from RCSB by 4-char id
    upload_pdb = "upload_pdb"  # user-uploaded .pdb
    upload_cif = "upload_cif"  # user-uploaded .cif/.mmcif (converted server-side)
    manual_box = "manual_box"  # explicit center + box, no ligand needed


class LigandCandidate(BaseModel):
    """One bound ligand the auto-detector found; user picks when >1."""
    resname: str
    chain: str
    resseq: str
    n_heavy: int
    center: Tuple[float, float, float]
    smiles: Optional[str] = None


class PocketRequest(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    mode: PocketMode
    pdb_id: Optional[str] = Field(None, pattern=r'^[A-Za-z0-9]{4}$', description="4-char RCSB id when mode=pdb_id")
    upload_token: Optional[str] = Field(
        None, description="token returned by /upload for uploaded pdb/cif")
    # ligand selection (when auto-detecting from a bound ligand)
    lig_resname: Optional[str] = None
    lig_chain: Optional[str] = None
    lig_resseq: Optional[str] = None
    # manual box (mode=manual_box, or to override auto-detected center)
    center: Optional[Tuple[float, float, float]] = None
    box_size: float = Field(20.0, ge=8, le=40)
    cutoff: float = Field(10.0, ge=4, le=20)

    @model_validator(mode="after")
    def _check(self):
        if self.mode == PocketMode.pdb_id and not self.pdb_id:
            raise ValueError("pdb_id required when mode=pdb_id")
        if self.mode in (PocketMode.upload_pdb, PocketMode.upload_cif) and not self.upload_token:
            raise ValueError("upload_token required when mode=upload_pdb/upload_cif")
        if self.mode == PocketMode.manual_box and self.center is None:
            raise ValueError("center required when mode=manual_box")
        return self


class PocketInfo(BaseModel):
    """Result of pocket prep — what the UI shows + the handle for generation."""
    pocket_id: str                       # server handle (points at the pickled record)
    key: str
    center: Tuple[float, float, float]
    box_size: Tuple[float, float, float]
    n_pocket_atoms: int
    ligand_smiles: Optional[str] = None
    ligand_resname: Optional[str] = None
    candidates: List[LigandCandidate] = Field(default_factory=list)  # if multiple ligands
    receptor_pdb_url: Optional[str] = None   # for 3Dmol.js rendering


# --- property conditioning ----------------------------------------------------
class PropMode(str, Enum):
    unset = "unset"    # omit -> model's learned unk_emb (de-novo for that slot)
    fixed = "fixed"    # single target value
    range = "range"    # per-candidate uniform draw in [lo, hi]


class PropertySetting(BaseModel):
    mode: PropMode = PropMode.unset
    value: Optional[float] = None                 # for fixed
    lo: Optional[float] = None                    # for range
    hi: Optional[float] = None                    # for range

    @model_validator(mode="after")
    def _check(self):
        if self.mode == PropMode.fixed and self.value is None:
            raise ValueError("value required when mode=fixed")
        if self.mode == PropMode.range and (self.lo is None or self.hi is None):
            raise ValueError("lo and hi required when mode=range")
        if self.mode == PropMode.range and self.lo is not None and self.hi is not None \
                and self.lo > self.hi:
            raise ValueError("lo must be <= hi")
        return self


# --- EFO / docking controls ---------------------------------------------------
class DockingMode(str, Enum):
    none = "none"    # no docking (fast property-only)
    fast = "fast"    # qvina-only quick consensus
    full = "full"    # qvina + smina + gnina consensus (background)


class EFOSettings(BaseModel):
    enabled: bool = False        # auto-on set by backend when any condition given
    n_iter: int = 8
    n_seed: int = 600
    top_k: int = 128
    n_children_per_parent: int = 4
    mask_frac_lo: float = 0.10
    mask_frac_hi: float = 0.40
    diversity_lambda: float = 0.6


class ScoringWeights(BaseModel):
    """Multi-objective (NSGA-II) reward weights + drug-likeness/synthesizability
    constraints, all tunable from the UI. Objectives (maximized): binding
    (primary), QED, SA-ease. w_* scale the crowding/tie-break; the rest are
    constraints — infeasible molecules are dominated by every feasible one.
    Mirror of core.config.SCORING_DEFAULTS (keep TS types.ts in lockstep)."""
    # objective preference weights
    w_binding: float = 1.0
    w_qed: float = 1.0
    w_sa: float = 1.0
    w_hbond: float = 0.6          # H-bond bonus folded into binding
    sa_target: float = 2.5        # SA-ease reference (raw SA 1=easy..10=hard)
    # constraint thresholds (the "bar")
    qed_min: float = 0.55
    sa_max: float = 3.5
    ro5_max_violations: int = 1
    mw_lo: float = 320.0
    mw_hi: float = 500.0
    logp_lo: float = 0.0
    logp_hi: float = 4.0


class GenerateRequest(BaseModel):
    pocket_id: Optional[str] = None      # None -> mol-only (no pocket) generation
    properties: Dict[str, PropertySetting] = Field(default_factory=dict)
    efo: EFOSettings = Field(default_factory=EFOSettings)
    scoring: ScoringWeights = Field(default_factory=ScoringWeights)
    docking: DockingMode = DockingMode.none
    n_deliver: int = 50
    # generation sampling
    num_samples: int = 200
    softmax_temp: float = 0.75
    randomness: float = 0.65
    top_p: float = 0.92
    cfg_scale: float = 1.0
    # diversity delivery quotas
    max_per_scaffold: int = 2
    max_frac_per_class: float = 0.30
    apply_medchem_filter: bool = True
    seed: int = 0


# --- results ------------------------------------------------------------------
class MedChemFlags(BaseModel):
    hydrazine: bool = False
    pains_brenk: bool = False
    reactive: bool = False
    passed: bool = True
    reasons: List[str] = Field(default_factory=list)


class Candidate(BaseModel):
    rank: int
    smiles: str
    functional_class: str
    scaffold: str = ""
    # properties (predicted or computed)
    qed: Optional[float] = None
    sa: Optional[float] = None
    mw: Optional[float] = None
    logp: Optional[float] = None
    # docking (present in fast/full mode)
    consensus: Optional[float] = None
    qvina: Optional[float] = None
    smina: Optional[float] = None
    gnina_cnnscore: Optional[float] = None
    gnina_cnnaffinity: Optional[float] = None
    n_hbonds: Optional[int] = None
    tanimoto_to_ref: Optional[float] = None
    flags: MedChemFlags = Field(default_factory=MedChemFlags)
    pose_sdf_url: Optional[str] = None
    complex_pdb_url: Optional[str] = None


class JobStatus(str, Enum):
    queued = "queued"
    running = "running"
    done = "done"
    error = "error"
    cancelled = "cancelled"


class JobProgress(BaseModel):
    stage: str                       # prep | seed | efo | dock | rank | done
    detail: str = ""
    current: int = 0
    total: int = 0
    fraction: float = 0.0


class JobInfo(BaseModel):
    job_id: str
    status: JobStatus
    progress: JobProgress
    error: Optional[str] = None
    n_candidates: int = 0


class JobResult(BaseModel):
    job_id: str
    status: JobStatus
    request: GenerateRequest
    pocket: Optional[PocketInfo] = None
    candidates: List[Candidate] = Field(default_factory=list)
    class_histogram: Dict[str, int] = Field(default_factory=dict)
    stats: Dict[str, float] = Field(default_factory=dict)
    error: Optional[str] = None
