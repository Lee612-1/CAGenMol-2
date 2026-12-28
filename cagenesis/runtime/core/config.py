"""Single source of truth for local paths, environment overrides, and conditioning bounds.

Resolves all artifacts cleanly from environment variables, ~/.cagenesis/config.toml,
or portable defaults inside ~/.cagenesis/ and <repo>/cagenmol2/.
Nothing here imports torch or rdkit — safe to load from any process.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import shutil
from typing import Dict, Tuple

from cagenesis.settings import apply_config_to_env, default_models_dir, default_workspace

apply_config_to_env()

# Repo root: cagenesis/runtime/core/config.py -> <repo>
REPO_ROOT = Path(__file__).resolve().parents[3]
CAGENMOL2_ROOT = REPO_ROOT / "cagenmol2"


def _env_path(*keys: str, default: Path) -> Path:
    for key in keys:
        v = os.environ.get(key, "").strip()
        if v:
            return Path(v).expanduser()
    return default


def _discover_ckpt() -> Path:
    for key in ("CAGENESIS_CKPT", "CAGEN_GENERATOR_CKPT"):
        v = os.environ.get(key, "").strip()
        if v:
            return Path(v).expanduser()
    candidates = [
        default_models_dir() / "generator.ckpt",
        default_models_dir() / "100000.ckpt",
        CAGENMOL2_ROOT / "ckpt" / "generator.ckpt",
        CAGENMOL2_ROOT / "ckpt" / "100000.ckpt",
    ]
    for p in candidates:
        if p.is_file():
            return p
    return default_models_dir() / "generator.ckpt"


def _discover_binary(env_keys: Tuple[str, ...], names: Tuple[str, ...], fallback_name: str) -> Path:
    for key in env_keys:
        v = os.environ.get(key, "").strip()
        if v:
            return Path(v).expanduser()
    for name in names:
        hit = shutil.which(name)
        if hit:
            return Path(hit)
    return default_models_dir() / "bin" / fallback_name


@dataclass
class Paths:
    """All on-disk artifacts. Override any via CAGENESIS_* or CAGEN_* environment variables."""
    generator_ckpt: Path = field(default_factory=_discover_ckpt)
    drugclip_ckpt: Path = field(
        default_factory=lambda: _env_path(
            "CAGENESIS_DRUGCLIP_CKPT", "CAGEN_DRUGCLIP_CKPT",
            default=default_models_dir() / "drugclip" / "checkpoint_best.pt",
        )
    )
    drugclip_dict_dir: Path = field(
        default_factory=lambda: _env_path(
            "CAGENESIS_DRUGCLIP_DICT_DIR", "CAGEN_DRUGCLIP_DICT_DIR",
            default=default_models_dir() / "drugclip" / "data",
        )
    )
    drugclip_repo: Path = field(
        default_factory=lambda: _env_path(
            "DRUGCLIP_REPO", "CAGENESIS_DRUGCLIP_REPO",
            default=default_models_dir() / "DrugCLIP",
        )
    )
    qvina: Path = field(
        default_factory=lambda: _discover_binary(("CAGENESIS_QVINA", "CAGEN_QVINA"), ("qvina02", "qvina2", "vina"), "qvina02")
    )
    smina: Path = field(
        default_factory=lambda: _discover_binary(("CAGENESIS_SMINA", "CAGEN_SMINA"), ("smina",), "smina")
    )
    gnina: Path = field(
        default_factory=lambda: _discover_binary(("CAGENESIS_GNINA", "CAGEN_GNINA"), ("gnina",), "gnina")
    )
    work_root: Path = field(default_factory=default_workspace)
    src_dir: Path = field(default_factory=lambda: CAGENMOL2_ROOT / "src")
    scripts_dir: Path = field(default_factory=lambda: CAGENMOL2_ROOT / "scripts")
    tools_dir: Path = field(default_factory=lambda: CAGENMOL2_ROOT / "tools")


@dataclass
class Envs:
    """Optional conda environment names when DrugCLIP runs in a separate env."""
    genmol: str = os.environ.get("CAGEN_GENMOL_ENV", "cagenesis")
    drugclip: str = os.environ.get("CAGEN_DRUGCLIP_ENV", "drugclip")


@dataclass
class DrugCLIPService:
    """Where the local pocket-encode service listens."""
    host: str = os.environ.get("CAGEN_DRUGCLIP_HOST", "127.0.0.1")
    port: int = int(os.environ.get("CAGEN_DRUGCLIP_PORT", "5556"))
    connect_timeout_s: float = 600.0


SCALAR_SLOTS = ("logp", "mw", "qed", "sa", "mr")

PROP_BOUNDS: Dict[str, Tuple[float, float]] = {
    "logp": (-2.0, 7.0),
    "mw":   (180.0, 600.0),
    "qed":  (0.25, 0.95),
    "sa":   (1.8, 6.0),     # inverted: lower is easier to synthesize
    "mr":   (50.0, 160.0),
}

PROP_META = {
    "logp": {"label": "logP",  "inverted": False, "desc": "lipophilicity"},
    "mw":   {"label": "MW",    "inverted": False, "desc": "molecular weight (Da)"},
    "qed":  {"label": "QED",   "inverted": False, "desc": "drug-likeness (higher better)"},
    "sa":   {"label": "SA",    "inverted": True,  "desc": "synthetic accessibility (LOWER is easier)"},
    "mr":   {"label": "MR",    "inverted": False, "desc": "molar refractivity"},
}

FAST_DEFAULTS = dict(
    num_samples=200, softmax_temp=0.75, randomness=0.65, top_p=0.92,
    min_add_len=40, cfg_scale=1.0,
)
EFO_DEFAULTS = dict(
    n_iter=8, n_seed=600, top_k=128, n_children_per_parent=4,
    mutate_batch=64, mask_frac_lo=0.10, mask_frac_hi=0.40,
    diversity_lambda=0.6,
)
DELIVERY_DEFAULTS = dict(
    n_deliver=50, max_per_scaffold=2, max_frac_per_class=0.30,
    min_hbonds=2, sa_max=4.5, mw_min=300.0,
)
SCORING_DEFAULTS = dict(
    w_binding=1.0, w_qed=1.0, w_sa=1.0,
    w_hbond=0.6,
    sa_target=2.5,
    qed_min=0.55, sa_max=3.5,
    ro5_max_violations=1,
    mw_lo=320.0, mw_hi=500.0,
    logp_lo=0.0, logp_hi=4.0,
)


class Settings:
    """Assembled singleton; import `settings` from this module."""
    def __init__(self):
        self.paths = Paths()
        self.envs = Envs()
        self.drugclip = DrugCLIPService()

    def ensure_dirs(self):
        self.paths.work_root.mkdir(parents=True, exist_ok=True)
        return self.paths.work_root


settings = Settings()
