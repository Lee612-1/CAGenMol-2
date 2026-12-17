"""Centralized paths, model settings, and budget configurations for CAGenesis."""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List


# Portable default roots (override via environment variables for local or cluster setups)
REMOTE_ROOT = Path(os.environ.get("CAGENESIS_ROOT", str(Path(__file__).resolve().parent.parent)))
ASSETS_DIR = Path(os.environ.get("CAGENESIS_ASSETS_DIR", str(REMOTE_ROOT / "assets")))

# Pretrained models & external oracle environments (configure via env vars)
CHEMBL_DB = os.environ.get("CAGENESIS_CHEMBL_DB", str(ASSETS_DIR / "chembl_37.db"))
CAGENMOL_CKPT = os.environ.get("CAGENMOL_CKPT", str(REMOTE_ROOT / "ckpt/generator.ckpt"))
CAGENMOL_TOKENIZER = os.environ.get("CAGENMOL_TOKENIZER", str(REMOTE_ROOT / "ckpt/tokenizer"))
CAGENMOL_SRC = os.environ.get("CAGENMOL_SRC", str(REMOTE_ROOT / "src"))
RUNTIME_PYTHON = os.environ.get("CAGENESIS_RUNTIME_PYTHON", sys.executable)
ADMET_PYTHON = os.environ.get("CAGENESIS_ADMET_PYTHON", sys.executable)
BOLTZ_BIN = os.environ.get("CAGENESIS_BOLTZ_BIN", "boltz")
BOLTZ_CACHE = os.environ.get("CAGENESIS_BOLTZ_CACHE", str(ASSETS_DIR / "boltz2"))
LIB_DIR = os.environ.get("CAGENESIS_LIB_DIR", "")

# CrossDocked2020 & docking binaries
SBDD_PACK_DIR = ASSETS_DIR / "sbdd_rl_pack"
TEST_PREP_ATTN_PKL = os.environ.get("CAGENESIS_TEST_PREP_PKL", str(SBDD_PACK_DIR / "test_prep_attn.pkl"))
CROSSDOCKED_PDB_DIR = os.environ.get("CAGENESIS_CROSSDOCKED_PDB", str(SBDD_PACK_DIR / "crossdocked_pdb"))
QVINA_BIN = os.environ.get("CAGENESIS_QVINA_BIN", "qvina02")
SMINA_BIN = os.environ.get("CAGENESIS_SMINA_BIN", "smina")

# Real PDB/ChEMBL targets with precomputed MSAs & DrugCLIP embeddings (for Suite S4 Boltz-2)
T3_POCKET_REGISTRY = os.environ.get("CAGENESIS_S4_REGISTRY", str(ASSETS_DIR / "s4/registry.json"))
T3_EVAL_TASKS_JSONL = os.environ.get("CAGENESIS_S4_TASKS", str(ASSETS_DIR / "s4/evaluation_tasks.jsonl"))
T3_MSA_DIRS = [
    p for p in os.environ.get("CAGENESIS_S4_MSA_DIRS", str(ASSETS_DIR / "s4/msa")).split(":") if p
]

# LLM API settings (key read strictly from environment variable CAGENESIS_API_KEY or OPENAI_API_KEY)
DEFAULT_LLM_BASE_URL = os.environ.get("CAGENESIS_LLM_BASE_URL", "https://api.openai.com/v1")
DEFAULT_LLM_MODEL = os.environ.get("CAGENESIS_LLM_MODEL", "gpt-6.2-sol")
DEFAULT_REASONING_EFFORT = os.environ.get("CAGENESIS_REASONING_EFFORT", "low")

# Native CAGenMol-2 scalar slots (ordered identically to genmol.mixed_sequence.SCALAR_KEYS[:5])
NATIVE_SCALAR_KEYS = ("logp", "mw", "qed", "sa", "mr")

# Empirical 200k corpus stds from CAGenMol-2 paper (used for Pure LLR target shifts & normalization)
EMPIRICAL_PROP_STD: Dict[str, float] = {
    "logp": 2.483,
    "mw": 131.27,
    "qed": 0.166,
    "sa": 0.860,
    "mr": 37.33,
}

# Allowed organic medicinal chemistry elements
ALLOWED_ELEMENTS = frozenset({"H", "C", "N", "O", "F", "P", "S", "Cl", "Br", "I"})


@dataclass
class SuiteBudget:
    """Strictly matched per-episode resource ceilings shared across all methods."""
    max_llm_turns: int
    max_dock_calls: int        # unique ligand docking evaluations during search
    max_admet_calls: int       # unique ligand ADMET-AI evaluations during search
    max_boltz_calls: int       # unique ligand Boltz-2 evaluations during search
    max_gen_draws: int         # cumulative generative / direct molecule proposals
    max_wall_seconds: float
    portfolio_k: int           # K diverse hits to deliver (1 for single lead, 3 or 5 for series)
    dock_search_exh: int = 4   # QuickVina 2 search exhaustiveness
    dock_verify_exh: int = 8   # Terminal verification exhaustiveness (redock all nominated)


SUITE_BUDGETS: Dict[str, SuiteBudget] = {
    "S1": SuiteBudget(
        max_llm_turns=16,
        max_dock_calls=80,
        max_admet_calls=100,
        max_boltz_calls=0,
        max_gen_draws=480,
        max_wall_seconds=900.0,
        portfolio_k=5,
        dock_search_exh=4,
        dock_verify_exh=8,
    ),
    "S2": SuiteBudget(
        max_llm_turns=16,
        max_dock_calls=48,
        max_admet_calls=64,
        max_boltz_calls=0,
        max_gen_draws=360,
        max_wall_seconds=900.0,
        portfolio_k=1,
        dock_search_exh=4,
        dock_verify_exh=8,
    ),
    "S3": SuiteBudget(
        max_llm_turns=16,
        max_dock_calls=64,
        max_admet_calls=80,
        max_boltz_calls=0,
        max_gen_draws=420,
        max_wall_seconds=900.0,
        portfolio_k=3,
        dock_search_exh=4,
        dock_verify_exh=8,
    ),
    "S4": SuiteBudget(
        max_llm_turns=12,
        max_dock_calls=0,
        max_admet_calls=32,
        max_boltz_calls=6,
        max_gen_draws=320,
        max_wall_seconds=1800.0,
        portfolio_k=1,
        dock_search_exh=4,
        dock_verify_exh=8,
    ),
}
