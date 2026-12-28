# CAGenesis

**An installable molecular design agent — terminal CLI and local Studio — built over the frozen 80M CAGenMol-2 masked diffusion model.**

[Paper (arXiv:2609.34301)](https://arxiv.org/abs/2609.34301) · [Pretrained Weights (Hugging Face)](https://huggingface.co/lyt12/CAGenMol-2) · [License](LICENSE/license_code.txt)

---

CAGenesis turns a single frozen 80M-parameter masked molecular diffusion model (**CAGenMol-2**) into an interactive drug-discovery workspace you run on your own machine. It ships in two modes that share the same local workspace (`~/.cagenesis/workspace`):

- **CLI (`cagenesis`)** — a terminal-native REPL and scriptable runner with persistent prompt history, streaming output, live tool status, turn checkpoints (`/undo`, `/redo`, `/retry`, `/edit`), multimodal file attachments (`/attach`), local artifact exports (`/artifacts`, `/save`), and `/studio`.
- **Local Studio (`cagenesis studio`)** — a clean local visual workspace (`http://127.0.0.1:8000`, no login required) with conversational design (edit-and-resend, regenerate, undo/redo, ↑/↓ prompt history, screenshot paste, one-click message/code/table copy), inline RDKit 2D figures & Matplotlib plots, downloadable PDF/HTML/SDF/CSV/PyMOL deliverables, 9 white-box diffusion tasks, interactive 2D atom/ring core selection, a 3D binding-site viewer, and a persistent SAR shortlist table.

> **Bring Your Own API Key (BYOK).** CAGenesis does not bundle any LLM API key, endpoint, or proxy. Both CLI and Studio ask for your own OpenAI-compatible `Base URL`, `API Key`, and `Model` (OpenAI, DeepSeek, OpenRouter, or local vLLM/Ollama). Local generation, 2D core picking, 3D binding visualization, and SAR shortlisting also work offline without an LLM API key.

<p align="center">
  <img src="docs/studio_dark.png" alt="CAGenesis Studio workspace" width="100%" />
</p>

---

## Quickstart

### 1. Install

```bash
git clone https://github.com/Lee612-1/CAGenesis.git
cd CAGenesis

# Base CLI + local Studio UI (fast install; RDKit, FastAPI, Rich, literature/PDB/3D tools)
pip install -e .

# Full GPU generation stack (CAGenMol-2 80M masked diffusion kernel)
pip install -e ".[model]"
```

### 2. Download frozen CAGenMol-2 weights

```bash
cagenesis download-weights
```

Weights are hosted at [huggingface.co/lyt12/CAGenMol-2](https://huggingface.co/lyt12/CAGenMol-2) and saved to `~/.cagenesis/models/`.

### 3. Configure your LLM API (BYOK)

```bash
cagenesis init
```

`cagenesis init` prompts for your OpenAI-compatible `Base URL`, `API Key`, and `Model`, writing them locally to `~/.cagenesis/config.toml` (`0600` permissions). You can also set environment variables directly:

```bash
export CAGENESIS_BASE_URL=https://api.openai.com/v1
export CAGENESIS_API_KEY=sk-...
export CAGENESIS_MODEL=gpt-4o
```

### 4. Run

```bash
# Interactive terminal agent (Codex-style REPL)
cagenesis

# Single-shot scriptable run
cagenesis run "Inspect KRAS G12D co-crystal 7RPZ, prepare the MRTX1133 pocket, and generate 3 drug-like analogs with QED >= 0.60."

# Local Studio visual workspace (opens http://127.0.0.1:8000, no login)
cagenesis studio

# Check GPU, weights, RDKit, docking, ADMET-AI, Boltz-2, and API configuration
cagenesis doctor
```

---

## What CAGenesis can do

### Autonomous agent + white-box diffusion controls
Under the hood, **CAGenMol-2** packs 3D protein pockets, five continuous physicochemical properties (`logP`, `MW`, `QED`, `SA`, `MR`), and fragment-level SAFE molecular tokens into one wrapped sequence. Varying which blocks are masked exposes four controls from one frozen checkpoint: 3D pocket conditioning, 5D continuous steering, bidirectional masked infilling, and calibrated scalar readout with uncertainty.

On top of that frozen checkpoint, **CAGenesis** compiles external drug-discovery objectives into native generator actions without fine-tuning:

- **Surrogate Coordinate Translation (SCT)** — translates pass/fail contrasts on external endpoints (ADMET-AI, docking, Boltz-2) into updated 5D Fourier conditioning targets.
- **Core-Projected Masked Infilling (CP-MIC & Pure LLR)** — locates property-conflicting atoms in a single batched forward pass, locks a Bemis–Murcko or user-clicked SMARTS core, and infills only peripheral fragments.
- **3D Bioisosteric Scaffold Hopping** — masks the core ring system while preserving peripheral pharmacophores inside a 3D pocket.
- **Dual-Queue Triage** — prioritizes expensive ADMET and 3D evaluations using calibrated generator confidence and local surrogate scores.

### Research & medicinal chemistry tools
- **Literature, targets, trials, and prior art** — NCBI PubMed & open-access PMC full-text XML parsing (including Markdown SAR tables and PDB/NCT/ChEMBL ID extraction), Open Targets v4 disease–target associations, ClinicalTrials.gov v2 pipeline search, and PubChem 2D similarity + `PatentID` prior-art screening.
- **Autonomous 3D pocket prep & binding viewer** — fetches RCSB/PDBe co-crystals or AlphaFold structures, separates cofactors from drug ligands, computes chemically validated 3D contacts (salt bridges, H-bonds, halogen bonds, $\pi$–$\pi$, cation–$\pi$, hydrophobic, steric clashes, cysteine proximity), renders interactive 3D scenes in Studio, and exports publication-ready PyMOL `.pml` scripts.
- **Interactive 2D core picker & persistent SAR shortlist** — click atoms or rings in Studio to emit stereochemistry-aware core SMARTS, compare candidates across rounds with reference deltas (computed strictly within matching pockets), and export CSV, 3D SDF, or Markdown reports.
- **Dual-pocket selectivity ($\Delta\Delta G$) & synthesizability** — parallel QuickVina 2 docking across primary vs. off-target/wild-type pockets, differential residue contact reporting, and RDKit BRICS retrosynthetic complexity + PubChem commercial building-block checks.
- **Multimodal inputs, local visual rendering, & deliverable exports** — paste or attach screenshots (2D molecular structures verified with RDKit redraws, paper pages linked to PubMed/PMC, or target figures checked against PDB/Open Targets) and chemical files (`.sdf`, `.mol`, `.smi`, `.csv`), render high-resolution local RDKit 2D structure grids and Matplotlib Pareto/property charts inline, and export reports in Markdown, self-contained HTML, multi-page PDF, CSV/TSV, 3D SDF, or PyMOL `.pml`.

<p align="center">
  <img src="docs/binding_3d.png" alt="3D Binding Studio on KRAS G12D 7RPZ" width="49%" />
  <img src="docs/shortlist_sar.png" alt="Cross-round SAR Shortlist Workbench" width="49%" />
</p>

---

## Repository structure

The repository has two clean parts: **`cagenesis/`** (the runnable product) and **`cagenmol2/`** (the frozen diffusion kernel and paper reproduction code).

```text
.
├── cagenesis/                 # Runnable product (CLI + local Studio + agent runtime)
│   ├── cli.py                 # Interactive REPL, `run`, `studio`, `init`, `download-weights`, `doctor`
│   ├── settings.py            # BYOK config loader (~/.cagenesis/config.toml + env vars)
│   ├── server.py              # Local Studio server launcher
│   ├── runtime/               # Agent coordinator, chemistry/research tools, 3D analyzer, FastAPI app
│   └── studio_ui/             # Standalone local Studio UI (React + Vite + prebuilt dist/)
├── cagenmol2/                 # Frozen 80M diffusion kernel & paper reproduction
│   ├── README.md              # Pretraining and benchmark reproduction commands
│   ├── src/genmol/            # Core PyTorch package (`genmol`)
│   ├── configs/base.yaml      # Model & training configuration
│   ├── scripts/               # Training and paper evaluation scripts
│   └── tools/                 # DrugCLIP pocket encoding & dataset packing
├── tests/                     # Unit tests for BYOK, CLI, 3D binding, frontier tools, shortlist, selectivity
├── pyproject.toml
├── CITATION.cff
└── LICENSE/
```

For pretraining and reproducing the tables in the paper, see [`cagenmol2/README.md`](cagenmol2/README.md).

---

## Optional scientific backends

Core generation, RDKit analysis, 2D/3D viewing, literature/target/trial/prior-art tools, and BRICS retrosynthesis work right after installation. Optional external engines can be connected via environment variables (see [`.env.example`](.env.example)):

| Backend | Purpose | Environment variable(s) |
|---|---|---|
| **DrugCLIP** | 3D protein pocket encoding | `CAGENESIS_DRUGCLIP_CKPT`, `CAGENESIS_DRUGCLIP_DICT_DIR`, `DRUGCLIP_REPO` |
| **QuickVina 2 / Smina + Open Babel** | 3D docking and dual-pocket $\Delta\Delta G$ selectivity | `CAGENESIS_QVINA`, `CAGENESIS_SMINA` (or on `PATH`) |
| **ADMET-AI** | Multi-endpoint ADMET profiling | `CAGEN_ADMET_ENABLED=1`, `CAGEN_ADMET_PYTHON` |
| **Boltz-2** | Protein–ligand co-folding validation | `CAGEN_BOLTZ2_ENABLED=1`, `CAGEN_BOLTZ2_BIN`, `CAGEN_BOLTZ2_CACHE` |

Run `cagenesis doctor` at any time to verify which backends are active.

---

## Scientific scope

Docking scores, ADMET-AI predictions, Boltz-2 affinity estimates, and PubChem prior-art lookups are computational proxies intended for research prioritization. They do not substitute for wet-lab validation, clinical safety testing, or legal freedom-to-operate analysis.

---

## License & attribution

Code is released under the Apache-2.0 License (`LICENSE/license_code.txt`); model weights are released under `LICENSE/license_weights.txt`. CAGenMol-2 builds on [GenMol](https://arxiv.org/abs/2501.06158) (NVIDIA, Apache-2.0) and [SAFE](https://github.com/datamol-io/safe); third-party notices live in `LICENSE/3rd_party/`.

## Citation

```bibtex
@misc{li2026maskvisibilitycontrolinterface,
      title={Mask Visibility as a Control Interface for Molecular Diffusion}, 
      author={Yanting Li and Enyan Dai and Lei Wang and Wen-Cai Ye and Li Liu},
      year={2026},
      eprint={2609.34301},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2609.34301}, 
}
```
