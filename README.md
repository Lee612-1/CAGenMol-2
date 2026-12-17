<h1 align="center">CAGenMol-2 &amp; CAGenesis</h1>
<p align="center">
<b>One Sequence, Many Objectives: Unified Masked Molecular Diffusion and Closed-Loop Control with CAGenMol-2</b>
</p>

CAGenMol-2 is an 80M-parameter masked discrete-diffusion model that represents
3D protein pockets, five continuous physicochemical properties, and fragment-based SAFE
molecular tokens inside a **single wrapped sequence**. Varying which blocks are masked
selects four reusable controls from one frozen checkpoint — 3D pocket conditioning,
continuous property steering, bidirectional masked infilling, and heteroscedastic scalar
readout with uncertainty — with no task-specific heads or fine-tuning.

On top of the frozen CAGenMol-2 checkpoint we provide both native single-stage procedures
and a closed-loop multi-constraint controller:

- **AdaFO** — gradient-free Adaptive Fragment Optimisation for pocket-conditioned (structure-based) design.
- **AdaFO-D / AdaFO-S** — single-pass directional property editing combining confidence-scaled edit widths with Pure LLR contrastive edit localization.
- **CAGenesis** (`cagenesis/`) — closed-loop controller over frozen CAGenMol-2 for unseen external objectives (multi-endpoint ADMET-AI safety/PK, exact Bemis–Murcko core rescue, 3D bioisosteric scaffold hopping, and scarce-budget Boltz-2 co-folding) via Surrogate Coordinate Translation (SCT), Core-Projected Masked Infill Compilation (CP-MIC), and Confidence-Gated Dual-Queue Triage.

CAGenMol-2 builds on the discrete-diffusion SAFE generator
[GenMol](https://arxiv.org/abs/2501.06158) (NVIDIA, Apache-2.0) and the
[SAFE](https://github.com/datamol-io/safe) representation; see **License & Attribution**.

---

## Repository layout

```
src/genmol/            core model (import package: `genmol`)
  model.py               diffusion LM backbone + training step
  sampler.py             MDLM unmasking / CFG sampling + property decoding
  property_head.py       continuous property head (Huber + ranking + Gaussian NLL)
  mixed_sequence.py      wrapped-sequence layout (pocket / scalars / molecule blocks)
  pocket_adapter.py      DrugCLIP per-atom -> token adapter
  condbert.py            conditioning-aware BERT encoder
  data/                  parquet / lmdb / pocket datasets + row-wise mixing
  utils/                 SAFE conversion, EMA, chem/data helpers
configs/base.yaml      full training + model configuration (Hydra)
scripts/               training, data prep, and all evaluation entry points
  train.py, preprocess_data.py
  eval_denovo.py, eval_propgen.py, eval_proppred.py, eval_confidence.py
  eval_admet_tdc.py, eval_molnet.py           (frozen-embedding transfer)
  eval_sbdd.py, efo_inference.py              (structure-based design + AdaFO)
  eval_propopt_v2.py  (AdaFO-D)  eval_propopt_v3.py  (AdaFO-S)  onestep_direction.py
  baselines/                                  (property-prediction / ADMET baselines)
tools/                 pocket encoding (DrugCLIP), dataset building, embedding export
cagenesis/             closed-loop controller over frozen CAGenMol-2 (`MolDesign-MC` S1–S4)
  config.py              portable paths, environment overrides, and matched suite budgets
  cagenmol_engine.py     frozen CAGenMol-2 primitive interface + CP-MIC core-safe infilling
  archive.py             verified archive, SCT coordinate contrasts, and dual-queue triage
  agents.py              CAGenesis, ReAct+CAGenMol-2, and ReAct+DirectSMILES coordinators
  baselines.py           ZeroShot+Filter, Fixed-AdaFO, and MO-AdaFO controllers
  contracts.py           exact structural/ADMET/docking/Boltz-2 contract verification
  oracles.py             QuickVina 2, ADMET-AI, and Boltz-2 oracle wrappers
  build_benchmark.py     generator-independent MolDesign-MC (S1–S4) benchmark builder
  run_experiments.py     budget-enforced runner for main, ablation, S4, and transfer suites
  analyze_results.py     paired cluster-bootstrap and sign-flip significance analysis
  tests/                 unit tests for chemistry, contracts, archive, and CP-MIC masking
env/                   conda/pip environment
```

---

## Installation

```bash
git clone <this-repo> && cd CAGenMolv2
bash env/setup.sh          # creates conda env `cagenmol2` (python 3.10), installs deps + this package
conda activate cagenmol2
```

`env/setup.sh` runs `pip install -r env/requirements.txt && pip install -e .`. Key
dependencies (pinned in `pyproject.toml`): `torch==2.6.0`, `bionemo-moco==0.0.2.1`,
`safe-mol==0.1.14`, `transformers==4.52.4`, `lightning==2.5.1`, `rdkit`, `pytdc`.

> **Import order matters.** `genmol/__init__.py` imports `rdkit`/`safe` before
> `torch`/`lightning`/`bionemo` to avoid a `libstdc++` ABI abort. Keep this order if
> you write new entry points.

---

## Pretrained checkpoint

Download the pretrained weights from Hugging Face:

**https://huggingface.co/lyt12/CAGenMol-2**

Place the checkpoint anywhere and pass its path via `--ckpt` (evaluation) or as the
Hydra resume path (training). Example:

```bash
mkdir -p ckpt && cd ckpt
# e.g. via huggingface_hub
python -c "from huggingface_hub import snapshot_download; snapshot_download('lyt12/CAGenMol-2', local_dir='.')"
```

---

## Data preparation

**Molecule corpus (pretraining).** Ten million molecules from the SAFE-GPT corpus,
each tokenised with the SAFE converter and augmented with five RDKit properties
(logP, MW, QED, SA, MR):

```bash
python scripts/preprocess_data.py --help
```

**Pocket–molecule corpus (structure-based).** Pockets from CrossDocked2020 are encoded
once, offline, by a frozen DrugCLIP encoder into per-atom features, then paired with
ligands and packed into a memory-mapped store:

```bash
# 1) encode pockets (DrugCLIP env)
python tools/encode_pockets_from_lmdb.py --help
python tools/encode_pocket_atoms_from_lmdb.py --help
# 2) build paired dataset + pack per-atom features (main env)
python tools/build_pocket_dataset.py --help
python tools/pack_pocket_atoms.py --help
```

---

## Training

Launch **with `torchrun`** (bare `python` segfaults due to the SAFE/bionemo fork
issue). Edit the data paths in `train.sh`, then:

```bash
bash train.sh
```

or directly:

```bash
torchrun --nproc_per_node=4 scripts/train.py \
  data=/path/to/mol_corpus \
  +pocket_data=/path/to/pocket_mol_score \
  +pocket_atoms_data=/path/to/pocket_atoms_mmap \
  pocket.adapter_type=attn +mix_alpha=0.5 \
  hydra.run.dir=./ckpt/pretrain
```

All hyperparameters live in `configs/base.yaml` (global batch 2048, lr 3e-4, EMA 0.9999,
prediction/generation mask regimes, CFG uncond prob, property-loss weights).

---

## Evaluation & reproduction

Every experiment in the paper has a single entry point. All take `--ckpt <path>`; run
any script with `--help` for the full flag list.

| Experiment | Command |
|---|---|
| De novo generation | `python scripts/eval_denovo.py --ckpt CKPT --out_dir out/denovo` |
| Property-conditioned generation | `python scripts/eval_propgen.py --ckpt CKPT --out_dir out/propgen` |
| Property prediction | `python scripts/eval_proppred.py --ckpt CKPT --test TESTSET --out_dir out/pred` |
| Confidence / selective prediction | `python scripts/eval_confidence.py --preds out/pred/preds.csv --out_dir out/conf` |
| ADMET transfer (TDC) | `python scripts/eval_admet_tdc.py --ckpt CKPT --tdc_path TDC --out_dir out/admet` |
| MoleculeNet transfer | `python scripts/eval_molnet.py --ckpt CKPT --data_root DATA --out_dir out/molnet` |
| Structure-based design (SBDD) | `python scripts/eval_sbdd.py --prep PREP --ckpt CKPT --out_dir out/sbdd` |
| AdaFO (pocket optimisation) | `python scripts/efo_inference.py --prep PREP --ckpt CKPT --out_dir out/adafo` |

Frozen-embedding transfer (`eval_admet_tdc.py`, `eval_molnet.py`) supports
`--pool {mean, mean_all, attn}` and the property-prediction baselines under
`scripts/baselines/`.

### Directional property editing (AdaFO-D vs AdaFO-S)

```bash
# AdaFO-S (saliency-guided) vs random-span baseline (= AdaFO-D), small-mask regime
python scripts/eval_propopt_v3.py --ckpt CKPT \
  --out_dir out/propopt --n_seeds 50 \
  --props qed sa logp --directions up down --deltas 0.5 1.0 \
  --methods random saliency --mask_frac_lo 0.06 --mask_frac_hi 0.20

# Single-edit directional test (isolates the localisation effect)
python scripts/onestep_direction.py --ckpt CKPT --n_seeds 60
```

`eval_propopt_v2.py` implements AdaFO-D (confidence-scaled **random**-span mask);
`eval_propopt_v3.py` implements AdaFO-S (adds the **contrastive token-saliency** window)
and reuses the v2 search engine so the comparison isolates the masking policy.

> Set `HF_HUB_OFFLINE=1` when tokenizer weights are cached locally to avoid network
> retries during long batches.

### Closed-loop multi-constraint discovery (CAGenesis)

Configure paths and an OpenAI-compatible coordinator endpoint via environment variables:

```bash
export CAGENMOL_CKPT=/path/to/ckpt/generator.ckpt
export CAGENMOL_TOKENIZER=/path/to/ckpt/tokenizer
export CAGENESIS_LLM_BASE_URL=https://api.openai.com/v1
export CAGENESIS_LLM_MODEL=gpt-6.2-sol
export CAGENESIS_API_KEY=<your-api-key>

# Run MolDesign-MC suites (S1–S4) with matched budget enforcement and independent verification
python -m cagenesis.run_experiments \
  --tasks /path/to/tasks.jsonl \
  --methods cagenesis react_cagenmol react_direct_smiles mo_adafo fixed_adafo zeroshot_filter \
  --out-dir out/cagenesis_main

# Paired cluster-bootstrap CIs and two-sided sign-flip significance tests
python -m cagenesis.analyze_results --runs-dir out/cagenesis_main
```

All external oracle adapters (`QuickVina 2`, `ADMET-AI`, `Boltz-2`) and benchmark asset paths can be configured through the `CAGENESIS_*` variables defined in `cagenesis/config.py`.

---

## Hardware

Pretraining used 4× A6000 (48 GB) for ~3 days (~350 GPU-hours). All downstream
evaluation runs on a single consumer GPU (a 4070 Ti, 12 GB); the SBDD/NNMT pipelines
additionally call a Vina docking binary.

---

## License & Attribution

Code is released under Apache-2.0 (`LICENSE/license_code.txt`); model weights under the
terms in `LICENSE/license_weights.txt`. Third-party licenses (GenMol/MDLM, SAFE,
FlashAttention, MOOD, PMO, GA) are in `LICENSE/3rd_party/`. CAGenMol-2 derives from
GenMol (NVIDIA) and the SAFE representation; please also cite those works.

## Citation

```bibtex
@article{li2026one,
  title={One Sequence, Many Decodings: CAGenMol-2 Recasts Drug Design as Masked Molecular Inference},
  author={Li, Yanting and Dai, Enyan and Wang, Lei and Ye, Wen-Cai and Liu, Li},
  journal={arXiv preprint arXiv:2609.34301},
  year={2026}
}
```
