# CAGenMol-2 Kernel & Paper Reproduction

`cagenmol2/` contains the frozen 80M-parameter masked discrete-diffusion model (`genmol`) and the minimal scripts needed to reproduce the core experiments in *Mask Visibility as a Control Interface for Molecular Diffusion* ([arXiv:2609.34301](https://arxiv.org/abs/2609.34301)).

## Layout

```text
cagenmol2/
├── src/genmol/        # Core PyTorch package (`genmol`): backbone, sampler, property head, pocket adapter, medchem filters
├── configs/base.yaml  # Model and pretraining Hydra config
├── data/              # SAFE fragment length priors (`fragments.csv`, `len.pk`)
├── scripts/           # Training, preprocessing, and paper evaluation entry points
├── tools/             # DrugCLIP pocket encoding and dataset packing utilities
└── env/               # Core Python requirements
```

## Pretrained Checkpoint

Download the frozen weights from Hugging Face: [lyt12/CAGenMol-2](https://huggingface.co/lyt12/CAGenMol-2).

```bash
cagenesis download-weights --dir cagenmol2/ckpt
```

## Pretraining

Launch with `torchrun` (avoid bare `python` when using SAFE/BioNeMo multiprocessing):

```bash
torchrun --nproc_per_node=4 cagenmol2/scripts/train.py \
  data=/path/to/mol_corpus \
  +pocket_data=/path/to/pocket_mol_score \
  +pocket_atoms_data=/path/to/pocket_atoms_mmap \
  pocket.adapter_type=attn +mix_alpha=0.5 \
  hydra.run.dir=./cagenmol2/ckpt/pretrain
```

All model and training hyperparameters are defined in `configs/base.yaml`.

## Reproduction Entry Points

Pass `--help` to any script for the full flag list.

| Benchmark | Command |
|---|---|
| De novo generation | `python cagenmol2/scripts/eval_denovo.py --ckpt CKPT --out_dir out/denovo` |
| Property-conditioned generation (P2) | `python cagenmol2/scripts/eval_propgen.py --ckpt CKPT --out_dir out/propgen` |
| Property readout & confidence (P4) | `python cagenmol2/scripts/eval_proppred.py --ckpt CKPT --test TESTSET --out_dir out/pred` |
| Selective prediction calibration | `python cagenmol2/scripts/eval_confidence.py --preds out/pred/preds.csv --out_dir out/conf` |
| Frozen-embedding ADMET transfer (TDC) | `python cagenmol2/scripts/eval_admet_tdc.py --ckpt CKPT --tdc_path TDC --out_dir out/admet` |
| Frozen-embedding MoleculeNet transfer | `python cagenmol2/scripts/eval_molnet.py --ckpt CKPT --data_root DATA --out_dir out/molnet` |
| Structure-based design (P1, CrossDocked) | `python cagenmol2/scripts/eval_sbdd.py --prep PREP --ckpt CKPT --out_dir out/sbdd` |
| AdaFO pocket optimization | `python cagenmol2/scripts/efo_inference.py --prep PREP --ckpt CKPT --out_dir out/adafo` |
| Directional editing (AdaFO-D vs AdaFO-S) | `python cagenmol2/scripts/eval_propopt_v3.py --ckpt CKPT --out_dir out/propopt` |
| Single-edit Pure LLR localization | `python cagenmol2/scripts/onestep_direction.py --ckpt CKPT` |

> **Import order note:** `genmol/__init__.py` imports `rdkit`/`safe` before `torch`/`lightning` to avoid a `libstdc++` ABI conflict. Preserve this order in custom scripts.
