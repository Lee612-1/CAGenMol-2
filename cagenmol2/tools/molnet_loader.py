"""MoleculeNet ingestion + Bemis-Murcko scaffold split (no DeepChem dependency).

Datasets supported (KA-GNN headline set):
  Classification (ROC-AUC, scaffold split):
    BACE, BBBP, ClinTox, SIDER, Tox21, HIV, MUV
  Regression (RMSE, scaffold split):
    ESOL (delaney), FreeSolv (sampl), Lipophilicity (lipo)

Raw CSVs are downloaded from the MoleculeNet S3 bucket and cached under
`runs/eval_60k/admet_molnet/_data/molnet_raw/`. The scaffold splitter
follows Yang et al. 2019 / Chemprop's reference implementation:
sort molecules into scaffold sets, then iterate sets largest-first
placing into train/val/test buckets until each target ratio (80/10/10
by default) is met. Result is deterministic given the input SMILES.

API:
    from molnet_loader import load_molnet
    bundle = load_molnet("bace", root="runs/eval_60k/admet_molnet/_data")
    # bundle: dict with keys
    #   smiles : list[str]   length N
    #   y      : np.ndarray  [N, T] float (NaN where missing)
    #   mask   : np.ndarray  [N, T] bool
    #   split  : dict {"train_idx", "val_idx", "test_idx"} (np.ndarray[int])
    #   tasks  : list[str]   length T (label column names)
    #   is_regression : bool
"""

import io
import os
import sys
import urllib.request
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# Public CSV URLs (MoleculeNet S3 / DeepChem).
DATASETS = {
    "bace":     {"url": "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/bace.csv",
                  "smiles_col": "mol", "task_cols": ["Class"], "is_regression": False},
    "bbbp":     {"url": "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/BBBP.csv",
                  "smiles_col": "smiles", "task_cols": ["p_np"], "is_regression": False},
    "clintox":  {"url": "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/clintox.csv.gz",
                  "smiles_col": "smiles", "task_cols": ["FDA_APPROVED", "CT_TOX"], "is_regression": False},
    "sider":    {"url": "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/sider.csv.gz",
                  "smiles_col": "smiles", "task_cols": "all_but_smiles", "is_regression": False},
    "tox21":    {"url": "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/tox21.csv.gz",
                  "smiles_col": "smiles", "task_cols": [
                      "NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase", "NR-ER",
                      "NR-ER-LBD", "NR-PPAR-gamma", "SR-ARE", "SR-ATAD5",
                      "SR-HSE", "SR-MMP", "SR-p53"
                  ], "is_regression": False},
    "hiv":      {"url": "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/HIV.csv",
                  "smiles_col": "smiles", "task_cols": ["HIV_active"], "is_regression": False},
    "muv":      {"url": "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/muv.csv.gz",
                  "smiles_col": "smiles", "task_cols": [
                      "MUV-466", "MUV-548", "MUV-600", "MUV-644", "MUV-652",
                      "MUV-689", "MUV-692", "MUV-712", "MUV-713", "MUV-733",
                      "MUV-737", "MUV-810", "MUV-832", "MUV-846", "MUV-852",
                      "MUV-858", "MUV-859"
                  ], "is_regression": False},
    "esol":     {"url": "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/delaney-processed.csv",
                  "smiles_col": "smiles", "task_cols": ["measured log solubility in mols per litre"],
                  "is_regression": True},
    "freesolv": {"url": "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/SAMPL.csv",
                  "smiles_col": "smiles", "task_cols": ["expt"], "is_regression": True},
    "lipo":     {"url": "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/Lipophilicity.csv",
                  "smiles_col": "smiles", "task_cols": ["exp"], "is_regression": True},
}


def _download(url: str, dest: str) -> str:
    """Cached download. Returns the path of the downloaded file.

    Some S3 buckets reject urllib's default Python User-Agent, so we
    explicitly set a browser-like one — the bucket has no actual
    auth, it just doesn't like the default UA."""
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return dest
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    print(f"   downloading {url} -> {dest}")
    req = urllib.request.Request(
        url,
        headers={"User-Agent":
                 "Mozilla/5.0 (X11; Linux x86_64; rv:124.0) "
                 "Gecko/20100101 Firefox/124.0"},
    )
    with urllib.request.urlopen(req) as r:
        data = r.read()
    with open(dest, "wb") as f:
        f.write(data)
    return dest


def _bemis_murcko_scaffold(smi: str) -> Optional[str]:
    """Generic Bemis-Murcko scaffold (no exo-cyclic atoms) — matches the
    Chemprop / Yang 2019 definition used by every MolNet GNN paper."""
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None or mol.GetNumAtoms() == 0:
            return None
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        return scaffold
    except Exception:
        return None


def scaffold_split(
    smiles: List[str],
    frac_train: float = 0.8, frac_val: float = 0.1, frac_test: float = 0.1,
    balanced: bool = True, seed: int = 0,
) -> Dict[str, np.ndarray]:
    """Yang 2019 / Chemprop scaffold split (verbatim algorithm).

    Reference: chemprop/data/scaffold.py:scaffold_split. With
    `balanced=True` (the default and the protocol used by every paper
    that compares against Yang 2019), big scaffold sets and small ones
    are each independently SHUFFLED with `seed`, then concatenated
    big-first; the greedy fill into train/val/test follows. The
    shuffle (not size-sort) is what prevents BACE-style class collapse
    where a few large positive-only scaffolds all end up in train.
    """
    import random
    if abs(frac_train + frac_val + frac_test - 1.0) > 1e-6:
        raise ValueError("fractions must sum to 1")
    N = len(smiles)
    sc_to_idx: Dict[str, List[int]] = defaultdict(list)
    skip = 0
    for i, smi in enumerate(smiles):
        sc = _bemis_murcko_scaffold(smi)
        if sc is None:
            sc = f"__skip_{i}"     # treat invalid SMILES as its own scaffold
            skip += 1
        sc_to_idx[sc].append(i)
    n_train = int(N * frac_train)
    n_val = int(N * frac_val)
    if balanced:
        big_sets, small_sets = [], []
        for s in sc_to_idx.values():
            if len(s) > n_val / 2 or len(s) > (N - n_train - n_val) / 2:
                big_sets.append(s)
            else:
                small_sets.append(s)
        rng = random.Random(seed)
        rng.shuffle(big_sets); rng.shuffle(small_sets)
        sets = big_sets + small_sets
    else:
        sets = sorted(sc_to_idx.values(), key=len, reverse=True)
    train, val, test = [], [], []
    for s in sets:
        if len(train) + len(s) <= n_train:
            train.extend(s)
        elif len(val) + len(s) <= n_val:
            val.extend(s)
        else:
            test.extend(s)
    print(f"   scaffold split: {len(train)} train  {len(val)} val  {len(test)} test  "
          f"(N={N}, skipped {skip}, balanced={balanced}, seed={seed})")
    return {"train_idx": np.asarray(train, dtype=np.int64),
            "val_idx":   np.asarray(val,   dtype=np.int64),
            "test_idx":  np.asarray(test,  dtype=np.int64)}


def load_molnet(
    name: str,
    root: str = "runs/eval_60k/admet_molnet/_data",
    frac_train: float = 0.8, frac_val: float = 0.1, frac_test: float = 0.1,
) -> Dict:
    """Returns a bundle dict for the requested MolNet dataset."""
    if name not in DATASETS:
        raise KeyError(f"unknown dataset {name}; known = {list(DATASETS.keys())}")
    cfg = DATASETS[name]
    raw_path = os.path.join(root, "molnet_raw", os.path.basename(cfg["url"]))
    raw_path = _download(cfg["url"], raw_path)

    if cfg["url"].endswith(".csv.gz"):
        df = pd.read_csv(raw_path, compression="gzip")
    else:
        df = pd.read_csv(raw_path)

    smi_col = cfg["smiles_col"]
    if cfg["task_cols"] == "all_but_smiles":
        task_cols = [c for c in df.columns if c != smi_col]
    else:
        task_cols = cfg["task_cols"]

    # Drop rows with empty/invalid SMILES
    from rdkit import Chem
    smiles_raw = df[smi_col].astype(str).tolist()
    keep = []
    for s in smiles_raw:
        m = Chem.MolFromSmiles(s)
        keep.append(m is not None and m.GetNumAtoms() > 0)
    keep_idx = np.where(np.asarray(keep))[0]
    df = df.iloc[keep_idx].reset_index(drop=True)
    smiles = df[smi_col].astype(str).tolist()
    print(f"   {name}: {len(smiles)} valid SMILES / {len(keep_idx)}/{len(smiles_raw)} kept")

    Y_raw = df[task_cols].to_numpy()
    is_reg = cfg["is_regression"]
    if is_reg:
        Y = Y_raw.astype(np.float32)
        mask = np.ones_like(Y, dtype=bool)
    else:
        # Multi-task classification with NaN entries for missing labels.
        Y = Y_raw.astype(np.float32)
        mask = ~np.isnan(Y)
        Y[np.isnan(Y)] = 0.0    # replace; not used where mask=False

    # Scaffold split, cached as npz.
    split_cache = os.path.join(root, "molnet_split", f"{name}.npz")
    os.makedirs(os.path.dirname(split_cache), exist_ok=True)
    if os.path.exists(split_cache):
        d = np.load(split_cache)
        split = {"train_idx": d["train_idx"], "val_idx": d["val_idx"],
                 "test_idx":  d["test_idx"]}
        print(f"   scaffold split: cache hit ({split_cache})")
    else:
        split = scaffold_split(smiles, frac_train, frac_val, frac_test)
        np.savez(split_cache, **split)
        print(f"   scaffold split cached -> {split_cache}")

    return {
        "smiles": smiles,
        "y": Y, "mask": mask,
        "split": split,
        "tasks": task_cols,
        "is_regression": is_reg,
    }


if __name__ == "__main__":
    # Quick standalone sanity-check.
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--root", default="runs/eval_60k/admet_molnet/_data")
    args = ap.parse_args()
    b = load_molnet(args.name, root=args.root)
    print(f"==> {args.name}: N={len(b['smiles'])}, T={b['y'].shape[1]}, "
          f"reg={b['is_regression']}")
    print(f"   tasks: {b['tasks'][:4]}{'...' if len(b['tasks']) > 4 else ''}")
    print(f"   split: train={len(b['split']['train_idx'])} "
          f"val={len(b['split']['val_idx'])} test={len(b['split']['test_idx'])}")
    print(f"   first 3 smiles: {b['smiles'][:3]}")
