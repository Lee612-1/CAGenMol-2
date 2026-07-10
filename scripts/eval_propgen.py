"""Property-conditioned generation benchmark.

Two phases:

  1. **Single-property** — for each of {logp, mw, qed, sa, mr} we sweep
     5 targets (3 in-distribution from the SAFE-GPT 10M empirical p10/p50/p90,
     plus 2 OOD-low / OOD-high tails). For each (prop, target) we generate
     `n_single` mols conditioned on ONLY that target and compute realized
     properties via RDKit. Output: table + per-target 1D histogram.

  2. **Multi-property** — 4 drug-relevant combos (a mix of in-dist and OOD).
     Each combo generates `n_multi` mols. Outputs per-combo scatter plots:
       - K=2 → 2D scatter
       - K=3 → 3D scatter
       - K=4 → PCA→2D scatter

Comparison baseline = the model's own de novo SMILES at (τ=0.5, r=0.5)
loaded from `runs/eval_60k/denovo/smiles_per_setting.json` (re-run on the
same checkpoint to keep the comparison apples-to-apples).

Usage (full sweep):
    python scripts/eval_propgen.py \
        --ckpt /home/lyt/cagenmolv2/cagenmol_upload_files/60000.ckpt \
        --denovo_smiles_json runs/eval_60k/denovo/smiles_per_setting.json \
        --out_dir runs/eval_60k/propgen \
        --n_single 200 --n_multi 500 \
        --cfg_scale 1.5

Smoke (one single-prop target, no multi):
    python scripts/eval_propgen.py --ckpt ... --out_dir ... \
        --n_single 16 --skip_multi --only_targets logp:2.3
"""

import argparse
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np


# ===================== Targets and dataset-wide std =====================
# Empirical quantiles + stds from `safe-gpt-prop-pq` 200k-row sample.

PROPS = ("logp", "mw", "qed", "sa", "mr")
DIST_MEAN = {"logp": 2.333, "mw": 371.558, "qed": 0.684, "sa": 3.491, "mr": 98.646}
DIST_STD = {"logp": 2.483, "mw": 131.271, "qed": 0.166, "sa": 0.860, "mr": 37.334}

# Each target list: (label, value). The model's training-time keys for
# the head are {logp, mw, qed, sa, mr}.
SINGLE_TARGETS: Dict[str, List[Tuple[str, float]]] = {
    "logp": [("ood_low", -2.0), ("p10", 0.0), ("p50", 2.3),  ("p90", 4.4),  ("ood_high", 7.0)],
    "mw":   [("ood_low", 180.0), ("p10", 290.0), ("p50", 360.0), ("p90", 450.0), ("ood_high", 600.0)],
    "qed":  [("ood_low", 0.25), ("p10", 0.47), ("p50", 0.72), ("p90", 0.86), ("ood_high", 0.95)],
    "sa":   [("ood_low", 1.8), ("p10", 2.45), ("p50", 3.4),  ("p90", 4.6),  ("ood_high", 6.0)],
    "mr":   [("ood_low", 50.0), ("p10", 76.0), ("p50", 95.0), ("p90", 121.0), ("ood_high", 160.0)],
}

# label, condition dict, OOD flag (for the title)
MULTI_COMBOS: List[Tuple[str, Dict[str, float], bool]] = [
    ("C1_lipinski",  {"logp": 2.5, "mw": 350.0, "qed": 0.75},               False),
    ("C2_leadlike",  {"qed": 0.7, "sa": 2.5},                                False),
    ("C3_big_lipo",  {"logp": 5.0, "mw": 550.0, "qed": 0.5, "sa": 4.0},     True),
    ("C4_tiny_drug", {"mw": 200.0, "qed": 0.85},                             True),
]


# ===================== RDKit realized-property computation =====================

def _rdkit_props_one(smi: str) -> Optional[Dict[str, float]]:
    """Compute {logp, mw, qed, sa, mr} for a single SMILES, or None on
    parse failure. Uses the same code path as
    `tools/build_mol_lib_from_lmdb.py:_process_row` so realized values are
    on the same scale as the training labels."""
    from rdkit import Chem
    from rdkit.Chem import Crippen, Descriptors, QED
    global _SASCORER
    try:
        _SASCORER  # type: ignore[used-before-assignment]
    except NameError:
        from rdkit.Chem import RDConfig
        sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
        import sascorer  # noqa: F401
        _SASCORER = sascorer  # type: ignore[assignment]
    mol = Chem.MolFromSmiles(smi) if smi else None
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    try:
        return {
            "logp": float(Crippen.MolLogP(mol)),
            "mw":   float(Descriptors.MolWt(mol)),
            "qed":  float(QED.qed(mol)),
            "sa":   float(_SASCORER.calculateScore(mol)),
            "mr":   float(Crippen.MolMR(mol)),
        }
    except Exception:
        return None


def compute_realized_batch(smiles_list: List[str]) -> List[Optional[Dict[str, float]]]:
    return [_rdkit_props_one(s) for s in smiles_list]


# ===================== Metrics =====================

def hit_rate_1d(realized: np.ndarray, target: float, dist_std: float,
                tol_std: float = 0.5) -> float:
    if realized.size == 0:
        return float("nan")
    return float(np.mean(np.abs(realized - target) <= tol_std * dist_std))


def joint_hit_rate(realized_dict: Dict[str, np.ndarray], targets: Dict[str, float],
                   tol_std: float = 0.5) -> float:
    keys = list(targets.keys())
    if not keys:
        return float("nan")
    n = realized_dict[keys[0]].size
    if n == 0:
        return float("nan")
    hits = np.ones(n, dtype=bool)
    for k in keys:
        ds = DIST_STD[k]
        hits &= np.abs(realized_dict[k] - targets[k]) <= tol_std * ds
    return float(np.mean(hits))


def single_metrics(realized: np.ndarray, target: float, prop: str,
                   denovo_mean: float) -> Dict[str, float]:
    ds = DIST_STD[prop]
    if realized.size == 0:
        nan = float("nan")
        return dict(n_valid=0, mean=nan, std=nan, MAE=nan, bias=nan,
                    hit_rate=nan, shift_z=nan)
    mean = float(realized.mean())
    std = float(realized.std())
    mae = float(np.mean(np.abs(realized - target)))
    bias = float(mean - target)
    hr = hit_rate_1d(realized, target, ds)
    shift_z = float((mean - denovo_mean) / ds) if denovo_mean == denovo_mean else float("nan")
    # Sign shift_z so positive = toward target.
    if target < denovo_mean:
        shift_z = -shift_z
    return dict(n_valid=int(realized.size), mean=mean, std=std,
                MAE=mae, bias=bias, hit_rate=hr, shift_z=shift_z)


# ===================== De novo baseline (compute realized + cache) =====================

def load_denovo_baseline(path: Optional[str]) -> Optional[Dict[str, np.ndarray]]:
    """Load de novo SMILES json, flatten over seeds, compute realized
    {logp, mw, qed, sa, mr} via RDKit. Returns dict prop → np.array."""
    if path is None or not os.path.exists(path):
        return None
    with open(path) as f:
        data = json.load(f)
    # Pick the (0.5, 0.5) setting if present, else the first.
    key = "tau0.5_r0.5" if "tau0.5_r0.5" in data else next(iter(data.keys()))
    seeds = data[key]
    smiles = [s for seed_list in seeds for s in seed_list if s]
    print(f"   denovo SMILES from {key}: {len(smiles)} valid")
    print(f"   computing realized props on de novo (RDKit)...")
    t0 = time.time()
    res = compute_realized_batch(smiles)
    rr = [r for r in res if r is not None]
    print(f"   {len(rr)}/{len(smiles)} valid (took {time.time()-t0:.1f}s)")
    out = {p: np.array([r[p] for r in rr], dtype=np.float64) for p in PROPS}
    return out


# ===================== Plotting =====================

def plot_single_hist(prop: str, target: float, label: str,
                     denovo_arr: Optional[np.ndarray],
                     propgen_arr: np.ndarray,
                     out_path: str, metrics: Dict[str, float]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.0, 3.4))
    # Use the same bin grid for both arrays so they're directly comparable.
    if denovo_arr is not None and denovo_arr.size:
        vmin = float(min(denovo_arr.min(), propgen_arr.min(), target))
        vmax = float(max(denovo_arr.max(), propgen_arr.max(), target))
    else:
        vmin = float(min(propgen_arr.min(), target))
        vmax = float(max(propgen_arr.max(), target))
    pad = 0.05 * max(vmax - vmin, 1e-6)
    bins = np.linspace(vmin - pad, vmax + pad, 36)
    if denovo_arr is not None and denovo_arr.size:
        ax.hist(denovo_arr, bins=bins, color="#888888", alpha=0.45,
                density=True, label=f"de novo (n={denovo_arr.size})")
    ax.hist(propgen_arr, bins=bins, color="#1f6feb", alpha=0.65,
            density=True, label=f"prop-gen (n={propgen_arr.size})")
    ax.axvline(target, color="#d62728", linestyle="--", linewidth=1.8,
               label=f"target = {target:g}")
    ax.set_xlabel(prop)
    ax.set_ylabel("density")
    ax.set_title(f"{prop} → {target:g} ({label})  "
                 f"hit@0.5σ={metrics['hit_rate']:.2f}  MAE={metrics['MAE']:.2g}  "
                 f"shift_z={metrics['shift_z']:+.2f}")
    ax.legend(fontsize=8, loc="best")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def plot_multi_2d(combo_id: str, props: List[str], target: Dict[str, float],
                  denovo: Optional[Dict[str, np.ndarray]],
                  propgen: Dict[str, np.ndarray],
                  out_path: str, joint_hr: float) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.0, 4.5))
    if denovo is not None and denovo[props[0]].size:
        ax.scatter(denovo[props[0]], denovo[props[1]],
                   s=8, color="#888888", alpha=0.18, label="de novo",
                   edgecolors="none")
    ax.scatter(propgen[props[0]], propgen[props[1]],
               s=12, color="#1f6feb", alpha=0.55, label=f"prop-gen (n={propgen[props[0]].size})",
               edgecolors="none")
    ax.scatter([target[props[0]]], [target[props[1]]],
               s=200, color="#d62728", marker="*", label="target",
               edgecolors="white", linewidths=1.0, zorder=5)
    ax.set_xlabel(props[0])
    ax.set_ylabel(props[1])
    ax.set_title(f"{combo_id} — joint_hit_rate@0.5σ = {joint_hr:.2f}")
    ax.legend(fontsize=9, loc="best")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def plot_multi_3d(combo_id: str, props: List[str], target: Dict[str, float],
                  denovo: Optional[Dict[str, np.ndarray]],
                  propgen: Dict[str, np.ndarray],
                  out_path: str, joint_hr: float) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    fig = plt.figure(figsize=(6.0, 5.0))
    ax = fig.add_subplot(111, projection="3d")
    if denovo is not None and denovo[props[0]].size:
        ax.scatter(denovo[props[0]], denovo[props[1]], denovo[props[2]],
                   s=4, color="#888888", alpha=0.10, label="de novo")
    ax.scatter(propgen[props[0]], propgen[props[1]], propgen[props[2]],
               s=10, color="#1f6feb", alpha=0.55, label="prop-gen",
               edgecolors="none")
    ax.scatter([target[props[0]]], [target[props[1]]], [target[props[2]]],
               s=180, color="#d62728", marker="*", label="target",
               edgecolors="white", linewidths=1.0)
    ax.set_xlabel(props[0]); ax.set_ylabel(props[1]); ax.set_zlabel(props[2])
    ax.set_title(f"{combo_id} — joint_hit_rate@0.5σ = {joint_hr:.2f}")
    ax.legend(fontsize=9, loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def plot_multi_pca(combo_id: str, props: List[str], target: Dict[str, float],
                   denovo: Optional[Dict[str, np.ndarray]],
                   propgen: Dict[str, np.ndarray],
                   out_path: str, joint_hr: float) -> None:
    """K>3: z-normalize per-prop with DIST_MEAN/DIST_STD (so PCA axes are
    feature-scale invariant), fit PCA on de-novo + prop-gen union, project
    target through the same basis."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA

    def _zmat(arr_dict):
        cols = [(arr_dict[p] - DIST_MEAN[p]) / DIST_STD[p] for p in props]
        return np.stack(cols, axis=1)

    pg = _zmat(propgen)
    parts = [pg]
    if denovo is not None and denovo[props[0]].size:
        # Subsample de novo to avoid PCA being dominated by it
        dn_arr = {p: denovo[p][:min(2000, denovo[p].size)] for p in props}
        dn = _zmat(dn_arr)
        parts.append(dn)
    else:
        dn = None
    fit_mat = np.concatenate(parts, axis=0)
    pca = PCA(n_components=2).fit(fit_mat)
    pg_xy = pca.transform(pg)
    dn_xy = pca.transform(dn) if dn is not None else None
    tgt_z = np.array([[(target[p] - DIST_MEAN[p]) / DIST_STD[p] for p in props]])
    tgt_xy = pca.transform(tgt_z)

    fig, ax = plt.subplots(figsize=(5.6, 4.5))
    if dn_xy is not None:
        ax.scatter(dn_xy[:, 0], dn_xy[:, 1], s=8, color="#888888",
                   alpha=0.18, label="de novo", edgecolors="none")
    ax.scatter(pg_xy[:, 0], pg_xy[:, 1], s=12, color="#1f6feb",
               alpha=0.55, label=f"prop-gen (n={pg.shape[0]})", edgecolors="none")
    ax.scatter(tgt_xy[:, 0], tgt_xy[:, 1], s=240, color="#d62728",
               marker="*", label="target", edgecolors="white", linewidths=1.0,
               zorder=5)
    loadings = ", ".join(
        f"{p}({pca.components_[0,i]:+.2f},{pca.components_[1,i]:+.2f})"
        for i, p in enumerate(props)
    )
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.0f}%)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.0f}%)")
    ax.set_title(f"{combo_id} (PCA over z-norm {','.join(props)})\n"
                 f"joint_hit_rate@0.5σ = {joint_hr:.2f}")
    ax.text(0.02, 0.02, loadings, transform=ax.transAxes,
            fontsize=7, color="#444444",
            bbox=dict(facecolor="white", alpha=0.7, edgecolor="none"))
    ax.legend(fontsize=9, loc="best")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


# ===================== Main =====================

def _select_targets(only: Optional[str]) -> Dict[str, List[Tuple[str, float]]]:
    if not only:
        return SINGLE_TARGETS
    items = {}
    for tok in only.split(","):
        prop, _, val = tok.partition(":")
        prop = prop.strip(); val = val.strip()
        if not prop or prop not in PROPS:
            raise ValueError(f"bad target '{tok}'")
        v = float(val)
        items.setdefault(prop, []).append((f"manual_{v:g}", v))
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--denovo_smiles_json", default=None,
                    help="path to runs/eval_60k/denovo/smiles_per_setting.json")
    ap.add_argument("--n_single", type=int, default=200,
                    help="mols per single-property target")
    ap.add_argument("--n_multi", type=int, default=500,
                    help="mols per multi-property combo")
    ap.add_argument("--cfg_scale", type=float, default=1.5,
                    help="classifier-free guidance scale (1.0 = off)")
    ap.add_argument("--cfg_sweep", default=None,
                    help="comma-separated CFG scales for an ablation, "
                         "e.g. '1.0,1.5,2.0,3.0'. When set, the single-property "
                         "phase repeats every (prop, target) at each scale and "
                         "the table gains a `cfg_scale` column. Histograms are "
                         "auto-disabled to keep the output clean.")
    ap.add_argument("--cfg_schedule", default="linear_up")
    ap.add_argument("--softmax_temp", type=float, default=0.5)
    ap.add_argument("--randomness", type=float, default=0.5)
    ap.add_argument("--min_add_len", type=int, default=40)
    ap.add_argument("--skip_single", action="store_true")
    ap.add_argument("--skip_multi", action="store_true")
    ap.add_argument("--only_targets", default=None,
                    help="comma list 'prop:value', e.g. 'logp:2.3,qed:0.8'")
    ap.add_argument("--only_combos", default=None,
                    help="comma list of combo IDs to run, e.g. 'C1_lipinski,C4_tiny_drug'")
    args = ap.parse_args()

    out_dir = args.out_dir
    single_dir = os.path.join(out_dir, "single")
    multi_dir = os.path.join(out_dir, "multi")
    os.makedirs(single_dir, exist_ok=True)
    os.makedirs(multi_dir, exist_ok=True)

    print(f"==> loading sampler {args.ckpt}")
    from genmol.sampler import Sampler
    sampler = Sampler(args.ckpt)

    print(f"==> de novo baseline = {args.denovo_smiles_json}")
    denovo = load_denovo_baseline(args.denovo_smiles_json)

    all_samples_rows = []   # parquet-friendly rows
    single_rows = []        # for table.md
    multi_rows = []

    # CFG sweep mode disables plotting (25 × N plots would be noise)
    cfg_values = ([float(x) for x in args.cfg_sweep.split(",")]
                  if args.cfg_sweep else [float(args.cfg_scale)])
    cfg_sweep_mode = len(cfg_values) > 1
    if cfg_sweep_mode:
        print(f"==> CFG sweep mode: {cfg_values}  (histograms disabled)")

    # ===================== Phase 1 — single-property =====================
    if not args.skip_single:
        targets = _select_targets(args.only_targets)
        print(f"\n==> SINGLE-PROPERTY targets:")
        for p in PROPS:
            if p in targets:
                print(f"    {p}: {[t for _, t in targets[p]]}")

        for cfg in cfg_values:
            if cfg_sweep_mode:
                print(f"\n==== cfg_scale = {cfg} ====")
            for prop in PROPS:
                if prop not in targets:
                    continue
                for label, target in targets[prop]:
                    t0 = time.time()
                    cond = {prop: target}
                    smiles = sampler.conditional_generation(
                        condition=cond,
                        num_samples=args.n_single,
                        softmax_temp=args.softmax_temp,
                        randomness=args.randomness,
                        min_add_len=args.min_add_len,
                        cfg_scale=cfg,
                        cfg_schedule=args.cfg_schedule,
                    )
                    t_gen = time.time() - t0
                    # realized props (RDKit)
                    realized_each = compute_realized_batch(smiles)
                    pg = {p: np.array([r[p] for r in realized_each if r is not None],
                                      dtype=np.float64) for p in PROPS}
                    m = single_metrics(
                        pg[prop], target, prop,
                        denovo_mean=float(denovo[prop].mean()) if denovo is not None else float("nan"),
                    )
                    m["n_attempt"] = args.n_single
                    m["t_gen_s"] = t_gen
                    print(f"   [cfg={cfg:.1f} {prop:5s} → {target:>7.2f} ({label:>9s})]  "
                          f"n_valid={m['n_valid']}/{args.n_single}  "
                          f"mean={m['mean']:.3f}±{m['std']:.2f}  "
                          f"MAE={m['MAE']:.3f}  bias={m['bias']:+.3f}  "
                          f"hit={m['hit_rate']:.2f}  shift={m['shift_z']:+.2f}  "
                          f"({t_gen:.1f}s)")
                    # record
                    row = {"prop": prop, "target": target, "target_label": label,
                           "cfg_scale": cfg, **m}
                    single_rows.append(row)
                    # plot (only when NOT sweeping)
                    if not cfg_sweep_mode:
                        fig_path = os.path.join(single_dir, f"hist_{prop}_{label}.png")
                        plot_single_hist(prop, target, label,
                                         denovo[prop] if denovo is not None else None,
                                         pg[prop], fig_path, m)
                    # accumulate samples
                    for i, r in enumerate(realized_each):
                        all_samples_rows.append({
                            "phase": "single",
                            "tag": f"cfg={cfg:.1f}|{prop}={target:g}({label})",
                            "smiles": smiles[i] if i < len(smiles) else "",
                            "target_prop": prop, "target_value": target,
                            "cfg_scale": cfg,
                            **({f"r_{k}": r[k] for k in PROPS} if r is not None
                               else {f"r_{k}": float("nan") for k in PROPS}),
                        })

        # Markdown table — same shape, gains cfg column when sweep mode is on.
        if cfg_sweep_mode:
            md = ["| cfg | prop | target | label | n_valid | mean ± std | MAE | bias | hit@0.5σ | shift_z |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
            for r in single_rows:
                md.append(
                    f"| {r['cfg_scale']:.1f} | {r['prop']} | {r['target']:.3g} | "
                    f"{r['target_label']} | {r['n_valid']}/{r['n_attempt']} | "
                    f"{r['mean']:.3g} ± {r['std']:.3g} | "
                    f"{r['MAE']:.3g} | {r['bias']:+.3g} | {r['hit_rate']:.2f} | "
                    f"{r['shift_z']:+.2f} |"
                )
            table_name = "single_table_cfg.md"
            results_name = "single_results_cfg.json"
        else:
            md = ["| prop | target | label | n_valid | mean ± std | MAE | bias | hit@0.5σ | shift_z |",
                  "|---|---|---|---|---|---|---|---|---|"]
            for r in single_rows:
                md.append(
                    f"| {r['prop']} | {r['target']:.3g} | {r['target_label']} | "
                    f"{r['n_valid']}/{r['n_attempt']} | "
                    f"{r['mean']:.3g} ± {r['std']:.3g} | "
                    f"{r['MAE']:.3g} | {r['bias']:+.3g} | {r['hit_rate']:.2f} | "
                    f"{r['shift_z']:+.2f} |"
                )
            table_name = "single_table.md"
            results_name = "single_results.json"
        with open(os.path.join(single_dir, table_name), "w") as f:
            f.write("\n".join(md) + "\n")
        with open(os.path.join(single_dir, results_name), "w") as f:
            json.dump({"cfg_values": cfg_values,
                       "n_single": args.n_single,
                       "rows": single_rows}, f, indent=2)
        print(f"\n==> single table -> {single_dir}/{table_name}")

        # When sweeping, also emit a compact pivot of `hit_rate` and `MAE`
        # over (target, cfg) for quick reading.
        if cfg_sweep_mode:
            from collections import defaultdict
            pivot_hit = defaultdict(dict)   # (prop, label) -> {cfg: hit}
            pivot_mae = defaultdict(dict)
            pivot_target = {}
            for r in single_rows:
                key = (r["prop"], r["target_label"])
                pivot_hit[key][r["cfg_scale"]] = r["hit_rate"]
                pivot_mae[key][r["cfg_scale"]] = r["MAE"]
                pivot_target[key] = r["target"]
            keys_sorted = sorted(pivot_hit.keys(),
                                 key=lambda k: (PROPS.index(k[0]),
                                                 pivot_target[k]))
            md2 = []
            md2.append(f"# CFG ablation — single-property hit@0.5σ\n")
            md2.append("| prop | target | label | " +
                       " | ".join(f"cfg={c:g}" for c in cfg_values) + " |")
            md2.append("|---|---|---" + "|---" * len(cfg_values) + "|")
            for k in keys_sorted:
                prop, label = k
                row = [prop, f"{pivot_target[k]:g}", label]
                for c in cfg_values:
                    v = pivot_hit[k].get(c, float("nan"))
                    row.append(f"{v:.2f}" if v == v else "—")
                md2.append("| " + " | ".join(row) + " |")
            md2.append("\n# CFG ablation — single-property MAE\n")
            md2.append("| prop | target | label | " +
                       " | ".join(f"cfg={c:g}" for c in cfg_values) + " |")
            md2.append("|---|---|---" + "|---" * len(cfg_values) + "|")
            for k in keys_sorted:
                prop, label = k
                row = [prop, f"{pivot_target[k]:g}", label]
                for c in cfg_values:
                    v = pivot_mae[k].get(c, float("nan"))
                    row.append(f"{v:.3g}" if v == v else "—")
                md2.append("| " + " | ".join(row) + " |")
            # Aggregate per cfg
            md2.append("\n# CFG ablation — aggregate over 25 targets\n")
            md2.append("| cfg | mean hit@0.5σ | mean MAE/σ | mean valid | mean shift_z |")
            md2.append("|---|---|---|---|---|")
            for c in cfg_values:
                rows_c = [r for r in single_rows if r["cfg_scale"] == c]
                if not rows_c:
                    continue
                hits = [r["hit_rate"] for r in rows_c if r["hit_rate"] == r["hit_rate"]]
                # Normalize MAE by per-prop dataset std so different props
                # can be averaged together meaningfully.
                mae_n = [r["MAE"] / DIST_STD[r["prop"]] for r in rows_c
                          if r["MAE"] == r["MAE"]]
                valids = [r["n_valid"] / max(r["n_attempt"], 1) for r in rows_c]
                shifts = [r["shift_z"] for r in rows_c
                          if r["shift_z"] == r["shift_z"]]
                md2.append(
                    f"| {c:g} | {np.mean(hits):.3f} | {np.mean(mae_n):.3f} | "
                    f"{np.mean(valids):.3f} | {np.mean(shifts):+.3f} |"
                )
            cfg_md = os.path.join(single_dir, "cfg_ablation.md")
            with open(cfg_md, "w") as f:
                f.write("\n".join(md2) + "\n")
            print(f"==> cfg ablation -> {cfg_md}")

    # ===================== Phase 2 — multi-property =====================
    if not args.skip_multi:
        only_combo_ids = set(args.only_combos.split(",")) if args.only_combos else None
        print(f"\n==> MULTI-PROPERTY combos")
        for combo_id, target, _ in MULTI_COMBOS:
            if only_combo_ids and combo_id not in only_combo_ids:
                continue
            t0 = time.time()
            smiles = sampler.conditional_generation(
                condition=target,
                num_samples=args.n_multi,
                softmax_temp=args.softmax_temp,
                randomness=args.randomness,
                min_add_len=args.min_add_len,
                cfg_scale=args.cfg_scale,
                cfg_schedule=args.cfg_schedule,
            )
            t_gen = time.time() - t0
            realized_each = compute_realized_batch(smiles)
            pg = {p: np.array([r[p] for r in realized_each if r is not None],
                              dtype=np.float64) for p in PROPS}
            target_props = list(target.keys())
            joint_hr = joint_hit_rate({p: pg[p] for p in target_props}, target)
            per_prop = {}
            for p in target_props:
                per_prop[p] = single_metrics(
                    pg[p], target[p], p,
                    denovo_mean=float(denovo[p].mean()) if denovo is not None else float("nan"),
                )
            print(f"   [{combo_id}]  target={target}  n_valid={pg[target_props[0]].size}/{args.n_multi}  "
                  f"joint_hit={joint_hr:.2f}  ({t_gen:.1f}s)")
            for p, pm in per_prop.items():
                print(f"      {p}: mean={pm['mean']:.3g}±{pm['std']:.3g}  "
                      f"MAE={pm['MAE']:.3g}  hit={pm['hit_rate']:.2f}  "
                      f"shift={pm['shift_z']:+.2f}")
            multi_rows.append({
                "combo_id": combo_id, "target": target,
                "n_attempt": args.n_multi,
                "n_valid": int(pg[target_props[0]].size),
                "joint_hit_rate": joint_hr,
                "per_prop": per_prop,
                "cfg_scale": args.cfg_scale,
            })

            # Plot
            K = len(target_props)
            if K == 2:
                plot_multi_2d(combo_id, target_props, target,
                              denovo, pg,
                              os.path.join(multi_dir,
                                           f"scatter_{combo_id}_{target_props[0]}_{target_props[1]}.png"),
                              joint_hr)
            elif K == 3:
                plot_multi_3d(combo_id, target_props, target,
                              denovo, pg,
                              os.path.join(multi_dir,
                                           f"scatter_{combo_id}_{'_'.join(target_props)}.png"),
                              joint_hr)
            else:
                plot_multi_pca(combo_id, target_props, target,
                               denovo, pg,
                               os.path.join(multi_dir,
                                            f"scatter_{combo_id}_pca.png"),
                               joint_hr)

            # accumulate samples
            for i, r in enumerate(realized_each):
                all_samples_rows.append({
                    "phase": "multi",
                    "tag": combo_id,
                    "smiles": smiles[i] if i < len(smiles) else "",
                    "target_prop": ",".join(target_props),
                    "target_value": float("nan"),
                    **({f"r_{k}": r[k] for k in PROPS} if r is not None
                       else {f"r_{k}": float("nan") for k in PROPS}),
                })

        with open(os.path.join(multi_dir, "multi_results.json"), "w") as f:
            json.dump({"cfg_scale": args.cfg_scale,
                       "n_multi": args.n_multi,
                       "rows": multi_rows}, f, indent=2)
        print(f"\n==> multi results -> {multi_dir}/multi_results.json")

    # samples parquet
    if all_samples_rows:
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
            tbl = pa.Table.from_pylist(all_samples_rows)
            pq.write_table(tbl, os.path.join(out_dir, "samples.parquet"))
            print(f"==> samples.parquet ({len(all_samples_rows)} rows)")
        except Exception as e:
            print(f"   skipped samples.parquet: {e}")

    print("\n==> DONE")


if __name__ == "__main__":
    main()
