"""DrugCLIP retrieval baseline for SBDD.

For each of the 100 CrossDocked2020 test pockets, retrieve the top-K
molecules from a pre-encoded mol_lib.parquet (2.94M DrugCLIP-retrieval mols
with pre-computed 128-d mol_emb) by pocket-mol cosine similarity, then
evaluate every top-K mol with AutoDock-Vina and write results in the same
schema as `runs/eval_100k/sbdd/summary.json`.

This mirrors the "similarity search" first stage of
`CAGenMolv2/tools/build_pocket_dataset.py` (one matmul per pocket vs the
mol library, then top-K by cosine) but adds the Vina evaluation stage on
top, so it serves as a **retrieval baseline** in the SBDD paper table.

Runs in the **genmol / cagenmol** env (no DrugCLIP needed — mol_emb is
pre-computed in the parquet).

Usage:
    python scripts/eval_drugclip_retrieval.py \\
        --prep runs/sbdd_eval/test_prep_attn.pkl \\
        --mol_lib /mnt/sdb/liyanting/pocket_pipeline/mol_lib_retrieval.parquet \\
        --data_root /mnt/sdb/liyanting/file_genmol/crossdocked_v1.1_rmsd1.0 \\
        --vina_binary /home/liyanting/genmol/qvina02 \\
        --out_dir runs/eval_100k/sbdd/drugclip_retrieval \\
        --top_k 100 --n_procs 32 --exhaustiveness 8

Outputs (under --out_dir):
    per_pocket/<KEY>__retrieval_top100.csv   [smiles, cos, vina, ref_vina, qed, sa_raw, sa_norm]
    summary.json                              same schema as sbdd/summary.json
    results_row.md                            single Markdown table row for pasting
                                               into runs/eval_100k/sbdd/results_table.md
"""

import argparse
import csv
import json
import os
import pickle
import re
import sys
import time
from typing import Optional

import numpy as np


_SAN_RX = re.compile(r"[^A-Za-z0-9_]+")


def _safe_filename(s: str, n: int = 24) -> str:
    return _SAN_RX.sub("_", s)[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", required=True,
                    help="test_prep_attn.pkl with per-pocket pocket_emb [128]")
    ap.add_argument("--mol_lib", required=True,
                    help="parquet with cols {smiles, mol_emb [128], qed, sa} — "
                         "produced by tools/build_mol_lib_from_retrieval.py")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--data_root", default=None,
                    help="re-root receptor_pdb under this dir")
    ap.add_argument("--top_k", type=int, default=100)
    ap.add_argument("--pocket_lo", type=int, default=0)
    ap.add_argument("--pocket_hi", type=int, default=-1)
    ap.add_argument("--skip_existing", action="store_true")

    ap.add_argument("--vina_binary", default="/home/liyanting/genmol/qvina02")
    ap.add_argument("--exhaustiveness", type=int, default=8)
    ap.add_argument("--n_procs", type=int, default=32)
    ap.add_argument("--vina_timeout_s", type=int, default=100)
    args = ap.parse_args()
    args.vina_binary = args.vina_binary.strip()

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

    os.makedirs(args.out_dir, exist_ok=True)
    per_pocket_dir = os.path.join(args.out_dir, "per_pocket")
    os.makedirs(per_pocket_dir, exist_ok=True)
    rec_pdbqt_dir = os.path.join(args.out_dir, "receptor_pdbqt")
    os.makedirs(rec_pdbqt_dir, exist_ok=True)
    dock_work = os.path.join(args.out_dir, "_dock_work")
    os.makedirs(dock_work, exist_ok=True)

    # ---- pockets ----
    print(f"==> loading prep {args.prep}")
    with open(args.prep, "rb") as f: recs = pickle.load(f)
    if args.data_root:
        for r in recs:
            base = os.path.relpath(
                r["receptor_pdb"],
                "/home/lyt/cagenmolv2/extracted_crossdocked/crossdocked_v1.1_rmsd1.0",
            )
            r["receptor_pdb"] = os.path.join(args.data_root, base)
    hi = args.pocket_hi if args.pocket_hi > 0 else len(recs)
    recs = recs[args.pocket_lo:hi]
    print(f"    {len(recs)} pockets [{args.pocket_lo}:{hi}]")

    # ---- mol library ----
    print(f"==> loading mol library {args.mol_lib}")
    import pyarrow.parquet as pq
    t = pq.read_table(args.mol_lib)
    if "mol_emb" not in t.column_names:
        raise SystemExit("mol_lib must have a 'mol_emb' column "
                         "(build with tools/build_mol_lib_from_retrieval.py)")
    smiles_all = t.column("smiles").to_pylist()
    mol_embs = np.asarray(t.column("mol_emb").to_pylist(), dtype=np.float32)
    if "qed" in t.column_names:
        qeds_lib = np.asarray(t.column("qed").to_pylist(), dtype=np.float32)
    else:
        qeds_lib = None
    if "sa" in t.column_names:
        sas_lib = np.asarray(t.column("sa").to_pylist(), dtype=np.float32)
    else:
        sas_lib = None
    print(f"    {len(smiles_all)} mols, emb_dim={mol_embs.shape[1]}")

    # ---- external deps ----
    from tdc import Oracle
    from eval_sbdd import receptor_to_pdbqt, dock_one
    from post_train_ppo_sbdd_v1full import dock_batch_parallel
    qed_oracle = Oracle("qed"); sa_oracle = Oracle("sa")

    summary = {
        "settings": {
            "style": "drugclip_retrieval", "top_k": args.top_k,
            "mol_lib": os.path.basename(args.mol_lib),
            "n_lib_mols": len(smiles_all),
            "exhaustiveness": args.exhaustiveness,
        },
        "per_pocket": [], "n_pockets": len(recs),
    }
    summary_partial = os.path.join(args.out_dir, "summary_partial.json")
    summary_final = os.path.join(args.out_dir, "summary.json")

    t_overall = time.time()
    for pi, rec in enumerate(recs):
        key = rec["key"]
        tag = _safe_filename(key.replace("/", "__"))
        csv_path = os.path.join(per_pocket_dir, f"{tag}__retrieval_top{args.top_k}.csv")
        if args.skip_existing and os.path.exists(csv_path):
            print(f"\n==> [{pi+1}/{len(recs)}] {key} (skip — CSV exists)")
            continue
        print(f"\n==> [{pi+1}/{len(recs)}] {key}")
        t_pocket = time.time()

        # (1) retrieve top-K by cosine
        pkt_emb = np.asarray(rec["pocket_emb"], dtype=np.float32)
        cos = mol_embs @ pkt_emb                     # [N_lib]
        top_idx = np.argpartition(-cos, args.top_k - 1)[:args.top_k]
        top_idx = top_idx[np.argsort(-cos[top_idx])]  # sort desc
        top_smi = [smiles_all[i] for i in top_idx]
        top_cos = cos[top_idx]

        # (2) receptor → pdbqt, ref-ligand dock
        try:
            receptor_pdbqt = receptor_to_pdbqt(rec["receptor_pdb"], rec_pdbqt_dir)
        except Exception as e:
            print(f"    receptor prep failed: {e}; skip"); continue
        ref_vina = float(dock_one({
            "smi": rec["ligand_smiles"], "receptor_pdbqt": receptor_pdbqt,
            "box_center": rec["ligand_center"], "work_dir": dock_work,
            "vina_binary": args.vina_binary,
            "exhaustiveness": args.exhaustiveness,
            "timeout_s": args.vina_timeout_s,
        }))
        if ref_vina >= 99: ref_vina = 99.9
        print(f"    ref_vina = {ref_vina:.2f}, docking top-{args.top_k} ...")

        # (3) dock top-K
        t0 = time.time()
        vinas = dock_batch_parallel(
            top_smi, receptor_pdbqt, rec["ligand_center"], dock_work,
            args.vina_binary, args.n_procs, args.exhaustiveness,
            args.vina_timeout_s,
        )
        t_dock = time.time() - t0
        # (4) QED / SA
        qeds = np.asarray(qed_oracle(top_smi), dtype=np.float32)
        sas_raw = np.asarray(sa_oracle(top_smi), dtype=np.float32)
        sas_norm = (10.0 - sas_raw) / 9.0

        # (5) write CSV
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["rank", "smiles", "cos", "vina", "ref_vina",
                         "qed", "sa_raw", "sa_norm"])
            for i, smi in enumerate(top_smi):
                w.writerow([i, smi, f"{top_cos[i]:.4f}",
                             f"{vinas[i]:.4f}", f"{ref_vina:.4f}",
                             f"{qeds[i]:.4f}", f"{sas_raw[i]:.4f}",
                             f"{sas_norm[i]:.4f}"])

        valid_v = vinas[vinas < 99]
        n = args.top_k
        row = {
            "key": key, "ref_vina": ref_vina, "n_valid": n,
            "mean_cos": float(np.mean(top_cos)),
            "mean_vina": float(valid_v.mean()) if valid_v.size else None,
            "mean_qed": float(qeds.mean()),
            "mean_sa_norm": float(sas_norm.mean()),
            "high_affinity_frac": float(sum(
                1 for v in vinas if v < 99 and v <= ref_vina) / max(n, 1)),
            "success_rate": float(sum(
                1 for v, q, sn in zip(vinas, qeds, sas_norm)
                if v < 99 and v < -8.18 and q > 0.25 and sn > 0.59
            ) / max(n, 1)),
            "n_failed_dock": int((vinas >= 99).sum()),
            "t_dock_s": t_dock, "csv": csv_path,
            "wall_clock_s": float(time.time() - t_pocket),
        }
        summary["per_pocket"].append(row)
        with open(summary_partial, "w") as f: json.dump(summary, f, indent=2)
        print(f"    vina={row['mean_vina']}  HA={row['high_affinity_frac']*100:.0f}%  "
              f"SR={row['success_rate']*100:.0f}%  ({t_dock:.0f}s dock)")

    with open(summary_final, "w") as f: json.dump(summary, f, indent=2)
    print(f"\n==> ALL DONE in {(time.time()-t_overall)/60:.1f} min → {summary_final}")

    # ---- write the one-line row for results_table.md ----
    per = summary["per_pocket"]
    if per:
        mv = float(np.mean([r["mean_vina"] for r in per if r["mean_vina"] is not None]))
        mq = float(np.mean([r["mean_qed"] for r in per]))
        ms = float(np.mean([r["mean_sa_norm"] for r in per]))
        mha = float(np.mean([r["high_affinity_frac"] for r in per])) * 100
        msr = float(np.mean([r["success_rate"] for r in per])) * 100
        # diversity is *within-pocket*; we compute it below on the top-K SMILES
        # cheaply via Morgan fingerprints.
        try:
            from tdc import Evaluator
            div_eval = Evaluator("diversity")
            divs = []
            for r in per:
                with open(r["csv"]) as fh:
                    smi = [row["smiles"] for row in csv.DictReader(fh)]
                if len(smi) >= 2:
                    divs.append(float(div_eval(smi)))
            div = float(np.mean(divs)) if divs else float("nan")
        except Exception:
            div = float("nan")

        row_md = ("| **DrugCLIP retrieval (top-100)** | "
                  f"{mv:.2f} | {mha:.1f} | {mq:.2f} | {ms:.2f} | "
                  f"{div:.2f} | {msr:.1f} |")
        with open(os.path.join(args.out_dir, "results_row.md"), "w") as f:
            f.write("<!-- append this row to runs/eval_100k/sbdd/results_table.md -->\n")
            f.write(row_md + "\n")
        print(f"\n==> aggregate row (paste into results_table.md):")
        print("    " + row_md)


if __name__ == "__main__":
    main()
