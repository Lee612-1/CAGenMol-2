"""Stage 2 — Generate molecules per pocket and dock with qvina02.

Runs in the **genmol** conda env.

Inputs:
  --prep      path to runs/sbdd_eval/test_prep.pkl from prep_sbdd_test.py
  --ckpt      CAGenMolv2 checkpoint
  --out_dir   results dir (per-pocket CSVs + summary JSON)

Two settings are run per pocket:
  setting=A : pocket-only conditioning
  setting=B : pocket + qed condition + sa condition (paper convention:
              raw SA value, lower is better — we condition on sa_raw_target
              which corresponds to a high normalized SA)

Output (under args.out_dir):
  per_pocket/<key_sanitized>__<setting>.csv     [smiles, qed, sa_raw, sa_norm, vina, ref_vina]
  summary.json                                  aggregated metrics per setting
"""

import argparse
import json
import multiprocessing as mp
import os
import pickle
import random
import re
import subprocess
import sys
import tempfile
import time
import warnings
from typing import List, Optional, Tuple


VINA_BINARY_DEFAULT = os.environ.get("CAGENESIS_QVINA") or os.environ.get("CAGEN_QVINA") or "qvina02"


# ===================== Receptor / ligand prep + docking =====================

def receptor_to_pdbqt(receptor_pdb: str, cache_dir: str) -> str:
    """One-time obabel conversion PDB -> PDBQT for the rigid receptor."""
    os.makedirs(cache_dir, exist_ok=True)
    base = os.path.basename(receptor_pdb).replace(".pdb", ".pdbqt")
    out = os.path.join(cache_dir, base)
    if os.path.exists(out) and os.path.getsize(out) > 1000:
        return out
    try:
        subprocess.run(
            ["obabel", receptor_pdb, "-O", out, "-xr"],
            check=True, timeout=120,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    except Exception as e:
        raise RuntimeError(f"obabel failed on {receptor_pdb}: {e}")
    return out


_SAN_RX = re.compile(r"[^A-Za-z0-9_]+")


def _safe_filename(s: str, n: int = 24) -> str:
    return _SAN_RX.sub("_", s)[:n]


def dock_one(args: dict) -> float:
    """Worker: SMILES -> 3D -> PDBQT -> qvina02 -> affinity (kcal/mol).
    Returns 99.9 on failure (matching CAGenMol convention).

    args dict: smi, receptor_pdbqt, box_center, work_dir, vina_binary,
               box_size, exhaustiveness, timeout_s
    """
    smi: str = args["smi"]
    receptor_pdbqt: str = args["receptor_pdbqt"]
    box_center = args["box_center"]
    work_dir = args["work_dir"]
    vina = args.get("vina_binary", VINA_BINARY_DEFAULT)
    box_size = args.get("box_size", [20, 20, 20])
    exh = args.get("exhaustiveness", 8)
    timeout = args.get("timeout_s", 100)

    if not smi:
        return 99.9

    tag = f"{os.getpid()}_{random.randint(0, 1 << 30):x}"
    mol_path = os.path.join(work_dir, f"lig_{tag}.mol")
    pdbqt_path = os.path.join(work_dir, f"lig_{tag}.pdbqt")
    out_path = os.path.join(work_dir, f"dock_{tag}.pdbqt")

    try:
        # 1) SMILES -> 3D mol
        subprocess.run(
            ["obabel", f"-:{smi}", "--gen3D", "-O", mol_path],
            check=True, timeout=30,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

        # 2) mol -> pdbqt via pybel
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from openbabel import pybel
        ms = list(pybel.readfile("mol", mol_path))
        if not ms:
            return 99.9
        ms[0].write("pdbqt", pdbqt_path, overwrite=True)

        # 3) qvina02
        cmd = [
            vina, "--receptor", receptor_pdbqt, "--ligand", pdbqt_path,
            "--out", out_path,
            "--center_x", str(box_center[0]),
            "--center_y", str(box_center[1]),
            "--center_z", str(box_center[2]),
            "--size_x", str(box_size[0]),
            "--size_y", str(box_size[1]),
            "--size_z", str(box_size[2]),
            "--cpu", "1", "--num_modes", "10",
            "--exhaustiveness", str(exh),
        ]
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout,
        )

        # 4) parse: first numeric row after the "-----+" header is mode #1
        in_table = False
        for line in result.stdout.split("\n"):
            line = line.strip()
            if line.startswith("-----+"):
                in_table = True; continue
            if not in_table:
                continue
            tok = line.split()
            if not tok or not tok[0].isdigit():
                break
            return float(tok[1])
        return 99.9
    except Exception:
        return 99.9
    finally:
        for f in (mol_path, pdbqt_path, out_path):
            try:
                if os.path.exists(f):
                    os.remove(f)
            except OSError:
                pass


# ============================== Generation ==================================

def generate_for_pocket(sampler, pocket_emb, n_samples: int,
                         condition: dict, softmax_temp: float,
                         randomness: float, min_add_len: int,
                         cfg_scale: float,
                         pocket_atoms_h=None,
                         pocket_atoms_mask=None) -> List[str]:
    """Wrapper around sampler.pocket_conditional_generation. Always returns a
    list of SMILES (length may be < n_samples since invalid decodes are
    filtered upstream).

    For attn-adapter checkpoints, pass pocket_atoms_h ([L, 512]) so the
    cross-attention pool runs over the real per-atom hiddens instead of
    falling back to a zero placeholder. pocket_emb is still required for
    linear-adapter checkpoints; both can be supplied — the sampler routes
    to the right one based on the model's adapter_type.
    """
    return sampler.pocket_conditional_generation(
        pocket_emb=pocket_emb,
        pocket_atoms_h=pocket_atoms_h,
        pocket_atoms_mask=pocket_atoms_mask,
        condition=condition,
        num_samples=n_samples,
        softmax_temp=softmax_temp,
        randomness=randomness,
        min_add_len=min_add_len,
        cfg_scale=cfg_scale,
    )


# ============================== Main loop ===================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--n_samples", type=int, default=100,
                    help="molecules generated per pocket per setting")
    ap.add_argument("--settings", nargs="+", default=["A", "B"],
                    help="A=pocket only; B=pocket+qed+sa")
    # Setting B condition values (raw scale):
    ap.add_argument("--qed_target", type=float, default=0.7)
    ap.add_argument("--sa_target_raw", type=float, default=2.5,
                    help="raw SA score to condition on (lower is better; "
                         "2.5 raw ~ 0.83 normalized)")
    # Generation hparams (matching de novo τ=0.5, r=0.5 best setting):
    ap.add_argument("--softmax_temp", type=float, default=0.5)
    ap.add_argument("--randomness", type=float, default=0.5)
    ap.add_argument("--min_add_len", type=int, default=40)
    ap.add_argument("--cfg_scale", type=float, default=1.0,
                    help="CFG guidance; 1.0 = no guidance")
    # Docking hparams:
    ap.add_argument("--vina_binary", default=VINA_BINARY_DEFAULT)
    ap.add_argument("--n_procs", type=int, default=16)
    ap.add_argument("--exhaustiveness", type=int, default=8)
    ap.add_argument("--timeout_s", type=int, default=100)
    ap.add_argument("--pocket_limit", type=int, default=-1,
                    help="cap on number of pockets (smoke testing)")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    per_pocket_dir = os.path.join(args.out_dir, "per_pocket")
    os.makedirs(per_pocket_dir, exist_ok=True)
    receptor_cache = os.path.join(args.out_dir, "receptor_pdbqt")
    work_dir = os.path.join(args.out_dir, "_dock_work")
    os.makedirs(work_dir, exist_ok=True)

    print(f"==> loading prep {args.prep}")
    with open(args.prep, "rb") as f:
        records = pickle.load(f)
    if args.pocket_limit > 0:
        records = records[:args.pocket_limit]
    print(f"    {len(records)} pockets")

    print(f"==> loading sampler from {args.ckpt}")
    from genmol.sampler import Sampler
    from tdc import Oracle
    qed_oracle = Oracle("qed")
    sa_oracle = Oracle("sa")
    sampler = Sampler(args.ckpt)

    # Build condition dicts per setting
    setting_cond = {
        "A": {},                                                    # pocket only
        "B": {"qed": args.qed_target, "sa": args.sa_target_raw},    # pocket + 2 props
    }

    # Pool for docking. Keep one global pool so qvina2 launch overhead is amortized.
    print(f"==> docking pool: {args.n_procs} procs")
    pool = mp.Pool(processes=args.n_procs)

    summary = {"settings": {}, "per_pocket": [], "n_pockets": len(records),
               "n_samples_per_pocket": args.n_samples,
               "ckpt": os.path.basename(args.ckpt)}

    t_overall = time.time()
    for pi, rec in enumerate(records):
        key = rec["key"]
        tag = _safe_filename(key.replace("/", "__"))
        # Resume helper: if every requested setting already has a per-pocket CSV
        # we re-aggregate from the CSVs (durable on disk) and skip generation
        # + docking. This lets an interrupted multi-hour run pick up cleanly.
        expected_csvs = [(s, os.path.join(per_pocket_dir, f"{tag}__{s}.csv"))
                          for s in args.settings]
        if all(os.path.exists(p) and os.path.getsize(p) > 32 for _, p in expected_csvs):
            print(f"\n==> [{pi+1}/{len(records)}] {key}  (cached, re-aggregating)")
            import csv as _csv
            cached_row = {"key": key, "ref_vina": None, "by_setting": {}}
            for s, csv_path in expected_csvs:
                rows = list(_csv.DictReader(open(csv_path)))
                if not rows:
                    continue
                if cached_row["ref_vina"] is None:
                    cached_row["ref_vina"] = float(rows[0]["ref_vina"])
                ref_vina_local = cached_row["ref_vina"]
                vinas = [float(r["vina"]) for r in rows]
                qeds = [float(r["qed"]) for r in rows]
                sas_norm = [float(r["sa_norm"]) for r in rows]
                valid_vinas = [v for v in vinas if v < 99]
                cached_row["by_setting"][s] = {
                    "n_valid": len(rows),
                    "n_failed_dock": sum(1 for v in vinas if v >= 99),
                    "mean_vina": float(sum(valid_vinas) /
                                        max(len(valid_vinas), 1)),
                    "mean_qed": float(sum(qeds) / max(len(qeds), 1)),
                    "mean_sa_norm": float(sum(sas_norm) / max(len(sas_norm), 1)),
                    "high_affinity_frac": float(
                        sum(1 for v in vinas if v < 99 and v <= ref_vina_local) /
                        max(len(rows), 1)),
                    "success_rate": float(sum(
                        1 for v, q, sn in zip(vinas, qeds, sas_norm)
                        if v < 99 and v < -8.18 and q > 0.25 and sn > 0.59
                    ) / max(len(rows), 1)),
                    "csv": csv_path,
                }
            summary["per_pocket"].append(cached_row)
            continue
        print(f"\n==> [{pi+1}/{len(records)}] {key}")
        try:
            receptor_pdbqt = receptor_to_pdbqt(rec["receptor_pdb"], receptor_cache)
        except RuntimeError as e:
            print(f"    receptor prep failed: {e}; skip")
            continue

        # Reference ligand docking (one-time per pocket) — for High Affinity.
        ref_job = {"smi": rec["ligand_smiles"], "receptor_pdbqt": receptor_pdbqt,
                   "box_center": rec["ligand_center"], "work_dir": work_dir,
                   "vina_binary": args.vina_binary,
                   "exhaustiveness": args.exhaustiveness,
                   "timeout_s": args.timeout_s}
        ref_vina = dock_one(ref_job)
        print(f"    reference ligand Vina = {ref_vina:.2f}")

        per_pocket_row = {"key": key, "ref_vina": ref_vina, "by_setting": {}}

        # Pre-extract per-atom hiddens for the attn adapter. Newer
        # test_prep_attn.pkl carries pocket_atoms_h [L_i, 512] per pocket;
        # older preps only have pocket_emb [128] and we fall back to the
        # linear adapter path automatically.
        pocket_atoms_h_np = rec.get("pocket_atoms_h")
        pocket_atoms_mask_np = None
        if pocket_atoms_h_np is not None:
            import numpy as _np
            pocket_atoms_mask_np = _np.ones(
                (pocket_atoms_h_np.shape[0],), dtype=_np.bool_,
            )

        for s in args.settings:
            cond = setting_cond[s]
            t0 = time.time()
            samples = generate_for_pocket(
                sampler, rec["pocket_emb"], args.n_samples, cond,
                args.softmax_temp, args.randomness, args.min_add_len,
                args.cfg_scale,
                pocket_atoms_h=pocket_atoms_h_np,
                pocket_atoms_mask=pocket_atoms_mask_np,
            )
            t_gen = time.time() - t0
            samples = [s for s in samples if s]
            print(f"    [{s}] generated {len(samples)} valid SMILES in {t_gen:.1f}s")

            # QED / SA via TDC (matches paper)
            qeds = qed_oracle(samples) if samples else []
            sas_raw = sa_oracle(samples) if samples else []
            sas_norm = [(10.0 - v) / 9.0 for v in sas_raw]

            # Docking via multiprocessing pool
            jobs = [{"smi": smi, "receptor_pdbqt": receptor_pdbqt,
                     "box_center": rec["ligand_center"], "work_dir": work_dir,
                     "vina_binary": args.vina_binary,
                     "exhaustiveness": args.exhaustiveness,
                     "timeout_s": args.timeout_s}
                    for smi in samples]
            t1 = time.time()
            vinas = pool.map(dock_one, jobs) if jobs else []
            t_dock = time.time() - t1
            print(f"    [{s}] docked {len(samples)} mols in {t_dock:.1f}s "
                  f"({t_dock/max(len(samples),1):.1f}s/mol)")

            # Save per-pocket CSV
            import csv
            csv_path = os.path.join(per_pocket_dir, f"{tag}__{s}.csv")
            with open(csv_path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["smiles", "qed", "sa_raw", "sa_norm", "vina", "ref_vina"])
                for smi, q, sr, sn, v in zip(samples, qeds, sas_raw, sas_norm, vinas):
                    w.writerow([smi, f"{q:.4f}", f"{sr:.4f}", f"{sn:.4f}",
                                f"{v:.4f}", f"{ref_vina:.4f}"])

            per_pocket_row["by_setting"][s] = {
                "n_valid": len(samples),
                "n_failed_dock": sum(1 for v in vinas if v >= 99),
                "mean_vina": float(sum(v for v in vinas if v < 99) /
                                   max(sum(1 for v in vinas if v < 99), 1)),
                "mean_qed": float(sum(qeds)/max(len(qeds), 1)),
                "mean_sa_norm": float(sum(sas_norm)/max(len(sas_norm), 1)),
                "high_affinity_frac": float(
                    sum(1 for v in vinas if v < 99 and v <= ref_vina) /
                    max(len(samples), 1)),
                "success_rate": float(sum(
                    1 for v, q, sn in zip(vinas, qeds, sas_norm)
                    if v < 99 and v < -8.18 and q > 0.25 and sn > 0.59
                ) / max(len(samples), 1)),
                "csv": csv_path,
            }

        summary["per_pocket"].append(per_pocket_row)
        # incremental save
        with open(os.path.join(args.out_dir, "summary_partial.json"), "w") as f:
            json.dump(summary, f, indent=2)

    pool.close(); pool.join()

    elapsed = time.time() - t_overall
    print(f"\n==> ALL DONE in {elapsed/60:.1f} min")

    # Final summary
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"==> wrote {args.out_dir}/summary.json")


if __name__ == "__main__":
    main()
