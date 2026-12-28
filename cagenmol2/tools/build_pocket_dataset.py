"""Pocket-conditioned dataset builder — TOP-K HIGH-BINDING ONLY (no score).

Runs in the **genmol** conda env (needs safe-mol for SAFE encoding; doesn't
need DrugCLIP since mol embeddings are pre-computed by
build_mol_lib_from_retrieval.py).

Design (changed 2026-06-16):
  Previously sampled across the full score distribution via stratified bins
  so the model could learn score-conditioning. We no longer condition on or
  predict score — only the pocket emb is a structural condition for
  generation. So we keep only the TOP binders per pocket and drop the score
  column entirely from the output.

Inputs:

    --pocket_emb     one or more parquets of (pocket_id, pocket_emb[128])
                     (produced by encode_pockets_from_lmdb /
                      encode_pockets_from_parquet in the drugclip env)
    --mol_lib        a single parquet of {smiles, 5 props, mol_emb[128]}
                     (produced by build_mol_lib_from_retrieval in the drugclip
                      env — has pre-computed mol_emb so this step skips DrugCLIP)
    --out_dir        output dir for sharded parquets

For each pocket:
    1) (optionally) randomly subsample `--per_pocket_pool` mols from mol_lib;
    2) score the subsample: cosine = mol_emb @ pocket_emb;
    3) **filter score > --min_score** (default 0.5);
    4) **take the top --top_k** from the filtered set (default 300);
    5) SAFE-encode each picked SMILES (via safe-mol, in genmol env).

Output schema (consumed by PocketParquetIterableDataset):
    safe, logp, mw, qed, sa, mol_mr, score (float),
    pocket_emb (list[float, 128]),     -- for the legacy 'linear' adapter
    pocket_id  (str)                   -- key into the per-atom lookup parquet
                                          (for the new 'attn' adapter).
    Note: NO score column.
"""

import argparse
import os
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pocket_emb", required=True, nargs="+",
                    help="one or more pocket-embedding parquets — concatenated")
    ap.add_argument("--mol_lib", required=True,
                    help="mol library parquet; must contain mol_emb column "
                         "(use build_mol_lib_from_retrieval.py to produce it)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--top_k", type=int, default=300,
                    help="cap on kept mols per pocket (after score filter).")
    ap.add_argument("--min_score", type=float, default=0.6,
                    help="lower bound on cosine score; mols at or below are "
                         "discarded UNLESS fewer than --topup_min mols pass, "
                         "in which case we fall back to the top --topup_min "
                         "mols by score (regardless of threshold).")
    ap.add_argument("--topup_min", type=int, default=50,
                    help="if fewer than this many mols pass the threshold, "
                         "fall back to the top --topup_min by score so every "
                         "pocket contributes at least some training rows.")
    ap.add_argument("--ppo_max_per_pocket", type=int, default=150,
                    help="cap on PPO-injected mols per pocket. Even if more "
                         "PPO mols pass the (vina/qed/sa) thresholds, only "
                         "the top this-many by docking_scores are added.")
    ap.add_argument("--per_pocket_pool", type=int, default=0,
                    help="if >0, randomly subsample this many mols from "
                         "mol_lib before scoring. Default 0 = score the "
                         "entire library every time (best top-k quality).")
    ap.add_argument("--shard_size", type=int, default=300000)
    ap.add_argument("--seed", type=int, default=42)
    # ---- optional PPO mol injection -----------------------------------------
    ap.add_argument("--ppo_dir", default=None,
                    help="optional directory of PPO-generated per-pocket "
                         "CSVs (one `final.csv` per "
                         "train_ppo_stepconf*-test_set-test_set-<KEY>-<RECEPTOR>/ "
                         "subdir). For each (pocket_key) in --pocket_emb whose "
                         "key appears in the PPO dir, mols passing "
                         "(vina < --ppo_vina_max ∧ qed > --ppo_qed_min ∧ "
                         "sa_norm > --ppo_sa_min) are added to the pocket's "
                         "rows with `score = 1.0` (sentinel). The PPO mols' "
                         "QED / SA columns come straight from the CSV (already "
                         "computed there).")
    ap.add_argument("--ppo_vina_max",  type=float, default=-8.5)
    ap.add_argument("--ppo_qed_min",   type=float, default=0.7)
    ap.add_argument("--ppo_sa_min",    type=float, default=0.8,
                    help="threshold on NORMALIZED SA (the CSV's sa_scores "
                         "column is already in [0,1] with higher = better).")
    args = ap.parse_args()

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    from tqdm import tqdm

    # ---- safe-mol availability for SAFE encoding ----------------------------
    try:
        import safe as sf  # provided by genmol env
        _has_safe = True
    except ImportError:
        _has_safe = False
        print("WARNING: safe-mol not importable; SAFE column will be empty. "
              "Re-run this script in the genmol env to fill it.")

    # ---- mol library --------------------------------------------------------
    print(f"==> loading mol library {args.mol_lib}")
    mol_tab = pq.read_table(args.mol_lib)
    if "mol_emb" not in mol_tab.column_names:
        raise SystemExit(
            "mol_lib must contain a 'mol_emb' column (use "
            "build_mol_lib_from_retrieval.py to produce one with pre-encoded "
            "DrugCLIP mol embeddings)."
        )
    mol_meta_cols = ["smiles", "logp", "mw", "qed", "sa", "mol_mr"]
    mol_meta = mol_tab.select(mol_meta_cols).to_pylist()
    mol_embs = np.asarray(mol_tab.column("mol_emb").to_pylist(), dtype=np.float32)
    N_lib = mol_embs.shape[0]
    print(f"    library has {N_lib} mols, emb dim={mol_embs.shape[1]}")

    # ---- pocket embeddings --------------------------------------------------
    print(f"==> loading pocket embeddings from {len(args.pocket_emb)} source(s)")
    pkt_rows = []
    for path in args.pocket_emb:
        chunk = pq.read_table(path).to_pylist()
        pkt_rows.extend(chunk)
        print(f"    + {len(chunk)} from {path}")
    print(f"==> {len(pkt_rows)} pockets total")

    # ---- PPO injection: scan dir, group mols by pocket_key -----------------
    # The PPO csv schema is:
    #   smiles, scores, docking_scores, qed_scores, sa_scores, success
    # `sa_scores` is ALREADY normalized into [0, 1] with higher = better.
    ppo_by_key: dict = {}      # pocket_key -> list of dicts (per kept PPO mol)
    if args.ppo_dir:
        print(f"==> scanning PPO dir {args.ppo_dir}")
        import csv
        import glob
        # Each subdir name looks like one of:
        #   train_ppo_stepconf{N}-test_set-test_set-{KEY}-{RECEPTOR}
        #   train_ppo_stepconf{N}-crossdocked_v1.1_rmsd1.0-{KEY}-{RECEPTOR}
        # Try both separators; skip anything that matches neither.
        ppo_n_kept = 0
        for subdir in sorted(glob.glob(os.path.join(args.ppo_dir,
                                                    "train_ppo_*"))):
            name = os.path.basename(subdir)
            pocket_key = ""
            for sep in ("-test_set-test_set-", "-crossdocked_v1.1_rmsd1.0-"):
                if sep in name:
                    right = name.split(sep, 1)[1]
                    pocket_key = right.rsplit("-", 1)[0]
                    break
            if not pocket_key:
                continue
            csv_path = os.path.join(subdir, "final.csv")
            if not os.path.exists(csv_path):
                continue
            kept = []
            with open(csv_path, "r", newline="") as fh:
                rdr = csv.DictReader(fh)
                for row in rdr:
                    try:
                        v = float(row["docking_scores"])
                        q = float(row["qed_scores"])
                        s = float(row["sa_scores"])
                    except (KeyError, ValueError, TypeError):
                        continue
                    if not (v < args.ppo_vina_max
                            and q > args.ppo_qed_min
                            and s > args.ppo_sa_min):
                        continue
                    kept.append({"smiles": row["smiles"], "qed": q, "sa_norm": s,
                                 "vina": v})
            if kept:
                # Sort by docking_scores ascending (lower = better) and
                # cap at --ppo_max_per_pocket. Same cap applies if a pocket
                # already had entries from a previous step's CSV.
                kept.sort(key=lambda r: r["vina"])
                existing = ppo_by_key.setdefault(pocket_key, [])
                room = args.ppo_max_per_pocket - len(existing)
                if room > 0:
                    existing.extend(kept[:room])
                ppo_n_kept += min(len(kept), max(room, 0))
        print(f"    {len(ppo_by_key)} pockets matched, "
              f"{ppo_n_kept} PPO mols pass thresholds + cap "
              f"(vina<{args.ppo_vina_max} qed>{args.ppo_qed_min} "
              f"sa>{args.ppo_sa_min}, cap={args.ppo_max_per_pocket}/pocket)")

    # ---- per-pocket top-K filtering -----------------------------------------
    os.makedirs(args.out_dir, exist_ok=True)
    np_rng = np.random.default_rng(args.seed)
    pool_size = (min(args.per_pocket_pool, N_lib)
                 if args.per_pocket_pool > 0 else N_lib)
    print(f"==> per pocket: pool={pool_size}, "
          f"score>{args.min_score} (else top-{args.topup_min} by score), "
          f"top_k={args.top_k}")

    def _pocket_key_from_id(pid: str) -> str:
        """The first `/`-separated segment of a CrossDocked pocket_id is the
        pocket key (e.g. 'GUX1_HYPJE_18_451_0'); for non-CrossDocked pockets
        (DrugCLIP retrieval LMDB) the id has no `/` and is returned as-is."""
        if not pid:
            return ""
        return pid.split("/", 1)[0]

    out_buf = []
    shard_idx = 0
    stats = {"pockets_processed": 0, "pockets_topup": 0,
             "rows_emitted": 0, "rows_emitted_ppo": 0,
             "rows_dropped_no_safe": 0}
    ppo_keys_used = set()

    for pkt in tqdm(pkt_rows):
        pkt_emb = np.asarray(pkt["pocket_emb"], dtype=np.float32)
        if pool_size < N_lib:
            sample_idx = np_rng.choice(N_lib, size=pool_size, replace=False)
            sub_embs = mol_embs[sample_idx]
        else:
            sample_idx = np.arange(N_lib)
            sub_embs = mol_embs
        scores = sub_embs @ pkt_emb                # [pool_size] cosine

        # Filter score > min_score; if fewer than topup_min pass, fall back to
        # the top topup_min by score regardless of threshold.
        passing_local = np.flatnonzero(scores > args.min_score)
        if len(passing_local) >= args.topup_min:
            passing_scores = scores[passing_local]
            order = np.argsort(-passing_scores)
            keep_local = passing_local[order[:args.top_k]]
        else:
            # Top-up: take top `topup_min` mols by score regardless.
            n_pick = min(args.topup_min, len(scores))
            keep_local = np.argpartition(-scores, n_pick - 1)[:n_pick]
            # sort that picked set by score desc for cleaner output
            keep_local = keep_local[np.argsort(-scores[keep_local])]
            stats["pockets_topup"] += 1
        stats["pockets_processed"] += 1

        for local_j in keep_local:
            global_j = int(sample_idx[int(local_j)])
            m = mol_meta[global_j]
            if _has_safe:
                try:
                    safe_str = sf.encode(m["smiles"])
                except Exception:
                    safe_str = ""
            else:
                safe_str = ""
            if not safe_str:
                stats["rows_dropped_no_safe"] += 1
                continue
            out_buf.append({
                "safe":       safe_str,
                "logp":       m["logp"], "mw": m["mw"], "qed": m["qed"],
                "sa":         m["sa"],   "mol_mr": m["mol_mr"],
                "score":      float(scores[local_j]),
                # legacy 128-d (kept for the 'linear' adapter / back-compat)
                "pocket_emb": pkt["pocket_emb"],
                # NEW: key into the per-atom lookup parquet (needed by the
                # 'attn' adapter). Cheap to add — just a string per row.
                "pocket_id":  pkt.get("pocket_id", ""),
            })
            stats["rows_emitted"] += 1

        # ---- PPO injection: add high-quality PPO mols for this pocket ------
        # PPO score column is set to the sentinel 1.0 (matches user spec).
        pkt_key = _pocket_key_from_id(pkt.get("pocket_id", ""))
        if pkt_key and pkt_key in ppo_by_key:
            ppo_keys_used.add(pkt_key)
            for ppo_row in ppo_by_key[pkt_key]:
                if _has_safe:
                    try:
                        safe_str = sf.encode(ppo_row["smiles"])
                    except Exception:
                        safe_str = ""
                else:
                    safe_str = ""
                if not safe_str:
                    stats["rows_dropped_no_safe"] += 1
                    continue
                # Convert normalized SA back to raw SA for the `sa` column
                # (training data convention is raw RDKit/TDC SA, low = better).
                #   sa_norm = (10 - sa_raw) / 9  =>  sa_raw = 10 - 9 * sa_norm
                sa_raw = 10.0 - 9.0 * float(ppo_row["sa_norm"])
                out_buf.append({
                    "safe":       safe_str,
                    "logp":       float("nan"),                     # unknown
                    "mw":         float("nan"),
                    "qed":        float(ppo_row["qed"]),
                    "sa":         sa_raw,
                    "mol_mr":     float("nan"),
                    "score":      1.0,                              # sentinel
                    "pocket_emb": pkt["pocket_emb"],
                    "pocket_id":  pkt.get("pocket_id", ""),
                })
                stats["rows_emitted"] += 1
                stats["rows_emitted_ppo"] += 1

        while len(out_buf) >= args.shard_size:
            chunk = out_buf[:args.shard_size]
            out_buf = out_buf[args.shard_size:]
            path = os.path.join(args.out_dir, f"shard_{shard_idx:05d}.parquet")
            pq.write_table(pa.Table.from_pylist(chunk), path)
            shard_idx += 1
            print(f"  wrote {path}")

    if out_buf:
        path = os.path.join(args.out_dir, f"shard_{shard_idx:05d}.parquet")
        pq.write_table(pa.Table.from_pylist(out_buf), path)
        print(f"  wrote final {path}")

    print("\n==> stats")
    for k, v in stats.items():
        print(f"    {k:>26s}: {v}")
    print(f"    {'avg rows/pocket':>26s}: "
          f"{stats['rows_emitted'] / max(stats['pockets_processed'], 1):.1f}")
    if args.ppo_dir:
        print(f"    {'PPO pockets matched':>26s}: {len(ppo_keys_used)}")
    print("done")


if __name__ == "__main__":
    main()
