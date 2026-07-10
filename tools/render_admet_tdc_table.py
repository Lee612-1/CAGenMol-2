"""Stack multiple TDC ADMET results.json files side-by-side.

Each results.json comes from a `scripts/eval_admet_tdc.py` run with a
different `--pool` (and possibly `--cond_mode`). This stacker is used
to show, in one table, how `mean` vs `mean_all` vs `attn` perform on
every task, plus the curated leaderboard top-1 for reference.

Direction-aware ranking (bold = best, underline = second) is across
the `ours` columns only — the leaderboard top-1 column is shown for
context but excluded from ranking, because pool variants are tested
against each other, not against the entire public leaderboard.

Usage:
    python tools/render_admet_tdc_table.py \\
        --results runs/eval_60k/admet_molnet/tdc_admet_none/results.json,\\
                  runs/eval_60k/admet_molnet/tdc_admet_none_mean_all/results.json,\\
                  runs/eval_60k/admet_molnet/tdc_admet_none_attn/results.json \\
        --leaderboard scripts/baselines/tdc_admet_leaderboard.json \\
        --out runs/eval_60k/admet_molnet/tdc_admet_pool_compare.md
"""

import argparse
import json
import os
from typing import Dict, List


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True,
                    help="comma-separated list of TDC results.json paths")
    ap.add_argument("--leaderboard",
                    default="scripts/baselines/tdc_admet_leaderboard.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ours_label_template",
                    default="ours (cond={cond_mode}, pool={pool})")
    args = ap.parse_args()

    paths = [p.strip() for p in args.results.split(",") if p.strip()]
    res_list = []
    for p in paths:
        with open(p) as f:
            res_list.append((p, json.load(f)))
    with open(args.leaderboard) as f:
        lb = json.load(f)

    # Use the first results' task order.
    primary = res_list[0][1]
    tasks = list(primary["metrics"].keys())

    def _flat(metrics, task):
        ms = metrics.get(task)
        if ms is None:
            return None
        if isinstance(ms, dict):
            metric_name, val = next(iter(ms.items()))
            return float(val[0]), float(val[1])
        return float(ms[0]), float(ms[1])

    # Build per-(method, task) numeric and display.
    col_labels = []
    cells: Dict[str, Dict[str, tuple]] = {}   # method -> task -> (mean, std, str)
    for path, r in res_list:
        mid = f"{r.get('cond_mode','?')}|{r.get('pool','?')}"
        col_labels.append(args.ours_label_template.format(
            cond_mode=r.get("cond_mode", "?"),
            pool=r.get("pool", "?"),
        ))
        cells[mid] = {}
        for t in tasks:
            v = _flat(r.get("metrics", {}), t)
            if v is None:
                cells[mid][t] = (None, None, "—")
            else:
                mean, std = v
                cells[mid][t] = (mean, std, f"{mean:.3f} ± {std:.3f}")

    method_ids = list(cells.keys())

    # Per-task ranking among ours columns.
    best: Dict[str, str] = {}
    second: Dict[str, str] = {}
    for t in tasks:
        direction = lb.get(t, {}).get("direction", "↑")
        reverse = (direction == "↑")
        scored = [(m, cells[m][t][0]) for m in method_ids if cells[m][t][0] is not None]
        if not scored: continue
        scored.sort(key=lambda kv: kv[1], reverse=reverse)
        best[t] = scored[0][0]
        if len(scored) >= 2:
            second[t] = scored[1][0]

    # ---- Markdown ----
    md = []
    md.append("# TDC ADMET Group — pooling-mode ablation\n")
    md.append("Each row is a task. Each `ours` column is a pool / cond_mode "
              "variant. Bold = best across ours columns, <u>underline</u> = #2. "
              "The right-most `LB #1` column is the curated public-leaderboard "
              "best for context only (not ranked).\n")
    headers = ["task", "dir"] + col_labels + ["LB #1"]
    md.append("| " + " | ".join(headers) + " |")
    md.append("|---" * len(headers) + "|")
    for t in tasks:
        direction = lb.get(t, {}).get("direction", "—")
        top = lb.get(t, {}).get("top3", [{"name": "—", "value": "—"}])
        lb_top = f"{top[0]['name']}: {top[0]['value']}"
        row = [t, direction]
        for m, label in zip(method_ids, col_labels):
            mean, std, disp = cells[m][t]
            if mean is None:
                cell = "—"
            elif m == best.get(t):
                cell = f"**{disp}**"
            elif m == second.get(t):
                cell = f"<u>{disp}</u>"
            else:
                cell = disp
            row.append(cell)
        row.append(lb_top)
        md.append("| " + " | ".join(row) + " |")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        f.write("\n".join(md) + "\n")
    print(f"==> wrote {args.out}")


if __name__ == "__main__":
    main()
