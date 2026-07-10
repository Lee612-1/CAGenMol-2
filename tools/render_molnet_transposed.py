"""Render a methods-as-rows, datasets-as-columns view of a MolNet result set.

Layout differences vs `eval_molnet.py`'s default table:
  - Rows = methods (baselines first, in `_methods_order` from the baseline
    JSON; our `ours` row last).
  - Columns = datasets (preserves the order of the results.json keys).
  - Per dataset, the **best** value is bold (`**…**`) and the runner-up is
    underlined via inline HTML (`<u>…</u>`). Markdown has no native
    underline, but `<u>` is rendered by every common markdown viewer.
  - Direction-aware ranking (RMSE: lower is better; ROC-AUC: higher).

Reads:
    <out_dir>/results.json
    scripts/baselines/molnet_published.json

Writes:
    <out_dir>/results_table_transposed.md

Usage:
    python tools/render_molnet_transposed.py \\
        --results runs/eval_60k/admet_molnet/molnet_none/results.json
"""

import argparse
import json
import os
import re
from typing import Dict, List, Optional, Tuple


_NUM_RX = re.compile(r"^\s*([+-]?\d+(?:\.\d+)?)")


def _parse_value(v) -> Optional[float]:
    """Extract a numeric mean from a string like '0.795 ± 0.016' or '0.768'.
    Returns None on dashes / blanks."""
    if v is None:
        return None
    s = str(v).strip()
    if not s or s in {"—", "-", "N/A", "NA"}:
        return None
    m = _NUM_RX.match(s)
    return float(m.group(1)) if m else None


def _render_row(values: List[Tuple[Optional[float], str]],
                directions: List[str]) -> List[str]:
    """Given (mean, display) per cell of one method-row and the
    direction (`↑`/`↓`) per dataset column, return formatted cells with
    bold for the best and `<u>…</u>` for the runner-up. The ranking is
    computed per column across ALL method rows passed via the closure
    in the outer loop — this function only renders one row given a
    pre-computed rank dict; see the caller."""
    # Unused — kept here for symmetry; the actual rank work happens in main().
    raise NotImplementedError


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True,
                    help="path(s) to MoleculeNet results.json. "
                         "Comma-separated to stack multiple `ours` rows "
                         "(e.g. one per pool variant).")
    ap.add_argument("--baselines",
                    default="scripts/baselines/molnet_published.json")
    ap.add_argument("--out", default=None,
                    help="output path; default = <first results dir>/results_table_transposed.md")
    ap.add_argument("--ours_label_template",
                    default="ours (cond={cond_mode}, pool={pool})",
                    help="label template; recognized keys are {cond_mode} and {pool}")
    args = ap.parse_args()

    results_paths = [p.strip() for p in args.results.split(",") if p.strip()]
    res_list = []
    for p in results_paths:
        with open(p) as f:
            res_list.append((p, json.load(f)))
    with open(args.baselines) as f:
        bl = json.load(f)

    # Use the first results.json for the cond_mode / dataset header.
    primary = res_list[0][1]
    cond_mode = primary.get("cond_mode", "?")
    ours_per_ds = primary["results"]
    dataset_order = list(ours_per_ds.keys())
    # Sanity: all results.json should expose the same dataset set.
    for path, r in res_list[1:]:
        if list(r["results"].keys()) != dataset_order:
            raise ValueError(
                f"results dataset sets mismatch:\n  primary = {dataset_order}\n"
                f"  {path} = {list(r['results'].keys())}"
            )

    # Direction per dataset (regression = lower better)
    directions: Dict[str, str] = {}
    for ds in dataset_order:
        directions[ds] = "↓" if ours_per_ds[ds]["is_regression"] else "↑"

    method_order: List[str] = list(bl.get("_methods_order", []))
    # Add one row per ours_<i> entry. Label uses cond_mode/pool fields
    # pulled from each results.json.
    ours_method_ids: List[Tuple[str, dict]] = []
    for i, (path, r) in enumerate(res_list):
        ours_method_ids.append((f"ours_{i}", r))
    method_order.extend(m for m, _ in ours_method_ids)

    # Build (method, dataset) -> display string and numeric mean
    cells: Dict[Tuple[str, str], Tuple[Optional[float], str]] = {}
    for method in method_order:
        for ds in dataset_order:
            if method.startswith("ours_"):
                r = dict(ours_method_ids)[method]["results"][ds]
                mean, std = r["mean"], r["std"]
                disp = f"{mean:.3f} ± {std:.3f}"
                cells[(method, ds)] = (mean, disp)
                continue
            ds_block = bl.get(ds, {})
            v = ds_block.get("methods", {}).get(method, "—")
            num = _parse_value(v)
            cells[(method, ds)] = (num, str(v))

    # Per-dataset ranking: rank methods that have a numeric value.
    # Best = 1st (bold), runner-up = 2nd (underline).
    best_per_ds: Dict[str, str] = {}    # ds -> method
    second_per_ds: Dict[str, str] = {}
    for ds in dataset_order:
        scored = [(method, cells[(method, ds)][0]) for method in method_order
                   if cells[(method, ds)][0] is not None]
        if not scored:
            continue
        reverse = (directions[ds] == "↑")
        scored.sort(key=lambda kv: kv[1], reverse=reverse)
        best_per_ds[ds] = scored[0][0]
        if len(scored) >= 2:
            second_per_ds[ds] = scored[1][0]

    # ---- Markdown ----
    md = []
    md.append(f"# MoleculeNet — frozen CAGenMolv2 (cond_mode = {cond_mode}) — transposed view\n")
    md.append("Rows = methods (published baselines first, `ours` last). "
              "Columns = datasets, with metric direction shown next to the "
              "name (`↑` = ROC-AUC, higher better; `↓` = RMSE, lower better). "
              "Per column: **bold** = #1, <u>underline</u> = #2.\n")
    md.append("| method | " +
              " | ".join(f"{ds} {directions[ds]}" for ds in dataset_order) +
              " |")
    md.append("|---" * (1 + len(dataset_order)) + "|")
    ours_label_map: Dict[str, str] = {}
    for mid, r in ours_method_ids:
        ours_label_map[mid] = args.ours_label_template.format(
            cond_mode=r.get("cond_mode", "?"),
            pool=r.get("pool", "?"),
        )
    for method in method_order:
        label = ours_label_map.get(method, method)
        row = [f"`{label}`"]
        for ds in dataset_order:
            num, disp = cells[(method, ds)]
            if num is None:
                cell = disp
            elif method == best_per_ds.get(ds):
                cell = f"**{disp}**"
            elif method == second_per_ds.get(ds):
                cell = f"<u>{disp}</u>"
            else:
                cell = disp
            row.append(cell)
        md.append("| " + " | ".join(row) + " |")

    # Citations footer
    md.append("")
    md.append("Citations (per dataset):")
    for ds in dataset_order:
        src = bl.get(ds, {}).get("source", "—")
        md.append(f"- `{ds}`: {src}")

    out = args.out or os.path.join(os.path.dirname(os.path.abspath(results_paths[0])),
                                    "results_table_transposed.md")
    with open(out, "w") as f:
        f.write("\n".join(md) + "\n")
    print(f"==> wrote {out}")


if __name__ == "__main__":
    main()
