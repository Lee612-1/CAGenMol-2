"""First-class owner-scoped scientific artifacts: RDKit 2D rendering, Matplotlib charts & deliverables.

Every generated image, plot, or downloadable file is persisted under
`work_root/artifacts/{id}/{filename}` with strict workspace ownership (`visitors`),
content hashing, and truthful provenance. The agent must use these local tools
rather than linking external image hosts or inventing unverified paths.
"""
from __future__ import annotations

import base64
import csv
import hashlib
import html
import io
import json
import math
import re
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from . import visitors
from .config import settings
from .studio_chem import canonical, conformer, descriptors

router = APIRouter(prefix="/api/studio/artifacts")

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_MEDIA_TYPES = {
    "png": "image/png",
    "svg": "image/svg+xml",
    "md": "text/markdown; charset=utf-8",
    "html": "text/html; charset=utf-8",
    "pdf": "application/pdf",
    "csv": "text/csv; charset=utf-8",
    "tsv": "text/tab-separated-values; charset=utf-8",
    "json": "application/json; charset=utf-8",
    "sdf": "chemical/x-mdl-sdfile",
    "smi": "text/plain; charset=utf-8",
    "pymol": "text/plain; charset=utf-8",
    "pml": "text/plain; charset=utf-8",
}


def _artifacts_root() -> Path:
    root = settings.paths.work_root / "artifacts"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _safe_filename(name: str, ext: str) -> str:
    ext = ext.lstrip(".").lower()
    if ext == "pymol":
        ext = "pml"
    base = _SAFE_NAME_RE.sub("_", Path(name or "artifact").name).strip("._") or "artifact"
    if not base.lower().endswith(f".{ext}"):
        base = f"{Path(base).stem[:64]}.{ext}"
    return base[:80]


def _safe_csv_cell(val: Any) -> str:
    s = "" if val is None else str(val)
    if s and s[0] in ("=", "+", "-", "@", "\t", "\r"):
        # Avoid breaking negative numbers like -10.4
        if s[0] == "-" and re.fullmatch(r"-\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", s):
            return s
        return "'" + s
    return s


def _persist_artifact(
    *,
    kind: str,
    filename: str,
    data: bytes,
    mime: str,
    title: str = "",
    provenance: Optional[Dict[str, Any]] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if not data:
        raise ValueError("生成的产物为空")
    if len(data) > 25 * 1024 * 1024:
        raise ValueError("生成的产物超过 25 MB 上限")
    ident = uuid.uuid4().hex[:12]
    folder = _artifacts_root() / ident
    folder.mkdir(parents=True, exist_ok=True)
    file_path = folder / filename
    file_path.write_bytes(data)
    try:
        file_path.chmod(0o600)
    except OSError:
        pass
    digest = hashlib.sha256(data).hexdigest()
    meta = {
        "id": ident,
        "owner_id": visitors.owner(),
        "kind": kind,
        "filename": filename,
        "mime": mime,
        "bytes": len(data),
        "size_bytes": len(data),
        "sha256": digest,
        "title": (title or filename)[:160],
        "created_at": round(time.time(), 1),
        "provenance": provenance or {},
        "is_image": mime.startswith("image/"),
        "url": f"/api/studio/artifacts/{ident}/{filename}",
        "download_url": f"/api/studio/artifacts/{ident}/{filename}?download=1",
        **(extra or {}),
    }
    meta_path = folder / "meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        meta_path.chmod(0o600)
    except OSError:
        pass
    visitors.claim("artifacts", ident)
    return {k: v for k, v in meta.items() if k != "owner_id"}


def load_artifact_meta(ident: str) -> Tuple[Dict[str, Any], Path]:
    if not re.fullmatch(r"[a-f0-9]{12}", ident):
        raise HTTPException(404, "产物不存在")
    visitors.require("artifacts", ident)
    folder = (_artifacts_root() / ident).resolve()
    meta_path = folder / "meta.json"
    if not meta_path.is_file():
        raise HTTPException(404, "产物不存在")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if not visitors.owns(meta.get("owner_id")):
        raise HTTPException(404, "产物不存在")
    file_path = (folder / meta["filename"]).resolve()
    if not file_path.is_relative_to(folder) or not file_path.is_file():
        raise HTTPException(404, "产物文件不存在")
    return meta, file_path


def get_artifact_file(ident: str) -> Tuple[Path, Dict[str, Any]]:
    meta, file_path = load_artifact_meta(ident)
    return file_path, meta


@router.get("/{ident}/{filename}")
def serve_artifact(ident: str, filename: str, download: int = 0):
    meta, file_path = load_artifact_meta(ident)
    if filename != meta["filename"]:
        raise HTTPException(404, "产物文件名不匹配")
    mime = meta["mime"]
    headers = {
        "X-Content-Type-Options": "nosniff",
        "Cache-Control": "private, max-age=3600",
    }
    if mime.startswith("text/html") or mime == "image/svg+xml":
        headers["Content-Security-Policy"] = "sandbox; default-src 'none'; img-src data:; style-src 'unsafe-inline'"
    if download or not (mime.startswith("image/") or mime == "application/pdf"):
        headers["Content-Disposition"] = f'attachment; filename="{meta["filename"]}"'
    else:
        headers["Content-Disposition"] = f'inline; filename="{meta["filename"]}"'
    return FileResponse(file_path, media_type=mime, headers=headers)


# ---- 1. Local RDKit 2D Molecule / Grid Renderer -----------------------------
def render_molecules(
    *,
    smiles: Sequence[str],
    labels: Optional[Sequence[str]] = None,
    legends: Optional[Sequence[str]] = None,
    highlight_smarts: Optional[str] = None,
    align_to_smarts: Optional[str] = None,
    title: Optional[str] = None,
    cols: int = 3,
    fmt: Literal["png", "svg"] = "png",
) -> Dict[str, Any]:
    """Render 1–16 molecules locally with RDKit (single or aligned SAR grid) as PNG/SVG."""
    from rdkit import Chem, rdBase
    from rdkit.Chem import Draw, rdDepictor

    if not 1 <= len(smiles) <= 16:
        raise ValueError("每次绘图支持 1–16 个分子")
    fmt = "svg" if str(fmt).lower() == "svg" else "png"

    hl_patt = None
    if highlight_smarts:
        hl_patt = Chem.MolFromSmarts(highlight_smarts)
        if hl_patt is None:
            raise ValueError(f"highlight_smarts 无效: {highlight_smarts}")

    align_mol = None
    if align_to_smarts:
        align_mol = Chem.MolFromSmarts(align_to_smarts) or Chem.MolFromSmiles(align_to_smarts)
        if align_mol is None:
            raise ValueError(f"align_to_smarts 无效: {align_to_smarts}")
        rdDepictor.Compute2DCoords(align_mol)

    mols = []
    mol_legends = []
    hl_atoms_list = []
    hl_bonds_list = []
    valid_smiles = []
    invalid_rows = []

    for i, raw in enumerate(smiles):
        try:
            smi = canonical(str(raw))
            m = Chem.MolFromSmiles(smi)
            if m is None:
                raise ValueError("RDKit 解析失败")
        except Exception as exc:
            invalid_rows.append({"index": i + 1, "input": str(raw)[:120], "error": str(exc)})
            continue

        rdDepictor.SetPreferCoordGen(True)
        if align_mol is not None and m.HasSubstructMatch(align_mol):
            try:
                rdDepictor.GenerateDepictionMatching2DStructure(m, align_mol)
            except Exception:
                rdDepictor.Compute2DCoords(m)
        else:
            rdDepictor.Compute2DCoords(m)

        d = descriptors(smi)
        lbl = (labels[i].strip() if labels and i < len(labels) and labels[i] else f"#{i + 1}")
        sub = (
            legends[i].strip()
            if legends and i < len(legends) and legends[i]
            else f"MW {d['mw']:.0f} · logP {d['logp']:.2f} · QED {d['qed']:.2f} · SA {d['sa']:.2f}"
        )
        mol_legends.append(f"{lbl}\n{sub}" if sub else lbl)

        hl_atoms: List[int] = []
        hl_bonds: List[int] = []
        if hl_patt is not None:
            match = m.GetSubstructMatch(hl_patt)
            if match:
                hl_atoms = list(match)
                match_set = set(match)
                for bond in m.GetBonds():
                    if bond.GetBeginAtomIdx() in match_set and bond.GetEndAtomIdx() in match_set:
                        hl_bonds.append(bond.GetIdx())
        hl_atoms_list.append(hl_atoms)
        hl_bonds_list.append(hl_bonds)
        mols.append(m)
        valid_smiles.append(smi)

    if not mols:
        raise ValueError("没有可供 RDKit 绘制的有效 SMILES")

    n_cols = max(1, min(4, int(cols), len(mols)))
    sub_w = 460 if len(mols) == 1 else (380 if n_cols <= 2 else 330)
    sub_h = 340 if len(mols) == 1 else 280

    dopts = Draw.MolDrawOptions()
    dopts.legendFontSize = 15 if len(mols) == 1 else 13
    dopts.bondLineWidth = 2.0
    dopts.padding = 0.08
    dopts.setHighlightColour((0.06, 0.56, 0.52, 0.35))

    use_svg = fmt == "svg"
    raw_img = Draw.MolsToGridImage(
        mols,
        molsPerRow=n_cols,
        subImgSize=(sub_w, sub_h),
        legends=mol_legends,
        highlightAtomLists=hl_atoms_list if hl_patt is not None else None,
        highlightBondLists=hl_bonds_list if hl_patt is not None else None,
        useSVG=use_svg,
        drawOptions=dopts,
        returnPNG=not use_svg,
    )

    width = sub_w * n_cols
    height = sub_h * math.ceil(len(mols) / n_cols)

    if use_svg:
        svg_str = raw_img if isinstance(raw_img, str) else str(raw_img)
        data = svg_str.encode("utf-8")
    else:
        png_bytes = raw_img if isinstance(raw_img, (bytes, bytearray)) else b""
        if not png_bytes:
            buf = io.BytesIO()
            raw_img.save(buf, format="PNG")
            png_bytes = buf.getvalue()
        if title:
            try:
                from PIL import Image, ImageDraw
                im = Image.open(io.BytesIO(png_bytes)).convert("RGB")
                banner_h = 44
                canvas = Image.new("RGB", (im.width, im.height + banner_h), (255, 255, 255))
                draw = ImageDraw.Draw(canvas)
                draw.rectangle([(0, 0), (im.width, banner_h)], fill=(248, 250, 252))
                draw.line([(0, banner_h - 1), (im.width, banner_h - 1)], fill=(226, 232, 240), width=1)
                draw.text((16, 14), title[:110], fill=(15, 23, 42))
                canvas.paste(im, (0, banner_h))
                width, height = canvas.size
                out_buf = io.BytesIO()
                canvas.save(out_buf, format="PNG", optimize=True)
                png_bytes = out_buf.getvalue()
            except Exception:
                pass
        data = bytes(png_bytes)

    fname = _safe_filename(title or ("molecule" if len(mols) == 1 else "molecules_grid"), fmt)
    art = _persist_artifact(
        kind="molecule_grid" if len(mols) > 1 else "molecule_2d",
        filename=fname,
        data=data,
        mime=_MEDIA_TYPES[fmt],
        title=title or (f"2D Structure ({len(mols)} molecules)" if len(mols) > 1 else (labels[0] if labels else "2D Structure")),
        provenance={
            "renderer": "RDKit",
            "rdkit_version": rdBase.rdkitVersion,
            "highlight_smarts": highlight_smarts,
            "align_to_smarts": align_to_smarts,
        },
        extra={
            "width": width,
            "height": height,
            "rendered_count": len(mols),
            "smiles": valid_smiles,
            "invalid_rows": invalid_rows,
        },
    )
    return {
        "status": "ok",
        "artifact": art,
        "rendered_count": len(mols),
        "invalid_count": len(invalid_rows),
        "invalid_rows": invalid_rows,
        "notice": (
            f"Rendered {len(mols)} structure(s) locally with RDKit. "
            f"The image is displayed automatically in the UI at `{art['url']}` — "
            f"do NOT paste external PubChem/RCSB image URLs."
        ),
    }


# ---- 2. Headless Matplotlib Scientific Chart Renderer -----------------------
def _load_job_points(job_ids: Sequence[str]) -> List[Dict[str, Any]]:
    from .studio_api import get_job, result_public

    rows: List[Dict[str, Any]] = []
    for jid in list(dict.fromkeys(job_ids))[:6]:
        res = result_public(get_job(jid))
        for cand in res.get("candidates") or []:
            c = cand.get("computed") or {}
            dk = cand.get("docking") or {}
            rows.append({
                "label": f"{jid[:6]}#{cand.get('rank')}",
                "smiles": cand.get("smiles"),
                "mw": c.get("mw"),
                "logp": c.get("logp"),
                "qed": c.get("qed"),
                "sa": c.get("sa"),
                "mr": c.get("mr"),
                "similarity": cand.get("similarity"),
                "qvina": dk.get("qvina"),
                "smina": dk.get("smina"),
            })
    return rows


def plot_properties(
    *,
    kind: Literal["scatter", "bar", "histogram", "pareto", "radar"],
    title: str,
    points: Optional[Sequence[Dict[str, Any]]] = None,
    job_ids: Optional[Sequence[str]] = None,
    x_field: Optional[str] = None,
    y_field: Optional[str] = None,
    color_field: Optional[str] = None,
    label_field: str = "label",
    x_label: Optional[str] = None,
    y_label: Optional[str] = None,
    radar_fields: Optional[Sequence[str]] = None,
    higher_x_better: bool = False,
    higher_y_better: bool = True,
    fmt: Literal["png", "svg"] = "png",
) -> Dict[str, Any]:
    """Generate a publication-grade Matplotlib chart (PNG/SVG) saved as an owned artifact."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fmt = "svg" if str(fmt).lower() == "svg" else "png"
    rows: List[Dict[str, Any]] = list(points or [])
    if job_ids:
        rows.extend(_load_job_points(job_ids))
    if not rows:
        raise ValueError("绘图需要提供 points 数据或有效的 job_ids")
    rows = rows[:400]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
        "grid.color": "#e2e8f0",
        "grid.linestyle": "--",
        "grid.alpha": 0.8,
    })

    fig = None
    plotted_n = 0
    excluded_n = 0

    try:
        if kind in ("scatter", "pareto"):
            if not x_field or not y_field:
                raise ValueError(f"{kind} 图需要指定 x_field 与 y_field")
            xs, ys, cs, lbls = [], [], [], []
            for r in rows:
                xv, yv = r.get(x_field), r.get(y_field)
                if isinstance(xv, (int, float)) and isinstance(yv, (int, float)) and math.isfinite(xv) and math.isfinite(yv):
                    xs.append(float(xv))
                    ys.append(float(yv))
                    cv = r.get(color_field) if color_field else None
                    cs.append(float(cv) if isinstance(cv, (int, float)) and math.isfinite(cv) else None)
                    lbls.append(str(r.get(label_field) or ""))
                else:
                    excluded_n += 1
            if not xs:
                raise ValueError(f"在字段 ({x_field}, {y_field}) 上没有找到有效数值")
            plotted_n = len(xs)
            fig, ax = plt.subplots(figsize=(6.8, 4.6), dpi=180)
            has_color = bool(color_field and all(v is not None for v in cs))
            if has_color:
                sc = ax.scatter(xs, ys, c=cs, cmap="viridis", s=54, alpha=0.88, edgecolors="#ffffff", linewidths=0.7)
                cbar = fig.colorbar(sc, ax=ax, pad=0.02)
                cbar.set_label(color_field, fontsize=9)
            else:
                ax.scatter(xs, ys, color="#0284c7", s=54, alpha=0.88, edgecolors="#ffffff", linewidths=0.7)

            if kind == "pareto":
                # Compute non-dominated Pareto front
                sx = 1.0 if higher_x_better else -1.0
                sy = 1.0 if higher_y_better else -1.0
                front_idx = []
                for i in range(len(xs)):
                    dominated = False
                    for j in range(len(xs)):
                        if i == j:
                            continue
                        if sx * xs[j] >= sx * xs[i] and sy * ys[j] >= sy * ys[i] and (
                            sx * xs[j] > sx * xs[i] or sy * ys[j] > sy * ys[i]
                        ):
                            dominated = True
                            break
                    if not dominated:
                        front_idx.append(i)
                front_idx.sort(key=lambda i: xs[i])
                ax.plot(
                    [xs[i] for i in front_idx],
                    [ys[i] for i in front_idx],
                    color="#0f766e",
                    linewidth=1.8,
                    linestyle="-",
                    marker="o",
                    markersize=7,
                    label=f"Pareto front (n={len(front_idx)})",
                )
                ax.legend(frameon=False, fontsize=9)
                for i in front_idx[:10]:
                    if lbls[i]:
                        ax.annotate(lbls[i][:18], (xs[i], ys[i]), textcoords="offset points", xytext=(6, 5), fontsize=8, color="#0f172a")
            elif len(xs) <= 18:
                for i in range(len(xs)):
                    if lbls[i]:
                        ax.annotate(lbls[i][:18], (xs[i], ys[i]), textcoords="offset points", xytext=(5, 4), fontsize=8, color="#334155")

            ax.set_xlabel(x_label or x_field, fontsize=10, color="#1e293b")
            ax.set_ylabel(y_label or y_field, fontsize=10, color="#1e293b")
            ax.grid(True)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        elif kind == "bar":
            metric = y_field or x_field
            if not metric:
                raise ValueError("bar 图需要指定 y_field")
            items = []
            for idx, r in enumerate(rows):
                v = r.get(metric)
                if isinstance(v, (int, float)) and math.isfinite(v):
                    items.append((str(r.get(label_field) or f"#{idx + 1}")[:24], float(v)))
                else:
                    excluded_n += 1
            if not items:
                raise ValueError(f"字段 {metric} 没有有效数值")
            items = items[:24]
            plotted_n = len(items)
            fig, ax = plt.subplots(figsize=(7.0, max(3.8, 0.36 * len(items) + 1.4)), dpi=180)
            y_pos = np.arange(len(items))
            vals = [v for _, v in items]
            names = [k for k, _ in items]
            colors = ["#0f766e" if i == 0 else "#0284c7" for i in range(len(items))]
            bars = ax.barh(y_pos, vals, color=colors, alpha=0.88, height=0.62)
            ax.set_yticks(y_pos)
            ax.set_yticklabels(names, fontsize=9)
            ax.invert_yaxis()
            ax.set_xlabel(y_label or metric, fontsize=10, color="#1e293b")
            ax.grid(True, axis="x")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            for bar, v in zip(bars, vals):
                offset = 4 if v >= 0 else -4
                ha = "left" if v >= 0 else "right"
                ax.annotate(f"{v:.2f}", (v, bar.get_y() + bar.get_height() / 2), textcoords="offset points", xytext=(offset, 0), va="center", ha=ha, fontsize=8.5, color="#1e293b")

        elif kind == "histogram":
            metric = x_field or y_field
            if not metric:
                raise ValueError("histogram 图需要指定 x_field")
            vals = [float(r[metric]) for r in rows if isinstance(r.get(metric), (int, float)) and math.isfinite(r[metric])]
            excluded_n = len(rows) - len(vals)
            if not vals:
                raise ValueError(f"字段 {metric} 没有有效数值")
            plotted_n = len(vals)
            fig, ax = plt.subplots(figsize=(6.6, 4.3), dpi=180)
            bins = min(24, max(6, int(math.sqrt(len(vals)) * 1.5)))
            ax.hist(vals, bins=bins, color="#0284c7", alpha=0.82, edgecolor="#ffffff")
            mean_v = float(np.mean(vals))
            ax.axvline(mean_v, color="#e11d48", linestyle="--", linewidth=1.5, label=f"Mean = {mean_v:.2f}")
            ax.legend(frameon=False, fontsize=9)
            ax.set_xlabel(x_label or metric, fontsize=10)
            ax.set_ylabel(y_label or "Count", fontsize=10)
            ax.grid(True, axis="y")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        elif kind == "radar":
            fields = list(radar_fields or [])
            if len(fields) < 3:
                raise ValueError("radar 图至少需要 3 个数值字段 (radar_fields)")
            subset = rows[:6]
            # Normalize each axis [0, 1] across the displayed series for visual comparability
            mins, maxs = {}, {}
            for f in fields:
                vs = [float(r[f]) for r in subset if isinstance(r.get(f), (int, float)) and math.isfinite(r[f])]
                if not vs:
                    raise ValueError(f"radar 字段 {f} 缺少数值")
                mins[f], maxs[f] = min(vs), max(vs)
            angles = np.linspace(0, 2 * np.pi, len(fields), endpoint=False).tolist()
            angles += angles[:1]
            fig, ax = plt.subplots(figsize=(5.8, 5.4), dpi=180, subplot_kw=dict(polar=True))
            palette = ["#0284c7", "#0f766e", "#d97706", "#7c3aed", "#e11d48", "#475569"]
            for idx, r in enumerate(subset):
                norm_vals = []
                valid = True
                for f in fields:
                    v = r.get(f)
                    if not isinstance(v, (int, float)) or not math.isfinite(v):
                        valid = False
                        break
                    span = maxs[f] - mins[f]
                    norm_vals.append(0.5 if span < 1e-9 else 0.15 + 0.85 * (float(v) - mins[f]) / span)
                if not valid:
                    excluded_n += 1
                    continue
                plotted_n += 1
                norm_vals += norm_vals[:1]
                col = palette[idx % len(palette)]
                lbl = str(r.get(label_field) or f"#{idx + 1}")[:22]
                ax.plot(angles, norm_vals, color=col, linewidth=2.0, label=lbl)
                ax.fill(angles, norm_vals, color=col, alpha=0.12)
            ax.set_xticks(angles[:-1])
            ax.set_xticklabels(fields, fontsize=9.5)
            ax.set_yticks([0.25, 0.5, 0.75, 1.0])
            ax.set_yticklabels(["", "", "", "max"], fontsize=7.5, color="#64748b")
            ax.legend(loc="upper right", bbox_to_anchor=(1.28, 1.1), frameon=False, fontsize=8.5)
        else:
            raise ValueError(f"不支持的图表类型: {kind}")

        subtitle = f"n = {plotted_n}" + (f" (excluded {excluded_n} missing)" if excluded_n else "")
        fig.suptitle(title[:100], fontsize=12, fontweight="bold", color="#0f172a", y=0.98)
        fig.text(0.5, 0.925, subtitle, ha="center", fontsize=8.5, color="#64748b")
        fig.tight_layout(rect=[0, 0, 1, 0.90])

        buf = io.BytesIO()
        fig.savefig(buf, format=fmt, dpi=180, facecolor="#ffffff")
        data = buf.getvalue()
    finally:
        if fig is not None:
            plt.close(fig)

    fname = _safe_filename(title or f"chart_{kind}", fmt)
    art = _persist_artifact(
        kind=f"chart_{kind}",
        filename=fname,
        data=data,
        mime=_MEDIA_TYPES[fmt],
        title=title[:120],
        provenance={"renderer": "matplotlib", "kind": kind, "plotted_n": plotted_n, "excluded_n": excluded_n},
        extra={"plotted_n": plotted_n, "excluded_n": excluded_n},
    )
    return {
        "status": "ok",
        "artifact": art,
        "plotted_n": plotted_n,
        "excluded_n": excluded_n,
        "notice": f"Generated {kind} chart ({plotted_n} points) at `{art['url']}`. Displayed automatically inline.",
    }


# ---- 3. Downloadable Research Deliverable Exporter --------------------------
def _build_pdf_bytes(title: str, content: str, image_paths: Sequence[Tuple[str, Path]]) -> bytes:
    import textwrap
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from PIL import Image

    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        # Paginate clean monospace/prose text pages
        raw_lines: List[str] = []
        for para in (content or "").splitlines():
            if not para.strip():
                raw_lines.append("")
                continue
            wrapped = textwrap.wrap(para, width=92, replace_whitespace=False) or [para]
            raw_lines.extend(wrapped)

        lines_per_page = 46
        pages = [raw_lines[i:i + lines_per_page] for i in range(0, max(1, len(raw_lines)), lines_per_page)]
        for pno, chunk in enumerate(pages, 1):
            fig = plt.figure(figsize=(8.27, 11.69), dpi=150)  # A4
            fig.patch.set_facecolor("white")
            if pno == 1:
                fig.text(0.07, 0.94, title[:90], fontsize=15, fontweight="bold", color="#0f172a")
                fig.text(0.07, 0.915, f"CAGenesis Research Deliverable · Page {pno}/{len(pages) + len(image_paths)}", fontsize=8.5, color="#64748b")
                top_y = 0.885
            else:
                fig.text(0.07, 0.95, f"{title[:70]} · Page {pno}/{len(pages) + len(image_paths)}", fontsize=8.5, color="#64748b")
                top_y = 0.915
            body = "\n".join(chunk)
            fig.text(0.07, top_y, body, fontsize=9.2, family="DejaVu Sans", va="top", color="#1e293b", linespacing=1.42)
            pdf.savefig(fig)
            plt.close(fig)

        for fig_title, img_path in image_paths:
            try:
                im = Image.open(img_path).convert("RGB")
                fig, ax = plt.subplots(figsize=(8.27, 11.69), dpi=150)
                fig.patch.set_facecolor("white")
                ax.imshow(im)
                ax.axis("off")
                ax.set_title(fig_title[:90], fontsize=12, fontweight="bold", pad=12, color="#0f172a")
                fig.tight_layout(rect=[0.04, 0.06, 0.96, 0.94])
                pdf.savefig(fig)
                plt.close(fig)
            except Exception:
                continue
    return buf.getvalue()


def export_deliverable(
    *,
    kind: Literal["md", "html", "pdf", "csv", "tsv", "json", "sdf", "smi", "pymol"],
    filename: str,
    title: Optional[str] = None,
    content: Optional[str] = None,
    rows: Optional[Sequence[Dict[str, Any]]] = None,
    smiles: Optional[Sequence[str]] = None,
    labels: Optional[Sequence[str]] = None,
    properties: Optional[Sequence[Dict[str, Any]]] = None,
    embed_artifact_ids: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Create a real, downloadable research deliverable persisted as an owned artifact."""
    kind_l = str(kind).lower().strip()
    if kind_l not in ("md", "html", "pdf", "csv", "tsv", "json", "sdf", "smi", "pymol"):
        raise ValueError(f"不支持的导出格式: {kind}")

    doc_title = (title or Path(filename).stem or "CAGenesis Deliverable").strip()[:140]
    safe_name = _safe_filename(filename, kind_l)
    embedded_imgs: List[Tuple[str, Path]] = []
    for aid in (embed_artifact_ids or [])[:8]:
        meta, path = load_artifact_meta(aid)
        if meta.get("mime") == "image/png":
            embedded_imgs.append((meta.get("title") or meta["filename"], path))

    omitted_smiles: List[str] = []

    if kind_l in ("md", "pymol"):
        body = (content or "").strip()
        if not body:
            raise ValueError(f"导出 {kind_l} 需要提供 content 内容")
        if kind_l == "md" and embedded_imgs:
            body += "\n\n## Figures\n\n" + "\n".join(f"- **{t}** (`{p.name}`)" for t, p in embedded_imgs) + "\n"
        data = (body + "\n").encode("utf-8")

    elif kind_l == "html":
        body_text = (content or "").strip()
        if not body_text and not embedded_imgs:
            raise ValueError("导出 HTML 报告需要提供 content 或 embed_artifact_ids")
        img_blocks = []
        for fig_t, p in embedded_imgs:
            b64 = base64.b64encode(p.read_bytes()).decode("ascii")
            img_blocks.append(
                f'<figure><figcaption>{html.escape(fig_t)}</figcaption>'
                f'<img src="data:image/png;base64,{b64}" alt="{html.escape(fig_t)}"/></figure>'
            )
        escaped_body = html.escape(body_text).replace("\n", "<br/>\n")
        doc_html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>{html.escape(doc_title)}</title>
<style>
body{{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;max-width:920px;margin:32px auto;padding:0 20px;color:#0f172a;line-height:1.6}}
h1{{font-size:22px;border-bottom:1px solid #e2e8f0;padding-bottom:10px}}
.body{{white-space:pre-wrap;font-size:14px}}
figure{{margin:24px 0;padding:14px;border:1px solid #e2e8f0;border-radius:10px;background:#f8fafc}}
figcaption{{font-size:13px;font-weight:600;margin-bottom:10px;color:#334155}}
img{{max-width:100%;height:auto;border-radius:6px;background:#fff}}
footer{{margin-top:32px;font-size:12px;color:#64748b;border-top:1px solid #e2e8f0;padding-top:12px}}
</style></head><body>
<h1>{html.escape(doc_title)}</h1>
<div class="body">{escaped_body}</div>
{"".join(img_blocks)}
<footer>Generated by CAGenesis (powered by CAGenMol-2). Computational proxies are for research prioritization, not experimental activity.</footer>
</body></html>"""
        data = doc_html.encode("utf-8")

    elif kind_l == "pdf":
        body_text = (content or "").strip()
        if not body_text and not embedded_imgs:
            raise ValueError("导出 PDF 报告需要提供 content 或 embed_artifact_ids")
        data = _build_pdf_bytes(doc_title, body_text, embedded_imgs)

    elif kind_l in ("csv", "tsv"):
        if not rows:
            raise ValueError(f"导出 {kind_l} 需要提供 rows 表格数据")
        cols: List[str] = []
        for r in rows:
            for k in r.keys():
                if k not in cols:
                    cols.append(str(k))
        buf = io.StringIO()
        delim = "\t" if kind_l == "tsv" else ","
        w = csv.DictWriter(buf, fieldnames=cols, delimiter=delim, extrasaction="ignore")
        w.writeheader()
        for r in rows[:2000]:
            w.writerow({c: _safe_csv_cell(r.get(c)) for c in cols})
        prefix = "\ufeff" if kind_l == "csv" else ""
        data = (prefix + buf.getvalue()).encode("utf-8")

    elif kind_l == "json":
        payload = rows if rows is not None else (json.loads(content) if content else {})
        data = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")

    elif kind_l == "smi":
        if smiles:
            lines = []
            for idx, raw in enumerate(smiles[:500]):
                try:
                    smi = canonical(str(raw))
                except ValueError:
                    omitted_smiles.append(str(raw)[:80])
                    continue
                lbl = (labels[idx] if labels and idx < len(labels) and labels[idx] else f"Cmpd_{idx + 1}")
                lines.append(f"{smi}\t{lbl}")
            if not lines:
                raise ValueError("没有有效的 SMILES 可导出")
            data = ("\n".join(lines) + "\n").encode("utf-8")
        elif content:
            data = (content.strip() + "\n").encode("utf-8")
        else:
            raise ValueError("导出 .smi 需要提供 smiles 列表或 content")

    elif kind_l == "sdf":
        from rdkit import Chem
        if not smiles:
            raise ValueError("导出 3D SDF 需要提供 smiles 列表")
        blocks: List[str] = []
        for idx, raw in enumerate(smiles[:64]):
            try:
                smi = canonical(str(raw))
                sdf_txt = conformer(smi)
                mol = Chem.MolFromMolBlock(sdf_txt, removeHs=False)
                if mol is None:
                    raise ValueError("molblock parse failed")
            except Exception:
                omitted_smiles.append(str(raw)[:80])
                continue
            lbl = (labels[idx] if labels and idx < len(labels) and labels[idx] else f"Cmpd_{idx + 1}")
            mol.SetProp("_Name", str(lbl))
            mol.SetProp("SMILES", smi)
            mol.SetProp("COORD_PROVENANCE", "RDKit_ETKDGv3_computed_conformer_not_experimental_pose")
            d = descriptors(smi)
            for k in ("mw", "logp", "qed", "sa", "mr"):
                mol.SetProp(k.upper(), f"{d[k]:.3f}")
            if properties and idx < len(properties) and isinstance(properties[idx], dict):
                for pk, pv in properties[idx].items():
                    if pv is not None:
                        mol.SetProp(str(pk).upper()[:40], str(pv)[:200])
            out = io.StringIO()
            w = Chem.SDWriter(out)
            w.write(mol)
            w.close()
            blocks.append(out.getvalue())
        if not blocks:
            raise ValueError("所有分子的 3D 构象生成均失败，无法导出 SDF")
        data = "".join(blocks).encode("utf-8")
    else:
        raise ValueError(f"不支持的格式: {kind_l}")

    art = _persist_artifact(
        kind=f"deliverable_{kind_l}",
        filename=safe_name,
        data=data,
        mime=_MEDIA_TYPES[kind_l],
        title=doc_title,
        provenance={"format": kind_l, "embedded_figures": len(embedded_imgs), "omitted_count": len(omitted_smiles)},
        extra={"omitted_smiles": omitted_smiles[:12]},
    )
    return {
        "status": "ok",
        "artifact": art,
        "omitted_count": len(omitted_smiles),
        "notice": f"Deliverable saved as `{art['filename']}` ({art['bytes']} bytes). Download link: `{art['download_url']}`.",
    }
