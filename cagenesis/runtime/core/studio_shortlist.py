"""Persistent owner-scoped Lead Shortlist & SAR Comparison Workbench."""
from __future__ import annotations

from contextlib import contextmanager
import csv
import fcntl
import hashlib
import io
import json
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from .config import settings
from .studio_chem import canonical, conformer, descriptors, similarity

MAX_SHORTLIST_ITEMS = 64
VALID_TAGS = ("reference", "lead", "backup", "rejected")
_TAG_ORDER = {"reference": 0, "lead": 1, "backup": 2, "rejected": 3}


def _store_path(owner_id: str) -> Path:
    root = settings.paths.work_root / "shortlist"
    root.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256((owner_id or "local").encode("utf-8")).hexdigest()[:24]
    return root / f"{h}.json"


@contextmanager
def _owner_lock(owner_id: str):
    """Per-owner interprocess lock serializing read-modify-write shortlist transactions."""
    lock_path = _store_path(owner_id).with_suffix(".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as fh:
        try:
            lock_path.chmod(0o600)
        except OSError:
            pass
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _load_raw(owner_id: str) -> List[Dict[str, Any]]:
    p = _store_path(owner_id)
    if not p.is_file():
        return []
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"收藏夹存储文件读取失败或已损坏，为防止数据丢失已中止覆盖: {exc}") from exc
    if not isinstance(data, list):
        raise RuntimeError("收藏夹存储格式异常，为防止数据丢失已中止覆盖")
    return data


def _save_raw(owner_id: str, items: List[Dict[str, Any]]) -> None:
    p = _store_path(owner_id)
    tmp = p.with_suffix(f".{uuid.uuid4().hex[:6]}.tmp")
    try:
        tmp.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.chmod(0o600)
        os.replace(tmp, p)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _compute_rich_descriptors(smi: str) -> Dict[str, Any]:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        raise ValueError("无效的 SMILES")
    d = dict(descriptors(smi))
    tpsa = round(float(rdMolDescriptors.CalcTPSA(mol)), 1)
    hbd = int(rdMolDescriptors.CalcNumHBD(mol))
    hba = int(rdMolDescriptors.CalcNumHBA(mol))
    rot = int(rdMolDescriptors.CalcNumRotatableBonds(mol))
    fsp3 = round(float(rdMolDescriptors.CalcFractionCSP3(mol)), 3)
    rings = int(rdMolDescriptors.CalcNumRings(mol))
    ro5 = int(d["mw"] > 500) + int(d["logp"] > 5) + int(hbd > 5) + int(hba > 10)
    alerts: List[str] = []
    alert_status = "unavailable"
    try:
        import sys
        sys.path.insert(0, str(settings.paths.src_dir))
        from genmol.chem_filters import structural_filter
        alerts = list(structural_filter().check(smi).reasons)
        alert_status = "flagged" if alerts else "passed"
    except Exception:
        alerts = []
        alert_status = "unavailable"
    d.update(
        tpsa=tpsa,
        hbd=hbd,
        hba=hba,
        rotatable_bonds=rot,
        fsp3=fsp3,
        rings=rings,
        ro5_violations=ro5,
        structural_alerts=alerts,
        alert_screen_status=alert_status,
    )
    return d


def list_items(owner_id: str) -> List[Dict[str, Any]]:
    with _owner_lock(owner_id):
        items = _load_raw(owner_id)
    # Keep reference baseline ordering deterministic by creation time so editing a reference note never flips baseline.
    items.sort(key=lambda x: (
        _TAG_ORDER.get(x.get("tag", "lead"), 9),
        float(x.get("created_at", 0)) if x.get("tag") == "reference" else -float(x.get("updated_at", 0)),
        str(x.get("id", "")),
    ))
    return items


def _safe_local_url(val: Any) -> Optional[str]:
    if not isinstance(val, str):
        return None
    s = val.strip()
    if s.startswith(("/api/studio/", "/api/pocket/")) and ".." not in s and len(s) <= 240:
        return s
    return None


def _safe_csv_cell(val: Any) -> str:
    s = str(val or "")
    if s and s[0] in ("=", "+", "@", "\t", "\r"):
        return "'" + s
    return s


def upsert_item(owner_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    smi = canonical(str(payload.get("smiles") or ""))
    tag = str(payload.get("tag") or "lead")
    if tag not in VALID_TAGS:
        tag = "lead"
    label = str(payload.get("label") or "").strip()[:80]
    note = str(payload.get("note") or "").strip()[:500]
    computed = _compute_rich_descriptors(smi)
    safe_urls = {
        k: _safe_local_url(payload.get(k))
        for k in ("pose_url", "complex_url", "interactions_url", "pymol_url")
    }

    with _owner_lock(owner_id):
        items = _load_raw(owner_id)
        existing = next((x for x in items if x.get("smiles") == smi), None)
        now = round(time.time(), 1)
        if existing:
            if label:
                existing["label"] = label
            if note:
                existing["note"] = note
            if payload.get("tag") in VALID_TAGS:
                existing["tag"] = payload["tag"]
            existing["computed"] = computed

            # Atomically replace/clear ALL provenance & pose fields whenever pocket/job provenance changes
            # so Pocket A's pose/interactions can never mix with Pocket B's receptor/score.
            prov_changed = any(
                payload.get(f) is not None and payload.get(f) != existing.get(f)
                for f in ("pocket_id", "source_job_id", "source_rank")
            )
            has_new_pose_bundle = any(v is not None for v in safe_urls.values())
            if prov_changed:
                existing["source_job_id"] = payload.get("source_job_id")
                existing["source_rank"] = payload.get("source_rank")
                existing["pocket_id"] = payload.get("pocket_id")
                existing["pocket_key"] = payload.get("pocket_key")
                existing["docking"] = payload.get("docking") or {}
                existing["admet"] = payload.get("admet") or existing.get("admet") or {}
                existing["boltz2"] = payload.get("boltz2") or {}
                existing["confidence"] = payload.get("confidence")
                for k, v in safe_urls.items():
                    existing[k] = v
            else:
                for field in ("source_job_id", "source_rank", "pocket_id", "pocket_key", "docking", "admet", "boltz2", "confidence"):
                    if payload.get(field) is not None:
                        existing[field] = payload[field]
                if has_new_pose_bundle:
                    for k, v in safe_urls.items():
                        existing[k] = v
            existing["updated_at"] = now
            _save_raw(owner_id, items)
            return existing

        if len(items) >= MAX_SHORTLIST_ITEMS:
            raise ValueError(f"收藏夹最多保存 {MAX_SHORTLIST_ITEMS} 个分子，请先移除不需要的候选")

        item = {
            "id": uuid.uuid4().hex[:12],
            "smiles": smi,
            "label": label or computed.get("formula") or f"Cmpd-{len(items) + 1}",
            "tag": tag,
            "note": note,
            "computed": computed,
            "source_job_id": payload.get("source_job_id"),
            "source_rank": payload.get("source_rank"),
            "pocket_id": payload.get("pocket_id"),
            "pocket_key": payload.get("pocket_key"),
            **safe_urls,
            "docking": payload.get("docking") or {},
            "admet": payload.get("admet") or {},
            "boltz2": payload.get("boltz2") or {},
            "confidence": payload.get("confidence"),
            "created_at": now,
            "updated_at": now,
        }
        items.append(item)
        _save_raw(owner_id, items)
        return item


def update_item(
    owner_id: str,
    item_id: str,
    *,
    tag: Optional[str] = None,
    label: Optional[str] = None,
    note: Optional[str] = None,
) -> Dict[str, Any]:
    if not re.fullmatch(r"[a-f0-9]{12}", item_id):
        raise ValueError("收藏项编号无效")
    with _owner_lock(owner_id):
        items = _load_raw(owner_id)
        target = next((x for x in items if x.get("id") == item_id), None)
        if target is None:
            raise FileNotFoundError("收藏项不存在")
        if tag is not None:
            if tag not in VALID_TAGS:
                raise ValueError("无效标签")
            target["tag"] = tag
        if label is not None:
            target["label"] = label.strip()[:80] or target["label"]
        if note is not None:
            target["note"] = note.strip()[:500]
        target["updated_at"] = round(time.time(), 1)
        _save_raw(owner_id, items)
        return target


def delete_item(owner_id: str, item_id: str) -> bool:
    if not re.fullmatch(r"[a-f0-9]{12}", item_id):
        raise ValueError("收藏项编号无效")
    with _owner_lock(owner_id):
        items = _load_raw(owner_id)
        after = [x for x in items if x.get("id") != item_id]
        if len(after) == len(items):
            raise FileNotFoundError("收藏项不存在")
        _save_raw(owner_id, after)
        return True


def export_csv(owner_id: str) -> str:
    items = list_items(owner_id)
    ref_smi = next((x["smiles"] for x in items if x.get("tag") == "reference"), None)
    buf = io.StringIO()
    cols = [
        "label", "tag", "smiles", "formula", "mw", "logp", "qed", "sa", "mr",
        "tpsa", "hbd", "hba", "rotatable_bonds", "fsp3", "ro5_violations",
        "tanimoto_to_ref", "qvina", "smina", "hERG", "AMES", "DILI",
        "scaffold", "alert_screen_status", "structural_alerts", "pocket_key", "source_job_id", "note",
    ]
    w = csv.DictWriter(buf, fieldnames=cols)
    w.writeheader()
    for it in items:
        c = it.get("computed") or {}
        dk = it.get("docking") or {}
        ad = it.get("admet") or {}
        tani = round(float(similarity(it["smiles"], ref_smi)), 3) if ref_smi else ""
        w.writerow({
            "label": _safe_csv_cell(it.get("label", "")),
            "tag": it.get("tag", ""),
            "smiles": it.get("smiles", ""),
            "formula": c.get("formula", ""),
            "mw": round(c["mw"], 2) if c.get("mw") is not None else "",
            "logp": round(c["logp"], 2) if c.get("logp") is not None else "",
            "qed": round(c["qed"], 3) if c.get("qed") is not None else "",
            "sa": round(c["sa"], 2) if c.get("sa") is not None else "",
            "mr": round(c["mr"], 1) if c.get("mr") is not None else "",
            "tpsa": c.get("tpsa", ""),
            "hbd": c.get("hbd", ""),
            "hba": c.get("hba", ""),
            "rotatable_bonds": c.get("rotatable_bonds", ""),
            "fsp3": c.get("fsp3", ""),
            "ro5_violations": c.get("ro5_violations", ""),
            "tanimoto_to_ref": tani,
            "qvina": dk.get("qvina", ""),
            "smina": dk.get("smina", ""),
            "hERG": ad.get("hERG", ""),
            "AMES": ad.get("AMES", ""),
            "DILI": ad.get("DILI", ""),
            "scaffold": c.get("scaffold", ""),
            "alert_screen_status": c.get("alert_screen_status", "unavailable"),
            "structural_alerts": "; ".join(c.get("structural_alerts") or []),
            "pocket_key": it.get("pocket_key") or "",
            "source_job_id": it.get("source_job_id") or "",
            "note": _safe_csv_cell(it.get("note") or ""),
        })
    return "\ufeff" + buf.getvalue()


def export_sdf_with_report(owner_id: str) -> Tuple[str, List[str]]:
    """Export multi-molecule 3D SDF bundle and return (sdf_text, omitted_item_ids)."""
    items = list_items(owner_id)
    blocks: List[str] = []
    omitted: List[str] = []
    for it in items:
        try:
            sdf_text = conformer(it["smiles"])
            m = Chem.MolFromMolBlock(sdf_text, removeHs=False)
        except Exception:
            m = None
        if m is None:
            omitted.append(str(it.get("id") or it.get("label") or "?"))
            continue
        m.SetProp("_Name", str(it.get("label") or it["id"]))
        m.SetProp("TAG", str(it.get("tag") or "lead"))
        m.SetProp("SMILES", it["smiles"])
        c = it.get("computed") or {}
        for k in ("mw", "logp", "qed", "sa", "mr", "tpsa", "fsp3", "ro5_violations", "scaffold", "alert_screen_status"):
            if c.get(k) is not None:
                m.SetProp(k.upper(), str(c[k]))
        dk = it.get("docking") or {}
        if dk.get("qvina") is not None:
            m.SetProp("QVINA_KCAL_MOL", str(dk["qvina"]))
        if it.get("note"):
            m.SetProp("NOTE", str(it["note"]))
        buf = io.StringIO()
        w = Chem.SDWriter(buf)
        w.write(m)
        w.close()
        blocks.append(buf.getvalue())
    return "".join(blocks), omitted


def export_sdf(owner_id: str) -> str:
    """Export multi-molecule 3D SDF bundle with embedded SAR property tags."""
    sdf_text, omitted = export_sdf_with_report(owner_id)
    if omitted and not sdf_text:
        raise ValueError(f"3D 构象生成失败，未能导出任何分子（省略条目: {', '.join(omitted)}）")
    return sdf_text


def export_markdown(owner_id: str) -> str:
    items = list_items(owner_id)
    ref = next((x for x in items if x.get("tag") == "reference"), None)
    lines = [
        "# CAGenMol-2 × CAGenesis — Lead Shortlist & SAR Comparison",
        "",
        f"Total curated molecules: **{len(items)}**" + (f" · Reference baseline: **{ref['label']}**" if ref else ""),
        "",
        "| Label | Tag | MW | logP | QED | SA | TPSA | Fsp3 | QVina | Sim(Ref) | Alerts | Note |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for it in items:
        c = it.get("computed") or {}
        dk = it.get("docking") or {}
        tani = f"{similarity(it['smiles'], ref['smiles']):.2f}" if ref else "—"
        qv = f"{dk['qvina']:.2f}" if isinstance(dk.get("qvina"), (int, float)) else "—"
        status = c.get("alert_screen_status")
        alerts_list = c.get("structural_alerts") or []
        if status == "unavailable" or (status is None and not alerts_list):
            al = "Unavailable"
        elif alerts_list:
            al = ", ".join(alerts_list)
        else:
            al = "Clean"
        note = (it.get("note") or "").replace("|", "/")[:80]
        lines.append(
            f"| {it.get('label','')} | {it.get('tag','')} | {c.get('mw',0):.1f} | {c.get('logp',0):.2f} | "
            f"{c.get('qed',0):.2f} | {c.get('sa',0):.2f} | {c.get('tpsa',0):.1f} | {c.get('fsp3',0):.2f} | "
            f"{qv} | {tani} | {al} | {note} |"
        )
    lines += [
        "",
        "## Canonical SMILES",
        "",
    ]
    for it in items:
        lines.append(f"- **{it.get('label','')}** (`{it.get('tag','')}`): `{it['smiles']}`")
    lines += [
        "",
        "> *Disclaimer: All docking, ADMET, and model confidence values are computational proxies for prioritization and do not represent experimental activity or clinical safety.*",
        "",
    ]
    return "\n".join(lines)
