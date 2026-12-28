"""Autonomous structure-prep, RDKit analysis, and standalone docking tools for the Agent.

Every tool enforces strict workspace ownership (`visitors`), bounded inputs,
and truthful provenance (no invented SMILES, coordinates, or docking scores).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from . import auth, visitors
from .config import settings
from .pocket_prep import PocketPreparer
from .studio_chem import canonical, descriptors, similarity

_POCKET_SEMAPHORE = threading.BoundedSemaphore(2)


def list_owned_pockets() -> Dict[str, Any]:
    """List all 3D protein pockets prepared and owned by the current workspace."""
    prep = PocketPreparer()
    out: List[Dict[str, Any]] = []
    for path in sorted(prep.pockets_dir.glob("*.pkl"), key=lambda x: x.stat().st_mtime, reverse=True):
        if not re.fullmatch(r"[a-f0-9]{12}", path.stem):
            continue
        if not visitors.allowed("pockets", path.stem):
            continue
        try:
            r = prep.load(path.stem)
            if not Path(r["receptor_pdb"]).is_file():
                continue
            out.append({
                "pocket_id": path.stem,
                "key": r.get("key"),
                "ligand_resname": r.get("ligand_resname"),
                "ligand_chain": r.get("ligand_chain"),
                "ligand_resseq": r.get("ligand_resseq"),
                "ligand_smiles": r.get("ligand_smiles"),
                "site_residues": r.get("site_residues"),
                "center": [round(float(v), 2) for v in (r.get("ligand_center") or [])],
                "box_size": [round(float(v), 1) for v in (r.get("box_size") or [])],
                "cutoff": float(r["cutoff"]) if r.get("cutoff") is not None else None,
                "n_pocket_atoms": len(r.get("pocket_atoms_h") or []),
                "receptor_pdb_url": f"/api/pocket/{path.stem}/receptor",
            })
        except (ValueError, KeyError, OSError):
            continue
        if len(out) >= 24:
            break
    return {"count": len(out), "pockets": out}


def prepare_pocket(
    *,
    pdb_id: Optional[str] = None,
    uniprot_id: Optional[str] = None,
    lig_resname: Optional[str] = None,
    lig_chain: Optional[str] = None,
    lig_resseq: Optional[str] = None,
    site_residues: Optional[Sequence[str]] = None,
    center: Optional[Sequence[float]] = None,
    box_size: float = 20.0,
    cutoff: float = 10.0,
) -> Dict[str, Any]:
    """Autonomously fetch, carve, and DrugCLIP-encode a 3D protein pocket in the current workspace."""
    from .capacity import snapshot
    state = snapshot(for_start=True)
    if not state.get("ready"):
        raise ValueError(f"计算资源暂不可用，无法编码口袋：{state.get('reason') or '请稍后重试'}")
    min_disk = max(1, int(os.environ.get("CAGEN_DISK_MIN_FREE_GIB", "20")))
    if shutil.disk_usage(settings.paths.work_root).free < min_disk * 1024**3:
        raise ValueError(f"工作目录剩余空间不足 {min_disk} GiB，暂停准备新口袋")

    if not pdb_id and not uniprot_id:
        raise ValueError("prepare_pocket 需要提供 4 位 pdb_id（推荐共晶结构）或 AlphaFold uniprot_id")

    # Reuse an owned pocket ONLY when every preparation-defining parameter strictly matches.
    target_key = pdb_id.upper() if pdb_id else f"AF-{uniprot_id.upper()}"
    if not center and not site_residues:
        req_lig = lig_resname.strip().upper() if lig_resname else None
        req_chain = lig_chain.strip().upper() if lig_chain else None
        req_resseq = str(lig_resseq).strip() if lig_resseq is not None and str(lig_resseq).strip() else None
        req_box = round(float(box_size), 1)
        req_cut = float(cutoff)
        for existing in list_owned_pockets()["pockets"]:
            if existing["key"] != target_key:
                continue
            if existing.get("site_residues"):
                continue
            ex_lig = (existing.get("ligand_resname") or "").upper()
            ex_chain = (existing.get("ligand_chain") or "").upper()
            ex_resseq = str(existing.get("ligand_resseq") or "").strip()
            ex_box = existing.get("box_size") or []
            ex_cut = existing.get("cutoff")
            if req_lig and ex_lig != req_lig:
                continue
            if req_chain and ex_chain != req_chain:
                continue
            if req_resseq and ex_resseq != req_resseq:
                continue
            if len(ex_box) != 3 or any(abs(float(b) - req_box) > 0.05 for b in ex_box):
                continue
            if ex_cut is None or abs(float(ex_cut) - req_cut) > 0.05:
                continue
            return {
                "status": "ok",
                "reused": True,
                **existing,
                "notice": f"Reused existing prepared pocket {existing['pocket_id']} ({existing['key']}, ligand={existing.get('ligand_resname')}, chain={existing.get('ligand_chain') or '?'}, resseq={existing.get('ligand_resseq') or '?'}). Pass pocket_id='{existing['pocket_id']}' to run_cagenmol, dock_candidates, or run_boltz2_validation.",
            }

    if not _POCKET_SEMAPHORE.acquire(blocking=False):
        raise ValueError("口袋准备服务繁忙，请稍后重试")
    try:
        if auth.ENABLED:
            auth.consume(visitors.owner(), "pocket")
        prep = PocketPreparer()
        if uniprot_id and not pdb_id:
            if not center and not site_residues:
                raise ValueError(
                    "AlphaFold 预测结构没有共晶配体；准备 AlphaFold 口袋必须提供 site_residues（例如 ['A:12','A:61','A:68']）或手动 center 坐标。"
                )
            mode = "alphafold"
        elif center is not None:
            mode = "manual_box"
        else:
            mode = "pdb_id"

        out = prep.prepare(
            mode,
            pdb_id=pdb_id.upper() if pdb_id else None,
            uniprot_id=uniprot_id.upper() if uniprot_id else None,
            lig_resname=lig_resname,
            lig_chain=lig_chain,
            lig_resseq=lig_resseq,
            center=center,
            site_residues=site_residues,
            box_size=box_size,
            cutoff=cutoff,
        )
        pocket_id = out["pocket_id"]
        rec = out["record"]
        visitors.claim("pockets", pocket_id)
        avail_ligs = [
            {
                "resname": c["resname"],
                "chain": c["chain"],
                "resseq": c["resseq"],
                "n_heavy": c["n_heavy"],
                "is_cofactor": bool(c.get("is_cofactor")),
            }
            for c in (out.get("candidates") or [])[:8]
        ]
        ref_desc = None
        if rec.get("ligand_smiles"):
            try:
                ref_desc = descriptors(rec["ligand_smiles"])
            except Exception:
                ref_desc = None
        return {
            "status": "ok",
            "reused": False,
            "pocket_id": pocket_id,
            "key": rec["key"],
            "ligand_resname": rec.get("ligand_resname"),
            "ligand_chain": rec.get("ligand_chain"),
            "ligand_resseq": rec.get("ligand_resseq"),
            "match_basis": rec.get("match_basis"),
            "ligand_smiles": rec.get("ligand_smiles"),
            "ligand_descriptors": ref_desc,
            "site_residues": out.get("matched_residues") or None,
            "center": [round(float(v), 2) for v in rec["ligand_center"]],
            "box_size": [round(float(v), 1) for v in rec["box_size"]],
            "n_pocket_atoms": out["n_pocket_atoms"],
            "available_ligands": avail_ligs,
            "receptor_pdb_url": f"/api/pocket/{pocket_id}/receptor",
            "reference_ligand_url": f"/api/studio/pockets/{pocket_id}/reference-ligand" if rec.get("ligand_pdb") else None,
            "interactions_url": f"/api/studio/pockets/{pocket_id}/interactions" if rec.get("ligand_pdb") else None,
            "pymol_url": f"/api/studio/pockets/{pocket_id}/pymol.pml" if rec.get("ligand_pdb") else None,
            "notice": (
                f"Pocket {pocket_id} ({rec['key']}, ligand={rec.get('ligand_resname') or 'site/center'}, "
                f"{out['n_pocket_atoms']} atoms) is encoded and ready. Pass pocket_id='{pocket_id}' to "
                f"run_cagenmol(task='pocket'/'joint'/'cp_llr_edit'/'scaffold_hop'/'adafo'), dock_candidates, or run_boltz2_validation."
            ),
        }
    finally:
        _POCKET_SEMAPHORE.release()


def analyze_molecules(
    *,
    smiles: Sequence[str],
    reference_smiles: Optional[str] = None,
    smarts_queries: Sequence[str] = (),
) -> Dict[str, Any]:
    """Fast local RDKit medicinal-chemistry analysis (descriptors, scaffolds, alerts, Tanimoto, SMARTS)."""
    if not 1 <= len(smiles) <= 32:
        raise ValueError("每次分析 1–32 条 SMILES")
    ref_smi = canonical(reference_smiles) if reference_smiles else None
    compiled_smarts = []
    for q in smarts_queries:
        patt = Chem.MolFromSmarts(q)
        if patt is None:
            raise ValueError(f"无效的 SMARTS 表达式: {q}")
        compiled_smarts.append((q, patt))

    mol_filter = None
    try:
        sys.path.insert(0, str(settings.paths.src_dir))
        from genmol.chem_filters import structural_filter
        mol_filter = structural_filter()
    except Exception:
        mol_filter = None

    rows: List[Dict[str, Any]] = []
    scaffolds = set()
    for idx, raw in enumerate(smiles, 1):
        try:
            smi = canonical(raw)
            mol = Chem.MolFromSmiles(smi)
        except ValueError as exc:
            rows.append({"index": idx, "input": raw, "valid": False, "error": str(exc)})
            continue
        d = dict(descriptors(smi))
        tpsa = round(float(rdMolDescriptors.CalcTPSA(mol)), 1)
        hbd = int(rdMolDescriptors.CalcNumHBD(mol))
        hba = int(rdMolDescriptors.CalcNumHBA(mol))
        rot = int(rdMolDescriptors.CalcNumRotatableBonds(mol))
        fsp3 = round(float(rdMolDescriptors.CalcFractionCSP3(mol)), 3)
        rings = int(rdMolDescriptors.CalcNumRings(mol))
        arom = int(rdMolDescriptors.CalcNumAromaticRings(mol))
        charge = int(Chem.GetFormalCharge(mol))
        ro5_viol = int(d["mw"] > 500) + int(d["logp"] > 5) + int(hbd > 5) + int(hba > 10)
        alerts: List[str] = []
        alert_status = "unavailable"
        if mol_filter is not None:
            try:
                alerts = list(mol_filter.check(smi).reasons)
                alert_status = "flagged" if alerts else "passed"
            except Exception:
                alerts = []
                alert_status = "unavailable"
        if d.get("scaffold"):
            scaffolds.add(d["scaffold"])
        entry: Dict[str, Any] = {
            "index": idx,
            "valid": True,
            "smiles": smi,
            "formula": d["formula"],
            "scaffold": d["scaffold"],
            "qed": round(float(d["qed"]), 3),
            "sa": round(float(d["sa"]), 2),
            "logp": round(float(d["logp"]), 2),
            "mw": round(float(d["mw"]), 1),
            "mr": round(float(d["mr"]), 1),
            "tpsa": tpsa,
            "hbd": hbd,
            "hba": hba,
            "rotatable_bonds": rot,
            "fsp3": fsp3,
            "rings": rings,
            "aromatic_rings": arom,
            "formal_charge": charge,
            "ro5_violations": ro5_viol,
            "structural_alerts": alerts,
            "alert_screen_status": alert_status,
        }
        if ref_smi:
            entry["tanimoto_to_ref"] = round(float(similarity(smi, ref_smi)), 3)
        if compiled_smarts:
            entry["smarts_matches"] = {q: bool(mol.HasSubstructMatch(p, useChirality=True)) for q, p in compiled_smarts}
        rows.append(entry)

    return {
        "count": len(rows),
        "valid_count": sum(1 for r in rows if r.get("valid")),
        "unique_scaffolds": len(scaffolds),
        "reference_smiles": ref_smi,
        "results": rows,
    }


def dock_candidates(
    *,
    pocket_id: str,
    job_ids: Sequence[str] = (),
    smiles: Sequence[str] = (),
    mode: str = "fast",
    max_candidates: int = 12,
    cancel=None,
) -> Dict[str, Any]:
    """Dock owned generated candidates or reference SMILES into a prepared pocket via QVina/Smina/GNINA."""
    visitors.require("pockets", pocket_id)
    record = PocketPreparer().load(pocket_id)
    import sys
    has_obabel = bool(shutil.which("obabel") or (Path(sys.executable).parent / "obabel").is_file())
    if not settings.paths.qvina.is_file() or not has_obabel:
        raise ValueError("对接需要 QVina 和 Open Babel；当前环境未找到二进制文件")
    if mode == "full" and not settings.paths.smina.is_file():
        raise ValueError("完整共识对接需要 Smina")
    if cancel is not None and cancel.is_set():
        raise RuntimeError("对接任务已取消")

    from .studio_api import get_job, result_public
    collected: Dict[str, List[Dict[str, Any]]] = {}
    for jid in job_ids:
        res = result_public(get_job(jid))
        for row in res.get("candidates", []):
            smi = canonical(row["smiles"])
            collected.setdefault(smi, []).append({"job_id": jid, "rank": row["rank"]})
            if len(collected) >= max_candidates:
                break
        if len(collected) >= max_candidates:
            break
    for raw in smiles:
        if len(collected) >= max_candidates:
            break
        smi = canonical(raw)
        collected.setdefault(smi, []).append({"kind": "provided_input"})
    if not collected:
        raise ValueError("请提供至少 1 个来源任务 job_ids 或参考分子 smiles 进行对接")

    ident = uuid.uuid4().hex[:12]
    dest = settings.paths.work_root / "docking" / ident
    dest.mkdir(parents=True, exist_ok=True)
    visitors.claim("docking", ident)

    from .docking import DockingEngine
    from .binding_interactions import analyze_docked_pose
    started = time.monotonic()
    engine = DockingEngine(n_procs=4)
    smi_list = list(collected.keys())
    raw_rows = engine.dock(smi_list, record, str(dest), mode=mode, exhaustiveness=8)
    raw_rows.sort(key=lambda x: x["qvina"] if x.get("qvina") is not None else 999.0)
    engine.export_poses(raw_rows, record, str(dest))

    persisted_rows = []
    public_rows = []
    for idx, r in enumerate(raw_rows):
        smi = r["smiles"]
        pose_path = r.get("pose_sdf")
        comp_path = r.get("complex_pdb")
        has_pose = bool(pose_path and os.path.isfile(pose_path))
        has_comp = bool(comp_path and os.path.isfile(comp_path))
        inter_summary = None
        key_residues: List[str] = []
        if has_pose:
            try:
                analysis = analyze_docked_pose(record["receptor_pdb"], pose_path)
                inter_summary = analysis.get("summary")
                key_residues = [
                    pr["label"]
                    for pr in (analysis.get("pocket_residues") or [])
                    if pr.get("interactions")
                ][:8]
            except Exception:
                pass
        row_pub = {
            "index": idx,
            "smiles": smi,
            "sources": collected.get(smi, []),
            "qvina": round(r["qvina"], 2) if r.get("qvina") is not None else None,
            "smina": round(r["smina"], 2) if r.get("smina") is not None else None,
            "gnina_cnnscore": round(r["gnina_cnnscore"], 3) if r.get("gnina_cnnscore") is not None else None,
            "gnina_cnnaffinity": round(r["gnina_cnnaffinity"], 2) if r.get("gnina_cnnaffinity") is not None else None,
            "n_hbonds": (inter_summary or {}).get("hbond", r.get("n_hbonds")),
            "interaction_summary": inter_summary,
            "key_residues": key_residues,
            "qed": round(r["qed"], 3) if r.get("qed") is not None else None,
            "sa": round(r["sa"], 2) if r.get("sa") is not None else None,
            "tanimoto_to_ref": round(r["tanimoto_to_ref"], 3) if r.get("tanimoto_to_ref") is not None else None,
            "pose_url": f"/api/studio/docking/{ident}/pose/{idx}" if has_pose else None,
            "complex_url": f"/api/studio/docking/{ident}/complex/{idx}" if has_comp else None,
            "interactions_url": f"/api/studio/docking/{ident}/interactions/{idx}" if has_pose else None,
            "pymol_url": f"/api/studio/docking/{ident}/pymol/{idx}.pml" if has_pose else None,
        }
        public_rows.append(row_pub)
        persisted_rows.append({**row_pub, "_pose": pose_path if has_pose else None, "_complex": comp_path if has_comp else None})

    payload = {
        "status": "ok",
        "docking_id": ident,
        "pocket_id": pocket_id,
        "pocket_key": record.get("key"),
        "mode": mode,
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "results": public_rows,
        "caveat": "QuickVina/Smina/GNINA scores are computational docking proxies, not experimental binding affinity.",
    }
    (dest / "result.json").write_text(
        json.dumps({**payload, "results": persisted_rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return payload


def list_owned_jobs(limit: int = 16) -> Dict[str, Any]:
    """List recent owned CAGenMol jobs in the current workspace."""
    from .jobs import job_manager
    rows = []
    for j in job_manager.list():
        if not j.request or "task" not in j.request or not visitors.owns(j.owner_id):
            continue
        rows.append({
            "job_id": j.job_id,
            "task": j.request.get("task"),
            "status": j.status.value,
            "count": len((j.result or {}).get("candidates", [])),
            "pocket_id": j.request.get("pocket_id"),
            "created_at": round(float(j.created_at), 1),
        })
        if len(rows) >= max(1, min(32, int(limit))):
            break
    return {"count": len(rows), "jobs": rows}


def read_artifact(*, kind: str, ident: str, offset: int = 0, limit: int = 12) -> Dict[str, Any]:
    """Rehydrate bounded paginated slices of an owned job or ADMET/Boltz artifact after compaction."""
    if not re.fullmatch(r"[a-f0-9]{12}", ident):
        raise ValueError("artifact 编号无效")
    limit = max(1, min(24, int(limit)))
    offset = max(0, int(offset))
    if kind == "job":
        from .studio_api import get_job, result_public
        res = result_public(get_job(ident))
        cands = res.get("candidates") or []
        page = [
            {
                "rank": c.get("rank"),
                "smiles": c.get("smiles"),
                "computed": c.get("computed"),
                "core_preserved": c.get("core_preserved"),
                "novel_scaffold": c.get("novel_scaffold"),
                "similarity": c.get("similarity"),
                "docking": c.get("docking"),
            }
            for c in cands[offset:offset + limit]
        ]
        return {
            "kind": "job",
            "id": ident,
            "task": res.get("task"),
            "total": len(cands),
            "offset": offset,
            "next_offset": offset + len(page) if offset + len(page) < len(cands) else None,
            "rows": page,
        }
    if kind in ("admet", "boltz2"):
        import json
        visitors.require(kind, ident)
        path = settings.paths.work_root / kind / ident / "result.json"
        if not path.is_file():
            raise ValueError("未找到该预测产物")
        data = json.loads(path.read_text())
        rows = data.get("results") or []
        page = rows[offset:offset + limit]
        return {
            "kind": kind,
            "id": ident,
            "status": data.get("status"),
            "total": len(rows),
            "offset": offset,
            "next_offset": offset + len(page) if offset + len(page) < len(rows) else None,
            "rows": page,
        }
    raise ValueError("支持的 artifact kind 仅限 job / admet / boltz2")


def compare_selectivity(
    *,
    primary_pocket_id: str,
    offtarget_pocket_id: str,
    job_ids: Sequence[str] = (),
    smiles: Sequence[str] = (),
    mode: str = "fast",
    max_candidates: int = 8,
    cancel=None,
) -> Dict[str, Any]:
    """Dock the same candidate set into a primary target pocket vs an off-target/WT pocket and compute ΔΔG & differential residue contacts."""
    if primary_pocket_id == offtarget_pocket_id:
        raise ValueError("主靶点口袋与对照/脱靶口袋不能相同，请提供两个不同的 pocket_id（例如突变型 vs 野生型）")
    visitors.require("pockets", primary_pocket_id)
    visitors.require("pockets", offtarget_pocket_id)
    prep = PocketPreparer()
    rec_primary = prep.load(primary_pocket_id)
    rec_off = prep.load(offtarget_pocket_id)

    has_obabel = bool(shutil.which("obabel") or (Path(sys.executable).parent / "obabel").is_file())
    if not settings.paths.qvina.is_file() or not has_obabel:
        raise ValueError("选择性对接需要 QVina 和 Open Babel；当前环境未找到二进制文件")
    if mode == "full" and not settings.paths.smina.is_file():
        raise ValueError("完整共识对接需要 Smina")
    if cancel is not None and cancel.is_set():
        raise RuntimeError("选择性对接任务已取消")

    from .studio_api import get_job, result_public
    cap = max(1, min(8, int(max_candidates)))
    collected: Dict[str, List[Dict[str, Any]]] = {}
    for jid in job_ids:
        res = result_public(get_job(jid))
        for row in res.get("candidates", []):
            smi = canonical(row["smiles"])
            collected.setdefault(smi, []).append({"job_id": jid, "rank": row["rank"]})
            if len(collected) >= cap:
                break
        if len(collected) >= cap:
            break
    for raw in smiles:
        if len(collected) >= cap:
            break
        smi = canonical(raw)
        collected.setdefault(smi, []).append({"kind": "provided_input"})
    if not collected:
        raise ValueError("请提供至少 1 个来源任务 job_ids 或分子 smiles 执行双口袋选择性对比")

    ident = uuid.uuid4().hex[:12]
    dest = settings.paths.work_root / "selectivity" / ident
    prim_dir = dest / "primary"
    off_dir = dest / "offtarget"
    prim_dir.mkdir(parents=True, exist_ok=True)
    off_dir.mkdir(parents=True, exist_ok=True)
    visitors.claim("selectivity", ident)

    from .docking import DockingEngine
    from .binding_interactions import analyze_docked_pose
    started = time.monotonic()
    engine = DockingEngine(n_procs=4)
    smi_list = list(collected.keys())

    raw_prim = engine.dock(smi_list, rec_primary, str(prim_dir), mode=mode, exhaustiveness=8)
    engine.export_poses(raw_prim, rec_primary, str(prim_dir))
    if cancel is not None and cancel.is_set():
        raise RuntimeError("选择性对接任务已取消")
    raw_off = engine.dock(smi_list, rec_off, str(off_dir), mode=mode, exhaustiveness=8)
    engine.export_poses(raw_off, rec_off, str(off_dir))

    persisted_rows = []
    public_rows = []
    for idx, (rp, ro) in enumerate(zip(raw_prim, raw_off)):
        smi = rp["smiles"]
        pq = round(rp["qvina"], 2) if rp.get("qvina") is not None else None
        oq = round(ro["qvina"], 2) if ro.get("qvina") is not None else None
        ddg = round(pq - oq, 2) if (pq is not None and oq is not None) else None

        p_pose, p_comp = rp.get("pose_sdf"), rp.get("complex_pdb")
        o_pose, o_comp = ro.get("pose_sdf"), ro.get("complex_pdb")
        has_p = bool(p_pose and os.path.isfile(p_pose))
        has_o = bool(o_pose and os.path.isfile(o_pose))

        p_res_labels: Optional[List[str]] = None
        o_res_labels: Optional[List[str]] = None
        if has_p:
            try:
                ap = analyze_docked_pose(rec_primary["receptor_pdb"], p_pose)
                p_res_labels = [x["label"] for x in ap.get("pocket_residues") or [] if x.get("interactions")]
            except Exception:
                p_res_labels = None
        if has_o:
            try:
                ao = analyze_docked_pose(rec_off["receptor_pdb"], o_pose)
                o_res_labels = [x["label"] for x in ao.get("pocket_residues") or [] if x.get("interactions")]
            except Exception:
                o_res_labels = None
        both_analyzed = (p_res_labels is not None and o_res_labels is not None)
        p_set = set(p_res_labels) if p_res_labels is not None else set()
        o_set = set(o_res_labels) if o_res_labels is not None else set()
        row_pub = {
            "index": idx,
            "smiles": smi,
            "sources": collected.get(smi, []),
            "primary_qvina": pq,
            "offtarget_qvina": oq,
            "delta_ddg": ddg,
            "favors_primary": bool(ddg is not None and ddg <= -0.5),
            "differential_contacts_available": both_analyzed,
            "primary_key_residues": p_res_labels[:6] if p_res_labels is not None else None,
            "offtarget_key_residues": o_res_labels[:6] if o_res_labels is not None else None,
            "primary_only_residues": sorted(p_set - o_set)[:6] if both_analyzed else None,
            "offtarget_only_residues": sorted(o_set - p_set)[:6] if both_analyzed else None,
            "primary_pose_url": f"/api/studio/selectivity/{ident}/primary/pose/{idx}" if has_p else None,
            "primary_complex_url": f"/api/studio/selectivity/{ident}/primary/complex/{idx}" if (p_comp and os.path.isfile(p_comp)) else None,
            "primary_interactions_url": f"/api/studio/selectivity/{ident}/primary/interactions/{idx}" if has_p else None,
            "primary_pymol_url": f"/api/studio/selectivity/{ident}/primary/pymol/{idx}.pml" if has_p else None,
            "offtarget_pose_url": f"/api/studio/selectivity/{ident}/offtarget/pose/{idx}" if has_o else None,
            "offtarget_complex_url": f"/api/studio/selectivity/{ident}/offtarget/complex/{idx}" if (o_comp and os.path.isfile(o_comp)) else None,
            "offtarget_interactions_url": f"/api/studio/selectivity/{ident}/offtarget/interactions/{idx}" if has_o else None,
            "offtarget_pymol_url": f"/api/studio/selectivity/{ident}/offtarget/pymol/{idx}.pml" if has_o else None,
        }
        public_rows.append(row_pub)
        persisted_rows.append({
            **row_pub,
            "_primary_pose": p_pose if has_p else None,
            "_primary_complex": p_comp if (p_comp and os.path.isfile(p_comp)) else None,
            "_offtarget_pose": o_pose if has_o else None,
            "_offtarget_complex": o_comp if (o_comp and os.path.isfile(o_comp)) else None,
        })

    public_rows.sort(key=lambda x: x["delta_ddg"] if x["delta_ddg"] is not None else 999.0)
    payload = {
        "status": "ok",
        "selectivity_id": ident,
        "primary_pocket_id": primary_pocket_id,
        "primary_key": rec_primary.get("key"),
        "offtarget_pocket_id": offtarget_pocket_id,
        "offtarget_key": rec_off.get("key"),
        "mode": mode,
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "results": public_rows,
        "caveat": "Rigid-receptor QuickVina ΔΔG (= E_primary − E_offtarget; negative favors primary target) is a computational selectivity proxy, not biochemical selectivity. Differential residue labels compare PDB residue identifiers directly and require matching sequence numbering across structures.",
    }
    (dest / "result.json").write_text(
        json.dumps({**payload, "results": persisted_rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return payload


def _clean_brics_fragment(frag_smi: str) -> Optional[str]:
    """Replace BRICS attachment dummy atoms ([n*]) with H to obtain plausible synthon/building-block SMILES."""
    try:
        cleaned = re.sub(r"\[\d+\*\]", "[H]", frag_smi)
        mol = Chem.MolFromSmiles(cleaned)
        if mol is None:
            return None
        mol = Chem.RemoveHs(mol)
        if mol.GetNumHeavyAtoms() < 4:
            return None
        return Chem.MolToSmiles(mol, canonical=True)
    except Exception:
        return None


def assess_synthesizability_local(smiles_list: Sequence[str]) -> List[Dict[str, Any]]:
    """Compute honest local synthetic complexity & BRICS retrosynthetic disconnections."""
    from rdkit.Chem import BRICS, GraphDescriptors

    rows: List[Dict[str, Any]] = []
    for raw in smiles_list[:12]:
        try:
            smi = canonical(raw)
            mol = Chem.MolFromSmiles(smi)
        except Exception:
            rows.append({"smiles": str(raw), "valid": False})
            continue
        if mol is None:
            rows.append({"smiles": str(raw), "valid": False})
            continue
        d = descriptors(smi)
        sa = round(float(d["sa"]), 2)
        chiral_all = Chem.FindMolChiralCenters(mol, includeUnassigned=True)
        n_chiral = len(chiral_all)
        n_unassigned_chiral = sum(1 for _, c in chiral_all if c == "?")
        n_spiro = int(rdMolDescriptors.CalcNumSpiroAtoms(mol))
        n_bridgehead = int(rdMolDescriptors.CalcNumBridgeheadAtoms(mol))
        ring_sizes = [len(r) for r in mol.GetRingInfo().AtomRings()]
        max_ring = max(ring_sizes) if ring_sizes else 0
        is_macrocycle = max_ring >= 12
        bertz = round(float(GraphDescriptors.BertzCT(mol)), 1)

        brics_bonds = list(BRICS.FindBRICSBonds(mol))
        raw_frags = sorted(BRICS.BRICSDecompose(mol, minFragmentSize=3))
        building_blocks = []
        seen_bb = set()
        for f in raw_frags:
            bb = _clean_brics_fragment(f)
            if bb and bb not in seen_bb:
                seen_bb.add(bb)
                building_blocks.append({"brics_synthon": f, "building_block_smiles": bb})

        flags: List[str] = []
        if n_bridgehead >= 2:
            flags.append(f"{n_bridgehead} bridgehead atoms (bridged/cage ring system)")
        if n_spiro >= 1:
            flags.append(f"{n_spiro} spiro center(s)")
        if is_macrocycle:
            flags.append(f"macrocycle (max ring size {max_ring})")
        if n_chiral >= 3:
            flags.append(f"{n_chiral} stereocenters (asymmetric synthesis / chiral resolution needed)")
        if n_unassigned_chiral > 0:
            flags.append(f"{n_unassigned_chiral} undefined stereocenter(s)")
        if sa >= 4.5:
            flags.append(f"high Ertl SA score ({sa})")
        if not brics_bonds and mol.GetNumHeavyAtoms() > 14:
            flags.append("no standard BRICS disconnection bonds (fused/custom ring synthesis)")

        tier = "easy" if sa <= 3.0 and not flags else "moderate" if sa <= 4.5 and n_bridgehead < 2 and not is_macrocycle else "challenging"
        rows.append({
            "smiles": smi,
            "valid": True,
            "sa": sa,
            "complexity_tier": tier,
            "chiral_centers": n_chiral,
            "undefined_chiral_centers": n_unassigned_chiral,
            "spiro_atoms": n_spiro,
            "bridgehead_atoms": n_bridgehead,
            "macrocycle": is_macrocycle,
            "bertz_ct": bertz,
            "n_brics_disconnections": len(brics_bonds),
            "building_blocks": building_blocks[:8],
            "difficulty_flags": flags,
        })
    return rows


async def assess_synthesizability(
    *,
    smiles: Sequence[str] = (),
    job_ids: Sequence[str] = (),
    check_vendors: bool = True,
) -> Dict[str, Any]:
    """Assess synthetic feasibility via RDKit BRICS disconnections + optional PubChem commercial vendor checks."""
    import asyncio
    from .studio_api import get_job, result_public
    from .agent_research import PUBCHEM, PUBCHEM_VIEW, fetch

    collected: List[str] = []
    seen = set()
    for jid in job_ids:
        res = result_public(get_job(jid))
        for r in res.get("candidates", []):
            smi = canonical(r["smiles"])
            if smi not in seen:
                seen.add(smi)
                collected.append(smi)
            if len(collected) >= 12:
                break
        if len(collected) >= 12:
            break
    for raw in smiles:
        if len(collected) >= 12:
            break
        smi = canonical(raw)
        if smi not in seen:
            seen.add(smi)
            collected.append(smi)
    if not collected:
        raise ValueError("请提供至少 1 个分子 smiles 或来源任务 job_ids 进行合成可行性评估")

    rows = await asyncio.to_thread(assess_synthesizability_local, collected)

    vendor_cache: Dict[str, Dict[str, Any]] = {}
    if check_vendors:
        unique_bbs: List[str] = []
        for r in rows:
            for bb in (r.get("building_blocks") or [])[:4]:
                s = bb["building_block_smiles"]
                if s not in vendor_cache and len(unique_bbs) < 10:
                    vendor_cache[s] = {"in_pubchem": False, "has_vendors": False, "cid": None, "url": None}
                    unique_bbs.append(s)

        async def _check_one(bb_smi: str):
            try:
                c_res = await fetch(
                    f"{PUBCHEM}/compound/smiles/cids/JSON",
                    method="POST",
                    form_data={"smiles": bb_smi},
                    timeout_s=10.0,
                )
                cids = (c_res.get("IdentifierList") or {}).get("CID") or []
                if not cids or int(cids[0]) <= 0:
                    return
                cid = int(cids[0])
                info = {
                    "in_pubchem": True,
                    "has_vendors": False,
                    "cid": cid,
                    "url": f"https://pubchem.ncbi.nlm.nih.gov/compound/{cid}",
                }
                try:
                    v_res = await fetch(
                        f"{PUBCHEM_VIEW}/data/compound/{cid}/JSON",
                        params={"heading": "Chemical Vendors"},
                        timeout_s=10.0,
                    )
                    info["has_vendors"] = bool((v_res.get("Record") or {}).get("Section"))
                except Exception:
                    pass
                vendor_cache[bb_smi] = info
            except Exception:
                pass

        if unique_bbs:
            await asyncio.gather(*(_check_one(s) for s in unique_bbs), return_exceptions=True)

        for r in rows:
            bbs = r.get("building_blocks") or []
            checked = 0
            vendored = 0
            for bb in bbs:
                vinfo = vendor_cache.get(bb["building_block_smiles"])
                if vinfo is not None:
                    bb.update(vinfo)
                    checked += 1
                    if vinfo.get("has_vendors") or vinfo.get("in_pubchem"):
                        vendored += 1
            if checked > 0:
                r["commercial_bb_summary"] = f"{vendored}/{checked} BRICS building blocks indexed in PubChem"

    return {
        "status": "ok",
        "count": len(rows),
        "vendors_checked": bool(check_vendors),
        "results": rows,
        "caveat": "BRICS disconnections and PubChem vendor lookups indicate building-block availability and structural complexity, not a validated multi-step bench synthesis or reaction yield.",
    }


def get_capabilities() -> Dict[str, Any]:
    """Report live compute capacity, enabled engines (ADMET/Boltz/DrugCLIP/Docking), and workspace pockets."""
    from .capacity import snapshot
    from .pocket_client import PocketClient
    from . import agent_admet, agent_sandbox, boltz2
    cap = snapshot(for_start=True)
    has_obabel = bool(shutil.which("obabel") or (Path(sys.executable).parent / "obabel").is_file())
    return {
        "capacity": cap,
        "drugclip_ready": PocketClient().ping(),
        "admet_ready": agent_admet.ready(),
        "boltz2_ready": boltz2.enabled(),
        "docking_ready": bool(settings.paths.qvina.is_file() and has_obabel),
        "sandbox_ready": agent_sandbox.ready(),
        "owned_pockets": list_owned_pockets()["pockets"][:8],
    }

