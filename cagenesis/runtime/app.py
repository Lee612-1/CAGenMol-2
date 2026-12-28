"""FastAPI app: pocket prep + generation jobs + live progress (genmol env).

Endpoints
  GET  /api/meta                      property slots/bounds/defaults for the UI
  POST /api/upload                    upload a .pdb/.cif, returns an upload_token
  POST /api/pocket                    prepare a pocket -> PocketInfo (blocking, threaded)
  GET  /api/pocket/{id}/receptor      serve receptor.pdb for 3Dmol.js
  POST /api/generate                  enqueue a generation job -> {job_id}
  GET  /api/job/{id}                  JobInfo (status + progress snapshot)
  GET  /api/job/{id}/result           JobResult (candidates + histogram + stats)
  POST /api/job/{id}/cancel           cooperative cancel
  GET  /api/job/{id}/pose/{rank}      serve a delivered pose SDF
  GET  /api/job/{id}/complex/{rank}   serve a delivered receptor-ligand complex PDB
  GET  /api/job/{id}/export.csv       delivered set as CSV
  WS   /api/ws/job/{id}               progress/done/error stream

Shared deployments use the authenticated Studio API and two bounded, isolated
workers. Legacy job endpoints are disabled there. Pocket prep uses a separate
DrugCLIP process on the same GPU with bounded preparation concurrency.

rdkit/safe must import before torch (memory `rdkit_preload_order`); the guard is
at the very top of this entrypoint, before anything pulls the generator in.
"""
from __future__ import annotations

# Compute workers keep their own rdkit/safe/torch import ordering. The web
# process needs no Torch/Transformers import in isolated production mode.
import os
from rdkit import Chem  # noqa: F401
if os.environ.get('CAGEN_ISOLATED_WORKERS') != '1':
    import safe as _safe  # noqa: F401

import asyncio
import csv
import io
import os
import uuid
import re
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, UploadFile, File, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .core.config import settings, PROP_BOUNDS, PROP_META, SCALAR_SLOTS, \
    FAST_DEFAULTS, EFO_DEFAULTS, DELIVERY_DEFAULTS, SCORING_DEFAULTS
from .core.schemas import (
    PocketRequest, PocketInfo, LigandCandidate, GenerateRequest,
    JobInfo, JobResult, JobProgress, JobStatus, Candidate, MedChemFlags,
)
from .core.jobs import job_manager
from .core.pocket_prep import PocketPreparer
from .core.pocket_client import PocketClient, PocketServiceError
from .core import visitors, auth

app = FastAPI(title="CAGenesis Studio", version="2.1.0", docs_url=None if auth.ENABLED else "/docs", redoc_url=None if auth.ENABLED else "/redoc", openapi_url=None if auth.ENABLED else "/openapi.json")
app.add_middleware(visitors.WorkspaceMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_methods=["*"],
    allow_headers=["*"],
)

settings.ensure_dirs()
_UPLOAD_DIR = settings.paths.work_root / "uploads"
_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
_preparer = PocketPreparer()
_pocket_slots = asyncio.Semaphore(2)
# pocket_id -> PocketInfo (for embedding in JobResult and receptor serving)
_pocket_info: dict[str, PocketInfo] = {}


@app.on_event("startup")
async def _startup():
    from .core import agent_documents
    await asyncio.to_thread(agent_documents.initialize)
    job_manager.bind_loop(asyncio.get_running_loop())
    from .core.capacity import ENABLED, admission
    if ENABLED:job_manager.set_admission(admission)

@app.on_event('shutdown')
async def _shutdown():
    if os.environ.get('CAGEN_ISOLATED_WORKERS')=='1':
        await asyncio.to_thread(job_manager.shutdown)


# ------------------------------------------------------------------ meta ------
@app.get("/api/meta")
def meta():
    return {
        "slots": list(SCALAR_SLOTS),
        "bounds": PROP_BOUNDS,
        "meta": PROP_META,
        "defaults": {
            "fast": FAST_DEFAULTS, "efo": EFO_DEFAULTS, "delivery": DELIVERY_DEFAULTS,
            "scoring": SCORING_DEFAULTS,
        },
    }


# ---------------------------------------------------------------- upload ------
@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in (".pdb", ".cif", ".mmcif"):
        raise HTTPException(400, "only .pdb / .cif / .mmcif accepted")
    if auth.ENABLED:
        try:auth.consume(visitors.owner(),'upload')
        except ValueError as exc:raise HTTPException(429,str(exc))
    min_disk = max(1, int(os.environ.get('CAGEN_DISK_MIN_FREE_GIB', '20')))
    if __import__('shutil').disk_usage(settings.paths.work_root).free < min_disk*1024**3:raise HTTPException(503,f'工作目录剩余空间不足 {min_disk} GiB，暂停新计算')
    token = uuid.uuid4().hex[:12] + ext
    dest = _UPLOAD_DIR / token
    data = await file.read(20 * 1024 * 1024 + 1)
    if len(data) > 20 * 1024 * 1024:
        raise HTTPException(413, "文件不能超过 20 MB")
    dest.write_bytes(data)
    visitors.claim('uploads', token)
    return {"upload_token": token, "filename": file.filename, "size": len(data)}


# ---------------------------------------------------------------- pocket ------
def _prepare_pocket_blocking(req: PocketRequest) -> PocketInfo:
    upload_path: Optional[str] = None
    if req.upload_token:
        visitors.require('uploads', req.upload_token)
        if not re.fullmatch(r'[a-f0-9]{12}\.(pdb|cif|mmcif)', req.upload_token):
            raise ValueError('invalid upload token')
        p = _UPLOAD_DIR / req.upload_token
        if not p.exists():
            raise FileNotFoundError(f"unknown upload_token {req.upload_token}")
        upload_path = str(p)
    out = _preparer.prepare(
        req.mode.value, pdb_id=req.pdb_id, upload_path=upload_path,
        lig_resname=req.lig_resname, lig_chain=req.lig_chain, lig_resseq=req.lig_resseq,
        center=req.center, box_size=req.box_size, cutoff=req.cutoff,
    )
    rec = out["record"]
    info = PocketInfo(
        pocket_id=out["pocket_id"], key=rec["key"],
        center=tuple(rec["ligand_center"]), box_size=tuple(rec["box_size"]),
        n_pocket_atoms=out["n_pocket_atoms"],
        ligand_smiles=rec.get("ligand_smiles"),
        ligand_resname=rec.get("ligand_resname"),
        candidates=[LigandCandidate(**c) for c in out["candidates"]],
        receptor_pdb_url=f"/api/pocket/{out['pocket_id']}/receptor",
    )
    _pocket_info[info.pocket_id] = info
    visitors.claim('pockets', info.pocket_id)
    return info


@app.post("/api/pocket", response_model=PocketInfo)
async def prepare_pocket(req: PocketRequest):
    if _pocket_slots.locked():
        raise HTTPException(429, '口袋准备繁忙，请稍后重试', headers={'Retry-After':'10'})
    from .core.capacity import snapshot
    state = await asyncio.to_thread(snapshot, for_start=True)
    if not state['ready']:
        raise HTTPException(503, state['reason'], headers={'Retry-After':'15'})
    if auth.ENABLED:
        try:auth.consume(visitors.owner(),'pocket')
        except ValueError as exc:raise HTTPException(429,str(exc))
    try:
        async with _pocket_slots:
            return await asyncio.to_thread(_prepare_pocket_blocking, req)
    except HTTPException:
        raise
    except PocketServiceError as e:
        raise HTTPException(503, f"pocket-encode service unavailable: {e}")
    except (FileNotFoundError, ValueError) as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(500, str(e))


@app.get("/api/pocket/{pocket_id}/receptor")
def get_receptor(pocket_id: str):
    visitors.require('pockets', pocket_id)
    try:
        rec = _preparer.load(pocket_id)
    except FileNotFoundError:
        raise HTTPException(404, "unknown pocket_id")
    path = rec["receptor_pdb"]
    if not os.path.exists(path):
        raise HTTPException(404, "receptor file missing")
    return FileResponse(path, media_type="chemical/x-pdb", filename=f"{rec['key']}_receptor.pdb")


# -------------------------------------------------------------- generate ------
def _job_dir(job_id: str) -> str:
    d = settings.paths.work_root / "jobs" / job_id
    d.mkdir(parents=True, exist_ok=True)
    return str(d)


@app.post("/api/generate")
def generate(req: GenerateRequest):
    # auto-on EFO when any condition is given (per the plan)
    any_cond = any(s.mode.value != "unset" for s in req.properties.values())
    if any_cond and req.docking.value != "none" and not req.efo.enabled:
        req.efo.enabled = True

    pocket_record = None
    if req.pocket_id:
        try:
            pocket_record = _preparer.load(req.pocket_id)
        except FileNotFoundError:
            raise HTTPException(404, f"unknown pocket_id {req.pocket_id}")

    job = job_manager.create(request=req.model_dump(mode="json"))
    job_dir = _job_dir(job.job_id)

    # import the pipeline lazily so a failed generator import doesn't kill the app
    from .core.pipeline import run_generation

    def fn(progress_cb):
        return run_generation(
            req.model_dump(mode="json"), progress_cb=progress_cb,
            pocket_record=pocket_record, job_dir=job_dir,
        )

    job_manager.submit(job, fn)
    return {"job_id": job.job_id, "status": job.status.value}


@app.get("/api/job/{job_id}", response_model=JobInfo)
def job_info(job_id: str):
    job = job_manager.get(job_id)
    if not job:
        raise HTTPException(404, "unknown job_id")
    n = len(job.result.get("candidates", [])) if job.result else 0
    return JobInfo(job_id=job.job_id, status=job.status,
                   progress=job.progress, error=job.error, n_candidates=n)


@app.get("/api/job/{job_id}/result", response_model=JobResult)
def job_result(job_id: str):
    job = job_manager.get(job_id)
    if not job:
        raise HTTPException(404, "unknown job_id")
    if job.status != JobStatus.done or job.result is None:
        raise HTTPException(409, f"job not done (status={job.status.value})")
    req = GenerateRequest(**job.request)
    pocket = _pocket_info.get(req.pocket_id) if req.pocket_id else None
    res = job.result
    cands = []
    for c in res.get("candidates", []):
        c = dict(c)
        flags = c.pop("flags", {}) or {}
        # rewrite server file paths to download URLs
        c["pose_sdf_url"] = (f"/api/job/{job_id}/pose/{c['rank']}"
                             if c.get("pose_sdf_url") else None)
        c["complex_pdb_url"] = (f"/api/job/{job_id}/complex/{c['rank']}"
                                if c.get("complex_pdb_url") else None)
        cands.append(Candidate(flags=MedChemFlags(**flags), **c))
    return JobResult(
        job_id=job_id, status=job.status, request=req, pocket=pocket,
        candidates=cands, class_histogram=res.get("class_histogram", {}),
        stats=res.get("stats", {}), error=res.get("error"),
    )


@app.post("/api/job/{job_id}/cancel")
def cancel_job(job_id: str):
    if not job_manager.get(job_id):
        raise HTTPException(404, "unknown job_id")
    ok = job_manager.cancel(job_id)
    return {"cancelled": ok}


def _delivered_file(job_id: str, rank: int, key: str) -> str:
    job = job_manager.get(job_id)
    if not job or not job.result:
        raise HTTPException(404, "no result")
    for c in job.result.get("candidates", []):
        if c["rank"] == rank and c.get(key):
            path = c[key]
            if os.path.exists(path):
                return path
    raise HTTPException(404, "file not found")


@app.get("/api/job/{job_id}/pose/{rank}")
def get_pose(job_id: str, rank: int):
    path = _delivered_file(job_id, rank, "pose_sdf_url")
    return FileResponse(path, media_type="chemical/x-mdl-sdfile",
                        filename=f"{job_id}_{rank:03d}.sdf")


@app.get("/api/job/{job_id}/complex/{rank}")
def get_complex(job_id: str, rank: int):
    path = _delivered_file(job_id, rank, "complex_pdb_url")
    return FileResponse(path, media_type="chemical/x-pdb",
                        filename=f"{job_id}_{rank:03d}_complex.pdb")


_CSV_COLS = ["rank", "smiles", "functional_class", "scaffold", "qed", "sa", "mw",
             "logp", "consensus", "qvina", "smina", "gnina_cnnscore",
             "gnina_cnnaffinity", "n_hbonds", "tanimoto_to_ref"]


@app.get("/api/job/{job_id}/export.csv")
def export_csv(job_id: str):
    job = job_manager.get(job_id)
    if not job or not job.result:
        raise HTTPException(404, "no result")
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(_CSV_COLS + ["hydrazine", "pains_brenk", "reactive", "passed"])
    for c in job.result.get("candidates", []):
        f = c.get("flags", {}) or {}
        w.writerow([c.get(k) for k in _CSV_COLS] +
                   [f.get("hydrazine"), f.get("pains_brenk"),
                    f.get("reactive"), f.get("passed")])
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]), media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{job_id}.csv"'})


# ------------------------------------------------------------------- ws -------
@app.websocket("/api/ws/job/{job_id}")
async def ws_job(ws: WebSocket, job_id: str):
    if visitors.SHARED:
        await ws.close(code=1008)
        return
    await ws.accept()
    job = job_manager.get(job_id)
    if not job:
        await ws.send_json({"type": "error", "error": "unknown job_id"})
        await ws.close()
        return
    # replay current state so a late subscriber isn't stuck
    await ws.send_json({"type": "progress", "job_id": job_id,
                        "status": job.status.value,
                        "progress": job.progress.model_dump()})
    q = job_manager.subscribe(job_id)
    try:
        while True:
            msg = await q.get()
            await ws.send_json(msg)
            if msg.get("type") in ("done", "error", "cancelled"):
                break
    except WebSocketDisconnect:
        pass
    finally:
        job_manager.unsubscribe(job_id, q)
        try:
            await ws.close()
        except Exception:
            pass


@app.get("/api/health")
def health():
    client = PocketClient()
    try:
        drugclip_ok = client.ping()
    except Exception:
        drugclip_ok = False
    return {"ok": True, "drugclip_service": drugclip_ok}


from .core.studio_api import router as studio_router
app.include_router(studio_router)
app.include_router(auth.router)
from .core.agent_documents import router as documents_router
app.include_router(documents_router)
from .core.agent_artifacts import router as artifacts_router
app.include_router(artifacts_router)
from .core.agent_images import router as images_router
app.include_router(images_router)

@app.get("/healthz")
def liveness():return {"ok":True}

from fastapi.exceptions import RequestValidationError
@app.exception_handler(RequestValidationError)
async def validation_error(request, exc):
    return JSONResponse({"detail":[{"loc":e["loc"],"msg":e["msg"],"type":e["type"]} for e in exc.errors()]}, status_code=422)

# Standalone local Studio UI: root serves Studio directly with no marketing site or login wall.
_dist = Path(__file__).resolve().parents[1] / 'studio_ui' / 'dist'
if _dist.is_dir():
    @app.get('/studio', include_in_schema=False)
    @app.get('/zh', include_in_schema=False)
    @app.get('/en', include_in_schema=False)
    @app.get('/ja', include_in_schema=False)
    @app.get('/zh/studio', include_in_schema=False)
    @app.get('/en/studio', include_in_schema=False)
    @app.get('/ja/studio', include_in_schema=False)
    def site_page():return FileResponse(_dist/'index.html', headers={'Cache-Control':'no-cache'})
    app.mount('/', StaticFiles(directory=str(_dist), html=True), name='studio_ui')
