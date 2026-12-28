import csv
import io
import json
import os
import re
import shutil
import threading
from functools import lru_cache
from pathlib import Path
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import Response, FileResponse
from .config import settings, SCALAR_SLOTS
from .jobs import job_manager, QueueFull
from .capacity import snapshot, classify
from .schemas import JobStatus
from .studio_schema import TaskRequest, ChatRequest, ChatSteer, ChatUndo, ChatRewind, HistoryUpdate, TASKS, BOUNDS
from .studio_chem import depiction, conformer
from . import visitors, auth

router = APIRouter(prefix='/api/studio')
_conformer_slots=threading.BoundedSemaphore(2)
_cached_conformer=lru_cache(maxsize=128)(conformer)

def get_job(jid):
    job = job_manager.get(jid)
    if not job or not job.request or 'task' not in job.request or not visitors.owns(job.owner_id):
        raise HTTPException(404, '任务不存在')
    return job

@router.get('/predictions/{kind}/{ident}/export')
def export_prediction(kind: str, ident: str):
    if kind not in ('admet', 'boltz2') or not re.fullmatch('[a-f0-9]{12}', ident):
        raise HTTPException(404, '预测结果不存在')
    visitors.require(kind, ident)
    path = settings.paths.work_root / kind / ident / 'result.json'
    if not path.is_file(): raise HTTPException(404, '预测结果尚未生成')
    return FileResponse(path, media_type='application/json', filename=f'{kind}-{ident}.json')

@router.get('/predictions/boltz2/{ident}/complex/{index}')
def export_boltz_complex(ident: str, index: int):
    if not re.fullmatch('[a-f0-9]{12}', ident) or not 0 <= index < 8:
        raise HTTPException(404, '预测复合物不存在')
    visitors.require('boltz2', ident)
    root = (settings.paths.work_root / 'boltz2' / ident).resolve()
    try:
        data = json.loads((root/'result.json').read_text())
        row = data['results'][index]
        path = (root / row['structure_file']).resolve()
        if row['status'] != 'ok' or not path.is_relative_to(root) or not path.is_file():
            raise ValueError('missing complex')
    except (OSError, ValueError, KeyError, IndexError):
        raise HTTPException(404, '预测复合物不存在') from None
    return FileResponse(path, media_type='chemical/x-mmcif', filename=f'boltz2-{ident}-{index}.cif')


def _boltz_row_and_path(ident: str, index: int):
    if not re.fullmatch('[a-f0-9]{12}', ident) or not 0 <= index < 8:
        raise HTTPException(404, '预测复合物不存在')
    visitors.require('boltz2', ident)
    root = (settings.paths.work_root / 'boltz2' / ident).resolve()
    try:
        data = json.loads((root/'result.json').read_text())
        row = data['results'][index]
        path = (root / row['structure_file']).resolve()
        if row['status'] != 'ok' or not path.is_relative_to(root) or not path.is_file():
            raise ValueError('missing complex')
        return row, path
    except (OSError, ValueError, KeyError, IndexError):
        raise HTTPException(404, '预测复合物不存在') from None


@router.get('/predictions/boltz2/{ident}/interactions/{index}')
def boltz_interactions(ident: str, index: int):
    from .binding_interactions import analyze_boltz_complex
    row, path = _boltz_row_and_path(ident, index)
    try:
        return analyze_boltz_complex(str(path), ref_smiles=row.get('smiles'))
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None


@router.get('/predictions/boltz2/{ident}/pymol/{index}.pml')
def boltz_pymol(ident: str, index: int):
    from .binding_interactions import analyze_boltz_complex, build_pymol_script
    row, path = _boltz_row_and_path(ident, index)
    analysis = analyze_boltz_complex(str(path), ref_smiles=row.get('smiles'))
    script = build_pymol_script(title=f'Boltz-2 {ident} #{index+1}', complex_filename=f'boltz2-{ident}-{index}.cif', analysis=analysis, is_cif=True)
    return Response(script, media_type='text/plain; charset=utf-8',
                    headers={'Content-Disposition': f'attachment; filename="boltz2-{ident}-{index}.pml"'})

def submit_task(req):
    if req.pocket_id:
        visitors.require('pockets', req.pocket_id)
        from .pocket_prep import PocketPreparer
        PocketPreparer().load(req.pocket_id)
    if req.docking != 'none':
        if not settings.paths.qvina.is_file() or not shutil.which('obabel'):
            raise ValueError('对接需要 QVina 和 Open Babel；请使用 genmol 环境启动')
        if req.docking == 'full' and not settings.paths.smina.is_file():
            raise ValueError('完整对接需要 Smina')
    job = job_manager.create(req.model_dump(mode='json'), owner_id=visitors.owner(),
                             on_admit=lambda: auth.consume(visitors.owner(),'jobs'))
    dest = settings.paths.work_root / 'jobs' / job.job_id
    dest.mkdir(parents=True, exist_ok=True)
    def fn(cb):
        if os.environ.get('CAGEN_ISOLATED_WORKERS') == '1':
            from .compute_workers import execute_isolated
            return execute_isolated(req.model_dump(mode='json'),cb,str(dest),job.lane)
        from .studio_tasks import execute
        return execute(req, cb, str(dest))
    job_manager.submit(job, fn)
    return job

def summary(job):
    return dict(id=job.job_id, status=job.status.value, request=job.request, title=job.title, pinned=job.pinned,
                created_at=job.created_at, started_at=job.started_at, progress=job.progress.model_dump(),
                error=(job.error or '').split('\n')[0] or None,
                queue_class=classify(job.request),
                count=len((job.result or {}).get('candidates', [])))

def result_public(job):
    if job.status != JobStatus.done or job.result is None:
        raise HTTPException(409, '任务尚未完成')
    result = dict(job.result)
    candidates = []
    for c in result['candidates']:
        row = {k: v for k, v in c.items() if not k.startswith('_')}
        if c.get('_pose'):
            row['pose_url'] = f'/api/studio/jobs/{job.job_id}/pose/{c["rank"]}'
            row['interactions_url'] = f'/api/studio/jobs/{job.job_id}/interactions/{c["rank"]}'
            row['pymol_url'] = f'/api/studio/jobs/{job.job_id}/pymol/{c["rank"]}.pml'
        if c.get('_complex'):
            row['complex_url'] = f'/api/studio/jobs/{job.job_id}/complex/{c["rank"]}'
        candidates.append(row)
    return dict(result, candidates=candidates, job_id=job.job_id, request=job.request)

@router.get('/meta')
def meta():
    from .studio_agent import configured
    from .agent_tools import schemas
    from .pocket_client import PocketClient
    from cagenesis.settings import resolve_llm_config
    llm = resolve_llm_config()
    return dict(tasks=TASKS, slots=list(SCALAR_SLOTS), bounds=BOUNDS,
                model_ready=settings.paths.generator_ckpt.is_file(), agent_ready=llm.configured,
                pocket_ready=PocketClient().ping(), model='CAGenesis (CAGenMol-2)',
                llm_model=llm.model, llm_base_host=llm.base_host,
                standalone=not auth.ENABLED,
                shared=visitors.SHARED,
                guest_enabled=auth.GUEST_ENABLED,
                agent_capabilities=[tool['function']['name'] for tool in schemas()],
                queue_size=sum(j.status in (JobStatus.queued, JobStatus.running) for j in job_manager.list()))


def _require_local_origin(request: Request) -> None:
    """Block cross-site browser requests from modifying local BYOK settings."""
    origin = (request.headers.get('origin') or '').strip()
    if origin:
        import urllib.parse
        host = (urllib.parse.urlparse(origin).hostname or '').lower()
        if host not in ('127.0.0.1', 'localhost', '::1'):
            raise HTTPException(403, 'Cross-origin config writes are forbidden')


@router.get('/config')
def get_local_config():
    if auth.ENABLED:
        raise HTTPException(403, 'Runtime configuration is managed on the server in multi-user mode')
    from cagenesis.settings import resolve_llm_config
    return resolve_llm_config().public_dict()


@router.post('/config')
def set_local_config(payload: dict, request: Request):
    if auth.ENABLED:
        raise HTTPException(403, 'Runtime configuration is managed on the server in multi-user mode')
    _require_local_origin(request)
    if not isinstance(payload, dict):
        raise HTTPException(422, 'Request body must be a JSON object')
    from cagenesis.settings import save_user_config
    try:
        cfg = save_user_config(
            api_key=payload.get('api_key') if 'api_key' in payload else None,
            base_url=payload.get('base_url') if 'base_url' in payload else None,
            model=payload.get('model') if 'model' in payload else None,
            reasoning_effort=payload.get('reasoning_effort') if 'reasoning_effort' in payload else None,
            clear_api_key=bool(payload.get('clear_api_key')),
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
    return cfg.public_dict()

@router.get('/capacity')
def capacity():
    return dict(**snapshot(for_start=True), **job_manager.capacity())

@router.post('/tasks')
def run_task(req: TaskRequest):
    try:
        return summary(submit_task(req))
    except QueueFull as exc:
        raise HTTPException(429,str(exc),headers={'Retry-After':'15'})
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(400, str(exc))

@router.get('/jobs')
def jobs():
    records = [summary(j) for j in job_manager.list() if j.request and 'task' in j.request and visitors.owns(j.owner_id)]
    return sorted(records, key=lambda j: (j['pinned'], j['created_at']), reverse=True)[:200]

@router.patch('/jobs/{jid}')
def update_job(jid: str, req: HistoryUpdate):
    j = get_job(jid)
    job_manager.update_history(j, req.model_dump(exclude_none=True))
    return summary(j)

@router.delete('/jobs/{jid}')
async def delete_job(jid: str):
    from .studio_agent import STORE, get_session, save
    j = get_job(jid)
    linked = []
    for path in STORE.glob('*.json'):
        if not visitors.allowed('chats', path.stem): continue
        s = get_session(path.stem)
        if s and any(e.get('job_id') == jid for e in s.get('events', [])):
            if s['status'] == 'running': raise HTTPException(409, '此任务仍被运行中的对话使用，请稍后删除')
            linked.append(s)
    try: job_manager.remove_finished(j)
    except ValueError as exc: raise HTTPException(409, str(exc)) from None
    for s in linked:
        for event in s.get('events', []):
            if event.get('job_id') == jid: event['job_deleted'] = True
        wf = s.get('workflow') or {}
        if jid in (wf.get('source_jobs') or []):
            wf['source_jobs'] = [x for x in wf['source_jobs'] if x != jid]
        if wf.get('requests'):
            wf['requests'] = {fp: val for fp, val in wf['requests'].items() if val != jid}
        save(s)
    return {'ok': True}

@router.get('/jobs/{jid}')
def job(jid: str):
    return summary(get_job(jid))

@router.get('/jobs/{jid}/result')
def result(jid: str):
    return result_public(get_job(jid))

@router.post('/jobs/{jid}/cancel')
def cancel_job(jid: str):
    get_job(jid)
    return dict(cancelled=job_manager.cancel(jid))

@router.get('/jobs/{jid}/export.json')
def export_json(jid: str):
    j = get_job(jid)
    data = result_public(j) if j.status == JobStatus.done and j.result is not None else dict(summary(j), job_id=jid)
    data.update(title=j.title, pinned=j.pinned)
    return Response(json.dumps(data, ensure_ascii=False, indent=2), media_type='application/json',
                    headers={'Content-Disposition': f'attachment; filename="cagenmol-{jid}.json"'})

@router.get('/jobs/{jid}/export.csv')
def export_csv(jid: str):
    data = result_public(get_job(jid))
    buf = io.StringIO()
    keys = ['rank', 'smiles', 'formula', *SCALAR_SLOTS, 'similarity', 'qvina', 'smina', 'gnina_cnnscore']
    for k in SCALAR_SLOTS:
        keys += [f'{k}_predicted', f'{k}_std', f'{k}_confidence', f'{k}_observed']
    w = csv.DictWriter(buf, fieldnames=keys)
    w.writeheader()
    for c in data['candidates']:
        row = {k: c.get(k) for k in keys}
        row.update({k: v for k, v in c['computed'].items() if k in keys})
        row.update({k: v for k, v in c.get('docking', {}).items() if k in keys})
        for k, p in c['predicted'].items():
            row.update({f'{k}_predicted': p['value'], f'{k}_std': p['std'], f'{k}_confidence': p['confidence'], f'{k}_observed': p['observed']})
        w.writerow(row)
    return Response('\ufeff'+buf.getvalue(), media_type='text/csv',
                    headers={'Content-Disposition': f'attachment; filename="cagenmol-{jid}.csv"'})

def artifact(jid, rank, key):
    j = get_job(jid)
    for c in (j.result or {}).get('candidates', []):
        if c['rank'] == rank and c.get(key) and Path(c[key]).is_file():
            return c[key]
    raise HTTPException(404, '此候选没有可用的对接文件')

@router.get('/jobs/{jid}/pose/{rank}')
def pose(jid: str, rank: int):
    return FileResponse(artifact(jid, rank, '_pose'), media_type='chemical/x-mdl-sdfile', filename=f'{jid}-{rank}.sdf')

@router.get('/jobs/{jid}/complex/{rank}')
def complex_pdb(jid: str, rank: int):
    return FileResponse(artifact(jid, rank, '_complex'), media_type='chemical/x-pdb', filename=f'{jid}-{rank}.pdb')

@router.get('/jobs/{jid}/interactions/{rank}')
def job_interactions(jid: str, rank: int):
    from .pocket_prep import PocketPreparer
    from .binding_interactions import analyze_docked_pose
    j = get_job(jid)
    pose_path = artifact(jid, rank, '_pose')
    pid = (j.result or {}).get('pocket_id') or (j.request or {}).get('pocket_id')
    if not pid:
        raise HTTPException(404, '此任务未关联蛋白口袋')
    visitors.require('pockets', pid)
    rec = PocketPreparer().load(pid)
    try:
        return analyze_docked_pose(rec['receptor_pdb'], pose_path)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None

@router.get('/jobs/{jid}/pymol/{rank}.pml')
def job_pymol(jid: str, rank: int):
    from .pocket_prep import PocketPreparer
    from .binding_interactions import analyze_docked_pose, build_pymol_script
    j = get_job(jid)
    pose_path = artifact(jid, rank, '_pose')
    pid = (j.result or {}).get('pocket_id') or (j.request or {}).get('pocket_id')
    if not pid:
        raise HTTPException(404, '此任务未关联蛋白口袋')
    visitors.require('pockets', pid)
    rec = PocketPreparer().load(pid)
    analysis = analyze_docked_pose(rec['receptor_pdb'], pose_path)
    script = build_pymol_script(title=f'Job {jid} #{rank}', complex_filename=f'{jid}-{rank}.pdb', analysis=analysis)
    return Response(script, media_type='text/plain; charset=utf-8',
                    headers={'Content-Disposition': f'attachment; filename="cagenmol-{jid}-{rank}.pml"'})


def _owned_docking_data(ident: str):
    if not re.fullmatch('[a-f0-9]{12}', ident):
        raise HTTPException(404, '对接记录不存在')
    visitors.require('docking', ident)
    root = (settings.paths.work_root / 'docking' / ident).resolve()
    rpath = root / 'result.json'
    if not rpath.is_file():
        raise HTTPException(404, '对接记录不存在')
    return root, json.loads(rpath.read_text(encoding='utf-8'))


@router.get('/docking/{ident}/result')
def docking_result(ident: str):
    _, data = _owned_docking_data(ident)
    pub_rows = [{k: v for k, v in r.items() if not k.startswith('_')} for r in data.get('results', [])]
    return {**data, 'results': pub_rows}


@router.get('/docking/{ident}/pose/{index}')
def docking_pose(ident: str, index: int):
    root, data = _owned_docking_data(ident)
    rows = data.get('results') or []
    if not 0 <= index < len(rows):
        raise HTTPException(404, '对接姿态不存在')
    p = Path(rows[index].get('_pose') or '').resolve()
    if not p.is_relative_to(root) or not p.is_file():
        raise HTTPException(404, '对接姿态文件不存在')
    return FileResponse(p, media_type='chemical/x-mdl-sdfile', filename=f'dock-{ident}-{index}.sdf')


@router.get('/docking/{ident}/complex/{index}')
def docking_complex(ident: str, index: int):
    root, data = _owned_docking_data(ident)
    rows = data.get('results') or []
    if not 0 <= index < len(rows):
        raise HTTPException(404, '复合物文件不存在')
    p = Path(rows[index].get('_complex') or '').resolve()
    if not p.is_relative_to(root) or not p.is_file():
        raise HTTPException(404, '复合物文件不存在')
    return FileResponse(p, media_type='chemical/x-pdb', filename=f'dock-{ident}-{index}.pdb')


@router.get('/docking/{ident}/interactions/{index}')
def docking_interactions(ident: str, index: int):
    from .pocket_prep import PocketPreparer
    from .binding_interactions import analyze_docked_pose
    root, data = _owned_docking_data(ident)
    rows = data.get('results') or []
    if not 0 <= index < len(rows):
        raise HTTPException(404, '对接姿态不存在')
    p = Path(rows[index].get('_pose') or '').resolve()
    if not p.is_relative_to(root) or not p.is_file():
        raise HTTPException(404, '对接姿态文件不存在')
    pid = data.get('pocket_id')
    visitors.require('pockets', pid)
    rec = PocketPreparer().load(pid)
    try:
        return analyze_docked_pose(rec['receptor_pdb'], str(p))
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None


@router.get('/docking/{ident}/pymol/{index}.pml')
def docking_pymol(ident: str, index: int):
    from .pocket_prep import PocketPreparer
    from .binding_interactions import analyze_docked_pose, build_pymol_script
    root, data = _owned_docking_data(ident)
    rows = data.get('results') or []
    if not 0 <= index < len(rows):
        raise HTTPException(404, '对接姿态不存在')
    p = Path(rows[index].get('_pose') or '').resolve()
    if not p.is_relative_to(root) or not p.is_file():
        raise HTTPException(404, '对接姿态文件不存在')
    pid = data.get('pocket_id')
    visitors.require('pockets', pid)
    rec = PocketPreparer().load(pid)
    analysis = analyze_docked_pose(rec['receptor_pdb'], str(p))
    script = build_pymol_script(title=f'Docking {ident} #{index+1}', complex_filename=f'dock-{ident}-{index}.pdb', analysis=analysis)
    return Response(script, media_type='text/plain; charset=utf-8',
                    headers={'Content-Disposition': f'attachment; filename="dock-{ident}-{index}.pml"'})


def _owned_selectivity_row(ident: str, side: str, index: int):
    if side not in ('primary', 'offtarget') or not re.fullmatch('[a-f0-9]{12}', ident):
        raise HTTPException(404, '选择性对比记录不存在')
    visitors.require('selectivity', ident)
    root = (settings.paths.work_root / 'selectivity' / ident).resolve()
    rpath = root / 'result.json'
    if not rpath.is_file():
        raise HTTPException(404, '选择性对比记录不存在')
    data = json.loads(rpath.read_text(encoding='utf-8'))
    rows = data.get('results') or []
    if not 0 <= index < len(rows):
        raise HTTPException(404, '候选姿态不存在')
    return root, data, rows[index]


@router.get('/selectivity/{ident}/{side}/pose/{index}')
def selectivity_pose(ident: str, side: str, index: int):
    root, _, row = _owned_selectivity_row(ident, side, index)
    p = Path(row.get(f'_{side}_pose') or '').resolve()
    if not p.is_relative_to(root) or not p.is_file():
        raise HTTPException(404, '对接姿态文件不存在')
    return FileResponse(p, media_type='chemical/x-mdl-sdfile', filename=f'sel-{ident}-{side}-{index}.sdf')


@router.get('/selectivity/{ident}/{side}/complex/{index}')
def selectivity_complex(ident: str, side: str, index: int):
    root, _, row = _owned_selectivity_row(ident, side, index)
    p = Path(row.get(f'_{side}_complex') or '').resolve()
    if not p.is_relative_to(root) or not p.is_file():
        raise HTTPException(404, '复合物文件不存在')
    return FileResponse(p, media_type='chemical/x-pdb', filename=f'sel-{ident}-{side}-{index}.pdb')


@router.get('/selectivity/{ident}/{side}/interactions/{index}')
def selectivity_interactions(ident: str, side: str, index: int):
    from .pocket_prep import PocketPreparer
    from .binding_interactions import analyze_docked_pose
    root, data, row = _owned_selectivity_row(ident, side, index)
    p = Path(row.get(f'_{side}_pose') or '').resolve()
    if not p.is_relative_to(root) or not p.is_file():
        raise HTTPException(404, '对接姿态文件不存在')
    pid = data.get(f'{side}_pocket_id')
    visitors.require('pockets', pid)
    rec = PocketPreparer().load(pid)
    return analyze_docked_pose(rec['receptor_pdb'], str(p))


@router.get('/selectivity/{ident}/{side}/pymol/{index}.pml')
def selectivity_pymol(ident: str, side: str, index: int):
    from .pocket_prep import PocketPreparer
    from .binding_interactions import analyze_docked_pose, build_pymol_script
    root, data, row = _owned_selectivity_row(ident, side, index)
    p = Path(row.get(f'_{side}_pose') or '').resolve()
    if not p.is_relative_to(root) or not p.is_file():
        raise HTTPException(404, '对接姿态文件不存在')
    pid = data.get(f'{side}_pocket_id')
    visitors.require('pockets', pid)
    rec = PocketPreparer().load(pid)
    analysis = analyze_docked_pose(rec['receptor_pdb'], str(p))
    script = build_pymol_script(title=f'Selectivity {ident} ({side}) #{index+1}', complex_filename=f'sel-{ident}-{side}-{index}.pdb', analysis=analysis)
    return Response(script, media_type='text/plain; charset=utf-8',
                    headers={'Content-Disposition': f'attachment; filename="sel-{ident}-{side}-{index}.pml"'})

@router.get('/molecule.svg')
def molecule_svg(smiles: str = Query(max_length=2000)):
    try:
        return Response(depiction(smiles), media_type='image/svg+xml', headers={'Cache-Control': 'private, max-age=86400'})
    except ValueError as exc:
        raise HTTPException(422, str(exc))

@router.get('/molecule.sdf')
def molecule_sdf(smiles: str = Query(max_length=2000)):
    if not _conformer_slots.acquire(blocking=False):raise HTTPException(429,'三维构象服务繁忙，请稍后重试')
    try:
        return Response(_cached_conformer(smiles), media_type='chemical/x-mdl-sdfile',
                        headers={'Content-Disposition': 'attachment; filename="cagenmol-conformer.sdf"'})
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    finally:_conformer_slots.release()

@router.get('/pockets')
def pockets():
    from .pocket_prep import PocketPreparer, ensure_reference_ligand_pdb
    p = PocketPreparer()
    out = []
    for path in sorted(p.pockets_dir.glob('*.pkl'), key=lambda x: x.stat().st_mtime, reverse=True):
        if not re.fullmatch('[a-f0-9]{12}', path.stem):
            continue
        if not visitors.allowed('pockets', path.stem):
            continue
        try:
            r = p.load(path.stem)
            if not Path(r['receptor_pdb']).is_file():
                continue
            ref_lig = ensure_reference_ligand_pdb(r)
            out.append(dict(
                pocket_id=path.stem, key=r['key'], center=r['ligand_center'], box_size=r['box_size'],
                ligand_smiles=r.get('ligand_smiles'), ligand_resname=r.get('ligand_resname'),
                ligand_chain=r.get('ligand_chain'), ligand_resseq=r.get('ligand_resseq'),
                n_pocket_atoms=len(r['pocket_atoms_h']),
                receptor_pdb_url=f'/api/pocket/{path.stem}/receptor',
                has_reference_ligand=bool(ref_lig),
                reference_ligand_url=f'/api/studio/pockets/{path.stem}/reference-ligand' if ref_lig else None,
                interactions_url=f'/api/studio/pockets/{path.stem}/interactions' if ref_lig else None,
                pymol_url=f'/api/studio/pockets/{path.stem}/pymol.pml' if ref_lig else None,
            ))
        except (ValueError, KeyError, OSError):
            continue
    return out


@router.get('/pockets/{pocket_id}/reference-ligand')
def pocket_reference_ligand(pocket_id: str):
    from .pocket_prep import PocketPreparer, ensure_reference_ligand_pdb
    if not re.fullmatch('[a-f0-9]{12}', pocket_id):
        raise HTTPException(404, '口袋不存在')
    visitors.require('pockets', pocket_id)
    try:
        rec = PocketPreparer().load(pocket_id)
    except FileNotFoundError:
        raise HTTPException(404, '口袋不存在') from None
    lig_pdb = ensure_reference_ligand_pdb(rec)
    if not lig_pdb:
        raise HTTPException(404, '此口袋没有保存共晶参考配体三维坐标')
    return FileResponse(lig_pdb, media_type='chemical/x-pdb', filename=f'{rec["key"]}_{rec.get("ligand_resname") or "ref"}.pdb')


@router.get('/pockets/{pocket_id}/interactions')
def pocket_interactions(pocket_id: str):
    from .pocket_prep import PocketPreparer, ensure_reference_ligand_pdb
    from .binding_interactions import analyze_cocrystal
    if not re.fullmatch('[a-f0-9]{12}', pocket_id):
        raise HTTPException(404, '口袋不存在')
    visitors.require('pockets', pocket_id)
    try:
        rec = PocketPreparer().load(pocket_id)
    except FileNotFoundError:
        raise HTTPException(404, '口袋不存在') from None
    lig_pdb = ensure_reference_ligand_pdb(rec)
    if not lig_pdb:
        raise HTTPException(404, '此口袋没有共晶配体可供分析')
    try:
        return analyze_cocrystal(rec['receptor_pdb'], lig_pdb, ref_smiles=rec.get('ligand_smiles'))
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None


@router.get('/pockets/{pocket_id}/pymol.pml')
def pocket_pymol(pocket_id: str):
    from .pocket_prep import PocketPreparer, ensure_reference_ligand_pdb
    from .binding_interactions import analyze_cocrystal, build_pymol_script
    if not re.fullmatch('[a-f0-9]{12}', pocket_id):
        raise HTTPException(404, '口袋不存在')
    visitors.require('pockets', pocket_id)
    try:
        rec = PocketPreparer().load(pocket_id)
    except FileNotFoundError:
        raise HTTPException(404, '口袋不存在') from None
    lig_pdb = ensure_reference_ligand_pdb(rec)
    if not lig_pdb:
        raise HTTPException(404, '此口袋没有共晶配体')
    analysis = analyze_cocrystal(rec['receptor_pdb'], lig_pdb, ref_smiles=rec.get('ligand_smiles'))
    lig_fn = f'{rec["key"]}_{rec.get("ligand_resname") or "ref"}.pdb'
    script = build_pymol_script(title=f'Pocket {rec["key"]} ({rec.get("ligand_resname")})', complex_filename=f'{rec["key"]}_receptor.pdb', ligand_filename=lig_fn, analysis=analysis)
    return Response(script, media_type='text/plain; charset=utf-8',
                    headers={'Content-Disposition': f'attachment; filename="{rec["key"]}_pocket.pml"'})

@router.post('/chat')
async def chat(req: ChatRequest):
    from .studio_agent import start
    try:
        return start(req)
    except ValueError as exc:
        raise HTTPException(400, str(exc))

@router.get('/chats')
def chat_list():
    from .studio_agent import STORE, get_session
    out = []
    for p in STORE.glob('*.json'):
        if not visitors.allowed('chats', p.stem):
            continue
        s = get_session(p.stem)
        if s:
            messages = s.get('messages', [])
            out.append(dict(id=s['id'], title=s.get('title') or next((m['content'][:60] for m in messages if m['role']=='user'), '新对话'), pinned=bool(s.get('pinned')),
                            status=s['status'], updated_at=max((m.get('time', 0) for m in messages), default=0)))
    return sorted(out, key=lambda s: (s['pinned'], s['updated_at']), reverse=True)[:100]

def owned_chat(sid):
    visitors.require('chats', sid)
    from .studio_agent import get_session
    s = get_session(sid)
    if not s or not visitors.owns(s.get('owner_id')): raise HTTPException(404, '会话不存在')
    return s

@router.patch('/chat/{sid}')
async def update_chat(sid: str, req: HistoryUpdate):
    from .studio_agent import save, public
    s = owned_chat(sid); s.update(req.model_dump(exclude_none=True)); save(s)
    return public(s)

@router.delete('/chat/{sid}')
async def delete_chat(sid: str):
    from .studio_agent import STORE, SESSIONS, ACTIVE
    s = owned_chat(sid)
    if s['status'] == 'running' or sid in ACTIVE: raise HTTPException(409, '请先停止对话并等待结束后再删除')
    (STORE / (sid + '.json')).unlink(missing_ok=True)
    (visitors.ROOT / 'chats' / sid).unlink(missing_ok=True)
    SESSIONS.pop(sid, None)
    return {'ok': True}

@router.get('/chat/{sid}/export.json')
def export_chat_json(sid: str):
    from .studio_agent import public
    return Response(json.dumps(public(owned_chat(sid)), ensure_ascii=False, indent=2), media_type='application/json',
                    headers={'Content-Disposition': f'attachment; filename="cagenmol-chat-{sid}.json"'})

@router.get('/chat/{sid}/export.md')
def export_chat_markdown(sid: str):
    s = owned_chat(sid)
    lines = ['# ' + (s.get('title') or 'CAGenMol conversation'), '']
    timeline = sorted([dict(m, kind='message') for m in s.get('messages', [])] +
                      [dict(e, kind='tool') for e in s.get('events', [])], key=lambda item: item.get('time', 0))
    for item in timeline:
        if item['kind'] == 'message':
            lines += ['## ' + item['role'], '', item.get('content', ''), '']
            lines += [f"Attachment: {doc['name']}" for doc in item.get('documents', [])]
        else:
            lines += ['## Tool: ' + item.get('name', 'run_cagenmol'), '',
                      json.dumps({k: v for k, v in item.items() if k not in ('kind', 'time')}, ensure_ascii=False, indent=2), '']
    return Response('\n'.join(lines), media_type='text/markdown',
                    headers={'Content-Disposition': f'attachment; filename="cagenmol-chat-{sid}.md"'})

@router.get('/chat/{sid}')
def chat_state(sid: str):
    visitors.require('chats', sid)
    from .studio_agent import get_session, public
    s = get_session(sid)
    if not s:
        raise HTTPException(404, '会话不存在')
    return public(s)

@router.post('/chat/{sid}/cancel')
async def cancel_chat(sid: str):
    visitors.require('chats', sid)
    from .studio_agent import cancel
    return dict(cancelled=cancel(sid))

@router.post('/chat/{sid}/steer')
async def steer_chat(sid: str, req: ChatSteer):
    from .studio_agent import steer
    try: return steer(owned_chat(sid), req.message)
    except ValueError as exc: raise HTTPException(409, str(exc)) from None

@router.post('/chat/{sid}/undo')
async def undo_chat(sid: str, req: ChatUndo | None = None):
    from .studio_agent import undo
    try: return undo(owned_chat(sid), steps=(req.steps if req else 1))
    except ValueError as exc: raise HTTPException(400, str(exc)) from None

@router.post('/chat/{sid}/redo')
async def redo_chat(sid: str):
    from .studio_agent import redo
    try: return redo(owned_chat(sid))
    except ValueError as exc: raise HTTPException(400, str(exc)) from None

@router.post('/chat/{sid}/rewind')
async def rewind_chat(sid: str, req: ChatRewind):
    from .studio_agent import rewind
    try: return rewind(owned_chat(sid), req)
    except ValueError as exc: raise HTTPException(400, str(exc)) from None

@router.get('/chat/{sid}/artifacts')
def chat_artifacts(sid: str):
    return list(owned_chat(sid).get('artifacts') or [])

def owned_selection(sid, ident):
    result = owned_chat(sid).get('selections',{}).get(ident)
    if result is None: raise HTTPException(404, '筛选结果不存在')
    return result

@router.get('/chat/{sid}/selections/{ident}/result')
def selection_result(sid: str, ident: str):
    return owned_selection(sid, ident)

@router.get('/chat/{sid}/selections/{ident}/export.json')
def selection_json(sid: str, ident: str):
    result = owned_selection(sid, ident)
    return Response(json.dumps(result,ensure_ascii=False,indent=2),media_type='application/json',
        headers={'Content-Disposition':f'attachment; filename="cagenmol-selection-{result["job_id"]}.json"'})

@router.get('/chat/{sid}/selections/{ident}/export.csv')
def selection_csv(sid: str, ident: str):
    result = owned_selection(sid, ident)
    buf = io.StringIO(); writer = csv.DictWriter(buf,fieldnames=['rank','smiles','source_job','source_rank','elements',*SCALAR_SLOTS])
    writer.writeheader()
    for c in result['candidates']:
        writer.writerow(dict(rank=c['rank'],smiles=c['smiles'],source_job=c['source']['job_id'],source_rank=c['source']['rank'],
            elements=','.join(c['verification']['elements']),**{k:c['computed'][k] for k in SCALAR_SLOTS}))
    return Response(buf.getvalue(),media_type='text/csv',headers={'Content-Disposition':f'attachment; filename="cagenmol-selection-{result["job_id"]}.csv"'})


# ---- Interactive 2D Atom/Fragment Selection Studio --------------------------
@router.post('/molecule/interactive-map')
def molecule_interactive_map(payload: dict):
    from .studio_interactive import interactive_molecule_map
    if not isinstance(payload, dict):
        raise HTTPException(422, '请求体必须是 JSON 对象')
    try:
        smiles = str(payload.get('smiles') or '')
        width = int(payload.get('width', 460))
        height = int(payload.get('height', 270))
        return interactive_molecule_map(smiles, width=width, height=height)
    except (ValueError, TypeError) as exc:
        raise HTTPException(422, str(exc)) from None


@router.post('/molecule/selection-to-smarts')
def molecule_selection_to_smarts(payload: dict):
    from .studio_interactive import atoms_to_smarts
    if not isinstance(payload, dict):
        raise HTTPException(422, '请求体必须是 JSON 对象')
    atoms = payload.get('atom_indices')
    if not isinstance(atoms, list) or not all(isinstance(x, int) and not isinstance(x, bool) for x in atoms):
        raise HTTPException(422, 'atom_indices 必须是整数数组')
    try:
        smiles = str(payload.get('smiles') or '')
        return atoms_to_smarts(smiles, atoms)
    except (ValueError, TypeError) as exc:
        raise HTTPException(422, str(exc)) from None


# ---- Persistent Owner-Scoped Shortlist & SAR Comparison Workbench -----------
@router.get('/shortlist')
def shortlist_list():
    from .studio_shortlist import list_items
    return list_items(visitors.owner())


@router.post('/shortlist')
def shortlist_add(payload: dict):
    from .studio_shortlist import upsert_item
    try:
        return upsert_item(visitors.owner(), payload)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None


@router.patch('/shortlist/{item_id}')
def shortlist_patch(item_id: str, payload: dict):
    from .studio_shortlist import update_item
    try:
        return update_item(
            visitors.owner(),
            item_id,
            tag=payload.get('tag'),
            label=payload.get('label'),
            note=payload.get('note'),
        )
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from None
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None


@router.delete('/shortlist/{item_id}')
def shortlist_delete(item_id: str):
    from .studio_shortlist import delete_item
    try:
        delete_item(visitors.owner(), item_id)
        return {'ok': True}
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from None
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None


@router.get('/shortlist/export.csv')
def shortlist_export_csv():
    from .studio_shortlist import export_csv
    return Response(
        export_csv(visitors.owner()),
        media_type='text/csv; charset=utf-8',
        headers={'Content-Disposition': 'attachment; filename="cagenmol-shortlist-sar.csv"'},
    )


@router.get('/shortlist/export.sdf')
def shortlist_export_sdf():
    from .studio_shortlist import export_sdf_with_report
    sdf_text, omitted = export_sdf_with_report(visitors.owner())
    if omitted and not sdf_text:
        raise HTTPException(422, f"3D 构象生成失败，未能导出任何分子（省略条目: {', '.join(omitted)}）")
    headers = {'Content-Disposition': 'attachment; filename="cagenmol-shortlist-3d.sdf"'}
    if omitted:
        headers['X-Shortlist-Omitted-Count'] = str(len(omitted))
        headers['X-Shortlist-Omitted-Ids'] = ','.join(omitted[:32])
    return Response(
        sdf_text,
        media_type='chemical/x-mdl-sdfile',
        headers=headers,
    )


@router.get('/shortlist/export.md')
def shortlist_export_md():
    from .studio_shortlist import export_markdown
    return Response(
        export_markdown(visitors.owner()),
        media_type='text/markdown; charset=utf-8',
        headers={'Content-Disposition': 'attachment; filename="cagenmol-shortlist-report.md"'},
    )
