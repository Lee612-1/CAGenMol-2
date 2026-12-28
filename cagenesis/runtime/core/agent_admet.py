"""ADMET-AI predictions with explicit provenance and no invented endpoint values."""
import json
import math
import os
from pathlib import Path
import threading
import time
import uuid
from . import visitors
from .config import settings
from .studio_chem import canonical
from .model_process import exclusive, model_env, run_process


def ready():
    return (os.environ.get('CAGEN_ADMET_ENABLED', '0') == '1'
            and Path(os.environ.get('CAGEN_ADMET_PYTHON', '/nonexistent')).is_file())


def collect_inputs(job_ids, smiles, *, skip_smiles=None, offset=0, limit=32):
    from .studio_api import get_job, result_public
    skip = set(skip_smiles or ())
    inputs = {}
    for job_id in job_ids:
        result = result_public(get_job(job_id))  # enforces ownership and completion
        for row in result['candidates']:
            smi = canonical(row['smiles'])
            if smi in skip:
                continue
            inputs.setdefault(smi, []).append(dict(job_id=job_id, rank=row['rank']))
    for smi in smiles:
        c = canonical(smi)
        inputs.setdefault(c, []).append(dict(kind='provided_input'))
    if not inputs:
        raise ValueError('没有需要预测的新分子（或所有分子已有 ADMET 记录）')
    total_unique = len(inputs)
    page_limit = min(32, max(1, int(limit)))
    if total_unique > page_limit or offset > 0:
        keys = list(inputs.keys())[offset:offset + page_limit]
        if not keys:
            raise ValueError(f'offset={offset} 超出可预测分子总数 ({total_unique})')
        inputs = {k: inputs[k] for k in keys}
    return inputs


def run(*, job_ids, smiles, skip_smiles=None, offset=0, limit=32, cancel=None):
    if not ready():
        return dict(status='unavailable', results=[], reason='ADMET-AI 环境尚未启用，没有运行预测。')
    inputs = collect_inputs(job_ids, smiles, skip_smiles=skip_smiles, offset=offset, limit=limit)
    cancel = cancel or threading.Event()
    root = settings.paths.work_root / 'admet'
    root.mkdir(parents=True, exist_ok=True)
    ident = uuid.uuid4().hex[:12]
    with exclusive(root / '.worker.lock'):
        dest = root / ident
        dest.mkdir()
        visitors.claim('admet', ident)
        (dest / 'input.json').write_text(json.dumps(list(inputs)))
        started = time.monotonic()
        run_process([os.environ['CAGEN_ADMET_PYTHON'], str(Path(__file__).with_name('admet_worker.py')),
                     str(dest / 'input.json'), str(dest / 'prediction.json')],
                    cwd=dest, log=dest / 'worker.log', env=model_env(), cancel=cancel, timeout_s=240)
        data = json.loads((dest / 'prediction.json').read_text())
        indexed = {canonical(r['smiles']): r['values'] for r in data['rows']}
        results = []
        for smi, sources in inputs.items():
            values = indexed.get(smi, {})
            valid = {key: float(value) for key, value in values.items()
                     if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
                     and (data['endpoints'].get(key, {}).get('task_type') != 'classification' or 0 <= value <= 1)}
            missing = sorted(set(data['endpoints']) - valid.keys())
            results.append(dict(smiles=smi, sources=sources, values=valid,
                                status='ok' if valid and not missing else 'incomplete', missing=missing))
        result = dict(status='ok' if all(r['status'] == 'ok' for r in results) else 'partial',
                      tool='ADMET-AI', prediction_id=ident, results=results, export_url=f'/api/studio/predictions/admet/{ident}/export',
                      endpoints=data['endpoints'], provenance=data['provenance'],
                      elapsed_seconds=round(time.monotonic()-started, 3),
                      caveat='模型预测用于候选优先级与迭代，不是实验 ADMET 或安全性结论；不同版本预测不可直接比较。')
        (dest / 'result.json').write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
        return result


def remember(state, result):
    if result.get('status') not in ('ok', 'partial'):
        return
    evidence = state.setdefault('admet_evidence', {})
    for row in result['results']:
        evidence[row['smiles']] = dict(values=row['values'], prediction_id=result['prediction_id'],
                                      provenance=result['provenance'], sources=row['sources'])
    # Bound session persistence; old results remain in owned prediction artifacts.
    while len(evidence) > 512:
        del evidence[next(iter(evidence))]


def evaluate(smiles, ranges, evidence):
    entry = evidence.get(smiles) or {}
    values = entry.get('values', {})
    failures = []
    for key, bound in ranges.items():
        value = values.get(key)
        if value is None or not isinstance(value, (int, float)) or not math.isfinite(value):
            failures.append('admet_missing:' + key)
        elif not bound.contains(value):
            failures.append('admet:' + key)
    return failures, entry
