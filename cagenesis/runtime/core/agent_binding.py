"""Target-scoped binding evidence participates in explicit task acceptance.

Chemical eligibility permits validation, never final delivery by itself. Raw
prediction artifacts remain authoritative; these values are computational proxies.
"""
import hashlib
import json
import math

from .studio_chem import canonical

ENDPOINTS = ('affinity_pred_value', 'affinity_probability_binary')


def scope(value):
    obj = value.model_dump() if hasattr(value, 'model_dump') else value
    return dict(pocket_id=obj['pocket_id'], use_msa_server=bool(obj.get('use_msa_server', False)),
                protein_chains=sorted(set(obj.get('protein_chains') or [])))


def key(value, smiles):
    return hashlib.sha256(json.dumps(dict(scope=scope(value), smiles=canonical(smiles)),
                                    sort_keys=True).encode()).hexdigest()


def remember(state, result, request):
    if result.get('status') not in ('ok', 'partial'):
        return
    requested = request.model_dump() if hasattr(request, 'model_dump') else request
    allowed = {(canonical(r['smiles']), r['source_job_id'], r['source_rank'])
               for r in requested.get('candidates', [])}
    ledger = state.setdefault('binding_evidence', {})
    for row in result.get('results', []):
        if row.get('status') != 'ok':
            continue
        if (canonical(row['smiles']), row.get('source_job_id'), row.get('source_rank')) not in allowed:
            continue
        values = {name: row.get(name) for name in ENDPOINTS}
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
               for v in values.values()):
            continue
        if not 0 <= values['affinity_probability_binary'] <= 1:
            continue
        # The caller validates source identity before inference. Keep it with the evidence.
        ledger[key(request, row['smiles'])] = dict(smiles=canonical(row['smiles']), target=scope(request),
            values=values, validation_id=result.get('validation_id'), provenance=result.get('provenance', {}),
            source_job_id=row.get('source_job_id'), source_rank=row.get('source_rank'))
    while len(ledger) > 512:
        del ledger[next(iter(ledger))]


def evaluate(smiles, goal, evidence):
    if goal is None:
        return [], {}
    entry = evidence.get(key(goal, smiles)) or {}
    values = entry.get('values') or {}
    failures = []
    for endpoint in ENDPOINTS:
        bound = getattr(goal, endpoint)
        if bound is None:
            continue
        value = values.get(endpoint)
        if (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
                or endpoint == 'affinity_probability_binary' and not 0 <= value <= 1):
            failures.append('binding_missing:' + endpoint)
        elif not bound.contains(value):
            failures.append('binding:' + endpoint)
    return failures, entry


def refines(old, new):
    if not old:
        return True
    if not new or scope(old) != scope(new):
        return False
    for name in ENDPOINTS:
        before, after = old.get(name), new.get(name)
        if not before:
            continue
        if not after:
            return False
        for side, exclusive in (('lo', 'lo_exclusive'), ('hi', 'hi_exclusive')):
            value = before.get(side)
            if value is None:
                continue
            changed = after.get(side)
            if changed is None or (changed < value if side == 'lo' else changed > value):
                return False
            if changed == value and before.get(exclusive) and not after.get(exclusive):
                return False
    return True
