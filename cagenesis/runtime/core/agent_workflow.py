"""Durable task state and chemistry-verified, owner-scoped candidate selections.

No model-written code is executed here. Source rows are loaded through the authenticated
job API and recomputed with RDKit, never accepted from LLM-generated candidate lists.
"""
import copy
import hashlib
import json
import time
import uuid
from collections import Counter
from typing import Literal
from pydantic import Field, field_validator
from rdkit import Chem
from rdkit import rdBase
from rdkit.Chem import rdMolDescriptors
from .studio_schema import StrictModel, MolecularConstraints
from .studio_chem import canonical, descriptors, similarity

MAX_CALLS = 48
MAX_JOBS = 10
MAX_POOL = 384

class PlanStep(StrictModel):
    label: str = Field(min_length=1, max_length=140)
    status: Literal['pending', 'active', 'done', 'blocked'] = 'pending'

class UpdatePlan(StrictModel):
    goal: str = Field(min_length=1, max_length=500)
    steps: list[PlanStep] = Field(min_length=1, max_length=8)
    constraints: MolecularConstraints = Field(default_factory=MolecularConstraints)
    target_count: int | None = Field(None, ge=1, le=64, description='Required unique accepted molecules; null for analysis/research with no candidate deliverable.')
    note: str = Field('', max_length=500, description='Concise progress/assumptions or reason for changing the strategy, not private reasoning.')
    reuse_previous: bool = Field(True, description='Reuse prior source jobs on a follow-up. Set false only when the user asks for a new independent design, not when a batch fails.')

class InspectCandidates(StrictModel):
    job_ids: list[str] = Field(default_factory=list, max_length=16, description='Source CAGenMol job IDs. Empty uses current plan source jobs. All candidates, not only the LLM preview, are checked.')
    sort_by: Literal['source','qed','sa','mw','logp','mr','qvina','smina','similarity'] = Field('source', description='Default preserves model ranking within source jobs. Explicit descriptor/score ranking is optional; docking scores normally use descending=false.')
    descending: bool = True

    @field_validator('job_ids')
    @classmethod
    def identifiers(cls, values):
        import re
        if any(not re.fullmatch('[a-f0-9]{12}', value) for value in values): raise ValueError('任务编号无效')
        return values


def checks(smiles, rules):
    smi = canonical(smiles)
    mol = Chem.MolFromSmiles(smi)
    if any(atom.GetAtomicNum()==0 for atom in mol.GetAtoms()):
        raise ValueError('候选包含未指定原子，不能通过元素验证')
    elements = {a.GetSymbol() for a in mol.GetAtoms() if a.GetAtomicNum() > 1}
    computed = dict(descriptors(smi))
    computed.update(tpsa=rdMolDescriptors.CalcTPSA(mol),hbd=rdMolDescriptors.CalcNumHBD(mol),hba=rdMolDescriptors.CalcNumHBA(mol),
        rotatable_bonds=rdMolDescriptors.CalcNumRotatableBonds(mol),rings=rdMolDescriptors.CalcNumRings(mol),
        aromatic_rings=rdMolDescriptors.CalcNumAromaticRings(mol),heavy_atoms=mol.GetNumHeavyAtoms(),formal_charge=Chem.GetFormalCharge(mol))
    failures = []
    if rules.allowed_elements and not elements <= set(rules.allowed_elements): failures.append('allowed_elements')
    if not set(rules.required_elements) <= elements: failures.append('required_elements')
    if elements & set(rules.forbidden_elements): failures.append('forbidden_elements')
    for key, interval in rules.property_ranges.items():
        value = computed[key]
        if not interval.contains(value): failures.append('property:'+key)
    for index, pattern in enumerate(rules.required_smarts):
        if not mol.HasSubstructMatch(Chem.MolFromSmarts(pattern), recursionPossible=False, useChirality=True): failures.append('required_smarts:'+str(index+1))
    for index, pattern in enumerate(rules.forbidden_smarts):
        if mol.HasSubstructMatch(Chem.MolFromSmarts(pattern), recursionPossible=False, useChirality=True): failures.append('forbidden_smarts:'+str(index+1))
    sim = similarity(smi, rules.reference_smiles) if (rules.min_similarity is not None or rules.max_similarity is not None) else None
    if rules.min_similarity is not None and sim is not None and sim < rules.min_similarity: failures.append('similarity')
    if rules.max_similarity is not None and sim is not None and sim > rules.max_similarity: failures.append('max_similarity')
    if rules.exclude_reference and smi == rules.reference_smiles: failures.append('unchanged_reference')
    if rules.scaffold_policy != 'any' and rules.reference_smiles:
        ref_scaf = descriptors(rules.reference_smiles).get('scaffold', '')
        cand_scaf = computed.get('scaffold', '')
        if rules.scaffold_policy == 'preserve' and (not ref_scaf or cand_scaf != ref_scaf):
            failures.append('scaffold_preserve')
        elif rules.scaffold_policy == 'novel' and (not cand_scaf or (ref_scaf and cand_scaf == ref_scaf)):
            failures.append('scaffold_novel')
    return smi, computed, sorted(elements), failures, sim


def refines(old, new):
    """Permit correcting an incomplete plan by adding constraints, never weakening it."""
    from .agent_binding import refines as binding_refines
    if not binding_refines(old.get('binding'), new.get('binding')): return False
    if old['allowed_elements'] and (not new['allowed_elements'] or not set(new['allowed_elements']) <= set(old['allowed_elements'])): return False
    for key in ('required_elements','forbidden_elements','required_smarts','forbidden_smarts'):
        if not set(old[key]) <= set(new[key]): return False
    for key, bounds in {**{'rdkit:'+k:v for k,v in old['property_ranges'].items()}, **{'admet:'+k:v for k,v in old.get('admet_ranges',{}).items()}}.items():
        kind, endpoint = key.split(':',1)
        after = new['property_ranges' if kind=='rdkit' else 'admet_ranges'].get(endpoint)
        if after is None: return False
        if bounds['lo'] is not None and (after['lo'] is None or after['lo'] < bounds['lo'] or (after['lo'] == bounds['lo'] and not after.get('lo_exclusive', False) and bounds.get('lo_exclusive', False))): return False
        if bounds['hi'] is not None and (after['hi'] is None or after['hi'] > bounds['hi'] or (after['hi'] == bounds['hi'] and not after.get('hi_exclusive', False) and bounds.get('hi_exclusive', False))): return False
    if old.get('exclude_reference') and (not new.get('exclude_reference') or old['reference_smiles'] != new['reference_smiles']): return False
    if old['min_similarity'] is not None and (new['reference_smiles'] != old['reference_smiles'] or new['min_similarity'] is None or new['min_similarity'] < old['min_similarity']): return False
    if old.get('max_similarity') is not None and (new.get('reference_smiles') != old.get('reference_smiles') or new.get('max_similarity') is None or new['max_similarity'] > old['max_similarity']): return False
    if old.get('scaffold_policy', 'any') != 'any' and (new.get('scaffold_policy') != old['scaffold_policy'] or new.get('reference_smiles') != old.get('reference_smiles')): return False
    if old.get('distinct_murcko') and not new.get('distinct_murcko'): return False
    if old.get('max_pairwise_similarity') is not None and (new.get('max_pairwise_similarity') is None or new['max_pairwise_similarity'] > old['max_pairwise_similarity']): return False
    return True


def update_plan(s, args):
    old = s.get('workflow', {})
    revision = s.get('input_revision', 0)
    # A strategy may change on observations, but the user's acceptance criteria may not
    # silently be loosened in the same turn to manufacture success.
    if old.get('input_revision') == revision and (not refines(old['constraints'],args.constraints.model_dump()) or (old['target_count'] is not None and (args.target_count is None or args.target_count < old['target_count']))):
        raise ValueError('本轮验收条件已固定；可以调整步骤和策略，不能自行改变硬条件或数量。需要用户的新指示才可修改。')
    changed = old.get('constraints') != args.constraints.model_dump() or old.get('target_count') != args.target_count
    fresh = not args.reuse_previous and old.get('input_revision') != revision
    s['workflow'] = dict(args.model_dump(), input_revision=revision, revision=old.get('revision',0)+1,
        status='active', source_jobs=[] if fresh else old.get('source_jobs',[]), requests={} if fresh else old.get('requests',{}),
        assessment=None if changed or fresh else old.get('assessment'), selection_id=None if changed or fresh else old.get('selection_id'), updated_at=time.time())
    if not changed and not fresh:
        for key in ('recovery', 'review'):
            if key in old: s['workflow'][key] = old[key]
    if old.get('known_seeds'):
        s['workflow']['known_seeds'] = list(old['known_seeds'])
    # Clear absorbing stagnation/budget locks on a new user turn ("继续") while keeping resource guard rules intact.
    if old.get('input_revision') != revision:
        rec = s['workflow'].get('recovery')
        if rec and rec.get('stop_reason') in ('stagnation', 'budget_exhausted', 'strategy_exhausted'):
            s['workflow']['recovery'] = {
                k: v for k, v in rec.items()
                if k not in ('stop_reason', 'exhausted_budget')
            }
            s['workflow']['recovery']['consecutive_no_progress'] = 0
            s['workflow'].pop('review', None)
    if (old.get('recovery') or {}).get('stop_reason') == 'resource_unavailable':
        if old.get('input_revision') == revision:
            s['workflow']['recovery'] = old['recovery']
        else:
            recovery = s['workflow'].get('recovery')
            if recovery:
                s['workflow']['recovery'] = {k:v for k,v in recovery.items()
                    if k != 'stop_reason' and not k.startswith('resource_')}
            s['workflow'].pop('review', None)
    return memory(s)


def memory(s):
    plan = s.get('workflow')
    if not plan: return {'plan':None}
    return {k: v for k,v in plan.items() if k != 'requests'}


def compact_memory(s):
    """Bounded, prefix-cache-friendly working memory summary for LLM context."""
    plan = s.get('workflow')
    if not plan:
        return None
    out = {
        'goal': plan.get('goal'),
        'status': plan.get('status'),
        'target_count': plan.get('target_count'),
        'input_revision': plan.get('input_revision'),
        'steps': plan.get('steps', []),
        'constraints': plan.get('constraints', {}),
        'source_jobs': plan.get('source_jobs', []),
        'selection_id': plan.get('selection_id'),
        'note': (plan.get('note') or '')[:300],
    }
    a = plan.get('assessment')
    if a:
        out['assessment'] = {
            k: a.get(k) for k in ('checked', 'unique', 'accepted', 'delivered', 'target', 'missing', 'satisfied', 'validation_ready', 'rejection_counts')
            if k in a
        }
        if a.get('near_misses'):
            out['top_near_misses'] = [
                {'smiles': r.get('smiles'), 'failures': r.get('failures'), 'distance': round(float(r.get('distance', 0)), 3)}
                for r in a['near_misses'][:4]
            ]
    if plan.get('recovery'):
        rec = plan['recovery']
        out['recovery'] = {
            'attempts_count': len(rec.get('attempts') or []),
            'consecutive_no_progress': rec.get('consecutive_no_progress', 0),
            'stop_reason': rec.get('stop_reason'),
        }
    if plan.get('review'):
        rev = plan['review']
        out['review'] = {'action': rev.get('action'), 'selection_id': rev.get('selection_id')}
    return out


def assessment_signature(plan) -> str:
    a = (plan or {}).get('assessment') or {}
    payload = {
        'jobs': sorted((plan or {}).get('source_jobs') or []),
        'delivered': a.get('delivered', 0),
        'accepted': a.get('accepted', 0),
        'rejections': sorted((a.get('rejection_counts') or {}).items()),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def verify_candidates(s, args):
    from .studio_api import get_job, result_public
    plan = s.get('workflow')
    if not plan or plan.get('input_revision') != s.get('input_revision',0):
        raise ValueError('先调用 update_plan，明确当前用户目标、验收条件和步骤。')
    ids = list(dict.fromkeys(args.job_ids or plan.get('source_jobs',[])))[-16:]
    if not ids: raise ValueError('还没有来源任务，请先生成或指定本账户已有的任务编号。')
    # Validate all ownership and terminal status before mutating the selection.
    # Enforce molecular provenance: prediction-only jobs (task=='predict') cannot smuggle
    # model-invented SMILES into discovery verification.
    sources = []
    for jid in ids:
        res = result_public(get_job(jid))
        if res.get('task') == 'predict':
            continue
        sources.append((jid, res))
    if not sources:
        raise ValueError('没有可用的生成/编辑来源任务（predict 预测任务不能作为候选发现来源）；请先调用 run_cagenmol 生成或编辑分子。')
    selections = s.setdefault('selections', {})
    # Prune oldest unreferenced selections instead of hard-failing long multi-turn sessions.
    if len(selections) >= 64:
        keep_id = plan.get('selection_id')
        for old_id in list(selections.keys()):
            if len(selections) < 60:
                break
            if old_id != keep_id:
                selections.pop(old_id, None)
    rules = MolecularConstraints.model_validate(plan['constraints'])
    seen = set(); accepted = []; rejected = []; reasons = Counter(); total = 0
    validation_candidates = []
    edit_seeds = []
    for jid, result in sources:
        if result.get('seed_smiles') and result['task'] in ('edit','mask_edit','cp_llr_edit','scaffold_hop','adafo'):
            edit_seeds.append(dict(smiles=canonical(result['seed_smiles']), source_job_id=jid, kind='source_seed_baseline'))
    for jid, result in sources:
        for row in result['candidates']:
            total += 1
            try:
                smi, computed, elements, failures, sim = checks(row['smiles'], rules)
            except ValueError:
                rejected.append({'job_id':jid,'rank':row.get('rank'),'reasons':['invalid_smiles']}); reasons['invalid_smiles'] += 1; continue
            from .agent_admet import evaluate
            admet_failures, admet = evaluate(smi, rules.admet_ranges, s.get('admet_evidence', {}))
            failures.extend(admet_failures)
            if smi in seen:
                reasons['duplicate'] += 1; continue
            seen.add(smi)
            candidate = copy.deepcopy(row)
            parent_smi = candidate.get('parent_smiles') or result.get('seed_smiles') or rules.reference_smiles
            if parent_smi and not candidate.get('parent_smiles'):
                candidate['parent_smiles'] = parent_smi
                candidate['parent_computed'] = result.get('seed_computed') or descriptors(parent_smi)
            candidate.update(smiles=smi, computed=computed, verification={'passed':not failures,'elements':elements,'similarity':sim},
                             source={'job_id':jid,'rank':row['rank'],'pocket_id':result.get('pocket_id'),'operator':result.get('task')})
            if admet: candidate['admet'] = admet
            if not failures and rules.binding:
                eligible = copy.deepcopy(candidate)
                eligible['verification'].update(passed=False, chemical_admet_passed=True, binding_pending=True)
                validation_candidates.append(eligible)
            from .agent_binding import evaluate as evaluate_binding
            binding_failures, binding = evaluate_binding(smi, rules.binding, s.get('binding_evidence', {})) if not failures else ([], {})
            if not failures and rules.binding:
                validation_candidates[-1]['verification'].update(
                    binding_pending=any(x.startswith('binding_missing:') for x in binding_failures),
                    binding_passed=not binding_failures)
            failures.extend(binding_failures)
            if binding: candidate['binding'] = binding
            if failures:
                reasons.update(failures)
                rejected_row={'job_id':jid,'rank':row['rank'],'reasons':failures,'elements':elements}
                from .agent_decisions import near_miss
                rejected_row['admet'] = admet
                rejected_row['binding'] = binding
                rejected_row.update(near_miss(smi, computed, elements, failures, sim,
                    {'job_id':jid,'rank':row['rank'],'smiles':smi}, rules, admet.get('values',{}), binding.get('values',{})))
                rejected.append(rejected_row)
                continue
            candidate['verification']['passed'] = True
            accepted.append(candidate)
    if args.sort_by != 'source':
        def score(candidate):
            if args.sort_by in ('qvina','smina'): return (candidate.get('docking') or {}).get(args.sort_by)
            if args.sort_by == 'similarity':
                verified = candidate['verification']['similarity']
                return verified if verified is not None else candidate.get('similarity')
            return candidate['computed'][args.sort_by]
        known = [c for c in accepted if score(c) is not None]
        missing = [c for c in accepted if score(c) is None]
        accepted = sorted(known,key=score,reverse=args.descending) + missing
    target = plan.get('target_count')
    limit = target or 64
    if rules.distinct_murcko or rules.max_pairwise_similarity is not None:
        from .studio_chem import select_diverse_portfolio
        scored_acc = [(row, float(len(accepted) - idx), row['computed'].get('scaffold', '')) for idx, row in enumerate(accepted)]
        delivered = select_diverse_portfolio(
            scored_acc,
            k=limit,
            max_tanimoto=rules.max_pairwise_similarity,
            require_distinct_scaffold=bool(rules.distinct_murcko),
        )
    else:
        delivered = accepted[:limit]
    for rank, row in enumerate(delivered,1): row['rank'] = rank
    latest_sal_traj = []
    for _, res in reversed(sources):
        sal = next((st for st in (res.get('trajectory') or []) if isinstance(st, dict) and st.get('token_saliency')), None)
        if sal:
            latest_sal_traj = [sal]
            break
    near = sorted([r for r in rejected if 'property_gaps' in r], key=lambda r: (len(r.get('other_failures',[])), r.get('distance',999), len(r['reasons'])))[:12]
    assessment = dict(checked=total, unique=len(seen), accepted=len(accepted), delivered=len(delivered), target=target,
        validation_ready=len(validation_candidates),
        missing=max(0,(target or 0)-len(delivered)), satisfied=bool(target is not None and len(delivered)>=target),
        portfolio_diverse=bool(rules.distinct_murcko or rules.max_pairwise_similarity is not None),
        rejection_counts=dict(reasons), rejected=rejected[:100], edit_seeds=edit_seeds[-8:], near_misses=near, constraints=plan['constraints'], source_jobs=ids)
    ident = uuid.uuid4().hex[:12]
    base = f'/api/studio/chat/{s["id"]}/selections/{ident}'
    sel_seed = rules.reference_smiles or next((r.get('seed_smiles') for _, r in reversed(sources) if r.get('seed_smiles')), None)
    artifact = dict(job_id=ident, task=sources[-1][1]['task'], request=sources[-1][1]['request'], candidates=delivered,
        validation_candidates=validation_candidates,
        warnings=[], trajectory=latest_sal_traj, assessment=assessment, selection=True, export_base=base,
        seed_smiles=sel_seed, seed_computed=descriptors(sel_seed) if sel_seed else None,
        pocket_id=sources[-1][1].get('pocket_id') if len({r.get('pocket_id') for _,r in sources})==1 else None,
        provenance={'method':'RDKit, ADMET and target-scoped Boltz bounds' if rules.binding else 'RDKit constraints plus recorded ADMET-AI predicted bounds' if rules.admet_ranges else 'RDKit constraint verification','source_jobs':','.join(ids),'rdkit_version':rdBase.rdkitVersion,
                    'criteria_sha256':fingerprint(plan['constraints']),'goal':plan['goal'],'created_at':time.time(), 'input_revision':s.get('input_revision',0)},
        stats={'delivered':len(delivered),'elapsed_seconds':sum(r.get('stats',{}).get('elapsed_seconds',0) for _,r in sources),
               'unique_scaffolds':len({r['computed']['scaffold'] for r in delivered})})
    if assessment['missing']: artifact['warnings'].append('验证后的候选数量尚未达到目标。')
    if plan.get('input_revision') != s.get('input_revision',0):
        raise ValueError('筛选期间用户已更新要求，请更新计划后重新验证。')
    s.setdefault('selections',{})[ident] = artifact
    plan.update(source_jobs=ids, assessment={k:v for k,v in assessment.items() if k!='rejected'},selection_id=ident,updated_at=time.time())
    return dict(plan['assessment'], selection_id=ident, export_base=base, candidates=delivered[:12],
                validation_candidates=validation_candidates[:12],
                shown_to_llm=min(12,len(delivered)), note='All source rows were checked. Preview is bounded; complete accepted structures and rejection reasons are in the saved selection.')


def fingerprint(request):
    return hashlib.sha256(json.dumps(request,sort_keys=True).encode()).hexdigest()


def needs_more(s):
    """True only when a workflow plan active on the current input_revision has an unmet target_count."""
    p = s.get('workflow')
    if not p or not p.get('target_count'):
        return False
    if p.get('input_revision') != s.get('input_revision', 0):
        return False
    return not (p.get('assessment') or {}).get('satisfied')


def final_state(s, exhausted=False):
    p = s.get('workflow')
    if not p:
        return
    # Preserve completed/prior workflow status during unrelated follow-up Q&A turns.
    if p.get('input_revision') != s.get('input_revision', 0):
        return
    p['status'] = 'partial' if needs_more(s) else ('verified' if p.get('target_count') else 'done')
    if p['status'] in ('verified', 'done'):
        for step in p.get('steps') or []:
            if step.get('status') in ('pending', 'active'):
                step['status'] = 'done'
    p['updated_at'] = time.time()
    if exhausted: p['stop_reason'] = '本轮预算或时限已用尽；保留已验证的结果与计划，可继续。'
