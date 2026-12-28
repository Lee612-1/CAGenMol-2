"""Evidence-based recovery and explicit wait-for-user decisions; no model execution here."""
import time
import re
from typing import Literal
from pydantic import Field
from .studio_schema import StrictModel, MolecularConstraints, BOUNDS
from .admet_endpoints import ENDPOINTS

GENERATORS = ('de_novo', 'property', 'pocket', 'joint')
SCALES = dict(logp=2.5, mw=130, qed=.17, sa=.86, mr=37, tpsa=50, hbd=2, hba=4,
              rotatable_bonds=4, rings=3, aromatic_rings=2, heavy_atoms=15, formal_charge=1)
PROPERTY_TERMS = ('logp', 'log p', 'qed', 'mw', 'molecular weight', '分子量', 'sa',
                  'synthetic accessibility', '合成可及性', 'mr', 'molar refractivity', '摩尔折射率',
                  '溶解度', '肝毒性', '心脏毒性', '渗透性', '致突变') + tuple(key.lower() for key in ENDPOINTS)


def ambiguity_hint(message, language='zh'):
    """Detect the narrow class of numeric-property requests whose target property is absent.

    This is a fail-closed routing guard, not a chemistry heuristic: ordinary requests such as
    “drug-like” remain model-directed, while an explicit ``property ... below/under`` request
    cannot silently turn into an arbitrary metric or an expensive GPU call.
    """
    text = (message or '').strip().lower()
    if not text or any(term in text for term in PROPERTY_TERMS):
        return None
    numeric = bool(re.search(r'(?:below|under|less than|greater than|above|小于|低于|大于|高于|未満|以下|以上)\s*[<≤>≥]?\s*[-+]?\d', text))
    generic = any(term in text for term in ('property', '性质', '指标', '特性', '性質'))
    if not (numeric and generic):
        return None
    if language == 'en':
        question = 'Which property should the bound apply to: logP, molecular weight (MW), QED, SA, or molar refractivity (MR)?'
    elif language == 'ja':
        question = 'どの性質に条件を適用しますか：logP、分子量（MW）、QED、SA、またはモル屈折率（MR）？'
    else:
        question = '请说明这个边界对应哪一种性质：logP、分子量（MW）、QED、SA 或摩尔折射率（MR）？'
    return dict(question=question, missing=['property_name'])


class AskClarification(StrictModel):
    question: str = Field(min_length=2, max_length=500, description='One concise question in the user language about the missing intent/input; combine closely related missing fields. Do not ask permission for routine work.')
    missing: list[str] = Field(min_length=1, max_length=4, description='Short names of the ambiguous/missing information, e.g. property name or starting molecule.')


class ReviewProgress(StrictModel):
    observation: str = Field(min_length=5, max_length=350, description='Brief evidence-based outcome: verified count, failed constraints and whether values improved. Not private reasoning.')
    action: Literal['continue_generation', 'optimize_candidates', 'cp_llr_edit', 'scaffold_hop', 'masked_edit', 'pocket_optimize', 'stop']
    reason: str = Field(min_length=5, max_length=350, description='What will change and why it addresses the observed shortfall, or why further attempts are unproductive.')


def ask_clarification(s, args):
    if any(len(item) > 100 for item in args.missing): raise ValueError('缺失信息名称过长')
    question = args.question.strip()
    if not question: raise ValueError('请提供需要用户回答的问题')
    s['clarification'] = dict(question=question, missing=args.missing, input_revision=s.get('input_revision', 0), status='pending')
    if s.get('workflow'): s['workflow']['status'] = 'needs_input'
    return dict(status='needs_input', question=question, missing=args.missing,
                notice='Wait for the user answer; no further tool actions in this response.')


def pending_question(s):
    q = s.get('clarification', {})
    return q.get('status') == 'pending' and q.get('input_revision') == s.get('input_revision', 0)


def near_miss(smiles, computed, elements, failures, sim, source, rules, admet_values=None, binding_values=None):
    gaps = []
    for key, bound in rules.property_ranges.items():
        if 'property:' + key not in failures: continue
        value = computed[key]
        delta = max((bound.lo-value) if bound.lo is not None else 0,
                    (value-bound.hi) if bound.hi is not None else 0, 0)
        gaps.append(dict(property=key, value=value, **bound.model_dump(), distance=max(delta/SCALES[key], 1e-6)))
    admet_gaps = []
    for key, bound in rules.admet_ranges.items():
        if 'admet:'+key not in failures: continue
        value = (admet_values or {}).get(key)
        if value is None: continue
        delta = max(bound.lo-value if bound.lo is not None else 0, value-bound.hi if bound.hi is not None else 0, 0)
        scale = max(1, abs(bound.lo or 0), abs(bound.hi or 0))
        admet_gaps.append(dict(property=key, value=value, **bound.model_dump(), distance=max(delta/scale,1e-6)))
    binding_gaps = []
    if rules.binding:
        from .agent_binding import ENDPOINTS as binding_endpoints
        for endpoint in binding_endpoints:
            bound = getattr(rules.binding, endpoint)
            value = (binding_values or {}).get(endpoint)
            if bound is None or value is None or 'binding:'+endpoint not in failures: continue
            delta = max(bound.lo-value if bound.lo is not None else 0,
                        value-bound.hi if bound.hi is not None else 0, 0)
            binding_gaps.append(dict(property=endpoint, value=value, **bound.model_dump(), distance=max(delta,1e-6)))
    other = [key for key in failures if not key.startswith(('property:', 'admet:', 'binding:'))]
    return dict(smiles=smiles, source=source, computed=computed, elements=elements,
                passed=False, failures=failures, property_gaps=gaps,
                other_failures=other, admet_gaps=admet_gaps, binding_gaps=binding_gaps,
                distance=sum(gap['distance'] for gap in gaps+admet_gaps+binding_gaps), similarity=sim)


def nearest_key(row):
    return len(row['other_failures']), row['distance'], len(row['failures'])


def edit_options(assessment):
    """Verified repair seeds may include an excluded, unchanged reference.

    Excluding the parent from final delivery must not prevent editing that parent.
    Structural violations and missing external evidence still block this path.
    A descriptor that already passes is not a new optimization objective: an
    unchanged but in-range parent remains available to masked/pocket editing.
    """
    rules = MolecularConstraints.model_validate(assessment['constraints'])
    options = []
    for row in assessment.get('near_misses', []):
        unchanged = (rules.exclude_reference and row['smiles'] == rules.reference_smiles
                     and 'unchanged_reference' in row['other_failures'])
        if set(row['other_failures']) - ({'unchanged_reference'} if unchanged else set()): continue
        gaps = list(row['property_gaps'])
        for gap in sorted(gaps, key=lambda g: -g['distance']):
            key = gap['property']
            if key not in BOUNDS: continue
            bound = rules.property_ranges[key]
            if bound.contains(gap['value']): continue
            lo = max(BOUNDS[key][0], bound.lo if bound.lo is not None else BOUNDS[key][0])
            hi = min(BOUNDS[key][1], bound.hi if bound.hi is not None else BOUNDS[key][1])
            if lo > hi: continue
            margin = min(SCALES[key]*.1, (hi-lo)/2)
            target = hi-margin if gap['value'] >= hi else lo+margin
            if not bound.contains(target): continue
            options.append(dict(source=row['source'], property=key, current=gap['value'], target=target,
                request=dict(task='edit', smiles=[row['smiles']], edit_property=key, target=target,
                             n=8, pool_size=8, iterations=3, children=4, similarity=.2)))
            break
    return options[:3]


def _operator_family(task: str) -> str:
    if task in GENERATORS:
        return 'generate'
    if task in ('cp_llr_edit', 'mask_edit', 'edit'):
        return 'local_edit'
    if task == 'scaffold_hop':
        return 'scaffold_hop'
    if task == 'adafo':
        return 'pocket_optimize'
    return task


def _allowed_edit_seeds(plan, assessment) -> set:
    seeds = {r['smiles'] for r in (assessment or {}).get('near_misses', []) + (assessment or {}).get('edit_seeds', []) if r.get('smiles')}
    ref = ((plan or {}).get('constraints') or {}).get('reference_smiles')
    if ref:
        seeds.add(ref)
    for smi in (plan or {}).get('known_seeds') or []:
        if smi:
            seeds.add(smi)
    return seeds


def record_attempt(plan, request, job_id):
    """Count distinct completed model jobs, not inspections, cached results or plan edits."""
    if request.task == 'predict' or not plan.get('assessment'): return
    if any(k.startswith(('admet_missing:', 'binding_missing:')) for k in plan['assessment'].get('rejection_counts', {})): return
    recovery = plan.setdefault('recovery', dict(attempts=[], consecutive_no_progress=0))
    if any(item['job_id'] == job_id for item in recovery['attempts']): return
    assessment = plan['assessment']
    nearest = assessment.get('near_misses', [])
    fitness = list(nearest_key(nearest[0])[:2]) if nearest else [999, 999]
    previous = recovery['attempts'][-1] if recovery['attempts'] else None
    improved = bool(previous and (
        assessment.get('delivered', 0) > previous.get('delivered', previous.get('accepted', 0))
        or assessment['accepted'] > previous['accepted']
        or fitness[0] < previous['fitness'][0]
        or (fitness[0] == previous['fitness'][0] and fitness[1] < previous['fitness'][1] - 1e-5)
    ))
    recovery['consecutive_no_progress'] = 0 if previous is None or improved else recovery['consecutive_no_progress']+1
    recovery['attempts'].append(dict(job_id=job_id, task=request.task, family=_operator_family(request.task),
        delivered=assessment.get('delivered', 0), accepted=assessment['accepted'], fitness=fitness,
        improved=improved, input_revision=plan['input_revision']))
    recovery['attempts'] = recovery['attempts'][-16:]
    # Stop on stagnation after 2 consecutive non-improving attempts in the SAME operator family,
    # or 3 consecutive non-improving attempts across different operator families.
    if not assessment['satisfied'] and recovery['consecutive_no_progress'] >= 2:
        last_two = recovery['attempts'][-2:]
        same_family = len(last_two) == 2 and last_two[0].get('family') == last_two[1].get('family')
        if same_family or recovery['consecutive_no_progress'] >= 3:
            recovery['stop_reason'] = 'stagnation'


def exhausted_budget(s):
    """Use executor counters, never the model's claim that its budget is spent."""
    budget = s.get('budget') or {}
    exhausted = []
    for name in ('tool_calls', 'gpu_jobs', 'generated_pool'):
        used, limit = budget.get(name), budget.get('max_' + name)
        if type(used) is int and type(limit) is int and 0 <= limit <= used:
            exhausted.append(name)
    return exhausted


def record_resource_stop(s, tool, result):
    """Only an executor's typed refusal can stop the current scientific plan."""
    plan = s.get('workflow') or {}
    if (result.get('resource_unavailable') is not True or result.get('status') == 'ok'
            or not plan or plan.get('input_revision') != s.get('input_revision', 0)
            or (plan.get('assessment') or {}).get('satisfied')):
        return False
    recovery = plan.setdefault('recovery', dict(attempts=[], consecutive_no_progress=0))
    recovery.update(stop_reason='resource_unavailable', resource_tool=tool,
                    resource_validation_id=result.get('validation_id'),
                    resource_error=str(result.get('reason') or 'Compute resources unavailable')[:1500])
    return True


def review_progress(s, args):
    plan = s.get('workflow') or {}
    assessment = plan.get('assessment')
    if not plan or plan.get('input_revision') != s.get('input_revision', 0):
        raise ValueError('先调用 update_plan 更新当前用户目标；review_progress 只用于已有候选评估后的复盘。')
    if (plan.get('recovery') or {}).get('stop_reason') == 'resource_unavailable':
        if args.action == 'stop':
            plan['review'] = dict(args.model_dump(), selection_id=plan.get('selection_id'), edit_options=[])
            return dict(plan['review'], assessment=assessment, recovery=plan['recovery'],
                        notice='Resource refusal recorded. Preserve evidence and report the incomplete goal; do not repeat computation.')
        raise ValueError('本轮因等待计算资源超时而停止；保留结果并报告未完成目标，不要重新生成或反复复盘。')
    if not assessment:
        if plan.get('source_jobs'):
            raise ValueError('已有来源任务尚未按当前计划评估。先调用 inspect_candidates，再根据实际缺口复盘。')
        raise ValueError('还没有候选评估，首批生成或修改不需要 review_progress。保持当前计划，直接调用 run_cagenmol；'
                         '若修改用户提供的母体，可先 predict_admet 或 inspect_edit_sites，再选择编辑方式。'
                         '生成候选后检查结果，再复盘；不要把母体预测当作已生成候选。')
    if assessment['satisfied']: raise ValueError('目标已满足，请交付已验证结果，不需要追加计算。')
    options = edit_options(assessment)
    recovery = plan.get('recovery') or {'attempts': [], 'consecutive_no_progress': 0}
    failed_generations = sum(a['task'] in GENERATORS for a in recovery['attempts'])
    if args.action == 'continue_generation' and options and failed_generations >= 2:
        raise ValueError('两次生成仍未满足性质条件；已有可编辑的近似候选，请改用 optimize_candidates，或复盘后停止。')
    if args.action in ('masked_edit', 'cp_llr_edit', 'scaffold_hop', 'pocket_optimize') and not _allowed_edit_seeds(plan, assessment):
        raise ValueError('局部优化需要真实来源候选、已准备口袋的共晶配体或已检索的参考化合物，请先 inspect_candidates、prepare_pocket 或 lookup_compound。')
    if args.action == 'optimize_candidates' and not options:
        raise ValueError('没有满足其它硬条件、且可用 edit 改进的来源候选；请改变生成策略或报告能力限制。')
    exhausted = exhausted_budget(s)
    if args.action == 'stop' and len(recovery['attempts']) < 2 and not exhausted:
        raise ValueError('一次失败尚不足以判定无效，请先尝试不同策略；缺少关键输入则用 ask_clarification。')
    from .agent_workflow import assessment_signature
    plan['review'] = dict(args.model_dump(), selection_id=plan['selection_id'], state_sig=assessment_signature(plan), edit_options=options)
    plan['note'] = args.observation + ' ' + args.reason
    if args.action == 'stop':
        plan.setdefault('recovery', recovery)['stop_reason'] = 'budget_exhausted' if exhausted else 'strategy_exhausted'
        if exhausted:
            recovery['exhausted_budget'] = exhausted
    return dict(plan['review'], assessment=assessment, recovery=recovery,
                notice='Near misses are not accepted results. Run edits on source SMILES and recheck every original criterion.')


def guard_recovery(plan, request):
    assessment = (plan or {}).get('assessment')
    if ((plan or {}).get('recovery') or {}).get('stop_reason') == 'resource_unavailable':
        raise ValueError('本轮任务因等待计算资源超时而停止，请保留结果并说明未完成目标，不要立即重复提交。')
    if request.task == 'predict' or not assessment: return
    if assessment['satisfied']: raise ValueError('目标数量和硬条件已满足，请交付结果。')
    if (plan.get('recovery') or {}).get('stop_reason'):
        raise ValueError('本轮已因连续无进展或策略耗尽停止，请报告实际缺口。')
    review = plan.get('review') or {}
    from .agent_workflow import assessment_signature
    same_state = bool(review.get('state_sig') and review.get('state_sig') == assessment_signature(plan))
    if review.get('selection_id') != plan.get('selection_id') and not same_state:
        raise ValueError('上一批仍有缺口。先调用 review_progress 根据 near_misses 和失败原因决定改策略，不能直接重复计算。')
    if review['action'] == 'optimize_candidates':
        choices = [o for o in review['edit_options'] if request.smiles == o['request']['smiles'] and request.edit_property == o['property']]
        if request.task != 'edit' or not choices:
            raise ValueError('本次复盘选择了定向编辑，请使用 edit_options 中真实来源的 SMILES 和性质。')
        bound = MolecularConstraints.model_validate(plan['constraints']).property_ranges[request.edit_property]
        if not bound.contains(request.target): raise ValueError('编辑目标必须落在用户原有性质区间内，不能放宽条件。')
    elif review['action'] in ('masked_edit', 'cp_llr_edit', 'scaffold_hop', 'pocket_optimize'):
        seeds = _allowed_edit_seeds(plan, assessment)
        allowed_tasks = {
            'masked_edit': ('mask_edit', 'cp_llr_edit'),
            'cp_llr_edit': ('cp_llr_edit', 'mask_edit'),
            'scaffold_hop': ('scaffold_hop',),
            'pocket_optimize': ('adafo',),
        }[review['action']]
        if request.task not in allowed_tasks or (request.task != 'adafo' and (len(request.smiles) != 1 or request.smiles[0] not in seeds)) or (request.task == 'adafo' and request.smiles and request.smiles[0] not in seeds):
            raise ValueError('请使用复盘选定方式与真实来源候选（或已准备口袋共晶配体/已查证参考分子）执行优化。')
    elif review['action'] != 'continue_generation' or request.task not in GENERATORS:
        raise ValueError('请按复盘选择执行；改用局部优化前先更新 review_progress。')


def stopped(s):
    plan = s.get('workflow') or {}
    return plan.get('input_revision') == s.get('input_revision', 0) and bool((plan.get('recovery') or {}).get('stop_reason'))


def stop_message(s):
    plan = s['workflow']; assessment = plan.get('assessment') or {}
    recovery = plan.get('recovery') or {}; attempts = recovery.get('attempts', [])
    count, target = assessment.get('delivered', 0), plan['target_count']
    if recovery.get('stop_reason') == 'resource_unavailable':
        if recovery.get('resource_tool'):
            return {
                'zh': f'计算资源不足，验证未完成，本轮已停止追加计算。目前已验证 {count}/{target} 个符合全部条件的候选，目标尚未完成。已有候选、预测结果和原有条件均已保留，可在资源空闲后继续验证。',
                'en': f'Validation could not finish because compute resources were unavailable; further computation has stopped. Verified {count}/{target} candidates meeting every condition. The goal remains incomplete. Candidates, predictions and original criteria are saved for validation when resources are available.',
                'ja': f'計算リソース不足により検証が完了せず、追加計算を停止しました。全条件を満たす候補は {count}/{target} 件で、目標は未達です。候補、予測結果、元の条件は保存されています。リソースが空き次第、検証を続行できます。',
            }[s.get('language', 'zh')]
        return {
            'zh': f'计算资源等待超时，尚未开始的任务已停止排队。目前已验证 {count}/{target} 个符合条件的候选，目标尚未完成。已保留已有结果和原有条件，可在资源空闲后继续。',
            'en': f'The compute-resource wait timed out; the unstarted job was removed from the queue. Verified {count}/{target} matching candidates. The goal remains incomplete. Existing results and criteria are saved; continue when resources are available.',
            'ja': f'計算リソースの待機がタイムアウトし、未開始のタスクをキューから取り除きました。条件を満たす候補は {count}/{target} 件で、目標は未達です。結果と条件は保存されています。リソースが空き次第、続行できます。',
        }[s.get('language', 'zh')]
    labels = {'zh':{'property':'条件生成','de_novo':'从零生成','edit':'定向编辑','cp_llr_edit':'核心保护 Pure LLR 编辑','scaffold_hop':'3D 骨架跃迁','mask_edit':'局部掩码编辑','pocket':'口袋生成','joint':'联合生成','adafo':'口袋优化'},
              'en':{'property':'conditional generation','de_novo':'generation','edit':'property editing','cp_llr_edit':'CP-MIC Pure LLR edit','scaffold_hop':'3D scaffold hop','mask_edit':'masked edit','pocket':'pocket generation','joint':'joint generation','adafo':'pocket optimization'},
              'ja':{'property':'条件付き生成','de_novo':'生成','edit':'特性編集','cp_llr_edit':'CP-MIC Pure LLR編集','scaffold_hop':'3D骨格ホッピング','mask_edit':'局所マスク編集','pocket':'ポケット生成','joint':'複合条件生成','adafo':'ポケット最適化'}}
    lang=s.get('language','zh'); strategies=' → '.join(labels[lang].get(a['task'],a['task']) for a in attempts)
    nearest = (assessment.get('near_misses') or [])[:1]
    gap = '; '.join(f"{g['property']}={g['value']:.4g}" for g in nearest[0]['property_gaps']) if nearest else ''
    if nearest: gap += ' ('+', '.join(nearest[0]['failures'])+')'
    stagnation = recovery.get('stop_reason') == 'stagnation'
    budget = recovery.get('stop_reason') == 'budget_exhausted'
    if lang == 'zh':
        reason='本轮计算或工具预算已用尽，目标仍未完成' if budget else '连续两次尝试未增加合格数量，也未缩小与条件的距离' if stagnation else '已尝试多种步骤，本轮不再追加计算'
        return f'本轮完成 {len(attempts)} 次模型任务（{strategies}），已验证 {count}/{target} 个符合条件的候选。{reason}，已停止。'+(f'最接近但仍未达标的候选：{gap}。' if gap else '')+'已保留结果和原有条件；你可以调整目标、提供新的起始结构，或明确要求继续尝试。'
    if lang == 'ja':
        reason='計算またはツールの実行上限に達したため停止しました。目標は未達です。' if budget else '連続2回、適合数も条件との差も改善しなかったため停止しました。' if stagnation else '追加計算を停止しました。'
        return f'{len(attempts)} 件のモデルタスク（{strategies}）で適合候補は {count}/{target} 件です。{reason}'+(f'最も近い未達候補：{gap}。' if gap else '')+'結果と条件は保存されています。目標の調整、新しい初期構造、または続行を指定できます。'
    reason='The computation or tool budget is exhausted; the goal remains incomplete.' if budget else 'Two consecutive attempts improved neither the matching count nor the distance to the criteria, so execution stopped.' if stagnation else 'Further computation has stopped after these attempts.'
    return f'Completed {len(attempts)} model tasks ({strategies}); verified {count}/{target} matching candidates. {reason} '+(f'Closest, still failing candidate: {gap}. ' if gap else '')+'Results and criteria are saved. Adjust the target, provide another starting structure, or explicitly request more attempts.'
