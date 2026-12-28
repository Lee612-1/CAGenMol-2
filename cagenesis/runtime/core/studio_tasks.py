"""Real checkpoint inference for all seven paper workflows; one GPU worker."""
import random
import sys
import time
import math
from pathlib import Path
import numpy as np

from .config import settings, SCALAR_SLOTS
from .studio_schema import TaskRequest
from .studio_chem import canonical, descriptors, similarity

def _predict(sampler, smiles, known=None, cb=None):
    merged = {}
    for start in range(0, len(smiles), 8):
        if cb:
            cb('predict', '模型预测性质与不确定性', start, len(smiles))
        batch = smiles[start:start+8]
        # Never silently truncate a user molecule to the checkpoint context.
        for smi in batch:
            encoded = sampler._encode_safe(smi, False)
            n = len(sampler.tokenizer(encoded, add_special_tokens=False)['input_ids'])
            if n + 34 > sampler.model.config.model.max_position_embeddings:
                raise ValueError('分子超过模型上下文长度，请使用较小的分子')
        pred = sampler.predict_continuous(batch, known=known)
        for key, vals in pred.items():
            if any(not math.isfinite(float(v)) for v in vals):
                raise ValueError('模型返回了非有限性质数值；请更换输入或重新运行')
            merged.setdefault(key, []).extend(vals)
    return merged

def _distance(smi, properties):
    p = descriptors(smi)
    scales = dict(logp=2.5, mw=130, qed=.17, sa=.86, mr=37)
    dist = 0.
    for key, t in properties.items():
        lo, hi = (t.value, t.value) if t.mode == 'fixed' else (t.lo, t.hi)
        dist += max(lo - p[key], p[key] - hi, 0) / scales[key]
    return dist

def execute(req: TaskRequest, cb, job_dir: str) -> dict:
    from .generation import GenerationEngine, build_filter
    import torch
    started = time.monotonic()
    random.seed(req.seed)
    np.random.seed(req.seed)
    torch.manual_seed(req.seed)
    torch.cuda.manual_seed_all(req.seed)
    engine = GenerationEngine()
    cb('loading', '加载 CAGenMol-2 checkpoint', 0, 1)
    sampler = engine._sampler(build_filter(req.filter))
    record = None
    if req.pocket_id:
        from .pocket_prep import PocketPreparer
        record = PocketPreparer().load(req.pocket_id)
    warnings, trajectory = [], []
    docked = {}
    seed_smi = req.smiles[0] if req.smiles else None
    if req.task == 'predict':
        smiles = req.smiles
    elif req.task == 'mask_edit':
        from .agent_mask import generate as generate_masked
        smiles, mask_record = generate_masked(sampler, req, cb)
        trajectory.append(mask_record)
    elif req.task == 'cp_llr_edit':
        from .cagenesis_ops import execute_cp_llr_edit
        smiles, cp_record = execute_cp_llr_edit(sampler, req, record, cb)
        trajectory.append(cp_record)
        if req.docking != 'none' and smiles and record is not None:
            from .docking import DockingEngine
            dock = DockingEngine(n_procs=2)
            cb('dock', '对接与评分', 0, len(smiles))
            rows = dock.dock(smiles, record, job_dir, mode=req.docking, progress_cb=cb)
            docked.update({r['smiles']: r for r in rows})
            if req.docking == 'full':
                smiles.sort(key=lambda s: -docked[s]['consensus'])
            else:
                smiles.sort(key=lambda s: docked.get(s, {}).get('qvina') if docked.get(s, {}).get('qvina') is not None else 999.)
            smiles = smiles[:req.n]
            dock.export_poses([docked[s] for s in smiles if s in docked], record, job_dir)
        else:
            smiles.sort(key=lambda s: (_distance(s, req.properties), -descriptors(s)['qed']))
            smiles = smiles[:req.n]
    elif req.task == 'scaffold_hop':
        from .cagenesis_ops import execute_scaffold_hop
        smiles, hop_record = execute_scaffold_hop(sampler, req, record, cb)
        trajectory.append(hop_record)
        if req.docking != 'none' and smiles and record is not None:
            from .docking import DockingEngine
            dock = DockingEngine(n_procs=2)
            cb('dock', '对接与评分', 0, len(smiles))
            rows = dock.dock(smiles, record, job_dir, mode=req.docking, progress_cb=cb)
            docked.update({r['smiles']: r for r in rows})
            if req.docking == 'full':
                smiles.sort(key=lambda s: -docked[s]['consensus'])
            else:
                smiles.sort(key=lambda s: docked.get(s, {}).get('qvina') if docked.get(s, {}).get('qvina') is not None else 999.)
            smiles = smiles[:req.n]
            dock.export_poses([docked[s] for s in smiles if s in docked], record, job_dir)
        else:
            smiles.sort(key=lambda s: (_distance(s, req.properties), -descriptors(s)['qed']))
            smiles = smiles[:req.n]
    elif req.task == 'edit':
        sys.path.insert(0, str(settings.paths.scripts_dir))
        from eval_propopt_v3 import SaliencyEFO
        from eval_propopt_v2 import _mmr_topk
        from .cagenesis_ops import compute_pure_llr_profile
        ed = SaliencyEFO(sampler, req.edit_property, req.target, seed_smi,
                        mask_lo=.1, mask_hi=.5, softmax_temp=req.temperature,
                        randomness=.5, confidence_guided=True, sim_bonus=.5, seed=req.seed)
        _predict(sampler, [seed_smi])  # validate full context before saliency
        try:
            llr_prof = compute_pure_llr_profile(
                sampler, seed_smi, {req.edit_property: float(req.target)},
                pocket_rec=None, protect_core_mode='none', n_windows=3,
            )
            trajectory.append(dict(
                operator='pure_llr_saliency',
                parent_smiles=seed_smi,
                target_props={req.edit_property: float(req.target)},
                token_saliency=llr_prof['token_saliency'],
                saliency_svg=llr_prof.get('saliency_svg', ''),
                top_windows=[
                    {'span': [st, st + mw], 'tokens': llr_prof['tok_strs'][st:st + mw], 'mean_llr': round(raw_llr, 3), 'alert_bonus': round(a_bonus, 2), 'selection_score': round(sel_sc, 3)}
                    for st, mw, sel_sc, raw_llr, a_bonus in llr_prof['chosen_windows']
                ],
            ))
        except Exception:
            pass
        pool = [(seed_smi, float(ed._score([seed_smi])[0]))]
        visited = {seed_smi}
        for it in range(req.iterations):
            cb('edit', f'AdaFO-S 第 {it+1}/{req.iterations} 轮：定位并重写局部片段', it, req.iterations)
            parents = [s for s, _ in pool[:4]]
            fractions = [ed._mask_frac_for_parent(s) for s in parents]
            mutants = []
            for s, frac in zip(parents, fractions):
                cb('edit', f'局部编辑，第 {it+1} 轮', it, req.iterations)
                mutants.extend(ed._mutate([s]*req.children, [frac]*req.children))
            fresh = []
            for smi in mutants:
                try:
                    smi = canonical(smi)
                except ValueError:
                    continue
                if smi not in visited and similarity(smi, seed_smi) >= req.similarity:
                    visited.add(smi)
                    fresh.append(smi)
            scores = ed._score(fresh)
            pool = _mmr_topk(pool + list(zip(fresh, map(float, scores))), max(8, req.n))
            best = max(pool, key=lambda x: x[1])[0]
            trajectory.append(dict(iteration=it+1, candidates=len(visited),
                                   best_smiles=best, value=descriptors(best)[req.edit_property],
                                   similarity=similarity(best, seed_smi)))
        # The seed remains an explicit baseline rather than a fabricated edit.
        smiles = [s for s, _ in sorted(pool, key=lambda x: -x[1])[:req.n]]
        if smiles == [seed_smi]:
            warnings.append('本轮没有找到满足相似度约束的新结构，保留起始分子作为基线。可增加轮数或降低相似度。')
    else:
        cb('generate', '生成候选分子', 0, req.pool_size)
        if req.task == 'adafo' and seed_smi:
            smiles = [seed_smi]
            _predict(sampler, smiles)
        else:
            smiles = engine.generate(
                pocket_record=record, properties={k: v.model_dump() for k, v in req.properties.items()},
                n_target=max(req.n, req.pool_size), num_samples=8, softmax_temp=req.temperature,
                randomness=.5, top_p=.95, cfg_scale=req.cfg_scale,
                apply_medchem_filter=req.filter, seed=req.seed, max_rounds=20,
                progress_cb=lambda c, t, r: cb('generate', f'第 {r} 批 · {c}/{t} 个有效分子', c, t))
        valid = []
        for s in smiles:
            try:
                c = canonical(s)
                if c not in valid:
                    valid.append(c)
            except ValueError:
                pass
        smiles = valid
        if req.task == 'adafo' and smiles:
            sys.path.insert(0, str(settings.paths.scripts_dir))
            from efo_inference import EFO
            from generate_wetlab_candidates import DiverseEFO
            from .docking import DockingEngine
            dock = DockingEngine(n_procs=2)
            memo = {}
            def score(items):
                fresh = [s for s in items if s not in memo]
                if fresh:
                    cb('dock', f'AdaFO 对接 {len(fresh)} 个新候选', 0, len(fresh))
                    rows = dock.dock(fresh, record, job_dir, mode='fast', exhaustiveness=4)
                    for row in rows:
                        s = row['smiles']
                        d = descriptors(s)
                        sim = similarity(s, seed_smi) if seed_smi else 1.
                        binding = -row['qvina'] if row['qvina'] is not None else -100.
                        violation = max(.25-d['qed'], 0) + max(d['sa']-6, 0) + max(req.similarity-sim, 0)
                        if row['qvina'] is None:
                            violation += 100
                        memo[s] = [binding, d['qed'], -d['sa'], violation]
                        docked[s] = row
                return np.array([memo[s] for s in items], dtype=np.float32).reshape(-1, 4)
            ed = EFO(sampler, record, score_fn=score, qed_cond=None, sa_cond_raw=None,
                     softmax_temp=req.temperature, randomness=.5, selection='pareto', seed=req.seed)
            initial = list(smiles)
            ranges = {k: (t.value, t.value) if t.mode == 'fixed' else (t.lo, t.hi) for k, t in req.properties.items()}
            if ranges:
                DiverseEFO(ed, ranges, seed=req.seed)
            ed.seed_pool = lambda *a, **kw: initial
            pool = ed.run(n_iter=req.iterations, n_seed=len(initial), top_k=min(8, len(initial)),
                          n_children_per_parent=req.children, mutate_batch=8, score_batch=8, verbose=False,
                          progress_cb=lambda i, n, f, p: cb('adafo', f'第 {i}/{n} 轮 · {p} 个候选 · {f} 个可行', i, n))
            trajectory = ed.progress
            smiles = [s for s, _ in pool if not seed_smi or similarity(s, seed_smi) >= req.similarity]
        if req.docking != 'none' and smiles:
            from .docking import DockingEngine
            dock = DockingEngine(n_procs=2)
            cb('dock', '对接与评分', 0, len(smiles))
            if req.task != 'adafo' or req.docking == 'full':
                rows = dock.dock(smiles, record, job_dir, mode=req.docking, progress_cb=cb)
                docked.update({r['smiles']: r for r in rows})
            if req.docking == 'full':
                smiles.sort(key=lambda s: -docked[s]['consensus'])
            else:
                smiles.sort(key=lambda s: docked.get(s, {}).get('qvina') if docked.get(s, {}).get('qvina') is not None else 999.)
            smiles = smiles[:req.n]
            rows = [docked[s] for s in smiles if s in docked]
            dock.export_poses(rows, record, job_dir)
            if any(docked[s].get('qvina') is None for s in smiles):
                warnings.append('部分候选对接失败；缺失评分和姿态不代表结合活性。')
            if req.docking == 'full' and all(docked[s].get('gnina_cnnscore') is None for s in smiles):
                warnings.append('GNINA 未返回 CNN 分数；可用结果中保留 QVina / Smina 分数。')
        else:
            smiles.sort(key=lambda s: (_distance(s, req.properties), -descriptors(s)['qed']))
            smiles = smiles[:req.n]
    if not smiles:
        warnings.append('没有获得有效候选。请放宽条件、关闭结构过滤或增加候选池后重试。')
    known = {k: t.value for k, t in req.properties.items()} if req.task == 'predict' else None
    predicted = _predict(sampler, smiles, known=known, cb=cb) if smiles else {}
    from rdkit import Chem as _Chem
    seed_desc = descriptors(seed_smi) if seed_smi else None
    seed_scaffold = seed_desc['scaffold'] if seed_desc else None
    core_patt = _Chem.MolFromSmarts(req.core_smarts) if getattr(req, 'core_smarts', None) else None
    candidates = []
    for i, smi in enumerate(smiles):
        d = dict(descriptors(smi))
        pred = {}
        for k in SCALAR_SLOTS:
            observed = bool(known and k in known)
            pred[k] = dict(value=predicted[k][i], std=None if observed else predicted.get(k+'_std', [None]*len(smiles))[i],
                           confidence=None if observed else predicted.get(k+'_conf', [None]*len(smiles))[i], observed=observed)
        row = dict(rank=i+1, smiles=smi, computed=d, predicted=pred,
                   similarity=similarity(smi, seed_smi) if seed_smi and req.task != 'predict' else None)
        if seed_smi and req.task != 'predict':
            row['parent_smiles'] = seed_smi
            row['parent_computed'] = seed_desc
            murcko_ok = (bool(seed_scaffold) and d.get('scaffold') == seed_scaffold) if seed_scaffold else None
            smarts_ok = bool(_Chem.MolFromSmiles(smi).HasSubstructMatch(core_patt, useChirality=True)) if core_patt is not None else None
            row['murcko_preserved'] = murcko_ok
            row['smarts_preserved'] = smarts_ok
            if req.task == 'cp_llr_edit':
                mode = req.protect_core_mode
                row['core_preserved'] = murcko_ok if mode == 'murcko' else smarts_ok if mode == 'smarts' else (bool(murcko_ok) and bool(smarts_ok)) if mode == 'both' else None
            else:
                row['core_preserved'] = murcko_ok
            row['novel_scaffold'] = bool(d.get('scaffold') and d.get('scaffold') != seed_scaffold)
        if req.task == 'mask_edit':
            row['masked_edit'] = dict(mask_record, changed=smi != seed_smi)
        if req.task == 'cp_llr_edit':
            row['cp_llr'] = dict(protect_core_mode=req.protect_core_mode, core_preserved=row.get('core_preserved'), murcko_preserved=row.get('murcko_preserved'), smarts_preserved=row.get('smarts_preserved'), changed=smi != seed_smi)
        if req.task == 'scaffold_hop':
            row['scaffold_hop'] = dict(novel_scaffold=row.get('novel_scaffold', True), parent_scaffold=seed_scaffold, changed=smi != seed_smi)
        if req.task == 'edit':
            baseline = descriptors(seed_smi)[req.edit_property]
            row['edit'] = dict(property=req.edit_property, baseline=baseline, target=req.target,
                               value=d[req.edit_property], delta=d[req.edit_property]-baseline,
                               closer=abs(d[req.edit_property]-req.target) < abs(baseline-req.target)-1e-8,
                               changed=smi != seed_smi)
        if req.properties and req.task != 'predict':
            row['target_distance'] = _distance(smi, req.properties)
        dr = docked.get(smi)
        if dr:
            row['docking'] = {k: dr.get(k) for k in ('qvina', 'smina', 'gnina_cnnscore', 'gnina_cnnaffinity', 'consensus', 'n_hbonds')}
            if req.docking != 'full':
                row['docking']['consensus'] = None  # Batch z-scores are not comparable between optimization rounds.
            # Keep paths private. The API resolves only these trusted generated artifacts.
            row['_pose'] = dr.get('pose_sdf')
            row['_complex'] = dr.get('complex_pdb')
        candidates.append(row)
    if req.task != 'predict' and len(smiles) < req.n:
        warnings.append(f'请求最多 {req.n} 个候选，本次获得 {len(smiles)} 个；不使用重复或示例分子补齐。')
    return dict(task=req.task, candidates=candidates, warnings=warnings, trajectory=trajectory,
                seed_smiles=seed_smi, seed_computed=seed_desc, pocket_id=req.pocket_id,
                stats=dict(delivered=len(candidates), elapsed_seconds=round(time.monotonic()-started, 2),
                           unique_scaffolds=len({c['computed']['scaffold'] for c in candidates})),
                provenance=dict(model='CAGenMol-2', checkpoint=Path(engine.ckpt).name,
                                seed=req.seed, descriptors='RDKit', conformer='ETKDGv3 + MMFF when available',
                                uncertainty='Model predictive std and confidence; not a calibrated probability of success'))
