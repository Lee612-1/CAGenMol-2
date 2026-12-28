"""LLM-chosen SAFE token masks, executed by the real CAGenMol checkpoint."""
import hashlib
import json
import os
from pathlib import Path
import sys
from .config import settings
from .studio_chem import canonical, similarity


def fingerprint(encoded, ids):
    return hashlib.sha256(json.dumps([encoded, ids]).encode()).hexdigest()


def preservation_candidates(smiles):
    """Optional parent-derived motifs, never automatic constraints or mask sites."""
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold
    from .studio_schema import MolecularConstraints

    parent = Chem.MolFromSmiles(smiles)
    if parent is None:
        raise ValueError('Cannot inspect preservation motifs for an invalid molecule')
    scaffold = MurckoScaffold.GetScaffoldForMol(parent)
    proposed = []
    if scaffold.GetNumAtoms():
        proposed.append(('scaffold', Chem.MolToSmarts(scaffold)))
    proposed.extend(('ring', Chem.MolFragmentToSmarts(parent, atomsToUse=list(ring)))
                    for ring in parent.GetRingInfo().AtomRings())
    accepted, seen = [], set()
    for kind, smarts in proposed:
        if smarts in seen:
            continue
        try:
            MolecularConstraints.patterns([smarts])
        except ValueError:
            continue
        query = Chem.MolFromSmarts(smarts)
        if not parent.HasSubstructMatch(query, useChirality=True):
            continue
        seen.add(smarts)
        accepted.append(dict(kind=kind, smarts=smarts, atom_count=query.GetNumAtoms(),
                             matches_parent=True))
        if len(accepted) == 6:
            break
    return accepted


def inspect(smiles):
    smi = canonical(smiles)
    import safe
    from safe.tokenizer import SAFETokenizer
    sys.path.insert(0, str(settings.paths.src_dir))
    from genmol.mixed_sequence import extend_tokenizer
    path = Path(os.environ.get('CAGEN_TOKENIZER_DIR', str(settings.paths.src_dir.parent / 'safe-gpt')))
    if not path.is_dir():
        raise ValueError('本地 tokenizer 尚未配置，无法提供与模型一致的 mask 位置。')
    tokenizer = SAFETokenizer.from_pretrained(str(path)).get_pretrained()
    extend_tokenizer(tokenizer)
    bracket = os.environ.get('CAGEN_BRACKET_SAFE', '0') == '1'
    if bracket:
        from genmol.utils.bracket_safe_converter import BracketSAFEConverter
        encoded = BracketSAFEConverter(slicer=None).encoder(smi, allow_empty=True)
    else:
        encoded = safe.SAFEConverter(slicer=None, ignore_stereo=True).encoder(smi, allow_empty=True)
    ids = tokenizer(encoded, add_special_tokens=False)['input_ids']
    if not 2 <= len(ids) <= 384 or tokenizer.unk_token_id in ids:
        raise ValueError('分子无法在受支持长度内完整编码，不能执行局部 mask。')
    from genmol.chem_filters import structural_filter
    from .cagenesis_ops import safe_core_token_flags, safe_alert_token_flags, murcko_scaffold_smiles
    alerts = structural_filter().check(smi)
    tok_strs = tokenizer.convert_ids_to_tokens(ids)
    safe_eff = ''.join(tok_strs)
    core_flags, align_ok = safe_core_token_flags(safe_eff, tok_strs, core_mode='murcko')
    alert_flags, _ = safe_alert_token_flags(safe_eff, tok_strs)
    return dict(smiles=smi, structural_alerts=alerts.reasons, descriptors=alerts.props, encoding='bracket_safe' if bracket else 'safe', safe=encoded,
                murcko_scaffold=murcko_scaffold_smiles(smi), core_alignment_ok=align_ok,
                mask_fingerprint=fingerprint(encoded, ids),
                tokens=[dict(index=i, token=t, is_core=bool(core_flags[i]), is_alert=bool(alert_flags[i])) for i, t in enumerate(tok_strs)],
                max_mask_tokens=max(1, len(ids)//2),
                preservation_candidates=preservation_candidates(smi),
                notice='Indices are zero-based SAFE tokens, not RDKit atom indices. is_core marks exact Bemis-Murcko scaffold tokens (when core_alignment_ok=true) and is_alert marks MedChem alert tokens. Prefer run_cagenmol(task="cp_llr_edit") for automatic Pure LLR + hard core-projected editing, or select a non-core local span here for explicit mask_edit.')


def validate_mask(ids, encoded, request):
    if fingerprint(encoded, ids) != request.mask_fingerprint:
        raise ValueError('mask 对应的分子或 tokenizer 已变化，请重新 inspect_edit_sites。')
    indices = request.mask_indices
    if len(indices) > max(1, len(ids)//2) or any(i >= len(ids) for i in indices):
        raise ValueError('mask 越界或超过分子 token 的一半；请选择局部区域。')
    return indices


def generate(sampler, request, cb):
    from rdkit import Chem
    from genmol.mixed_sequence import PREFIX_LEN_MOLONLY, SUFFIX_LEN
    from .generation import ConditionSampler
    parent = request.smiles[0]
    encoded = sampler._encode_safe(parent, False)
    ids = sampler.tokenizer(encoded, add_special_tokens=False)['input_ids']
    indices = validate_mask(ids, encoded, request)
    if len(ids) + PREFIX_LEN_MOLONLY + SUFFIX_LEN > sampler.model.config.model.max_position_embeddings:
        raise ValueError('完整分子超过 checkpoint 上下文长度，未执行截断或生成。')
    patterns = [Chem.MolFromSmarts(s) for s in request.preserve_smarts]
    if any(not Chem.MolFromSmiles(parent).HasSubstructMatch(p, useChirality=True) for p in patterns):
        raise ValueError('需要保留的 SMARTS 不在母体分子中。')
    condition = ConditionSampler({k:v.model_dump() for k,v in request.properties.items()}, request.seed)
    collected = []
    from collections import Counter
    rejection_counts = Counter()
    rejected_preview = []
    attempted = 0
    while attempted < request.pool_size:
        batch = min(8, request.pool_size-attempted)
        cb('mask_edit', '按选定位置填充分子片段', attempted, request.pool_size)
        x, _ = sampler._tokenize_and_wrap([parent]*batch, layout='molonly')
        x[:, [PREFIX_LEN_MOLONLY+i for i in indices]] = sampler.model.mask_index
        pc, sc, hp = sampler.model.build_condition_tokens(condition.draw())
        samples = sampler.generate(x, layout='molonly', pocket_cond=pc, scalar_cond=sc, has_pocket=hp,
                                   cfg_scale=request.cfg_scale, softmax_temp=request.temperature,
                                   randomness=.5, top_p=.95, apply_filter=False)
        attempted += batch
        for item in samples:
            try:
                smi = canonical(item)
            except ValueError:
                rejection_counts['invalid'] += 1
                continue
            if smi == parent or smi in collected:
                rejection_counts['unchanged_or_duplicate'] += 1
                continue
            if similarity(smi, parent) < request.similarity:
                rejection_counts['similarity'] += 1
                continue
            if sampler.mol_filter is not None:
                check = sampler.mol_filter.check(smi)
                if not check.passed:
                    rejection_counts['structural_alert'] += 1
                    if len(rejected_preview) < 3: rejected_preview.append(dict(smiles=smi,reasons=check.reasons))
                    continue
            mol = Chem.MolFromSmiles(smi)
            if all(mol.HasSubstructMatch(p, useChirality=True) for p in patterns):
                collected.append(smi)
            else:
                rejection_counts['preserved_motif'] += 1
    return collected[:request.n], dict(parent_smiles=parent, mask_fingerprint=request.mask_fingerprint,
        mask_indices=indices, masked_tokens=sampler.tokenizer.convert_ids_to_tokens([ids[i] for i in indices]),
        preserve_smarts=request.preserve_smarts, rationale=request.edit_rationale,
        attempted=attempted, unique_changed=len(collected), rejection_counts=dict(rejection_counts), rejected_preview=rejected_preview)
