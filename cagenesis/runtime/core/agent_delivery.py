"""Check explicit final SMILES labels against the current saved selection.

This is a source-consistency guard, not a general fact checker or a property
oracle. Original model wording remains in the private audit record.
"""
import hashlib
import re
import time

from .studio_chem import canonical


MOLECULE_LABEL = r'(?:Predicted SMILES|FINAL_SMILES|SMILES|最终\s*SMILES|候选\s*SMILES|候補\s*SMILES)'
LINE_PREFIX = r'^\s*(?:[-*]\s+)?(?:\*\*)?'
LABEL_END = r'(?:\*\*)?\s*[:：](?:\*\*)?\s*'
SMILES_LINE = re.compile(LINE_PREFIX + MOLECULE_LABEL + LABEL_END, re.IGNORECASE | re.MULTILINE)
LABEL = re.compile(LINE_PREFIX + r'(?:' + MOLECULE_LABEL + r'|Answer)' + LABEL_END + r'(.+)$', re.IGNORECASE | re.MULTILINE)


def verify(state, content):
    """Replace mismatched explicit delivery labels with saved evidence only."""
    if '[PRODUCT_CONSTRUCTION]' not in (content or '').upper() and not SMILES_LINE.search(content or ''):
        return content  # An ordinary prose "Answer:" is not a molecule delivery.
    matches = LABEL.findall(content or '')
    if not matches:
        return content
    plan = state.get('workflow') or {}
    if plan.get('input_revision') != state.get('input_revision', 0):
        return content  # The executor discards stale model decisions before calling us.
    artifact = (state.get('selections') or {}).get(plan.get('selection_id')) or {}
    rows = artifact.get('candidates') or []
    if not rows or not (plan.get('assessment') or {}).get('satisfied'):
        return content  # The existing incomplete-goal route owns these replies.
    allowed = {canonical(row['smiles']) for row in rows}
    findings = []
    for value in matches:
        value = value.strip().strip('`').strip()
        try:
            smi = canonical(value)
        except ValueError:
            findings.append('invalid_explicit_smiles')
            continue
        if smi not in allowed:
            findings.append('explicit_smiles_not_in_saved_selection')
    if not findings:
        return content
    audit = dict(time=time.time(), input_revision=state.get('input_revision'),
                 selection_id=plan['selection_id'], proposed_content=content,
                 proposed_content_sha256=hashlib.sha256(content.encode()).hexdigest(),
                 findings=sorted(set(findings)), action='replace_with_saved_selection')
    state.setdefault('final_answer_audits', []).append(audit)
    notice = {
        'zh': '模型最终文字中的分子与已保存的筛选结果不一致，已改为引用实际通过当前计划检查的候选。以下是计算筛选结果。',
        'en': 'The model\'s final molecule labels did not match the saved selection. The reply below uses the actual candidates checked against the current plan. These are computational screening results.',
        'ja': '最終文中の分子が保存済みの選択結果と一致しなかったため、現在の計画で検査済みの候補を表示します。計算によるスクリーニング結果です。',
    }[state.get('language', 'zh')]
    if len(rows) == 1:
        smiles = rows[0]['smiles']
        text = f'{notice}\n\n[PRODUCT_CONSTRUCTION]\nPredicted SMILES: {smiles}\nAnswer: {smiles}'
    else:
        # The UI and selection export retain every molecule, including large pools.
        text = notice + '\n\n' + '\n'.join(f"#{row['rank']}: {row['smiles']}" for row in rows[:12])
        if len(rows) > 12:
            text += f'\n({len(rows)} candidates in the saved selection/export.)'
    audit['delivered_content_sha256'] = hashlib.sha256(text.encode()).hexdigest()
    return text
