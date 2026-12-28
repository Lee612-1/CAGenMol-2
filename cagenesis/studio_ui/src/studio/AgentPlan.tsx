import {Check,Loader2,ArrowUpRight} from 'lucide-react';
import {t} from '../i18n';
import {Chat} from './api';

const STATES:Record<string,string>={
  active:'执行中',
  verified:'条件已验证',
  done:'计划已完成',
  partial:'目标尚未完成',
  needs_input:'等待补充信息',
  paused:'已暂停',
};

function fmtBound(name:string, v:{lo?:number;hi?:number;lo_exclusive?:boolean;hi_exclusive?:boolean}):string{
  const loOp = v.lo_exclusive ? '>' : '≥';
  const hiOp = v.hi_exclusive ? '<' : '≤';
  if(v.lo!=null && v.hi!=null) return `${v.lo} ${v.lo_exclusive?'<':'≤'} ${name} ${hiOp} ${v.hi}`;
  if(v.lo!=null) return `${name} ${loOp} ${v.lo}`;
  if(v.hi!=null) return `${name} ${hiOp} ${v.hi}`;
  return name;
}

export default function AgentPlan({chat,onSelection}:{chat:Chat;onSelection:()=>void}){
  const p=chat.workflow!;
  const c=p.constraints;
  const labels=[
    c.allowed_elements.length?t('重原子仅限 {0}',[c.allowed_elements.join(', ')]):'',
    c.required_elements.length?t('必须包含 {0}',[c.required_elements.join(', ')]):'',
    c.forbidden_elements.length?t('排除 {0}',[c.forbidden_elements.join(', ')]):'',
    ...Object.entries(c.property_ranges||{}).map(([k,v])=>fmtBound(k,v)),
    ...Object.entries(c.admet_ranges||{}).map(([k,v])=>`ADMET ${fmtBound(k,v)}`),
    c.binding?.affinity_pred_value?`Boltz ${fmtBound('log₁₀IC₅₀',c.binding.affinity_pred_value)}`:'',
    c.binding?.affinity_probability_binary?`Boltz ${fmtBound('P(bind)',c.binding.affinity_probability_binary)}`:'',
    ...c.required_smarts.map(x=>`SMARTS + ${x}`),
    ...c.forbidden_smarts.map(x=>`SMARTS − ${x}`),
    c.min_similarity!=null?`Sim ≥ ${c.min_similarity}`:'',
    c.max_similarity!=null?`Sim ≤ ${c.max_similarity}`:'',
    c.scaffold_policy==='preserve'?t('保留母体骨架'):c.scaffold_policy==='novel'?t('要求全新骨架'):'',
    c.distinct_murcko?t('不同 Murcko 骨架'):'',
    c.max_pairwise_similarity!=null?`Pairwise Sim ≤ ${c.max_pairwise_similarity}`:'',
  ].filter(Boolean);

  return <details className="agent-plan" open>
    <summary><span>{t('执行计划')}</span><small>{t(STATES[p.status]||p.status)}</small></summary>
    <p>{p.goal}</p>
    {labels.length>0&&<div className="plan-constraints">{labels.map((x,i)=><span key={i}>{x}</span>)}</div>}
    <ol>
      {p.steps.map((step,i)=>(
        <li key={i} data-state={step.status}>
          {step.status==='done'?<Check size={13}/>:step.status==='active'?<Loader2 size={13} className="spin"/>:<span className="plan-step-dot"/>}
          <span>{step.label}</span>
        </li>
      ))}
    </ol>
    {p.note&&<p className="small">{p.note}</p>}
    {p.stop_reason&&<p className="small muted">{p.stop_reason}</p>}
    {chat.status==='running'&&p.input_revision!==chat.input_revision&&<p className="plan-steering" role="status">{t('已收到补充，正在调整计划')}</p>}
    {p.assessment&&<div className="plan-assessment">
      <b>{t('已验证 {0} / {1} 个候选',[p.assessment.delivered,p.assessment.target??'—'])}</b>
      {p.selection_id&&<button className="text-button" onClick={onSelection}>{t('查看已验证候选')}<ArrowUpRight size={13}/></button>}
    </div>}
  </details>;
}
