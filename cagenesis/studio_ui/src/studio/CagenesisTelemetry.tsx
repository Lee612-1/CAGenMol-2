import {useEffect,useState} from 'react';
import {ChevronDown} from 'lucide-react';
import {t} from '../i18n';
import {Chat,svgUrl} from './api';
import PureLLRHeatmap from './PureLLRHeatmap';

export default function CagenesisTelemetry({chat,onPickSmiles}:{chat:Chat;onPickSmiles?:(s:string)=>void}){
  const cg = chat.cagenesis;
  const budget = chat.budget;
  const qAdmet = cg?.triage?.q_admet || [];
  const q3d = cg?.triage?.q_3d || [];
  const [queueTab, setQueueTab] = useState<'admet'|'3d'>(qAdmet.length ? 'admet' : '3d');

  useEffect(()=>{
    if(!qAdmet.length && q3d.length) setQueueTab('3d');
    else if(qAdmet.length && !q3d.length) setQueueTab('admet');
  },[qAdmet.length,q3d.length]);

  if(!cg && !budget) return null;

  const recEntries = Object.entries(cg?.recommended_5d || {});
  const appEntries = Object.entries(cg?.applied_5d || {});
  const qList = queueTab === 'admet' ? qAdmet : q3d;
  const targetCount = chat.workflow?.target_count;
  const delivered = chat.workflow?.assessment?.delivered ?? cg?.passing_count ?? 0;

  return <details className="cg-telemetry">
    <summary>
      <div className="cg-summary-left">
        <span className={`cg-status-dot${cg?.stale?' stale':''}`}/>
        <b>{t('闭环控制状态')}</b>
        {cg && <span className="cg-summary-meta">
          {targetCount ? `${delivered}/${targetCount} ${t('达标')}` : `${cg.archive_size} ${t('候选')}`}
          {' · '}{cg.unique_scaffolds} {t('骨架')}
          {cg.primary_bottleneck && ` · ${t('瓶颈')} ${cg.primary_bottleneck.constraint}`}
          {cg.stale && ` · ${t('待刷新')}`}
        </span>}
      </div>
      <ChevronDown size={14} className="cg-chevron"/>
    </summary>

    <div className="cg-body">
      {cg && (
        <div className="cg-funnel">
          <div><span>{t('存档')}</span><strong>{cg.archive_size}</strong></div>
          <div><span>{t('化学通过')}</span><strong>{cg.rdkit_pass_count ?? '—'}</strong></div>
          <div><span>{t('ADMET 通过')}</span><strong>{cg.admet_pass_count ?? '—'}</strong></div>
          <div><span>{t('完全达标')}</span><strong>{cg.passing_count}</strong></div>
        </div>
      )}

      {cg?.primary_bottleneck && (
        <div className="cg-bottleneck">
          <b>{t('当前瓶颈')} · {cg.primary_bottleneck.constraint}</b>
          <span>{cg.primary_bottleneck.n_pass}/{cg.primary_bottleneck.n_measured} {t('通过')}</span>
          {cg.primary_bottleneck.shifts.length > 0 && <small>{cg.primary_bottleneck.shifts.join(' · ')}</small>}
        </div>
      )}

      {(recEntries.length > 0 || appEntries.length > 0) && (
        <div className="cg-block">
          <div className="cg-block-head"><span>{t('SCT 五维引导坐标')}</span></div>
          {recEntries.length > 0 && (
            <div className="cg-5d-row">
              <small>{t('推荐')}</small>
              <div className="cg-5d-grid">
                {recEntries.map(([k,v])=>(
                  <span key={k} className="cg-5d-chip">{k.toUpperCase()} <strong>{Number(v).toFixed(k==='mw'||k==='mr'?0:2)}</strong></span>
                ))}
              </div>
            </div>
          )}
          {appEntries.length > 0 && (
            <div className="cg-5d-row">
              <small>{t('已应用')}</small>
              <div className="cg-5d-grid">
                {appEntries.map(([k,v])=>(
                  <span key={k} className="cg-5d-chip applied">{k.toUpperCase()} <strong>{Number(v).toFixed(k==='mw'||k==='mr'?0:2)}</strong></span>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      {(qAdmet.length > 0 || q3d.length > 0) && (
        <div className="cg-block">
          <div className="cg-block-head">
            <span>{t('候选评估建议队列')}</span>
            <div className="cg-queue-tabs">
              <button type="button" className={queueTab==='admet'?'active':''} onClick={()=>setQueueTab('admet')}>ADMET ({qAdmet.length})</button>
              <button type="button" className={queueTab==='3d'?'active':''} onClick={()=>setQueueTab('3d')}>3D / Boltz ({q3d.length})</button>
            </div>
          </div>
          <div className="cg-triage-list">
            {qList.map((item,i)=>(
              <button type="button" key={item.smiles} className="cg-triage-row" onClick={()=>onPickSmiles?.(item.smiles)} title={t('点击附加到输入框继续优化')}>
                <img src={svgUrl(item.smiles)} alt={`#${i+1}`}/>
                <div className="cg-triage-info">
                  <span><b>#{i+1}</b> · QED {item.qed} · logP {item.logp}</span>
                  <small>c(x) {item.confidence != null ? item.confidence.toFixed(2) : '—'} · {item.surrogate_mode} {item.surrogate>=0?'+':''}{item.surrogate.toFixed(2)}</small>
                </div>
              </button>
            ))}
          </div>
        </div>
      )}

      {budget && (
        <div className="cg-budget-line">
          <span>{t('工具')} {budget.tool_calls}/{budget.max_tool_calls}</span>
          <span>GPU {budget.gpu_jobs}/{budget.max_gpu_jobs}</span>
          {budget.max_generated_pool ? <span>{t('抽样')} {budget.generated_pool||0}/{budget.max_generated_pool}</span> : null}
        </div>
      )}

      {cg?.latest_saliency && <PureLLRHeatmap data={cg.latest_saliency} compact/>}
    </div>
  </details>;
}
