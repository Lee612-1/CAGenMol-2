import {t} from '../i18n';
import {useMemo,useState} from 'react';
import {ArrowUpRight,Bookmark,Download,FlaskConical,Grid2X2,List,Loader2,Search,X,ScatterChart,ShieldCheck,GitBranch,MessageSquarePlus,WandSparkles} from 'lucide-react';
import {Result,Candidate,Job,ShortlistPayload,fmt,svgUrl,api,isRunning,STATUS,LABELS,SaliencyPayload,meanConfidence} from './api';
import PureLLRHeatmap from './PureLLRHeatmap';

function ScatterView({candidates,onSelect}:{candidates:Candidate[];onSelect:(c:Candidate)=>void}){
  const hasDock = candidates.some(c => c.docking?.qvina != null);
  const [pair, setPair] = useState<'logp_qed'|'mw_sa'|'dock_qed'>(hasDock ? 'dock_qed' : 'logp_qed');
  const [hovered, setHovered] = useState<Candidate|null>(null);

  const pts = useMemo(()=>{
    return candidates.map(c=>{
      const x = pair==='logp_qed' ? c.computed.logp : pair==='mw_sa' ? c.computed.mw : (c.docking?.qvina ?? null);
      const y = pair==='mw_sa' ? c.computed.sa : c.computed.qed;
      return x==null||y==null ? null : {c, x, y, conf: meanConfidence(c) ?? 0.5};
    }).filter((p):p is {c:Candidate;x:number;y:number;conf:number}=>p!==null);
  },[candidates,pair]);

  if(!pts.length) return <div className="no-molecules">{t('当前视图无可绘制数据')}</div>;

  const xs = pts.map(p=>p.x), ys = pts.map(p=>p.y);
  const minX = Math.min(...xs), maxX = Math.max(...xs), minY = Math.min(...ys), maxY = Math.max(...ys);
  const padX = Math.max(0.2, (maxX - minX) * 0.12), padY = Math.max(0.05, (maxY - minY) * 0.12);
  const loX = minX - padX, hiX = maxX + padX, loY = minY - padY, hiY = maxY + padY;
  const W = 460, H = 260, L = 48, R = 18, T = 18, B = 36;
  const sx = (v:number) => L + ((v - loX) / Math.max(1e-6, hiX - loX)) * (W - L - R);
  const sy = (v:number) => H - B - ((v - loY) / Math.max(1e-6, hiY - loY)) * (H - T - B);
  const xLabel = pair==='logp_qed' ? 'logP' : pair==='mw_sa' ? 'MW (Da)' : 'QVina (kcal/mol)';
  const yLabel = pair==='mw_sa' ? 'SA (lower easier)' : 'QED ↑';

  return <div className="scatter-wrap">
    <div className="scatter-controls">
      <button type="button" className={pair==='logp_qed'?'active':''} onClick={()=>setPair('logp_qed')}>logP × QED</button>
      <button type="button" className={pair==='mw_sa'?'active':''} onClick={()=>setPair('mw_sa')}>MW × SA</button>
      {hasDock && <button type="button" className={pair==='dock_qed'?'active':''} onClick={()=>setPair('dock_qed')}>QVina × QED</button>}
      <span className="scatter-tip">{t('点按散点查看分子详情 · 颜色代表原生置信度 c(x)')}</span>
    </div>
    <svg viewBox={`0 0 ${W} ${H}`} className="scatter-svg" role="img" aria-label={t('候选分子性质分布散点图')}>
      {[0,0.25,0.5,0.75,1].map(f=>{
        const gx = L + f*(W-L-R), gy = T + f*(H-T-B);
        return <g key={f}>
          <line x1={gx} y1={T} x2={gx} y2={H-B} className="sc-grid"/>
          <line x1={L} y1={gy} x2={W-R} y2={gy} className="sc-grid"/>
        </g>;
      })}
      <line x1={L} y1={H-B} x2={W-R} y2={H-B} className="sc-axis"/>
      <line x1={L} y1={T} x2={L} y2={H-B} className="sc-axis"/>
      <text x={W/2} y={H-8} textAnchor="middle" className="sc-label">{xLabel}</text>
      <text x={14} y={H/2} textAnchor="middle" transform={`rotate(-90 14 ${H/2})`} className="sc-label">{yLabel}</text>
      <text x={L} y={H-20} className="sc-tick">{loX.toFixed(1)}</text>
      <text x={W-R} y={H-20} textAnchor="end" className="sc-tick">{hiX.toFixed(1)}</text>
      <text x={L-6} y={H-B} textAnchor="end" className="sc-tick">{loY.toFixed(2)}</text>
      <text x={L-6} y={T+6} textAnchor="end" className="sc-tick">{hiY.toFixed(2)}</text>
      {pts.map(({c,x,y,conf})=>{
        const fill = c.core_preserved ? '#0f766e' : conf >= 0.72 ? '#1d4ed8' : conf >= 0.5 ? '#3b82f6' : '#94a3b8';
        return <circle
          key={c.rank}
          cx={sx(x)}
          cy={sy(y)}
          r={hovered?.rank===c.rank ? 7 : 5.2}
          fill={fill}
          className="sc-dot"
          onMouseEnter={()=>setHovered(c)}
          onMouseLeave={()=>setHovered(null)}
          onClick={()=>onSelect(c)}
        />;
      })}
    </svg>
    {hovered && (
      <div className="scatter-hover-card">
        <img src={svgUrl(hovered.smiles)} alt={`#${hovered.rank}`}/>
        <div>
          <b>#{hovered.rank} · {hovered.computed.formula}</b>
          <span>QED {fmt(hovered.computed.qed)} · SA {fmt(hovered.computed.sa)} · logP {fmt(hovered.computed.logp)} · MW {fmt(hovered.computed.mw,0)}</span>
          {hovered.docking?.qvina!=null && <small>QVina {fmt(hovered.docking.qvina)} kcal/mol</small>}
        </div>
      </div>
    )}
  </div>;
}

export default function Results({result,job,onSelect,onRefresh,onSendToAgent,onQuickEdit,onPin,pinnedSmiles}:{result:Result|null;job:Job|null;onSelect:(c:Candidate)=>void;onRefresh:()=>void;onSendToAgent?:(s:string)=>void;onQuickEdit?:(s:string)=>void;onPin?:(item:ShortlistPayload)=>void;pinnedSmiles?:Set<string>}){
  const [layout,setLayout]=useState<'grid'|'table'|'plot'>('grid'),[search,setSearch]=useState(''),[sort,setSort]=useState('rank'),[page,setPage]=useState(0);
  const candidates=useMemo(()=>{
    const list=(result?.candidates||[]).filter(c=>c.smiles.toLowerCase().includes(search.toLowerCase()));
    return list.sort((a,b)=>sort==='rank'?a.rank-b.rank:sort==='qed'?b.computed.qed-a.computed.qed:sort==='sa'?a.computed.sa-b.computed.sa:sort==='conf'?(meanConfidence(b)??0)-(meanConfidence(a)??0):(a.docking?.qvina??999)-(b.docking?.qvina??999));
  },[result,search,sort]);
  const pages=Math.ceil(candidates.length/12),safePage=Math.min(page,Math.max(0,pages-1)),visible=candidates.slice(safePage*12,safePage*12+12);

  const saliencyData = useMemo(()=>{
    const traj = (result?.trajectory || []) as SaliencyPayload[];
    return traj.find(step => Array.isArray(step?.token_saliency) && step.token_saliency.length > 0) || null;
  },[result]);

  return <section className={`results-panel ${result?'':'is-empty'}`}>
    <div className="section-heading">
      <div><h2>{t("分子结果")}{result&&<span className="count-badge">{result.candidates.length}</span>}</h2></div>
      {result&&<a title={t("导出 CSV")} className="icon-button" href={`${result.export_base||`/api/studio/jobs/${result.job_id}`}/export.csv`}><Download size={19}/></a>}
    </div>

    {job&&(job.status!=='done'||!result)&&(
      <div className={`job-status ${job.status}`} role="status">
        <div className="status-line">
          {isRunning(job.status)?<Loader2 size={17} className="spin"/>:<span className="status-dot"/>}
          <b>{t(STATUS[job.status]||job.status)}</b>
          {job.progress.stage!==job.status&&<span className="small">{t(job.progress.stage==='waiting_resources'?job.progress.detail:({'queued':'排队中','loading':'加载模型中','generate':'正在生成分子','predict':'正在预测性质与置信度','cp_llr':'Pure LLR 显著性定位与核心编辑','scaffold_hop':'3D 骨架跃迁填充','dock':'正在进行对接','edit':'正在编辑分子','adafo':'正在优化分子'} as Record<string,string>)[job.progress.stage]||job.progress.detail)}</span>}
          {isRunning(job.status)&&<button title={t("停止任务")} className="icon-button" onClick={()=>api(`/studio/jobs/${job.id}/cancel`,{}).then(onRefresh)}><X size={16}/></button>}
        </div>
        {isRunning(job.status)&&<div className="progress-track"><div style={{width:Math.max(4,job.progress.fraction*100)+'%'}}/></div>}
        {job.error&&<p className="error">{t(job.error)}</p>}
      </div>
    )}

    {!result?(
      <div className="result-empty">
        <div className="empty-icon"><FlaskConical size={26} strokeWidth={1.3}/></div>
        <h3>{t("生成与验证结果将在这里呈现")}</h3>
        <p>{t("在左侧描述设计目标，或运行任意工作流查看分子结构、性质预测与三维构象。")}</p>
      </div>
    ):<>
      {result.selection&&result.assessment&&(
        <div className="selection-verification">
          <b>{t("已验证的筛选结果")}</b>
          <span>{t("检查 {0} 个 · 通过 {1} 个 · 目标 {2} 个",[result.assessment.checked,result.assessment.delivered,result.assessment.target??"—"])}</span>
        </div>
      )}
      <div className="result-meta">
        <span><strong>{result.stats.delivered}</strong> {t("个候选")}</span>
        <span><strong>{result.stats.unique_scaffolds}</strong> {t("类骨架")}</span>
        <span><strong>{fmt(result.stats.elapsed_seconds,1)}</strong> {t("秒")}</span>
        <span>seed {result.request.seed}</span>
      </div>

      {saliencyData && <PureLLRHeatmap data={saliencyData}/>}

      {result.warnings.map((w,i)=><div className="notice" key={i}>{/^请求最多 (\d+) 个候选，本次获得 (\d+) 个/.test(w)?t('请求最多 {0} 个候选，本次获得 {1} 个；不使用重复或示例分子补齐。',w.match(/^请求最多 (\d+) 个候选，本次获得 (\d+) 个/)!.slice(1)):t(w)}</div>)}

      <div className="results-toolbar">
        <div className="search-field"><Search size={15}/><input aria-label={t("搜索结果 SMILES")} placeholder={t("搜索 SMILES…")} value={search} onChange={e=>{setSearch(e.target.value);setPage(0);}}/></div>
        <select aria-label={t("结果排序")} value={sort} onChange={e=>setSort(e.target.value)}>
          <option value="rank">{t("默认排序")}</option>
          <option value="qed">{t("QED 从高到低")}</option>
          <option value="sa">{t("SA 从低到高")}</option>
          <option value="conf">{t("置信度 c(x) 从高到低")}</option>
          <option value="dock">{t("对接分数从低到高")}</option>
        </select>
        <div className="view-toggle">
          <button aria-label={t("卡片视图")} className={layout==='grid'?'active':''} onClick={()=>setLayout('grid')}><Grid2X2 size={16}/></button>
          <button aria-label={t("表格视图")} className={layout==='table'?'active':''} onClick={()=>setLayout('table')}><List size={16}/></button>
          <button aria-label={t("分布图视图")} className={layout==='plot'?'active':''} onClick={()=>setLayout('plot')}><ScatterChart size={16}/></button>
        </div>
      </div>

      {visible.length===0&&<div className="no-molecules"><FlaskConical/> {t("没有符合条件的分子")}</div>}

      {layout==='plot' ? (
        <ScatterView candidates={candidates} onSelect={onSelect}/>
      ) : layout==='grid' ? (
        <div className="molecule-grid">
          {visible.map(c=>{
            const conf = meanConfidence(c);
            return <div className="molecule-card" key={c.rank}>
              <button type="button" className="molecule-card-main" onClick={()=>onSelect(c)}>
                <div className="card-id">
                  <span>#{String(c.rank).padStart(2,'0')}</span>
                  <div className="card-pills">
                    {c.core_preserved && <span className="pill-teal"><ShieldCheck size={10}/>{t('核心保留')}</span>}
                    {!c.core_preserved && c.novel_scaffold && <span className="pill-indigo"><GitBranch size={10}/>{t('新骨架')}</span>}
                    {conf!=null && <span className="pill-conf">c {conf.toFixed(2)}</span>}
                    <ArrowUpRight size={14}/>
                  </div>
                </div>
                <img loading="lazy" src={svgUrl(c.smiles)} alt={t("候选 {0} 二维分子图", [c.rank])}/>
                <div className="molecule-formula">
                  {c.computed.formula}
                  {c.edit&&<span className={`edit-tag ${c.edit.closer?'better':''}`}>{c.edit.closer?t("接近目标"):c.edit.changed?t("未改善"):t("起始分子")}</span>}
                </div>
                <div className="card-metrics">
                  <span>QED <b>{fmt(c.computed.qed)}</b></span>
                  <span>SA <b>{fmt(c.computed.sa)}</b></span>
                  <span>logP <b>{fmt(c.computed.logp,1)}</b></span>
                </div>
                {c.docking&&<div className="card-docking">QVina {fmt(c.docking.qvina)} kcal/mol</div>}
                {c.edit&&<div className="card-docking">{LABELS[c.edit.property]} Δ {fmt(c.edit.delta)} · Sim {fmt(c.similarity)}</div>}
                {!c.edit&&c.similarity!=null&&<div className="card-docking">Tanimoto Sim {fmt(c.similarity)} · MW {fmt(c.computed.mw,0)}</div>}
              </button>
              {(onSendToAgent || onQuickEdit || onPin) && (
                <div className="card-quick-actions">
                  {onPin && (
                    <button
                      type="button"
                      className={pinnedSmiles?.has(c.smiles)?'is-pinned':''}
                      onClick={()=>onPin({
                        smiles:c.smiles,
                        label:`#${String(c.rank).padStart(2,'0')} · ${c.computed.formula}`,
                        tag:'lead',
                        source_job_id:result.job_id,
                        source_rank:c.rank,
                        pocket_id:result.pocket_id,
                        pose_url:c.pose_url,
                        complex_url:c.complex_url,
                        interactions_url:c.interactions_url,
                        pymol_url:c.pymol_url,
                        docking:c.docking,
                        confidence:conf,
                      })}
                      title={t('收藏到跨轮次 SAR 对比台')}
                    ><Bookmark size={12}/>{pinnedSmiles?.has(c.smiles)?t('已收藏'):t('收藏')}</button>
                  )}
                  {onSendToAgent && <button type="button" onClick={()=>onSendToAgent(c.smiles)} title={t('发送至 CAGenesis 对话继续优化')}><MessageSquarePlus size={12}/>{t('对话优化')}</button>}
                  {onQuickEdit && <button type="button" onClick={()=>onQuickEdit(c.smiles)} title={t('进入核心保护 Pure LLR 编辑')}><WandSparkles size={12}/>CP-MIC</button>}
                </div>
              )}
            </div>;
          })}
        </div>
      ) : (
        <div className="result-table">
          <table>
            <thead><tr><th>#</th><th>{t("结构")}</th><th>SMILES</th><th>QED</th><th>SA</th><th>logP</th><th>MW</th><th>c(x)</th><th>QVina</th></tr></thead>
            <tbody>
              {visible.map(c=>(
                <tr key={c.rank} onClick={()=>onSelect(c)}>
                  <td><button className="text-button" aria-label={t("查看候选 {0}", [c.rank])}>{c.rank}</button></td>
                  <td><img src={svgUrl(c.smiles)} alt={t("分子结构")}/></td>
                  <td><code>{c.smiles}</code></td>
                  <td>{fmt(c.computed.qed)}</td>
                  <td>{fmt(c.computed.sa)}</td>
                  <td>{fmt(c.computed.logp)}</td>
                  <td>{fmt(c.computed.mw,0)}</td>
                  <td>{fmt(meanConfidence(c))}</td>
                  <td>{fmt(c.docking?.qvina)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {pages>1&&layout!=='plot'&&(
        <div className="pagination">
          <button className="button secondary" disabled={safePage===0} onClick={()=>setPage(safePage-1)}>{t("上一页")}</button>
          <span>{safePage+1} / {pages}</span>
          <button className="button secondary" disabled={safePage>=pages-1} onClick={()=>setPage(safePage+1)}>{t("下一页")}</button>
        </div>
      )}

      <div className="result-footer">
        <span>{t("数值为 RDKit 计算；点击任意结构查看母体对比、模型预测与 3D 视图。")}</span>
        <a href={`${result.export_base||`/api/studio/jobs/${result.job_id}`}/export.csv`}>CSV ↗</a>
        <a href={`${result.export_base||`/api/studio/jobs/${result.job_id}`}/export.json`}>{t("完整 JSON ↗")}</a>
      </div>

      {result.trajectory.filter(st=>!(st as SaliencyPayload)?.token_saliency).length>0&&(
        <details className="trajectory">
          <summary>{t("查看优化轨迹 ·")}{result.trajectory.filter(st=>!(st as SaliencyPayload)?.token_saliency).length} {t("条记录")}</summary>
          {result.trajectory.filter(st=>!(st as SaliencyPayload)?.token_saliency).map((step,i)=>(
            <div key={i}>
              <b>{t("第")}{String(step.iteration??step.iter??i+1)} {t("轮")}</b>
              <span>{step.value!=null?t("性质值 {0} · 相似度 {1}", [fmt(Number(step.value)), fmt(Number(step.similarity))]):step.operator==='scaffold_hop'?t("新骨架 {0} 个 · 尝试 {1} 次", [step.novel_scaffold_count??'—', step.attempted_draws??'—']):t("候选 {0} · 可行 {1}", [step.n_pool??'—', step.n_feasible??'—'])}</span>
            </div>
          ))}
        </details>
      )}
    </>}
  </section>;
}
