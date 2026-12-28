import {t} from '../i18n';
import {useState} from 'react';
import {ArrowUpRight,Bookmark,Box,Download,FileText,Plus,Trash2,WandSparkles} from 'lucide-react';
import {api,BindingViewTarget,fmt,Pocket,ShortlistItem,svgUrl} from './api';

const TAG_LABELS:Record<ShortlistItem['tag'],string> = {
  reference: '参照药',
  lead: '优先先导',
  backup: '备选',
  rejected: '淘汰',
};

function DeltaCell({cur,refVal,digits=2,better='none',note}:{cur?:number|null;refVal?:number|null;digits?:number;better?:'higher'|'lower'|'none';note?:string}){
  if(cur==null) return <td className="num muted">—</td>;
  const d = (refVal!=null && cur!==refVal) ? cur - refVal : null;
  let cls = '';
  if(d!=null && Math.abs(d)>=0.005){
    if(better==='higher') cls = d>0?'good':'bad';
    else if(better==='lower') cls = d<0?'good':'bad';
  }
  return <td className="num">
    <div>{cur.toFixed(digits)}</div>
    {d!=null
      ? <small className={`sar-delta ${cls}`}>{d>=0?'+':''}{d.toFixed(digits)}</small>
      : note ? <small className="sar-delta" title={t('参照药与该候选所对接的口袋不同，不计算对接差值')}>{note}</small> : null}
  </td>;
}

export default function ShortlistPanel({
  items,
  pockets,
  onRefresh,
  onInspectBinding,
  onSendToAgent,
  onQuickEdit,
}:{
  items:ShortlistItem[];
  pockets:Pocket[];
  onRefresh:()=>void;
  onInspectBinding:(target:BindingViewTarget)=>void;
  onSendToAgent:(smiles:string)=>void;
  onQuickEdit:(smiles:string)=>void;
}){
  const [newSmiles,setNewSmiles]=useState('');
  const [newLabel,setNewLabel]=useState('');
  const [newTag,setNewTag]=useState<ShortlistItem['tag']>('reference');
  const [busy,setBusy]=useState(false);
  const [error,setError]=useState('');

  const refItem = items.find(x=>x.tag==='reference') || null;

  async function addManual(e:React.FormEvent){
    e.preventDefault();
    if(!newSmiles.trim()) return;
    setBusy(true);setError('');
    try{
      await api('/studio/shortlist',{smiles:newSmiles.trim(),label:newLabel.trim()||undefined,tag:newTag});
      setNewSmiles('');setNewLabel('');
      onRefresh();
    }catch(err){setError(String(err));}
    finally{setBusy(false);}
  }

  async function patchItem(id:string, patch:Partial<Pick<ShortlistItem,'tag'|'label'|'note'>>){
    try{
      await api(`/studio/shortlist/${id}`,patch,'PATCH');
      onRefresh();
    }catch(err){setError(String(err));}
  }

  async function removeItem(id:string){
    try{
      await api(`/studio/shortlist/${id}`,undefined,'DELETE');
      onRefresh();
    }catch(err){setError(String(err));}
  }

  return <section className="shortlist-panel">
    <div className="shortlist-head">
      <div>
        <h2><Bookmark size={18}/> {t('跨轮次候选收藏与 SAR 对比台')} <span className="count-badge">{items.length}</span></h2>
        <p className="small muted">{t('将任意参照药与多轮生成的候选收藏至此，自动按参照基准计算性质与对接增量 Δ，并支持一键导出立项数据包。')}</p>
      </div>
      {items.length>0 && (
        <div className="shortlist-exports">
          <a className="button secondary" href="/api/studio/shortlist/export.csv" download><Download size={14}/>CSV</a>
          <a className="button secondary" href="/api/studio/shortlist/export.sdf" download><Download size={14}/>3D SDF</a>
          <a className="button secondary" href="/api/studio/shortlist/export.md" download><FileText size={14}/>Markdown</a>
        </div>
      )}
    </div>

    <form className="shortlist-add-bar" onSubmit={addManual}>
      <input value={newSmiles} onChange={e=>setNewSmiles(e.target.value)} placeholder={t('粘贴 SMILES 快速添加参照药或外部化合物…')} aria-label={t('添加 SMILES')}/>
      <input className="sl-label-in" value={newLabel} onChange={e=>setNewLabel(e.target.value)} placeholder={t('名称（如 MRTX1133）')} aria-label={t('化合物名称')}/>
      <select value={newTag} onChange={e=>setNewTag(e.target.value as ShortlistItem['tag'])} aria-label={t('分类标签')}>
        <option value="reference">{t('参照药')}</option>
        <option value="lead">{t('优先先导')}</option>
        <option value="backup">{t('备选')}</option>
      </select>
      <button type="submit" className="button primary" disabled={busy||!newSmiles.trim()}><Plus size={14}/>{t('添加')}</button>
    </form>

    {error && <div className="error">{error}</div>}

    {items.length===0 ? (
      <div className="result-empty shortlist-empty">
        <div className="empty-icon"><Bookmark size={24} strokeWidth={1.4}/></div>
        <h3>{t('尚未收藏对比候选')}</h3>
        <p>{t('在分子结果卡片、分子详情弹窗或对话工具卡中点击「收藏」，或在上方粘贴参照药 SMILES，即可在此并排对比 SAR 与成药性。')}</p>
      </div>
    ) : (
      <div className="shortlist-table-wrap">
        <table className="shortlist-table">
          <thead>
            <tr>
              <th>{t('结构与名称')}</th>
              <th>{t('分类')}</th>
              <th>MW</th>
              <th>logP</th>
              <th>QED ↑</th>
              <th>SA ↓</th>
              <th>TPSA</th>
              <th>Fsp3</th>
              <th>QVina ↓</th>
              <th>{t('警报 / Ro5')}</th>
              <th>{t('备注')}</th>
              <th>{t('操作')}</th>
            </tr>
          </thead>
          <tbody>
            {items.map(it=>{
              const c=it.computed;
              const isRef = refItem?.id===it.id;
              const rc = (!isRef && refItem) ? refItem.computed : null;
              const samePocket = Boolean(!isRef && refItem && it.pocket_id && refItem.pocket_id && it.pocket_id===refItem.pocket_id);
              const rDock = samePocket ? refItem!.docking : null;
              const diffPocketDock = Boolean(!isRef && refItem && !samePocket && it.docking?.qvina!=null && refItem.docking?.qvina!=null);
              const matchedPocket = pockets.find(p=>p.pocket_id===it.pocket_id);
              const alerts = c.structural_alerts||[];
              const alertStatus = c.alert_screen_status;
              return <tr key={it.id} className={isRef?'is-ref-row':''}>
                <td>
                  <div className="sl-mol-cell">
                    <img src={svgUrl(it.smiles)} alt={it.label}/>
                    <div>
                      <input
                        className="sl-inline-title"
                        defaultValue={it.label}
                        onBlur={e=>{const v=e.target.value.trim(); if(v&&v!==it.label) patchItem(it.id,{label:v});}}
                        aria-label={t('编辑化合物名称')}
                      />
                      <code className="sl-smi-mini" title={it.smiles}>{it.smiles.slice(0,26)}{it.smiles.length>26?'…':''}</code>
                      {it.pocket_key && <span className="small muted">{it.pocket_key}</span>}
                    </div>
                  </div>
                </td>
                <td>
                  <select className={`sl-tag-select tag-${it.tag}`} value={it.tag} onChange={e=>patchItem(it.id,{tag:e.target.value as ShortlistItem['tag']})} aria-label={t('修改标签')}>
                    {(Object.keys(TAG_LABELS) as ShortlistItem['tag'][]).map(k=><option key={k} value={k}>{t(TAG_LABELS[k])}</option>)}
                  </select>
                </td>
                <DeltaCell cur={c.mw} refVal={rc?.mw} digits={1}/>
                <DeltaCell cur={c.logp} refVal={rc?.logp} digits={2}/>
                <DeltaCell cur={c.qed} refVal={rc?.qed} digits={2} better="higher"/>
                <DeltaCell cur={c.sa} refVal={rc?.sa} digits={2} better="lower"/>
                <td className="num">{fmt(c.tpsa,1)}</td>
                <td className="num">{fmt(c.fsp3,2)}</td>
                <DeltaCell cur={it.docking?.qvina} refVal={rDock?.qvina} digits={2} better="lower" note={diffPocketDock?t('异口袋'):undefined}/>
                <td>
                  <div className="sl-flags">
                    <span className={`sl-badge ${(c.ro5_violations||0)===0?'ok':'warn'}`}>Ro5 {c.ro5_violations??0}</span>
                    {alertStatus==='passed' && alerts.length===0
                      ? <span className="sl-badge ok">{t('无警报')}</span>
                      : (alerts.length>0 || alertStatus==='flagged')
                        ? <span className="sl-badge warn" title={alerts.join(', ')}>{alerts[0]||t('存在警报')}</span>
                        : <span className="sl-badge muted" title={t('结构警报筛查不可用或未执行')}>{t('未筛查')}</span>
                    }
                  </div>
                </td>
                <td>
                  <input
                    className="sl-note-in"
                    defaultValue={it.note}
                    placeholder={t('添加 SAR 备注…')}
                    onBlur={e=>{if(e.target.value!==it.note) patchItem(it.id,{note:e.target.value});}}
                    aria-label={t('编辑备注')}
                  />
                </td>
                <td>
                  <div className="sl-actions">
                    {it.pose_url && (
                      <button type="button" className="icon-button" title={t('3D 结合视图')} onClick={()=>onInspectBinding({
                        mode:'docked',
                        title:`${it.label}${it.pocket_key?` · ${it.pocket_key}`:''}`,
                        subtitle:'QuickVina 2',
                        smiles:it.smiles,
                        receptorPdbUrl:matchedPocket?.receptor_pdb_url||(it.pocket_id?`/api/pocket/${it.pocket_id}/receptor`:undefined),
                        poseSdfUrl:it.pose_url||undefined,
                        referenceLigandUrl:matchedPocket?.reference_ligand_url||(it.pocket_id?`/api/studio/pockets/${it.pocket_id}/reference-ligand`:undefined),
                        complexUrl:it.complex_url||undefined,
                        interactionsUrl:it.interactions_url||undefined,
                        pymolUrl:it.pymol_url||undefined,
                        center:matchedPocket?.center,
                        boxSize:matchedPocket?.box_size,
                      })}><Box size={15}/></button>
                    )}
                    <button type="button" className="icon-button" title={t('核心保护编辑')} onClick={()=>onQuickEdit(it.smiles)}><WandSparkles size={15}/></button>
                    <button type="button" className="icon-button" title={t('在对话中优化')} onClick={()=>onSendToAgent(it.smiles)}><ArrowUpRight size={15}/></button>
                    <button type="button" className="icon-button" title={t('移出收藏')} onClick={()=>removeItem(it.id)}><Trash2 size={15}/></button>
                  </div>
                </td>
              </tr>;
            })}
          </tbody>
        </table>
      </div>
    )}
  </section>;
}
