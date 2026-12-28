import {t} from '../i18n';
import {useEffect,useRef,useState} from 'react';
import {Bookmark,Download,Copy,Check,X,ArrowUpRight,ArrowRight,ShieldCheck,GitBranch,WandSparkles} from 'lucide-react';
import {Candidate,ComputedDesc,Pocket,ShortlistPayload,Slot,SLOTS,LABELS,DESC,fmt,svgUrl,sdfUrl,meanConfidence} from './api';
import BindingViewer3D from './BindingViewer3D';

function deltaTone(slot:Slot, delta:number):string{
  if(Math.abs(delta) < 0.005) return '';
  if(slot === 'qed') return delta > 0 ? 'good' : 'bad';
  if(slot === 'sa') return delta < 0 ? 'good' : 'bad';
  return '';
}

export default function Molecule({candidate,seedSmiles,seedComputed,pocket,onClose,onUse,onQuickEdit,onPin,isPinned}:{candidate:Candidate;seedSmiles?:string;seedComputed?:ComputedDesc;pocket?:Pocket;onClose:()=>void;onUse:(s:string)=>void;onQuickEdit?:(s:string)=>void;onPin?:(item:ShortlistPayload)=>void;isPinned?:boolean}){
  const [tab,setTab]=useState<'2d'|'3d'|'pose'>('2d');
  const [copied,setCopied]=useState(false);
  const [copyError,setCopyError]=useState('');
  const ref=useRef<HTMLDialogElement>(null);
  const conf = meanConfidence(candidate);
  const parentSmi = candidate.parent_smiles || seedSmiles;
  const parentDesc = candidate.parent_computed || seedComputed;
  const showCompare = Boolean(parentSmi && parentSmi !== candidate.smiles);

  useEffect(()=>{ref.current?.showModal();const el=ref.current;return()=>el?.close();},[]);

  async function copySmiles(){
    setCopyError('');
    try{
      if(navigator.clipboard&&window.isSecureContext)await navigator.clipboard.writeText(candidate.smiles);
      else{
        const input=document.createElement('textarea');input.value=candidate.smiles;
        input.style.cssText='position:fixed;opacity:0;left:0;top:0';
        ref.current!.appendChild(input);input.focus();input.select();
        let ok=false;try{ok=document.execCommand('copy');}finally{input.remove();}
        if(!ok)throw Error('copy unavailable');
      }
      setCopied(true);setTimeout(()=>setCopied(false),1500);
    }catch{setCopyError(t("浏览器未允许复制，请选中上方 SMILES 手动复制。"));}
  }

  return <dialog ref={ref} className="molecule-dialog" onCancel={onClose} onClick={e=>{if(e.target===e.currentTarget)onClose();}}>
    <div className="dialog-head">
      <div className="dialog-title-row">
        <h2>{t("候选")}{String(candidate.rank).padStart(2,'0')} <span className="formula">{candidate.computed.formula}</span></h2>
        <div className="card-pills">
          {candidate.core_preserved&&<span className="pill-teal"><ShieldCheck size={11}/>{t('核心保留')}</span>}
          {!candidate.core_preserved&&candidate.novel_scaffold&&<span className="pill-indigo"><GitBranch size={11}/>{t('全新骨架')}</span>}
          {conf!=null&&<span className="pill-conf">c(x) {conf.toFixed(3)}</span>}
        </div>
      </div>
      <button className="icon-button" aria-label={t("关闭分子详情")} onClick={onClose}><X/></button>
    </div>

    {showCompare && (
      <div className="mol-compare-strip">
        <div className="mol-compare-box">
          <span>{t('起始母体 x₀')}</span>
          <img src={svgUrl(parentSmi!)} alt={t('起始母体')}/>
        </div>
        <div className="mol-compare-arrow">
          <ArrowRight size={17}/>
          {candidate.similarity!=null && <small>Sim {fmt(candidate.similarity)}</small>}
        </div>
        <div className="mol-compare-box active">
          <span>{t('优化候选 x*')}</span>
          <img src={svgUrl(candidate.smiles)} alt={t('优化候选')}/>
        </div>
      </div>
    )}

    <div className="viewer-tabs">
      <button className={tab==='2d'?'active':''} onClick={()=>setTab('2d')}>{t("二维结构")}</button>
      <button className={tab==='3d'?'active':''} onClick={()=>setTab('3d')}>{t("三维构象")}</button>
      {candidate.pose_url&&<button className={tab==='pose'?'active':''} onClick={()=>setTab('pose')}>{t("对接姿态")}</button>}
    </div>

    {tab==='2d'
      ? <div className="large-depiction"><img src={svgUrl(candidate.smiles)} alt={t("候选 {0} 的二维分子结构", [candidate.rank])}/></div>
      : tab==='pose' && candidate.pose_url
        ? <BindingViewer3D
            mode="docked"
            smiles={candidate.smiles}
            receptorPdbUrl={pocket?.receptor_pdb_url}
            poseSdfUrl={candidate.pose_url}
            referenceLigandUrl={pocket?.reference_ligand_url||undefined}
            complexDownloadUrl={candidate.complex_url}
            interactionsUrl={candidate.interactions_url}
            pymolUrl={candidate.pymol_url}
            center={pocket?.center}
            boxSize={pocket?.box_size}
            height={360}
          />
        : <BindingViewer3D mode="conformer" smiles={candidate.smiles} height={320}/>
    }
    <div className="structure-caption">{tab==='pose'?t("QuickVina 2 对接姿态 · 口袋表面 + 5Å 残基 + 几何相互作用"):tab==='3d'?t("RDKit ETKDG 三维构象 · 非对接姿态"):t("RDKit 二维分子图 · 原子与化学键")}</div>

    <div className="smiles-box">
      <code>{candidate.smiles}</code>
      <button className="icon-button" title={copied?t("已复制"):t("复制 SMILES")} onClick={copySmiles}>{copied?<Check size={16}/>:<Copy size={16}/>}</button>
    </div>
    {copyError&&<p className="notice" role="status">{copyError}</p>}

    <div className="property-table">
      <table>
        <thead>
          <tr>
            <th>{t("性质")}</th>
            {showCompare && parentDesc && <th>{t("母体 x₀")}</th>}
            <th>{t("候选 (RDKit)")}</th>
            {showCompare && parentDesc && <th>Δ</th>}
            <th>{t("模型预测")}</th>
            <th>σ</th>
            <th>c(x)</th>
          </tr>
        </thead>
        <tbody>
          {SLOTS.map((k:Slot)=>{
            const cur = candidate.computed[k];
            const prev = parentDesc?.[k];
            const delta = (showCompare && typeof prev === 'number') ? cur - prev : null;
            const digits = (k==='mw'||k==='mr') ? 1 : 2;
            return <tr key={k}>
              <td title={t(DESC[k])}><b>{LABELS[k]}</b></td>
              {showCompare && parentDesc && <td className="num">{fmt(prev, digits)}</td>}
              <td className="num">{fmt(cur, digits)}</td>
              {showCompare && parentDesc && <td className={`num delta ${delta!=null?deltaTone(k,delta):''}`}>{delta!=null ? (delta>=0?'+':'')+delta.toFixed(digits) : '—'}</td>}
              <td className="num">{fmt(candidate.predicted[k].value, digits)}{candidate.predicted[k].observed&&<small> {t("已知")}</small>}</td>
              <td className="num muted">{fmt(candidate.predicted[k].std, digits)}</td>
              <td className="num">{fmt(candidate.predicted[k].confidence, 2)}</td>
            </tr>;
          })}
        </tbody>
      </table>
    </div>
    <p className="small muted">{t("RDKit 数值为精确计算描述符；模型预测、σ 与 c(x) 为内部不确定性读出，不代表实验成功概率。")}</p>

    {candidate.edit&&<div className="edit-summary">{LABELS[candidate.edit.property]}：{fmt(candidate.edit.baseline)} → {fmt(candidate.edit.value)} {t("· 目标")}{fmt(candidate.edit.target)} · {candidate.edit.closer?t("更接近目标"):t("未改善目标距离")} {t("· 相似度")}{fmt(candidate.similarity)}</div>}
    {candidate.docking&&<div className="metric-strip">{Object.entries(candidate.docking).map(([k,v])=><span key={k}>{k}<strong>{fmt(v)}</strong></span>)}</div>}

    <div className="dialog-actions">
      <a className="button secondary" href={tab==='pose'&&candidate.pose_url?candidate.pose_url:sdfUrl(candidate.smiles)}><Download size={15}/>{t("下载 SDF")}</a>
      {candidate.complex_url&&<a className="button secondary" href={candidate.complex_url}>{t("受体复合物 PDB")}</a>}
      {candidate.pymol_url&&<a className="button secondary" href={candidate.pymol_url}><Download size={15}/>PyMOL (.pml)</a>}
      {onPin&&<button type="button" className="button secondary" onClick={()=>onPin({
        smiles:candidate.smiles,
        label:`#${String(candidate.rank).padStart(2,'0')} · ${candidate.computed.formula}`,
        tag:'lead',
        pocket_id:pocket?.pocket_id,
        pocket_key:pocket?.key,
        pose_url:candidate.pose_url,
        complex_url:candidate.complex_url,
        interactions_url:candidate.interactions_url,
        pymol_url:candidate.pymol_url,
        docking:candidate.docking,
        confidence:conf,
      })}><Bookmark size={15}/>{isPinned?t("已收藏"):t("收藏对比")}</button>}
      {onQuickEdit&&<button className="button secondary" onClick={()=>{onQuickEdit(candidate.smiles);onClose();}}><WandSparkles size={15}/>{t("核心保护编辑")}</button>}
      <button className="button primary" onClick={()=>{onUse(candidate.smiles);onClose();}}>{t("在对话中使用")}<ArrowUpRight size={16}/></button>
    </div>
  </dialog>;
}
