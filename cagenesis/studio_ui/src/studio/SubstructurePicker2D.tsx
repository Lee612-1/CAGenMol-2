import {t} from '../i18n';
import {useEffect,useState} from 'react';
import {AlertTriangle,Check,Eraser,Loader2,MousePointerClick,RotateCcw,ShieldCheck} from 'lucide-react';
import {api} from './api';

interface AtomPoint {
  idx:number;
  symbol:string;
  x:number;
  y:number;
  is_core:boolean;
  is_aromatic:boolean;
  in_ring:boolean;
  ring_ids:number[];
  alerts:string[];
}

interface InteractiveMapData {
  smiles:string;
  width:number;
  height:number;
  svg:string;
  atoms:AtomPoint[];
  bonds:{a:number;b:number;order:number}[];
  rings:{id:number;atoms:number[]}[];
  core_atoms:number[];
  alert_atoms:number[];
}

interface SmartsConversion {
  sourceSmiles:string;
  coreSmarts:string;
  selectedAtoms:number[];
  atomCount:number;
}

export default function SubstructurePicker2D({
  smiles,
  onSmartsChange,
  compact=false,
}:{
  smiles:string;
  onSmartsChange:(smarts:string)=>void;
  compact?:boolean;
}){
  const [data,setData]=useState<InteractiveMapData|null>(null);
  const [selected,setSelected]=useState<number[]>([]);
  const [conversion,setConversion]=useState<SmartsConversion|null>(null);
  const [converting,setConverting]=useState(false);
  const [warning,setWarning]=useState('');
  const [error,setError]=useState('');
  const [loading,setLoading]=useState(false);
  const [applied,setApplied]=useState(false);

  const firstSmiles = smiles.split(/[\n\r]+/).map(s=>s.trim()).filter(Boolean)[0] || '';

  useEffect(()=>{
    // Immediately invalidate stale map & SMARTS before the debounce fires.
    setData(null);setSelected([]);setConversion(null);setConverting(false);setWarning('');setError('');setApplied(false);
    if(!firstSmiles || firstSmiles.length<2){
      setLoading(false);
      return;
    }
    let cancelled=false;
    setLoading(true);
    const timer=setTimeout(()=>{
      api<InteractiveMapData>('/studio/molecule/interactive-map',{smiles:firstSmiles,width:460,height:compact?220:260})
        .then(res=>{
          if(cancelled)return;
          setData(res);
          setSelected([]);
          setConversion(null);
          setWarning('');
        })
        .catch(e=>{if(!cancelled){setData(null);setError(String(e));}})
        .finally(()=>{if(!cancelled)setLoading(false);});
    },260);
    return()=>{cancelled=true;clearTimeout(timer);};
  },[firstSmiles,compact]);

  useEffect(()=>{
    // Immediately invalidate previous SMARTS whenever selection changes so stale SMARTS can never be applied.
    setConversion(null);
    setApplied(false);
    if(!data || selected.length===0){
      setConverting(false);setWarning('');setError('');
      return;
    }
    let cancelled=false;
    setConverting(true);
    setError('');
    api<{core_smarts:string;selected_atoms:number[];atom_count:number;warning?:string|null}>('/studio/molecule/selection-to-smarts',{smiles:data.smiles,atom_indices:selected})
      .then(res=>{
        if(cancelled)return;
        setConversion({
          sourceSmiles:firstSmiles,
          coreSmarts:res.core_smarts,
          selectedAtoms:res.selected_atoms||selected,
          atomCount:res.atom_count??selected.length,
        });
        setWarning(res.warning||'');
        setError('');
      })
      .catch(e=>{if(!cancelled){setConversion(null);setWarning('');setError(String(e));}})
      .finally(()=>{if(!cancelled)setConverting(false);});
    return()=>{cancelled=true;};
  },[data,selected,firstSmiles]);

  function toggleAtom(idx:number){
    setSelected(prev=>prev.includes(idx)?prev.filter(i=>i!==idx):[...prev,idx]);
  }

  function toggleRing(ringAtoms:number[]){
    setSelected(prev=>{
      const allIn = ringAtoms.every(a=>prev.includes(a));
      if(allIn) return prev.filter(a=>!ringAtoms.includes(a));
      return Array.from(new Set([...prev,...ringAtoms]));
    });
  }

  function selectCore(){
    if(!data)return;
    setSelected(data.core_atoms);
  }

  function invertSelection(){
    if(!data)return;
    setSelected(prev=>data.atoms.map(a=>a.idx).filter(i=>!prev.includes(i)));
  }

  const readyConversion = (!loading && !converting && conversion && conversion.sourceSmiles===firstSmiles) ? conversion : null;

  function applyNow(){
    if(!readyConversion)return;
    onSmartsChange(readyConversion.coreSmarts);
    setApplied(true);
    setTimeout(()=>setApplied(false),1500);
  }

  if(!firstSmiles) return null;

  // Synchronize highlighted overlay with backend-validated connected atoms when available.
  const activeAtoms = readyConversion ? readyConversion.selectedAtoms : selected;
  const selSet=new Set(activeAtoms);

  return <div className="substructure-picker">
    <div className="sp-header">
      <span className="sp-title"><MousePointerClick size={14}/>{t('交互式 2D 点选保护核心')}</span>
      <div className="sp-quick-btns">
        {data && data.core_atoms.length>0 && (
          <button type="button" className="binding-pill" onClick={selectCore}><ShieldCheck size={12}/>{t('选 Murcko 核心')}</button>
        )}
        {data && data.rings.slice(0,4).map(r=>(
          <button type="button" key={r.id} className={`binding-pill${r.atoms.every(a=>selSet.has(a))?' active':''}`} onClick={()=>toggleRing(r.atoms)}>
            {t('环')} #{r.id+1} ({r.atoms.length})
          </button>
        ))}
        {selected.length>0 && (
          <>
            <button type="button" className="binding-pill" onClick={invertSelection}><RotateCcw size={12}/>{t('反选')}</button>
            <button type="button" className="binding-pill" onClick={()=>setSelected([])}><Eraser size={12}/>{t('清空')}</button>
          </>
        )}
      </div>
    </div>

    <div className="sp-canvas-wrap">
      {loading && <div className="sp-loading"><Loader2 size={15} className="spin"/> {t('解析分子二维坐标…')}</div>}
      {data && (
        <div className="sp-stage" style={{aspectRatio:`${data.width}/${data.height}`}}>
          <div className="sp-rdkit-svg" dangerouslySetInnerHTML={{__html:data.svg}}/>
          <svg className="sp-overlay-svg" viewBox={`0 0 ${data.width} ${data.height}`} role="img" aria-label={t('点击原子选择要保护的核心子结构')}>
            {data.bonds.map((b,i)=>{
              if(!(selSet.has(b.a)&&selSet.has(b.b))) return null;
              const p1=data.atoms[b.a], p2=data.atoms[b.b];
              return <line key={i} x1={p1.x} y1={p1.y} x2={p2.x} y2={p2.y} stroke="#0f766e" strokeWidth={7} strokeLinecap="round" opacity={0.28}/>;
            })}
            {data.atoms.map(a=>{
              const isSel=selSet.has(a.idx);
              const isAlert=a.alerts.length>0;
              return <g key={a.idx} className="sp-atom-hit" onClick={()=>toggleAtom(a.idx)} onDoubleClick={()=>{
                if(a.ring_ids.length>0){
                  const ring=data.rings[a.ring_ids[0]];
                  if(ring) toggleRing(ring.atoms);
                }
              }}>
                <title>{`${a.symbol}${a.idx+1}${a.is_core?' · Murcko core':''}${isAlert?` · Alert: ${a.alerts.join(', ')}`:''} (${t('单击选中 / 双击选整环')})`}</title>
                {isSel && <circle cx={a.x} cy={a.y} r={11.5} fill="rgba(15, 118, 110, 0.24)" stroke="#0f766e" strokeWidth={1.8}/>}
                {!isSel && isAlert && <circle cx={a.x} cy={a.y} r={10} fill="rgba(225, 29, 72, 0.14)" stroke="rgba(225, 29, 72, 0.55)" strokeDasharray="2 2" strokeWidth={1.2}/>}
                <circle cx={a.x} cy={a.y} r={12} fill="transparent" className="sp-atom-hover"/>
              </g>;
            })}
          </svg>
        </div>
      )}
    </div>

    {warning && <p className="small muted sp-warn"><AlertTriangle size={12}/> {warning}</p>}
    {error && <p className="error small">{error}</p>}

    {converting ? (
      <p className="small muted sp-hint"><Loader2 size={12} className="spin"/> {t('正在生成精确核心 SMARTS…')}</p>
    ) : readyConversion ? (
      <div className="sp-smarts-bar">
        <div className="sp-smarts-code">
          <span>{t('已选 {0} 个原子',[readyConversion.atomCount])}</span>
          <code>{readyConversion.coreSmarts}</code>
        </div>
        <button type="button" className="inline-3d-btn" disabled={!readyConversion} onClick={applyNow}>
          {applied?<><Check size={12}/>{t('已填入')}</>:<><ShieldCheck size={12}/>{t('应用到 SMARTS 核心')}</>}
        </button>
      </div>
    ) : (
      <p className="small muted sp-hint">{t('单击原子（双击选中整个环）或点击上方快捷按钮，自动生成精确核心保护 SMARTS。')}</p>
    )}
  </div>;
}
