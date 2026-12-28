import {t} from '../i18n';
import {useEffect,useRef,useState} from 'react';
import {AlertTriangle,Box,Camera,Download,Eye,Layers,Loader2,RotateCw,Sparkles} from 'lucide-react';
import {BindingAnalysis,BindingInteraction,sdfUrl} from './api';

export interface BindingViewerProps {
  mode:'conformer'|'docked'|'cocrystal'|'boltz2';
  smiles?:string;
  receptorPdbUrl?:string;
  poseSdfUrl?:string;
  referenceLigandUrl?:string;
  complexCifUrl?:string;
  complexDownloadUrl?:string;
  interactionsUrl?:string;
  pymolUrl?:string;
  center?:number[];
  boxSize?:number[];
  height?:number;
}

const INTERACTION_META:Record<string,{label:string;color:string;short:string}> = {
  hbond: {label:'氢键', color:'#0284c7', short:'H-bond'},
  salt_bridge: {label:'盐桥', color:'#d97706', short:'Salt'},
  halogen_bond: {label:'卤键', color:'#059669', short:'Halogen'},
  pi_stack: {label:'π–π 堆积', color:'#7c3aed', short:'π–π'},
  cation_pi: {label:'阳离子–π', color:'#9333ea', short:'Cat–π'},
  hydrophobic: {label:'疏水接触', color:'#64748b', short:'Hydroph.'},
  clash: {label:'空间冲突', color:'#dc2626', short:'Clash'},
  covalent_proximity: {label:'Cys 邻近', color:'#0d9488', short:'Cys-SG'},
};

function isDarkTheme():boolean {
  if(typeof document==='undefined') return false;
  return document.documentElement.dataset.theme==='dark';
}

function parseResSeq(raw:string):{resi:number;icode:string}|null {
  const m = String(raw||'').trim().match(/^(-?\d+)([A-Za-z]?)$/);
  if(!m) return null;
  const resi = parseInt(m[1], 10);
  if(Number.isNaN(resi)) return null;
  return {resi, icode: m[2] || ''};
}

export default function BindingViewer3D({
  mode,
  smiles,
  receptorPdbUrl,
  poseSdfUrl,
  referenceLigandUrl,
  complexCifUrl,
  complexDownloadUrl,
  interactionsUrl,
  pymolUrl,
  center,
  boxSize,
  height=360,
}:BindingViewerProps){
  const host=useRef<HTMLDivElement>(null);
  const viewer=useRef<any>(null);
  const libRef=useRef<any>(null);
  const modelsRef=useRef<{receptor?:any;ligand?:any;refLigand?:any;complex?:any}>({});

  const [loading,setLoading]=useState(true);
  const [error,setError]=useState('');
  const [analysis,setAnalysis]=useState<BindingAnalysis|null>(null);
  const [showSurface,setShowSurface]=useState(mode!=='conformer');
  const [showResidues,setShowResidues]=useState(mode!=='conformer');
  const [showContacts,setShowContacts]=useState(mode!=='conformer');
  const [showDistances,setShowDistances]=useState(false);
  const [showHydrophobic,setShowHydrophobic]=useState(false);
  const [showRefOverlay,setShowRefOverlay]=useState(false);
  const [showBox,setShowBox]=useState(false);
  const [focusedIdx,setFocusedIdx]=useState<number|null>(null);
  const [sceneReady,setSceneReady]=useState(0);

  // Load 3D structure models + geometric interaction analysis once per target
  useEffect(()=>{
    let disposed=false;
    let resize:ResizeObserver|undefined;
    setLoading(true);setError('');setAnalysis(null);setFocusedIdx(null);
    modelsRef.current={};

    (async()=>{
      try{
        const mod=await import('3dmol/build/3Dmol.js');
        if(disposed||!host.current)return;
        const lib=(mod as any).createViewer?mod:(mod as any).default;
        libRef.current=lib;
        const dark=isDarkTheme();
        const v=lib.createViewer(host.current,{backgroundColor:dark?'#0f141c':'#f6f8fb',antialias:true});
        viewer.current=v;
        resize=new ResizeObserver(()=>{v.resize();v.render();});
        resize.observe(host.current);

        // Fetch interaction geometry in parallel with structures
        const analysisPromise = interactionsUrl
          ? fetch(interactionsUrl).then(r=>r.ok?r.json():null).catch(()=>null)
          : Promise.resolve(null);

        if(mode==='boltz2' && complexCifUrl){
          const r=await fetch(complexCifUrl);
          if(!r.ok) throw Error(t('无法读取 Boltz-2 协同折叠复合物'));
          const cifTxt=await r.text();
          if(disposed)return;
          const m=v.addModel(cifTxt,'cif');
          modelsRef.current.complex=m;
        } else if(mode==='conformer'){
          if(!smiles) throw Error(t('缺少 SMILES'));
          const r=await fetch(sdfUrl(smiles));
          if(!r.ok) throw Error(t('三维构象生成失败，请使用二维结构查看'));
          const txt=await r.text();
          if(disposed)return;
          modelsRef.current.ligand=v.addModel(txt,'sdf');
        } else {
          // docked or cocrystal: load receptor PDB + primary ligand + optional reference overlay
          if(receptorPdbUrl){
            const rr=await fetch(receptorPdbUrl);
            if(!rr.ok) throw Error(t('无法读取蛋白受体结构'));
            const rtxt=await rr.text();
            if(disposed)return;
            modelsRef.current.receptor=v.addModel(rtxt,'pdb');
          }
          if(mode==='docked' && poseSdfUrl){
            const lr=await fetch(poseSdfUrl);
            if(!lr.ok) throw Error(t('无法读取对接姿态文件'));
            const ltxt=await lr.text();
            if(disposed)return;
            modelsRef.current.ligand=v.addModel(ltxt,'sdf');
            if(referenceLigandUrl){
              const refRes=await fetch(referenceLigandUrl).catch(()=>null);
              if(refRes && refRes.ok && !disposed){
                const refTxt=await refRes.text();
                if(!disposed) modelsRef.current.refLigand=v.addModel(refTxt,'pdb');
              }
            }
          } else if(mode==='cocrystal' && referenceLigandUrl){
            const lr=await fetch(referenceLigandUrl);
            if(!lr.ok) throw Error(t('无法读取共晶参考配体三维结构'));
            const ltxt=await lr.text();
            if(disposed)return;
            modelsRef.current.ligand=v.addModel(ltxt,'pdb');
          }
        }

        const ana=await analysisPromise;
        if(disposed)return;
        if(ana && !ana.detail) setAnalysis(ana as BindingAnalysis);
        setLoading(false);
        setSceneReady(n=>n+1);
      }catch(e){
        if(!disposed){setError(String(e));setLoading(false);}
      }
    })();

    return()=>{
      disposed=true;
      resize?.disconnect();
      if(viewer.current){viewer.current.clear();viewer.current=null;}
      modelsRef.current={};
      host.current?.replaceChildren();
    };
  },[mode,smiles,receptorPdbUrl,poseSdfUrl,referenceLigandUrl,complexCifUrl,interactionsUrl]);

  // Apply styles, pocket surface, 5 Å residue sticks, residue labels, H-bond/interaction cylinders, reference overlay, and search box
  useEffect(()=>{
    const v=viewer.current;
    const lib=libRef.current;
    if(!v||!lib||sceneReady===0)return;
    const dark=isDarkTheme();
    const {receptor,ligand,refLigand,complex}=modelsRef.current;

    v.removeAllShapes();
    v.removeAllLabels();
    v.removeAllSurfaces();
    v.setBackgroundColor(dark?'#0f141c':'#f6f8fb');

    if(mode==='conformer' && ligand){
      v.setStyle({model:ligand.getID()},{stick:{radius:.17,colorscheme:'tealCarbon'},sphere:{scale:.24,colorscheme:'tealCarbon'}});
      v.zoomTo({model:ligand.getID()});
      v.zoom(.88);
      v.render();
      return;
    }

    // 1. Protein cartoon base
    const protSel = complex ? {model:complex.getID(), not:{chain:'L'}} : receptor ? {model:receptor.getID()} : null;
    if(protSel){
      v.setStyle(protSel,{cartoon:{color:dark?'#475569':'#94a8bc',opacity:.72,thickness:.35}});
    }

    // 2. Primary ligand (high-contrast teal/cyan carbon sticks)
    const ligSel = complex ? {model:complex.getID(), chain:'L'} : ligand ? {model:ligand.getID()} : null;
    if(ligSel){
      v.setStyle(ligSel,{
        stick:{radius:.21,colorscheme:mode==='cocrystal'?'orangeCarbon':'tealCarbon'},
        sphere:{scale:.25,colorscheme:mode==='cocrystal'?'orangeCarbon':'tealCarbon'},
      });
    }

    // 3. Optional co-crystal reference ligand overlay (docked comparison mode)
    if(refLigand){
      if(showRefOverlay){
        v.setStyle({model:refLigand.getID()},{
          stick:{radius:.14,color:'#f59e0b',opacity:.72},
        });
      }else{
        v.setStyle({model:refLigand.getID()},{});
      }
    }

    // 4. 5 Å pocket-lining residues (sticks + crisp labels on interacting residues, preserving PDB insertion codes)
    const pocketRes = analysis?.pocket_residues || [];
    if(protSel && pocketRes.length>0){
      const byChainIcode:Record<string,{chain:string;icode:string;resis:number[]}> = {};
      for(const r of pocketRes){
        const parsed=parseResSeq(r.resseq);
        if(parsed){
          const key=`${r.chain}::${parsed.icode}`;
          const bucket=(byChainIcode[key] ||= {chain:r.chain,icode:parsed.icode,resis:[]});
          bucket.resis.push(parsed.resi);
        }
      }
      if(showResidues){
        for(const {chain,icode,resis} of Object.values(byChainIcode)){
          const sel = complex
            ? {model:complex.getID(), chain, resi:resis, icode}
            : {model:receptor!.getID(), chain, resi:resis, icode};
          v.addStyle(sel,{
            stick:{radius:.11,colorscheme:dark?'whiteCarbon':'grayCarbon',opacity:.92},
          });
        }
        // Label only key polar / aromatic anchor residues (up to 9) so labels never pile up over the ligand
        const polarTypes = new Set(['salt_bridge','hbond','halogen_bond','pi_stack','cation_pi','clash','covalent_proximity']);
        const labeled = pocketRes.filter(r=>r.interactions.some(k=>polarTypes.has(k))).slice(0,9);
        for(const r of labeled){
          const parsed=parseResSeq(r.resseq);
          if(!parsed) continue;
          const caSel = complex
            ? {model:complex.getID(), chain:r.chain, resi:parsed.resi, icode:parsed.icode, atom:'CA'}
            : {model:receptor!.getID(), chain:r.chain, resi:parsed.resi, icode:parsed.icode, atom:'CA'};
          v.addLabel(`${r.resname}${r.resseq}`,{
            font:'SF Pro Text, Inter, sans-serif',
            fontSize:11,
            fontColor:dark?'#e2e8f0':'#1e293b',
            backgroundColor:dark?'rgba(15,23,42,0.72)':'rgba(255,255,255,0.82)',
            borderColor:dark?'rgba(148,163,184,0.35)':'rgba(148,163,184,0.45)',
            borderThickness:0.8,
            backgroundOpacity:0.85,
            inFront:false,
            padding:2,
          },caSel);
        }
      }

      // 5. Translucent pocket surface only around pocket residues
      if(showSurface){
        for(const {chain,icode,resis} of Object.values(byChainIcode)){
          const surfSel = complex
            ? {model:complex.getID(), chain, resi:resis, icode}
            : {model:receptor!.getID(), chain, resi:resis, icode};
          v.addSurface(lib.SurfaceType.VDW,{
            opacity:dark?0.42:0.55,
            color:dark?'#334155':'#e2e8f0',
          },surfSel);
        }
      }
    }

    // 6. 3D dashed interaction lines + crisp non-overlapping Å distance labels
    if(showContacts && analysis?.interactions){
      const visibleCount = analysis.interactions.filter(x=>x.type!=='hydrophobic'||showHydrophobic).length;
      analysis.interactions.forEach((item,idx)=>{
        if(item.type==='hydrophobic' && !showHydrophobic) return;
        const meta=INTERACTION_META[item.type]||{color:'#0284c7',label:item.type,short:item.type};
        const isFocused = focusedIdx===idx;
        v.addCylinder({
          start:{x:item.p_xyz[0],y:item.p_xyz[1],z:item.p_xyz[2]},
          end:{x:item.l_xyz[0],y:item.l_xyz[1],z:item.l_xyz[2]},
          radius:isFocused?0.10:0.055,
          dashed:true,
          dashLength:0.22,
          gapLength:0.16,
          color:meta.color,
          fromCap:1,
          toCap:1,
        });
        // Show floating Å badges only when focused, explicitly toggled on, or sparse (<=4 contacts)
        if(isFocused || showDistances || (visibleCount<=4 && item.type!=='hydrophobic')){
          const mid={
            x:(item.p_xyz[0]+item.l_xyz[0])/2,
            y:(item.p_xyz[1]+item.l_xyz[1])/2,
            z:(item.p_xyz[2]+item.l_xyz[2])/2,
          };
          v.addLabel(isFocused ? `${item.residue_label} · ${item.distance.toFixed(2)} Å` : `${item.distance.toFixed(1)} Å`,{
            position:mid,
            font:'SF Mono, Menlo, monospace',
            fontSize:isFocused?12:10,
            fontColor:'#ffffff',
            backgroundColor:meta.color,
            backgroundOpacity:0.94,
            inFront:true,
            padding:2,
          });
        }
      });
    }

    // 7. Optional docking grid box wireframe
    if(showBox && center && center.length===3 && boxSize && boxSize.length===3){
      v.addBox({
        center:{x:center[0],y:center[1],z:center[2]},
        dimensions:{w:boxSize[0],h:boxSize[1],d:boxSize[2]},
        color:dark?'#38bdf8':'#0284c7',
        wireframe:true,
        opacity:0.55,
      });
    }

    if(ligSel && focusedIdx===null){
      v.zoomTo(ligSel, 450);
      v.zoom(0.86);
    }
    v.render();
  },[sceneReady,analysis,mode,showSurface,showResidues,showContacts,showDistances,showHydrophobic,showRefOverlay,showBox,focusedIdx,center,boxSize]);

  function focusInteraction(item:BindingInteraction, idx:number){
    const nextIdx = focusedIdx===idx ? null : idx;
    setFocusedIdx(nextIdx);
    const v=viewer.current;
    if(!v)return;
    const {receptor,ligand,complex}=modelsRef.current;
    if(nextIdx===null){
      resetCamera();
      return;
    }
    const parsed=parseResSeq(item.resseq);
    if(parsed && (complex||receptor)){
      const sel=complex
        ? {model:complex.getID(), chain:item.chain, resi:parsed.resi, icode:parsed.icode}
        : {model:receptor.getID(), chain:item.chain, resi:parsed.resi, icode:parsed.icode};
      v.zoomTo(sel, 350);
      v.zoom(1.15);
      v.render();
    }else if(ligand){
      v.zoomTo({model:ligand.getID()}, 350);
      v.render();
    }
  }

  function resetCamera(){
    setFocusedIdx(null);
    const v=viewer.current;
    if(!v)return;
    const {ligand,complex}=modelsRef.current;
    if(complex) v.zoomTo({model:complex.getID(),chain:'L'}, 300);
    else if(ligand) v.zoomTo({model:ligand.getID()}, 300);
    else v.zoomTo();
    v.zoom(0.76);
    v.render();
  }

  function snapshotPng(){
    const v=viewer.current;
    if(!v||typeof v.pngURI!=='function')return;
    const uri=v.pngURI();
    const a=document.createElement('a');
    a.href=uri;
    a.download=`cagenmol-binding-${mode}.png`;
    a.click();
  }

  const isBindingMode = mode!=='conformer';
  const sum = analysis?.summary;
  const visibleContacts = (analysis?.interactions||[]).filter(x=>x.type!=='hydrophobic'||showHydrophobic);

  return <div className="binding-studio">
    {isBindingMode && (
      <div className="binding-toolbar" role="toolbar" aria-label={t('三维结合视图图层控制')}>
        <button type="button" className={`binding-pill${showSurface?' active':''}`} onClick={()=>setShowSurface(s=>!s)}><Layers size={13}/>{t('口袋表面')}</button>
        <button type="button" className={`binding-pill${showResidues?' active':''}`} onClick={()=>setShowResidues(s=>!s)}><Eye size={13}/>{t('接触残基 (5Å)')}</button>
        <button type="button" className={`binding-pill${showContacts?' active':''}`} onClick={()=>setShowContacts(s=>!s)}><Sparkles size={13}/>{t('相互作用')}</button>
        {showContacts && (
          <button type="button" className={`binding-pill${showDistances?' active':''}`} onClick={()=>setShowDistances(s=>!s)}>{t('距离标注')}</button>
        )}
        {analysis && analysis.summary.hydrophobic>0 && showContacts && (
          <button type="button" className={`binding-pill${showHydrophobic?' active':''}`} onClick={()=>setShowHydrophobic(s=>!s)}>{t('疏水')} ({analysis.summary.hydrophobic})</button>
        )}
        {mode==='docked' && referenceLigandUrl && (
          <button type="button" className={`binding-pill ref${showRefOverlay?' active':''}`} onClick={()=>setShowRefOverlay(s=>!s)}>{t('共晶参照叠合')}</button>
        )}
        {center && boxSize && (
          <button type="button" className={`binding-pill${showBox?' active':''}`} onClick={()=>setShowBox(s=>!s)}><Box size={13}/>{t('对接盒')}</button>
        )}
        <div className="binding-toolbar-spacer"/>
        <button type="button" className="binding-pill" title={t('导出高清截图')} onClick={snapshotPng}><Camera size={13}/>PNG</button>
        {pymolUrl && <a className="binding-pill" href={pymolUrl} download><Download size={13}/>PyMOL (.pml)</a>}
        {complexDownloadUrl && <a className="binding-pill" href={complexDownloadUrl} download><Download size={13}/>{mode==='boltz2'?'CIF':'PDB'}</a>}
      </div>
    )}

    <div className="viewer-wrap binding-stage" style={{height}}>
      <div className="mol-canvas" ref={host} style={{height}}/>
      {loading && <div className="viewer-overlay"><Loader2 className="spin"/> {t('正在构建三维结合视图')}</div>}
      {error && <div className="viewer-overlay error">{error}</div>}
      <button type="button" className="reset-view icon-button" title={t('重置视角')} onClick={resetCamera}><RotateCw size={16}/></button>
      <span className="viewer-help">{t('拖动旋转 · 滚轮缩放 · 点击下方接触点定位残基')}</span>
    </div>

    {isBindingMode && sum && (
      <div className="binding-summary-panel">
        <div className="binding-metrics-strip">
          <span className="bm-chip" style={{borderColor:'#0284c7'}}><i style={{background:'#0284c7'}}/>{t('氢键')} <b>{sum.hbond}</b></span>
          {sum.salt_bridge>0 && <span className="bm-chip" style={{borderColor:'#d97706'}}><i style={{background:'#d97706'}}/>{t('盐桥')} <b>{sum.salt_bridge}</b></span>}
          {sum.halogen_bond>0 && <span className="bm-chip" style={{borderColor:'#059669'}}><i style={{background:'#059669'}}/>{t('卤键')} <b>{sum.halogen_bond}</b></span>}
          {sum.pi_stack>0 && <span className="bm-chip" style={{borderColor:'#7c3aed'}}><i style={{background:'#7c3aed'}}/>π–π <b>{sum.pi_stack}</b></span>}
          {sum.cation_pi>0 && <span className="bm-chip" style={{borderColor:'#9333ea'}}><i style={{background:'#9333ea'}}/>Cat–π <b>{sum.cation_pi}</b></span>}
          <span className="bm-chip"><i style={{background:'#64748b'}}/>{t('疏水')} <b>{sum.hydrophobic}</b></span>
          <span className="bm-chip">{t('5Å 残基')} <b>{sum.pocket_residues}</b></span>
          {sum.clash>0 && <span className="bm-chip danger"><AlertTriangle size={12}/>{t('空间冲突')} <b>{sum.clash}</b></span>}
        </div>

        {visibleContacts.length>0 && (
          <div className="interaction-chip-list">
            {visibleContacts.slice(0,16).map((item,idx)=>{
              const meta=INTERACTION_META[item.type]||{color:'#64748b',label:item.type,short:item.type};
              return <button
                type="button"
                key={`${item.type}-${item.residue_label}-${item.protein_atom}-${idx}`}
                className={`interaction-chip${focusedIdx===idx?' focused':''}`}
                onClick={()=>focusInteraction(item,idx)}
                title={`${meta.label}: ${item.residue_label} (${item.protein_atom}) ↔ ${item.ligand_atom} · ${item.distance.toFixed(2)} Å`}
              >
                <span className="ic-dot" style={{background:meta.color}}/>
                <b>{item.residue_label}</b>
                <span className="ic-type">{t(meta.label)}</span>
                <code>{item.distance.toFixed(2)} Å</code>
              </button>;
            })}
          </div>
        )}

        {analysis?.caveat && <p className="small muted binding-caveat">{analysis.caveat}</p>}
      </div>
    )}
  </div>;
}
