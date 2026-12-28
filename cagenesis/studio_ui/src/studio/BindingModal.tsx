import {t} from '../i18n';
import {useEffect,useRef,useState} from 'react';
import {Check,Copy,Download,X} from 'lucide-react';
import {BindingViewTarget,sdfUrl} from './api';
import BindingViewer3D from './BindingViewer3D';

export default function BindingModal({target,onClose}:{target:BindingViewTarget;onClose:()=>void}){
  const ref=useRef<HTMLDialogElement>(null);
  const [copied,setCopied]=useState(false);

  useEffect(()=>{
    ref.current?.showModal();
    const el=ref.current;
    return()=>el?.close();
  },[]);

  async function copySmiles(){
    if(!target.smiles)return;
    try{
      await navigator.clipboard.writeText(target.smiles);
      setCopied(true);
      setTimeout(()=>setCopied(false),1500);
    }catch{}
  }

  return <dialog ref={ref} className="molecule-dialog binding-modal" onCancel={onClose} onClick={e=>{if(e.target===e.currentTarget)onClose();}}>
    <div className="dialog-head">
      <div className="dialog-title-row">
        <h2>{target.title}</h2>
        {target.subtitle && <span className="pill-conf">{target.subtitle}</span>}
      </div>
      <button type="button" className="icon-button" aria-label={t('关闭三维结合视图')} onClick={onClose}><X/></button>
    </div>

    {target.metrics && target.metrics.length>0 && (
      <div className="metric-strip">
        {target.metrics.map((m,i)=><span key={i}>{m.label}<strong>{m.value}</strong></span>)}
      </div>
    )}

    <BindingViewer3D
      mode={target.mode}
      smiles={target.smiles}
      receptorPdbUrl={target.receptorPdbUrl}
      poseSdfUrl={target.poseSdfUrl}
      referenceLigandUrl={target.referenceLigandUrl}
      complexCifUrl={target.mode==='boltz2'?target.complexUrl:undefined}
      complexDownloadUrl={target.complexUrl}
      interactionsUrl={target.interactionsUrl}
      pymolUrl={target.pymolUrl}
      center={target.center}
      boxSize={target.boxSize}
      height={440}
    />

    {target.smiles && (
      <div className="smiles-box">
        <code>{target.smiles}</code>
        <button type="button" className="icon-button" title={copied?t('已复制'):t('复制 SMILES')} onClick={copySmiles}>
          {copied?<Check size={16}/>:<Copy size={16}/>}
        </button>
      </div>
    )}

    <div className="dialog-actions">
      {target.poseSdfUrl && <a className="button secondary" href={target.poseSdfUrl} download><Download size={15}/>{t('下载对接姿态 SDF')}</a>}
      {!target.poseSdfUrl && target.smiles && <a className="button secondary" href={sdfUrl(target.smiles)} download><Download size={15}/>{t('下载 SDF')}</a>}
      {target.complexUrl && <a className="button secondary" href={target.complexUrl} download><Download size={15}/>{target.mode==='boltz2'?t('下载复合物 mmCIF'):t('下载复合物 PDB')}</a>}
      {target.pymolUrl && <a className="button secondary" href={target.pymolUrl} download><Download size={15}/>PyMOL (.pml)</a>}
      <button type="button" className="button primary" onClick={onClose}>{t('完成')}</button>
    </div>
  </dialog>;
}
