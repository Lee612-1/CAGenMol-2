import {useEffect,useRef,useState} from 'react';
import {FileText,Loader2,Plus,Trash2,Check} from 'lucide-react';
import {t} from '../i18n';
import {api,ResearchDocument} from './api';
import {DOCUMENT_ACCEPT} from './attachments';

export default function DocumentAttachments({selected,onChange,onUpload,uploading,revision,disabled}:{selected:ResearchDocument[];onChange:(docs:ResearchDocument[])=>void;onUpload:(files:File[])=>void;uploading:boolean;revision:number;disabled:boolean}){
  const [documents,setDocuments]=useState<ResearchDocument[]>([]),[loading,setLoading]=useState(true),[error,setError]=useState('');
  const input=useRef<HTMLInputElement>(null);
  useEffect(()=>{let active=true;setLoading(true);api<ResearchDocument[]>('/studio/documents').then(d=>{if(active){setDocuments(d);setError('');}}).catch(e=>{if(active)setError(String(e));}).finally(()=>{if(active)setLoading(false);});return()=>{active=false;};},[revision]);
  async function remove(doc:ResearchDocument){
    setError('');try{await api('/studio/documents/'+doc.id,{},'DELETE');setDocuments(d=>d.filter(x=>x.id!==doc.id));onChange(selected.filter(x=>x.id!==doc.id));}catch(e){setError(String(e));}
  }
  return <div className="document-library">
    <div className="document-library-heading"><b>{t('研究文档')}</b><button type="button" className="text-button" disabled={disabled||uploading} onClick={()=>input.current?.click()}>{uploading?<Loader2 size={14} className="spin"/>:<Plus size={14}/>} {t(uploading?'正在读取文件':'上传文件')}</button></div>
    <input ref={input} type="file" accept={DOCUMENT_ACCEPT} multiple hidden onChange={e=>{onUpload(Array.from(e.target.files||[]));e.target.value='';}}/>
    <p>{t('PDF、Word、文本或分子文件（SDF/MOL/SMI/CSV）· ≤ 10 MB · 可直接拖入对话')}</p>
    <div className="document-list" aria-busy={loading}>{loading&&<Loader2 size={14} className="spin"/>}{documents.map(doc=>{const attached=selected.some(x=>x.id===doc.id);return <div className="document-row" key={doc.id}><button type="button" disabled={disabled||uploading||(!attached&&selected.length>=8)} aria-pressed={attached} onClick={()=>onChange(attached?selected.filter(x=>x.id!==doc.id):[...selected,doc])}>{attached?<Check size={15}/>:<FileText size={15}/>}<span>{doc.name}<small>{doc.locator==='section'?t('{0} 段',[doc.page_count]):t('{0} 页',[doc.page_count])}{doc.truncated?' · '+t('部分内容可能截断'):''}</small></span></button><button type="button" className="icon-button" disabled={disabled||uploading} aria-label={t('删除文档 {0}',[doc.name])} onClick={()=>remove(doc)}><Trash2 size={14}/></button></div>;})}</div>
    {error&&<div className="error small" role="alert">{error}</div>}
  </div>;
}
