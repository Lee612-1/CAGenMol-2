import {useEffect,useRef,useState,ReactNode} from 'react';
import {createPortal} from 'react-dom';
import {MoreHorizontal,Pin,PinOff,Pencil,Download,Trash2,X} from 'lucide-react';
import {api,isRunning} from './api';
import {t} from '../i18n';

export default function HistoryEntry({kind,id,title,pinned,status,active,subtitle,icon,onSelect,onChanged,onDeleted}:{kind:'chat'|'jobs';id:string;title:string;pinned?:boolean;status:string;active:boolean;subtitle:string;icon:ReactNode;onSelect:()=>void;onChanged:()=>void;onDeleted:()=>void}){
  const [menu,setMenu]=useState<{left:number;top:number}|null>(null),[dialog,setDialog]=useState<'rename'|'delete'|null>(null),[name,setName]=useState(title),[error,setError]=useState(''),[busy,setBusy]=useState(false);
  const menuRef=useRef<HTMLDivElement>(null),trigger=useRef<HTMLButtonElement>(null),dialogRef=useRef<HTMLDivElement>(null);
  const path='/studio/'+kind+'/'+id;
  useEffect(()=>{
    if(!menu)return;
    const close=(event:PointerEvent)=>{if(!menuRef.current?.contains(event.target as Node)&&!trigger.current?.contains(event.target as Node))setMenu(null);};
    const escape=(e:KeyboardEvent)=>{if(e.key==='Escape'){setMenu(null);trigger.current?.focus();}};
    document.addEventListener('pointerdown',close);document.addEventListener('keydown',escape);
    return()=>{document.removeEventListener('pointerdown',close);document.removeEventListener('keydown',escape);};
  },[menu]);
  useEffect(()=>{
    if(!dialog)return;
    const key=(e:KeyboardEvent)=>{
      if(e.key==='Escape'&&!busy){setDialog(null);trigger.current?.focus();}
      if(e.key==='Tab'){
        const items=dialogRef.current?.querySelectorAll<HTMLElement>('button:not(:disabled),input:not(:disabled)');
        if(!items?.length)return;const first=items[0],last=items[items.length-1];
        if(e.shiftKey&&document.activeElement===first){e.preventDefault();last.focus();}
        if(!e.shiftKey&&document.activeElement===last){e.preventDefault();first.focus();}
      }
    };
    document.addEventListener('keydown',key);return()=>document.removeEventListener('keydown',key);
  },[dialog,busy]);
  async function update(changes:{title?:string;pinned?:boolean}){
    setBusy(true);setError('');try{await api(path,changes,'PATCH');setMenu(null);setDialog(null);onChanged();}catch(e){setError(String(e));}finally{setBusy(false);}
  }
  async function remove(){setBusy(true);setError('');try{await api(path,{},'DELETE');setDialog(null);onDeleted();}catch(e){setError(String(e));}finally{setBusy(false);}}
  function openDialog(next:'rename'|'delete'){setMenu(null);setName(title);setError('');setDialog(next);}
  return <div className={`history-entry ${active?'active':''}`} data-history-id={id}>
    <button type="button" className="history-select" onClick={onSelect} title={title}>{icon}<div><b>{pinned&&<Pin size={11} aria-label={t('已置顶')}/>} {title}</b><small>{subtitle}</small></div></button>
    <button type="button" className="history-more icon-button" ref={trigger} aria-label={t('管理 {0}',[title])} aria-haspopup="menu" aria-expanded={!!menu} onClick={()=>{const r=trigger.current!.getBoundingClientRect();setError('');setMenu(menu?null:{left:Math.max(8,Math.min(innerWidth-204,r.right-196)),top:Math.max(8,Math.min(innerHeight-270,r.bottom+5))});}}><MoreHorizontal size={17}/></button>
    {menu&&createPortal(<div className="history-menu" role="menu" ref={menuRef} style={menu} aria-label={t('历史记录操作')}>
      <button role="menuitem" disabled={busy} onClick={()=>update({pinned:!pinned})}>{pinned?<PinOff size={15}/>:<Pin size={15}/>} {t(pinned?'取消置顶':'置顶')}</button>
      <button role="menuitem" onClick={()=>openDialog('rename')}><Pencil size={15}/> {t('重命名')}</button>
      <a role="menuitem" href={'/api'+path+'/export.json'} onClick={()=>setMenu(null)}><Download size={15}/> {t('导出 JSON')}</a>
      {kind==='chat'?<a role="menuitem" href={'/api'+path+'/export.md'} onClick={()=>setMenu(null)}><Download size={15}/> {t('导出 Markdown')}</a>:status==='done'&&<a role="menuitem" href={'/api'+path+'/export.csv'} onClick={()=>setMenu(null)}><Download size={15}/> {t('导出 CSV')}</a>}
      <button role="menuitem" className="history-delete" disabled={isRunning(status)||busy} title={isRunning(status)?t('请先停止运行再删除'):undefined} onClick={()=>openDialog('delete')}><Trash2 size={15}/> {t('删除')}</button>
      {error&&<p className="error" role="alert">{error}</p>}
    </div>,document.body)}
    {dialog&&createPortal(<div className="history-dialog-backdrop" onClick={()=>{if(!busy)setDialog(null);}}><div className="history-dialog" role="dialog" aria-modal="true" aria-label={t(dialog==='rename'?'重命名':'删除历史记录')} ref={dialogRef} onClick={e=>e.stopPropagation()}>
      <button className="icon-button history-dialog-close" aria-label={t('关闭')} disabled={busy} onClick={()=>setDialog(null)}><X size={18}/></button>
      <h2>{t(dialog==='rename'?'重命名':'删除历史记录')}</h2>
      {dialog==='rename'?<form onSubmit={e=>{e.preventDefault();void update({title:name.trim()});}}><label>{t('名称')}<input autoFocus maxLength={80} value={name} disabled={busy} onChange={e=>setName(e.target.value)}/></label><button className="button primary full" disabled={busy||!name.trim()}>{t('保存')}</button></form>:<><p>{t(kind==='chat'?'删除这段对话？独立任务和文档库中的文件会保留。':'删除这项任务及结果？对话中已有的文字会保留。')}</p><div className="history-dialog-actions"><button autoFocus className="button secondary" disabled={busy} onClick={()=>setDialog(null)}>{t('取消')}</button><button className="button primary" disabled={busy} onClick={remove}>{t('确认删除')}</button></div></>}
      {error&&<p className="error" role="alert">{error}</p>}
    </div></div>,document.body)}
  </div>;
}
