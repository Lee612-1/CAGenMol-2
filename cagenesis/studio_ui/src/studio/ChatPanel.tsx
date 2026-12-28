import {t,locale} from '../i18n';
import {useEffect,useMemo,useRef,useState} from 'react';
import {ArrowUp,Box,Check,Copy,Download,FileText,Image as ImageIcon,KeyRound,Loader2,Paperclip,Pencil,Plus,Redo2,RotateCcw,Sparkles,Square,Undo2,Upload,X,ArrowUpRight} from 'lucide-react';
import {api,BindingViewTarget,Chat,ChatImage,Job,Pocket,Result,Request,ShortlistPayload,svgUrl,isRunning,TaskMeta,ResearchDocument} from './api';
import AgentPlan from './AgentPlan';
import CagenesisTelemetry from './CagenesisTelemetry';
import PocketInput from './PocketInput';
import DocumentAttachments from './DocumentAttachments';
import ResearchToolResult,{TOOL_NAMES} from './ResearchToolResult';
import MarkdownContent,{copyTextToClipboard} from './MarkdownContent';
import {DOCUMENT_EXTENSIONS,IMAGE_ACCEPT,IMAGE_EXTENSIONS,STRUCTURE_EXTENSIONS,fileExtension,uploadAttachment} from './attachments';

const PROMPT_HISTORY_KEY = 'cagenesis.promptHistory.v1';

function loadPromptHistory(): string[] {
  try {
    const raw = localStorage.getItem(PROMPT_HISTORY_KEY);
    const parsed = raw ? JSON.parse(raw) : [];
    return Array.isArray(parsed) ? parsed.filter((x): x is string => typeof x === 'string' && x.trim().length > 0).slice(-60) : [];
  } catch {
    return [];
  }
}

function savePromptHistory(items: string[]) {
  try {
    localStorage.setItem(PROMPT_HISTORY_KEY, JSON.stringify(items.slice(-60)));
  } catch {
    // ignore private browsing quota errors
  }
}

const PROMPTS = () => [
  {
    title: t('靶点结构检索与口袋定向发现'),
    prompt: t('针对胰腺癌最常用靶点 KRAS G12D，自动检索并准备共晶结构 7RPZ（MRTX1133 Switch-II 口袋），定向生成并筛选 3 个高类药性（QED ≥ 0.60）候选分子，并完成快速对接与 ADMET-AI 评估。'),
  },
  {
    title: t('保留核心骨架的先导优化'),
    prompt: t('以 COc1ccc2c(c1)c(CC(=O)O)c(C)n2C(=O)c1ccc(Cl)cc1 为母体，先测 ADMET，再用核心保护 Pure LLR 编辑（cp_llr_edit, protect_core_mode=murcko）保留骨架的同时降低 logP (< 3.5)，交付 3 个达标候选。'),
  },
  {
    title: t('生物电子等排骨架跃迁'),
    prompt: t('以布洛芬 CC(C)Cc1ccc(C(C)C(=O)O)cc1 为起点，使用骨架跃迁（scaffold_hop）生成 3 个全新不同 Murcko 骨架、QED ≥ 0.70 且 SA ≤ 3.5 的替代候选。'),
  },
  {
    title: t('已知药物查证与成药性评估'),
    prompt: t('联网检索 Osimertinib 的规范结构与结构警报，预测其五维性质与原生置信度 c(x)，并用 ADMET-AI 评估其 hERG 及代谢特征。'),
  },
];

const EXTRA_TASK_TITLES: Record<string,string> = {
  mask_edit: '局部掩码编辑',
  cp_llr_edit: '核心保护 Pure LLR 编辑',
  scaffold_hop: '3D 骨架跃迁',
};

export default function ChatPanel({sessionId,onSession,onNew,pockets,pocket,setPocket,onRefresh,onJob,onSelection,selectedSmiles,setSelectedSmiles,tasks,enabled,onInspectBinding,onPin,onOpenApiSettings}:{sessionId:string;onSession:(id:string)=>void;onNew:()=>void;pockets:Pocket[];pocket:string;setPocket:(s:string)=>void;onRefresh:()=>void;onJob:(j:Job)=>void;onSelection:(sid:string,id:string)=>void;selectedSmiles:string;setSelectedSmiles:(s:string)=>void;tasks:TaskMeta[];enabled:boolean;onInspectBinding?:(target:BindingViewTarget)=>void;onPin?:(item:ShortlistPayload)=>void;onOpenApiSettings?:()=>void}){
  const [chat,setChat]=useState<Chat|null>(null),[text,setText]=useState(''),[error,setError]=useState(''),[sending,setSending]=useState(false),[connectionError,setConnectionError]=useState(''),[attachments,setAttachments]=useState(false),[results,setResults]=useState<Record<string,Result>>({});
  const [documents,setDocuments]=useState<ResearchDocument[]>([]),[images,setImages]=useState<ChatImage[]>([]),[library,setLibrary]=useState(false),[documentBusy,setDocumentBusy]=useState(false),[imageBusy,setImageBusy]=useState(false),[pocketBusy,setPocketBusy]=useState(false),[revision,setRevision]=useState(0),[droppedPocket,setDroppedPocket]=useState<File>(),[dragging,setDragging]=useState(false);
  const [storedHistory,setStoredHistory]=useState<string[]>(()=>loadPromptHistory());
  const [copiedId,setCopiedId]=useState('');
  const [editingId,setEditingId]=useState<string|null>(null);
  const [editDraft,setEditDraft]=useState('');
  const [zoomImage,setZoomImage]=useState<{src:string;title?:string;downloadUrl?:string}|null>(null);

  const sid=sessionId;
  const loaded=useRef(new Set<string>());
  const lastSelection=useRef('');
  const lastPocket=useRef('');
  const lastJob=useRef(''),bottom=useRef<HTMLDivElement>(null),pollState=useRef('running'),fetchedAt=useRef(0);
  const uploading=useRef(false),dragDepth=useRef(0);
  const textareaRef=useRef<HTMLTextAreaElement>(null);
  const imageInputRef=useRef<HTMLInputElement>(null);
  const histPosRef=useRef(-1);
  const draftRef=useRef('');

  const busy=sending||documentBusy||imageBusy||pocketBusy||chat?.status==='running';
  const activePocket=pockets.find(p=>p.pocket_id===pocket);

  const promptHistory=useMemo(()=>{
    const combined:string[]=[...storedHistory];
    for(const m of chat?.messages||[]){
      if(m.role==='user'&&m.content&&m.content.trim()){
        const val=m.content.trim();
        if(combined[combined.length-1]!==val)combined.push(val);
      }
    }
    return combined.slice(-80);
  },[storedHistory,chat?.messages]);

  function recordPrompt(promptText:string){
    const clean=promptText.trim();
    if(!clean)return;
    setStoredHistory(prev=>{
      const next=prev[prev.length-1]===clean?prev:[...prev,clean].slice(-60);
      savePromptHistory(next);
      return next;
    });
    histPosRef.current=-1;
    draftRef.current='';
  }

  function resetCachedTurnState(){
    loaded.current.clear();
    lastJob.current='';
    lastSelection.current='';
    lastPocket.current='';
    setResults({});
    setEditingId(null);
    setEditDraft('');
  }

  useEffect(()=>{
    if(!zoomImage)return;
    const onKey=(e:KeyboardEvent)=>{if(e.key==='Escape')setZoomImage(null);};
    window.addEventListener('keydown',onKey);
    return()=>window.removeEventListener('keydown',onKey);
  },[zoomImage]);

  useEffect(()=>{
    setChat(null);setError('');resetCachedTurnState();
    if(!sid)return;
    let stopped=false,fetching=false;
    pollState.current='running';
    async function refresh(){
      if(fetching)return;fetching=true;
      try{
        const s=await api<Chat>('/studio/chat/'+sid);
        if(stopped)return;
        setConnectionError('');setChat(s);pollState.current=s.status;fetchedAt.current=Date.now();
        const agentPocket = s.active_pocket_id || s.events.filter(e=>e.name==='prepare_pocket'&&e.status==='done'&&(e.pocket_id||e.result?.pocket_id)).slice(-1)[0]?.result?.pocket_id || '';
        if(agentPocket && agentPocket !== lastPocket.current){
          lastPocket.current = agentPocket;
          onRefresh();
          setPocket(agentPocket);
        }
        const selection=s.workflow?.selection_id;
        if(selection&&selection!==lastSelection.current){lastSelection.current=selection;onSelection(s.id,selection);}
        const latest=s.events.filter(e=>e.job_id&&!e.job_deleted).slice(-1)[0];
        if(!selection&&latest?.job_id&&latest.job_id!==lastJob.current){
          lastJob.current=latest.job_id;
          api<Job>('/studio/jobs/'+latest.job_id).then(j=>{if(!stopped)onJob(j);}).catch(e=>{lastJob.current='';if(!stopped)setConnectionError(String(e));});
        }
        for(const e of s.events){
          if(e.job_id&&!e.job_deleted&&e.status==='done'&&!loaded.current.has(e.job_id)){
            loaded.current.add(e.job_id);
            api<Result>(`/studio/jobs/${e.job_id}/result`).then(r=>{if(!stopped)setResults(x=>({...x,[r.job_id]:r}));}).catch(()=>loaded.current.delete(e.job_id!));
          }
        }
      }catch(e){if(!stopped)setConnectionError(String(e));}
      finally{fetching=false;}
    }
    refresh();
    const id=setInterval(()=>{if(!document.hidden&&(pollState.current==='running'||Date.now()-fetchedAt.current>30000))refresh();},1500);
    return()=>{stopped=true;clearInterval(id);};
  },[sid]);

  useEffect(()=>{
    if(!chat)return;
    const scroll=bottom.current?.parentElement;
    scroll?.scrollTo({top:scroll.scrollHeight,behavior:'smooth'});
  },[chat?.messages.length,chat?.events.length]);

  async function send(e?:React.FormEvent){
    e?.preventDefault();
    const trimmed=text.trim();
    if((!trimmed&&images.length===0)||sending||documentBusy||imageBusy||pocketBusy)return;
    const messageBody=trimmed||t('请识别并分析这张图片中的分子、论文或靶点信息。');
    setSending(true);setError('');
    try{
      if(chat?.status==='running'){
        if(!trimmed){setSending(false);return;}
        const r=await api<Chat>('/studio/chat/'+sid+'/steer',{message:trimmed});
        recordPrompt(trimmed);
        setChat(r);setText('');return;
      }
      const r=await api<Chat>('/studio/chat',{
        session_id:sid||null,
        message:messageBody,
        language:locale(),
        pocket_id:pocket||null,
        selected_smiles:selectedSmiles||null,
        document_ids:documents.map(d=>d.id),
        image_ids:images.map(img=>img.id),
      });
      if(trimmed)recordPrompt(trimmed);
      setChat(r);pollState.current='running';onSession(r.id);setText('');setDocuments([]);setImages([]);
    }catch(e){setError(String(e));}finally{setSending(false);}
  }

  async function handleUndo(){
    if(!sid||busy||!chat?.can_undo)return;
    setSending(true);setError('');
    try{
      const r=await api<Chat>('/studio/chat/'+sid+'/undo',{steps:1});
      resetCachedTurnState();
      setChat(r);pollState.current=r.status;
    }catch(e){setError(String(e));}finally{setSending(false);}
  }

  async function handleRedo(){
    if(!sid||busy||!chat?.can_redo)return;
    setSending(true);setError('');
    try{
      const r=await api<Chat>('/studio/chat/'+sid+'/redo',{});
      resetCachedTurnState();
      setChat(r);pollState.current=r.status;
    }catch(e){setError(String(e));}finally{setSending(false);}
  }

  async function submitEditResend(messageId:string){
    const nextText=editDraft.trim();
    if(!sid||!nextText||busy)return;
    setSending(true);setError('');
    try{
      const r=await api<Chat>('/studio/chat/'+sid+'/rewind',{
        message_id:messageId,
        new_message:nextText,
        language:locale(),
      });
      recordPrompt(nextText);
      resetCachedTurnState();
      setChat(r);pollState.current='running';
    }catch(e){setError(String(e));}finally{setSending(false);}
  }

  async function handleRegenerate(messageId:string){
    if(!sid||busy)return;
    setSending(true);setError('');
    try{
      const r=await api<Chat>('/studio/chat/'+sid+'/rewind',{
        message_id:messageId,
        regenerate:true,
        language:locale(),
      });
      resetCachedTurnState();
      setChat(r);pollState.current='running';
    }catch(e){setError(String(e));}finally{setSending(false);}
  }

  async function handleCopyMessage(id:string,content:string){
    if(await copyTextToClipboard(content)){
      setCopiedId(id);
      setTimeout(()=>setCopiedId(cur=>cur===id?'':cur),1800);
    }
  }

  async function continueWorkflow(){
    if(!sid||busy)return;
    setSending(true);setError('');
    try{
      const r=await api<Chat>('/studio/chat',{session_id:sid,message:t('请基于当前已保存的计划、口袋与候选证据，继续完成剩余目标。'),language:locale(),pocket_id:pocket||null,allow_web:true,allow_code:true});
      setChat(r);pollState.current='running';
    }catch(e){setError(String(e));}finally{setSending(false);}
  }

  async function retryAnswer(){
    if(!sid||busy)return;
    setSending(true);setError('');
    try{
      const r=await api<Chat>('/studio/chat',{session_id:sid,message:t('请根据已完成工具的结果继续回答，不要重复计算。'),language:locale(),resume_only:true,allow_web:false,allow_code:false});
      setChat(r);pollState.current='running';
    }catch(e){setError(String(e));}finally{setSending(false);}
  }

  function reset(){setDocuments([]);setImages([]);setLibrary(false);setAttachments(false);setDroppedPocket(undefined);setConnectionError('');resetCachedTurnState();onNew();setChat(null);setError('');}

  async function uploadImages(imgFiles:File[]){
    if(!imgFiles.length)return;
    if(busy||uploading.current){setError(t('请等待当前操作完成后再添加附件'));return;}
    if(images.length+imgFiles.length>4){setError(t('每轮最多附加 4 张图片'));return;}
    if(imgFiles.some(f=>f.size>10*1024*1024)){setError(t('单张图片最大 10 MB'));return;}
    uploading.current=true;setImageBusy(true);setError('');
    try{
      for(const file of imgFiles){
        const uploaded=await uploadAttachment<ChatImage>('/studio/images',file);
        setImages(current=>[...current,uploaded]);
      }
    }catch(e){setError(String(e));}finally{uploading.current=false;setImageBusy(false);}
  }

  async function receiveFiles(files:File[]){
    if(!files.length)return;
    if(busy||uploading.current){setError(t('请等待当前操作完成后再添加附件'));return;}
    const imgs=files.filter(f=>IMAGE_EXTENSIONS.includes(fileExtension(f))||f.type.startsWith('image/'));
    const docs=files.filter(f=>!imgs.includes(f)&&DOCUMENT_EXTENSIONS.includes(fileExtension(f)));
    const structures=files.filter(f=>!imgs.includes(f)&&STRUCTURE_EXTENSIONS.includes(fileExtension(f)));
    if(imgs.length+docs.length+structures.length!==files.length){setError(t('支持图片（PNG/JPG/WebP）、PDF/Word/文本、分子文件（SDF/MOL/SMI）及 PDB/CIF 结构'));return;}
    if(structures.length>1){setError(t('每次只能附加一个蛋白结构'));return;}
    if(documents.length+docs.length>8){setError(t('每轮最多附加 8 份文档'));return;}
    if(images.length+imgs.length>4){setError(t('每轮最多附加 4 张图片'));return;}
    if(imgs.some(f=>f.size>10*1024*1024)||docs.some(f=>f.size>10*1024*1024)||structures.some(f=>f.size>20*1024*1024)){setError(t('图片与文档最大 10 MB，蛋白结构最大 20 MB'));return;}
    uploading.current=true;
    if(docs.length)setDocumentBusy(true);
    if(imgs.length)setImageBusy(true);
    setError('');
    try{
      for(const file of imgs){
        const img=await uploadAttachment<ChatImage>('/studio/images',file);
        setImages(current=>[...current,img]);
      }
      if(docs.length){setLibrary(true);setAttachments(false);}
      for(const file of docs){
        const doc=await uploadAttachment<ResearchDocument>('/studio/documents',file);
        setDocuments(current=>[...current,doc]);setRevision(v=>v+1);
      }
      if(structures.length){setPocket('');setLibrary(false);setAttachments(true);setDroppedPocket(structures[0]);}
    }catch(e){setError(String(e));}finally{uploading.current=false;setDocumentBusy(false);setImageBusy(false);}
  }

  function handlePaste(e:React.ClipboardEvent<HTMLTextAreaElement>){
    const items=Array.from(e.clipboardData?.items||[]);
    const imgFiles:File[]=[];
    for(const item of items){
      if(item.kind==='file'&&item.type.startsWith('image/')){
        const raw=item.getAsFile();
        if(raw){
          const ext=raw.type==='image/jpeg'?'jpg':raw.type==='image/webp'?'webp':'png';
          const named=raw.name&&raw.name.includes('.')?raw:new File([raw],`clipboard-${Date.now()}.${ext}`,{type:raw.type||'image/png'});
          imgFiles.push(named);
        }
      }
    }
    if(imgFiles.length){
      e.preventDefault();
      void uploadImages(imgFiles);
    }
  }

  function handleComposerKeyDown(e:React.KeyboardEvent<HTMLTextAreaElement>){
    if(e.nativeEvent.isComposing)return;
    if(e.key==='Enter'&&!e.shiftKey){
      e.preventDefault();
      void send();
      return;
    }
    const ta=e.currentTarget;
    if(e.key==='ArrowUp'&&!e.shiftKey&&!e.altKey&&!e.ctrlKey&&!e.metaKey){
      if(ta.selectionStart===ta.selectionEnd&&!text.slice(0,ta.selectionStart).includes('\n')&&promptHistory.length>0){
        e.preventDefault();
        if(histPosRef.current===-1){
          draftRef.current=text;
          histPosRef.current=promptHistory.length-1;
        }else if(histPosRef.current>0){
          histPosRef.current-=1;
        }
        const nextVal=promptHistory[histPosRef.current]||'';
        setText(nextVal);
        requestAnimationFrame(()=>{
          if(textareaRef.current){
            textareaRef.current.selectionStart=nextVal.length;
            textareaRef.current.selectionEnd=nextVal.length;
          }
        });
      }
      return;
    }
    if(e.key==='ArrowDown'&&!e.shiftKey&&!e.altKey&&!e.ctrlKey&&!e.metaKey&&histPosRef.current!==-1){
      if(ta.selectionStart===ta.selectionEnd&&!text.slice(ta.selectionEnd).includes('\n')){
        e.preventDefault();
        if(histPosRef.current<promptHistory.length-1){
          histPosRef.current+=1;
          const nextVal=promptHistory[histPosRef.current]||'';
          setText(nextVal);
          requestAnimationFrame(()=>{
            if(textareaRef.current){
              textareaRef.current.selectionStart=nextVal.length;
              textareaRef.current.selectionEnd=nextVal.length;
            }
          });
        }else{
          histPosRef.current=-1;
          const restored=draftRef.current;
          setText(restored);
          requestAnimationFrame(()=>{
            if(textareaRef.current){
              textareaRef.current.selectionStart=restored.length;
              textareaRef.current.selectionEnd=restored.length;
            }
          });
        }
      }
    }
  }

  function dropFiles(e:React.DragEvent){
    if(!Array.from(e.dataTransfer.types).includes('Files'))return;
    e.preventDefault();e.stopPropagation();dragDepth.current=0;setDragging(false);
    void receiveFiles(Array.from(e.dataTransfer.files));
  }

  const timeline=[...(chat?.messages||[]).map((m,i)=>({...m,type:'message' as const,keyId:m.id||('m'+i)})),...(chat?.events||[]).map(e=>({...e,type:'event' as const,keyId:e.id}))].sort((a,b)=>a.time-b.time);
  const lastAssistantKey=[...timeline].reverse().find(it=>it.type==='message'&&it.role==='assistant')?.keyId;

  return <section className="chat-panel" onDragEnter={e=>{if(Array.from(e.dataTransfer.types).includes('Files')){e.preventDefault();dragDepth.current++;setDragging(true);}}} onDragLeave={e=>{if(Array.from(e.dataTransfer.types).includes('Files')){dragDepth.current=Math.max(0,dragDepth.current-1);if(!dragDepth.current)setDragging(false);}}} onDragOver={e=>{if(Array.from(e.dataTransfer.types).includes('Files')){e.preventDefault();e.dataTransfer.dropEffect=busy?'none':'copy';}}} onDropCapture={()=>{dragDepth.current=0;setDragging(false);}} onDrop={dropFiles}>
    {dragging&&<div className="chat-drop-overlay"><Upload size={28}/><b>{t(busy?'请等待当前操作完成后再添加附件':'松开以添加附件')}</b><small>{t('图片 / 文档 / SDF 分子文件 / PDB·CIF 蛋白结构')}</small></div>}

    {zoomImage&&(
      <div className="image-lightbox" role="dialog" aria-modal="true" onClick={()=>setZoomImage(null)}>
        <div className="image-lightbox-inner" onClick={e=>e.stopPropagation()}>
          <div className="image-lightbox-head">
            <b>{zoomImage.title||t('图像预览')}</b>
            <div className="image-lightbox-actions">
              {zoomImage.downloadUrl&&<a className="inline-3d-btn" href={zoomImage.downloadUrl} download><Download size={13}/>{t('下载原图')}</a>}
              <button type="button" className="icon-button" aria-label={t('关闭')} onClick={()=>setZoomImage(null)}><X size={18}/></button>
            </div>
          </div>
          <div className="image-lightbox-stage">
            <img src={zoomImage.src} alt={zoomImage.title||t('图像预览')}/>
          </div>
        </div>
      </div>
    )}

    <div className="chat-header">
      <div className="assistant-symbol"><Sparkles size={16}/></div>
      <div><b>{t("分子设计助手")}</b></div>
      <div className="chat-header-actions">
        {chat?.can_undo&&<button type="button" className="icon-button" disabled={busy} title={t("撤销上一轮（回退会话状态）")} aria-label={t("撤销上一轮")} onClick={handleUndo}><Undo2 size={16}/></button>}
        {chat?.can_redo&&<button type="button" className="icon-button" disabled={busy} title={t("恢复已撤销轮次")} aria-label={t("恢复撤销")} onClick={handleRedo}><Redo2 size={16}/></button>}
        <button type="button" className="icon-button" disabled={busy} title={t("新建对话")} aria-label={t("新建对话")} onClick={reset}><Plus size={19}/></button>
      </div>
    </div>

    <div className="chat-scroll">
      {chat?.workflow&&<AgentPlan chat={chat} onSelection={()=>chat.workflow?.selection_id&&onSelection(chat.id,chat.workflow.selection_id)}/>}
      {chat&&<CagenesisTelemetry chat={chat} onPickSmiles={setSelectedSmiles}/>}
      {!chat&&(library||attachments||documents.length>0||images.length>0)&&<p className="chat-attachment-intro">{t("添加附件后，描述你想分析的问题。")}</p>}
      {!chat&&!library&&!attachments&&!documents.length&&!images.length&&(
        <div className="chat-welcome">
          <h3>{t("你想设计什么样的分子？")}</h3>
          <p>{t("直接描述目标，或从下方示例开始。支持粘贴 2D 分子/论文/靶点截图，或拖拽 SDF/PDF/PDB 文件。")}</p>
          <div className="prompt-list">
            {PROMPTS().map(p=>(
              <button type="button" key={p.title} onClick={()=>setText(p.prompt)}>
                <span>{p.title}</span>
                <ArrowUpRight size={15}/>
              </button>
            ))}
          </div>
        </div>
      )}

      {timeline.map(item=>{
        if(item.type==='message'){
          const isEditing=editingId===item.keyId;
          const canEdit=item.role==='user'&&!busy&&Boolean(item.rewindable)&&!item.steering&&Boolean(item.id)&&!item.id!.startsWith('legacy-');
          const canRegen=item.role==='assistant'&&!busy&&Boolean(item.rewindable)&&Boolean(item.id)&&!item.id!.startsWith('legacy-');
          const showAlways=item.keyId===lastAssistantKey;
          return <div key={item.keyId} className={`chat-message-wrap ${item.role}`}>
            <div className={`chat-message ${item.role}`}>
              {isEditing?(
                <div className="msg-edit-box">
                  <textarea
                    value={editDraft}
                    onChange={e=>setEditDraft(e.target.value)}
                    rows={3}
                    autoFocus
                    onKeyDown={e=>{
                      if(e.key==='Escape'){setEditingId(null);setEditDraft('');}
                      if((e.ctrlKey||e.metaKey)&&e.key==='Enter'){e.preventDefault();void submitEditResend(item.id!);}
                    }}
                  />
                  <div className="msg-edit-actions">
                    <button type="button" className="msg-edit-cancel" onClick={()=>{setEditingId(null);setEditDraft('');}}>{t('取消')}</button>
                    <button type="button" className="msg-edit-save" disabled={!editDraft.trim()||busy} onClick={()=>submitEditResend(item.id!)}>{t('保存并重发')}</button>
                  </div>
                </div>
              ):(
                <>
                  {item.images&&item.images.length>0&&(
                    <div className="message-images">
                      {item.images.map(img=>(
                        <button type="button" key={img.id} className="message-image-thumb" onClick={()=>setZoomImage({src:img.url,title:img.name,downloadUrl:img.url})} title={img.name}>
                          <img src={img.url} alt={img.name}/>
                        </button>
                      ))}
                    </div>
                  )}
                  <MarkdownContent content={item.content} onZoomImage={setZoomImage}/>
                  {item.documents?.map(doc=><a className="message-document" key={doc.id} href={`/api/studio/documents/${doc.id}/download`} target="_blank" rel="noopener noreferrer"><FileText size={13}/>{doc.name}</a>)}
                </>
              )}
            </div>
            {!isEditing&&(
              <div className={`message-actions ${item.role}${showAlways?' always':''}`}>
                <button type="button" className="msg-action-btn" onClick={()=>handleCopyMessage(item.keyId,item.content)} title={t('复制文本')}>
                  {copiedId===item.keyId?<Check size={12}/>:<Copy size={12}/>}
                  <span>{copiedId===item.keyId?t('已复制'):t('复制')}</span>
                </button>
                {canEdit&&(
                  <button type="button" className="msg-action-btn" onClick={()=>{setEditingId(item.keyId);setEditDraft(item.content);}} title={t('编辑此问题并从此轮继续')}>
                    <Pencil size={12}/><span>{t('编辑重发')}</span>
                  </button>
                )}
                {canRegen&&(
                  <button type="button" className="msg-action-btn" onClick={()=>handleRegenerate(item.id!)} title={t('重新生成本轮回答')}>
                    <RotateCcw size={12}/><span>{t('重做')}</span>
                  </button>
                )}
              </div>
            )}
          </div>;
        }
        return <div key={item.keyId} className="tool-event">
          <div className="tool-event-heading">
            {isRunning(item.status)?<Loader2 size={14} className="spin"/>:item.status==='done'?<Check size={14}/>:<X size={14}/>}
            <b>{t(TOOL_NAMES[item.name||'']||tasks.find(tk=>tk.id===item.request?.task)?.title||(item.request?.task?EXTRA_TASK_TITLES[item.request.task]:'')||'准备模型调用')}</b>
            <span>{item.status==='done'?t("完成"):item.status==='running'?t("运行中"):item.status==='cancelled'?t("已停止"):t("失败")}</span>
          </div>
          {item.selection_id&&<button className="text-button" onClick={()=>onSelection(sid,item.selection_id!)}>{t("查看已验证候选")}<ArrowUpRight size={14}/></button>}
          {item.request&&<ToolBrief request={item.request}/>}
          {item.name&&item.name!=='run_cagenmol'&&<ResearchToolResult event={item} pockets={pockets} onInspectBinding={onInspectBinding} onPin={onPin} onZoomImage={setZoomImage}/>}
          {item.job_deleted&&<p className="small muted">{t("此任务结果已删除")}</p>}
          {item.error&&<div className="error small">{item.error}</div>}
          {item.job_id&&!item.job_deleted&&results[item.job_id]&&(
            <div className="tool-molecules">
              {results[item.job_id].candidates.slice(0,3).map(c=>(
                <button key={c.rank} title={t("查看任务结果中的候选 {0}", [c.rank])} onClick={()=>api<Job>('/studio/jobs/'+item.job_id).then(onJob).catch(e=>setError(String(e)))}>
                  <img src={svgUrl(c.smiles)} alt={t("候选 {0}", [c.rank])}/>
                  <span>#{c.rank}{c.core_preserved?' · 核心':c.novel_scaffold?' · 新骨架':''}</span>
                </button>
              ))}
            </div>
          )}
          {item.job_id&&!item.job_deleted&&<button className="text-button" onClick={()=>api<Job>('/studio/jobs/'+item.job_id).then(onJob).catch(e=>setError(String(e)))}>{t("查看任务与分子结果")}<ArrowUpRight size={14}/></button>}
        </div>;
      })}

      {chat?.streaming_text&&<div className="chat-message-wrap assistant"><div className="chat-message assistant"><MarkdownContent content={chat.streaming_text} onZoomImage={setZoomImage}/></div></div>}
      {busy&&<div className="thinking"><span/><span/><span/> {t("正在规划或执行工具")}</div>}
      {(error||connectionError||chat?.error)&&<div className="error" role="alert">{error||connectionError||chat?.error}</div>}
      {!busy&&chat&&['partial','paused'].includes(chat.workflow?.status||'')&&<button className="text-button" onClick={continueWorkflow}>{t('继续推进未完成计划')}<ArrowUpRight size={14}/></button>}
      {chat?.status==='error'&&chat.events.some(e=>e.status==='done')&&<button className="text-button" disabled={busy} onClick={retryAnswer}>{t('继续生成回答（不重复计算）')}<ArrowUpRight size={14}/></button>}
      <div ref={bottom}/>
    </div>

    <div className="chat-compose">
      {activePocket&&(
        <div className="context-chip">
          <span>{t('当前口袋')} · <b>{activePocket.key}</b>{activePocket.ligand_resname?` (${activePocket.ligand_resname})`:''}</span>
          {onInspectBinding&&activePocket.reference_ligand_url&&(
            <button type="button" className="inline-3d-btn" onClick={()=>onInspectBinding({
              mode:'cocrystal',
              title:`${activePocket.key} · ${activePocket.ligand_resname||t('共晶结合位点')}`,
              subtitle:t('实验共晶结构'),
              smiles:activePocket.ligand_smiles,
              receptorPdbUrl:activePocket.receptor_pdb_url,
              referenceLigandUrl:activePocket.reference_ligand_url||undefined,
              interactionsUrl:activePocket.interactions_url||undefined,
              pymolUrl:activePocket.pymol_url||undefined,
              center:activePocket.center,
              boxSize:activePocket.box_size,
            })}><Box size={12}/>{t('3D 查看')}</button>
          )}
          <button type="button" className="icon-button" aria-label={t('移除口袋')} onClick={()=>setPocket('')}><X size={13}/></button>
        </div>
      )}
      {selectedSmiles&&<div className="attached-molecule"><img src={svgUrl(selectedSmiles)} alt={t("已选择分子")}/><span>{t("已附加分子")}<br/><code>{selectedSmiles}</code></span><button className="icon-button" aria-label={t("移除附加分子")} onClick={()=>setSelectedSmiles('')}><X size={14}/></button></div>}
      {images.length>0&&(
        <div className="attached-images">
          {images.map(img=>(
            <div key={img.id} className="attached-image-chip">
              <img src={img.url} alt={img.name} onClick={()=>setZoomImage({src:img.url,title:img.name,downloadUrl:img.url})}/>
              <button type="button" disabled={busy} aria-label={t("移除图片")} onClick={()=>setImages(cur=>cur.filter(x=>x.id!==img.id))}><X size={11}/></button>
            </div>
          ))}
        </div>
      )}
      {documents.length>0&&<div className="attached-documents">{documents.map(doc=><span key={doc.id}><FileText size={13}/>{doc.name}<button type="button" disabled={busy} aria-label={t("移除附件")} onClick={()=>setDocuments(documents.filter(d=>d.id!==doc.id))}><X size={12}/></button></span>)}</div>}
      {library&&<div className="attachment-shelf"><DocumentAttachments selected={documents} onChange={setDocuments} onUpload={receiveFiles} uploading={documentBusy} revision={revision} disabled={busy}/></div>}
      {attachments&&<div className="attachment-shelf"><PocketInput pockets={pockets} value={pocket} onChange={setPocket} onRefresh={onRefresh} droppedFile={droppedPocket} onDropConsumed={()=>setDroppedPocket(undefined)} onBusy={setPocketBusy} disabled={sending||documentBusy||chat?.status==='running'}/></div>}
      <input
        ref={imageInputRef}
        type="file"
        accept={IMAGE_ACCEPT}
        multiple
        hidden
        onChange={e=>{
          const files=Array.from(e.target.files||[]);
          e.target.value='';
          if(files.length)void uploadImages(files);
        }}
      />
      <form onSubmit={send}>
        <textarea
          ref={textareaRef}
          aria-label={t("向分子设计助手发送消息")}
          value={text}
          onChange={e=>{setText(e.target.value);histPosRef.current=-1;}}
          onPaste={handlePaste}
          placeholder={chat?.status==='running'?t("正在运行中：可直接输入追加问题（实时插入），或点击「打断」立即停止…"):t("描述设计目标、粘贴 2D 分子/论文/靶点截图，或按 ↑ 调用上一条指令…")}
          rows={3}
          onKeyDown={handleComposerKeyDown}
        />
        <div className="compose-actions">
          <button type="button" title={t("附加蛋白口袋")} className={attachments?'text-button attached':'text-button'} disabled={busy} onClick={()=>{setAttachments(!attachments);setLibrary(false);}}><Paperclip size={15}/>{pocket?t("已附加口袋"):t("口袋")}</button>
          <button type="button" title={t("上传或粘贴图片（分子/论文/靶点截图）")} className={images.length?'text-button attached':'text-button'} disabled={busy} onClick={()=>imageInputRef.current?.click()}><ImageIcon size={15}/>{images.length?`${t("图片")} (${images.length})`:t("图片")}</button>
          <button type="button" title={t("上传文档或分子文件 (PDF/CSV/SDF/MOL/SMI)")} className={library?'text-button attached':'text-button'} aria-pressed={library} disabled={busy} onClick={()=>{setLibrary(!library);setAttachments(false);}}><FileText size={15}/>{t("文件")}</button>
          {chat?.status==='running'&&text.trim()&&<button className="compose-pill steer" type="submit" aria-label={t("追加问题")} disabled={sending}><ArrowUp size={14}/>{t("追加")}</button>}
          {chat?.status==='running'?<button type="button" className="compose-pill stop" aria-label={t("打断当前任务")} onClick={()=>sid&&api('/studio/chat/'+sid+'/cancel',{}).then(()=>api<Chat>('/studio/chat/'+sid).then(setChat)).catch(e=>setError(String(e)))}><Square size={12}/>{t("打断")}</button>:<button className="send-button" aria-label={t("发送消息")} disabled={(!text.trim()&&images.length===0)||!enabled||busy}><ArrowUp size={18}/></button>}
        </div>
      </form>
      {!enabled && onOpenApiSettings && (
        <div className="byok-callout">
          <span>{t('请先配置您自己的 OpenAI 兼容 API Key 与 Base URL 以启用对话式 Agent（任务工作台与 3D 视图无需 API 即可使用）。')}</span>
          <button type="button" className="inline-3d-btn" onClick={onOpenApiSettings}><KeyRound size={12}/>{t('配置 API')}</button>
        </div>
      )}
      <p className="compose-note">{chat?.status==='running'?t("Enter 实时追加问题，或点击「打断」立即停止当前轮次"):enabled?t("Enter 发送 · ↑/↓ 历史指令 · Ctrl+V 粘贴截图"):onOpenApiSettings?t("点击上方「配置 API」填写您的 API Key 与 Base URL"):t("LLM 未配置")}</p>
    </div>
  </section>;
}

function ToolBrief({request:r}:{request:Request}){
  return <div className="tool-brief">
    {r.n&&<span>{t("最多")}{r.n} {t("个候选")}</span>}
    {r.task==='cp_llr_edit'&&r.protect_core_mode&&<span>Core: {r.protect_core_mode.toUpperCase()}</span>}
    {r.properties&&Object.entries(r.properties).map(([k,v])=><span key={k}>{k.toUpperCase()} {v?.mode==='fixed'?v.value:`${v?.lo}–${v?.hi}`}</span>)}
    {r.task==='edit'&&<span>{r.edit_property} → {r.target} · {r.iterations} {t("轮")}</span>}
    <span>seed {r.seed}</span>
  </div>;
}
