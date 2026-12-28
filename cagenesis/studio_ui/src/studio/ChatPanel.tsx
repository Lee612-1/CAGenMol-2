import {t,locale} from '../i18n';
import {useEffect,useRef,useState} from 'react';
import {ArrowUp,Box,KeyRound,Plus,Square,Paperclip,Sparkles,ArrowUpRight,Loader2,Check,X,FileText,Upload} from 'lucide-react';
import Markdown from 'react-markdown';
import remarkGfm from 'remark-gfm';

const MD_PLUGINS = [remarkGfm];
const MD_COMPONENTS = {
  a: ({children, ...props}: any) => <a {...props} target="_blank" rel="noopener noreferrer">{children}</a>,
  table: ({children, ...props}: any) => <div className="md-table-wrap"><table {...props}>{children}</table></div>,
};
import {api,BindingViewTarget,Chat,Job,Pocket,Result,Request,ShortlistPayload,svgUrl,isRunning,TaskMeta,ResearchDocument} from './api';
import AgentPlan from './AgentPlan';
import CagenesisTelemetry from './CagenesisTelemetry';
import PocketInput from './PocketInput';
import DocumentAttachments from './DocumentAttachments';
import ResearchToolResult,{TOOL_NAMES} from './ResearchToolResult';
import {DOCUMENT_EXTENSIONS,STRUCTURE_EXTENSIONS,fileExtension,uploadAttachment} from './attachments';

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
  const [documents,setDocuments]=useState<ResearchDocument[]>([]),[library,setLibrary]=useState(false),[documentBusy,setDocumentBusy]=useState(false),[pocketBusy,setPocketBusy]=useState(false),[revision,setRevision]=useState(0),[droppedPocket,setDroppedPocket]=useState<File>(),[dragging,setDragging]=useState(false);
  const sid=sessionId;
  const loaded=useRef(new Set<string>());
  const lastSelection=useRef('');
  const lastPocket=useRef('');
  const lastJob=useRef(''),bottom=useRef<HTMLDivElement>(null),pollState=useRef('running'),fetchedAt=useRef(0);
  const uploading=useRef(false),dragDepth=useRef(0);
  const busy=sending||documentBusy||pocketBusy||chat?.status==='running';
  const activePocket=pockets.find(p=>p.pocket_id===pocket);

  useEffect(()=>{
    setChat(null);setError('');setResults({});loaded.current.clear();lastJob.current='';lastSelection.current='';lastPocket.current='';
    if(!sid)return;
    let stopped=false,fetching=false;
    pollState.current='running';
    async function refresh(){
      if(fetching)return;fetching=true;
      try{
        const s=await api<Chat>('/studio/chat/'+sid);
        if(stopped)return;
        setConnectionError('');setChat(s);pollState.current=s.status;fetchedAt.current=Date.now();
        // Auto-sync any pocket prepared autonomously by the Agent into the workspace & 3D viewer.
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
    if(!text.trim()||sending||documentBusy||pocketBusy)return;
    setSending(true);setError('');
    try{
      if(chat?.status==='running'){
        const r=await api<Chat>('/studio/chat/'+sid+'/steer',{message:text});
        setChat(r);setText('');return;
      }
      const r=await api<Chat>('/studio/chat',{session_id:sid||null,message:text,language:locale(),pocket_id:pocket||null,selected_smiles:selectedSmiles||null,document_ids:documents.map(d=>d.id)});
      setChat(r);pollState.current='running';onSession(r.id);setText('');setDocuments([]);
    }catch(e){setError(String(e));}finally{setSending(false);}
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

  function reset(){setDocuments([]);setLibrary(false);setAttachments(false);setDroppedPocket(undefined);setConnectionError('');onNew();setChat(null);setError('');lastJob.current='';}

  async function receiveFiles(files:File[]){
    if(!files.length)return;
    if(busy||uploading.current){setError(t('请等待当前操作完成后再添加附件'));return;}
    const docs=files.filter(f=>DOCUMENT_EXTENSIONS.includes(fileExtension(f)));
    const structures=files.filter(f=>STRUCTURE_EXTENSIONS.includes(fileExtension(f)));
    if(docs.length+structures.length!==files.length){setError(t('支持 PDF、Word、文本，以及 PDB / CIF 结构文件'));return;}
    if(structures.length>1){setError(t('每次只能附加一个蛋白结构'));return;}
    if(documents.length+docs.length>8){setError(t('每轮最多附加 8 份文档'));return;}
    if(docs.some(f=>f.size>10*1024*1024)||structures.some(f=>f.size>20*1024*1024)){setError(t('文档最大 10 MB，蛋白结构最大 20 MB'));return;}
    uploading.current=true;setDocumentBusy(true);setError('');
    try{
      if(docs.length){setLibrary(true);setAttachments(false);}
      for(const file of docs){
        const doc=await uploadAttachment<ResearchDocument>('/studio/documents',file);
        setDocuments(current=>[...current,doc]);setRevision(v=>v+1);
      }
      if(structures.length){setPocket('');setLibrary(false);setAttachments(true);setDroppedPocket(structures[0]);}
    }catch(e){setError(String(e));}finally{uploading.current=false;setDocumentBusy(false);}
  }

  function dropFiles(e:React.DragEvent){
    if(!Array.from(e.dataTransfer.types).includes('Files'))return;
    e.preventDefault();e.stopPropagation();dragDepth.current=0;setDragging(false);
    void receiveFiles(Array.from(e.dataTransfer.files));
  }

  const timeline=[...(chat?.messages||[]).map((m,i)=>({...m,type:'message' as const,id:'m'+i})),...(chat?.events||[]).map(e=>({...e,type:'event' as const}))].sort((a,b)=>a.time-b.time);

  return <section className="chat-panel" onDragEnter={e=>{if(Array.from(e.dataTransfer.types).includes('Files')){e.preventDefault();dragDepth.current++;setDragging(true);}}} onDragLeave={e=>{if(Array.from(e.dataTransfer.types).includes('Files')){dragDepth.current=Math.max(0,dragDepth.current-1);if(!dragDepth.current)setDragging(false);}}} onDragOver={e=>{if(Array.from(e.dataTransfer.types).includes('Files')){e.preventDefault();e.dataTransfer.dropEffect=busy?'none':'copy';}}} onDropCapture={()=>{dragDepth.current=0;setDragging(false);}} onDrop={dropFiles}>
    {dragging&&<div className="chat-drop-overlay"><Upload size={28}/><b>{t(busy?'请等待当前操作完成后再添加附件':'松开以添加附件')}</b><small>{t('文档或 PDB / CIF 蛋白结构')}</small></div>}

    <div className="chat-header">
      <div className="assistant-symbol"><Sparkles size={16}/></div>
      <div><b>{t("分子设计助手")}</b></div>
      <button className="icon-button" disabled={busy} title={t("新建对话")} onClick={reset}><Plus size={19}/></button>
    </div>

    <div className="chat-scroll">
      {chat?.workflow&&<AgentPlan chat={chat} onSelection={()=>chat.workflow?.selection_id&&onSelection(chat.id,chat.workflow.selection_id)}/>}
      {chat&&<CagenesisTelemetry chat={chat} onPickSmiles={setSelectedSmiles}/>}
      {!chat&&(library||attachments||documents.length>0)&&<p className="chat-attachment-intro">{t("添加附件后，描述你想分析的问题。")}</p>}
      {!chat&&!library&&!attachments&&!documents.length&&(
        <div className="chat-welcome">
          <h3>{t("你想设计什么样的分子？")}</h3>
          <p>{t("直接描述目标，或从下方示例开始。")}</p>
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

      {timeline.map(item=>item.type==='message'?
        <div key={item.id} className={`chat-message ${item.role}`}>
          <Markdown remarkPlugins={MD_PLUGINS} components={MD_COMPONENTS}>{item.content}</Markdown>
          {item.documents?.map(doc=><a className="message-document" key={doc.id} href={`/api/studio/documents/${doc.id}/download`} target="_blank" rel="noopener noreferrer"><FileText size={13}/>{doc.name}</a>)}
        </div>
        :
        <div key={item.id} className="tool-event">
          <div className="tool-event-heading">
            {isRunning(item.status)?<Loader2 size={14} className="spin"/>:item.status==='done'?<Check size={14}/>:<X size={14}/>}
            <b>{t(TOOL_NAMES[item.name||'']||tasks.find(tk=>tk.id===item.request?.task)?.title||(item.request?.task?EXTRA_TASK_TITLES[item.request.task]:'')||'准备模型调用')}</b>
            <span>{item.status==='done'?t("完成"):item.status==='running'?t("运行中"):item.status==='cancelled'?t("已停止"):t("失败")}</span>
          </div>
          {item.selection_id&&<button className="text-button" onClick={()=>onSelection(sid,item.selection_id!)}>{t("查看已验证候选")}<ArrowUpRight size={14}/></button>}
          {item.request&&<ToolBrief request={item.request}/>}
          {item.name&&item.name!=='run_cagenmol'&&<ResearchToolResult event={item} pockets={pockets} onInspectBinding={onInspectBinding} onPin={onPin}/>}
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
        </div>
      )}

      {chat?.streaming_text&&<div className="chat-message assistant"><Markdown remarkPlugins={MD_PLUGINS} components={MD_COMPONENTS}>{chat.streaming_text}</Markdown></div>}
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
      {documents.length>0&&<div className="attached-documents">{documents.map(doc=><span key={doc.id}><FileText size={13}/>{doc.name}<button type="button" disabled={busy} aria-label={t("移除附件")} onClick={()=>setDocuments(documents.filter(d=>d.id!==doc.id))}><X size={12}/></button></span>)}</div>}
      {library&&<div className="attachment-shelf"><DocumentAttachments selected={documents} onChange={setDocuments} onUpload={receiveFiles} uploading={documentBusy} revision={revision} disabled={busy}/></div>}
      {attachments&&<div className="attachment-shelf"><PocketInput pockets={pockets} value={pocket} onChange={setPocket} onRefresh={onRefresh} droppedFile={droppedPocket} onDropConsumed={()=>setDroppedPocket(undefined)} onBusy={setPocketBusy} disabled={sending||documentBusy||chat?.status==='running'}/></div>}
      <form onSubmit={send}>
        <textarea aria-label={t("向分子设计助手发送消息")} value={text} onChange={e=>setText(e.target.value)} placeholder={chat?.status==='running'?t("正在运行中：可直接输入追加问题（实时插入），或点击「打断」立即停止…"):t("描述你的目标性质、ADMET 约束、核心保护或口袋优化要求…")} rows={3} onKeyDown={e=>{if(e.key==='Enter'&&!e.shiftKey&&!e.nativeEvent.isComposing){e.preventDefault();send();}}}/>
        <div className="compose-actions">
          <button type="button" title={t("附加蛋白口袋")} className={attachments?'text-button attached':'text-button'} disabled={busy} onClick={()=>{setAttachments(!attachments);setLibrary(false);}}><Paperclip size={15}/>{pocket?t("已附加口袋"):t("附加口袋")}</button>
          <button type="button" className={library?'text-button attached':'text-button'} aria-pressed={library} disabled={busy} onClick={()=>{setLibrary(!library);setAttachments(false);}}><FileText size={15}/>{t("文档")}</button>
          {chat?.status==='running'&&text.trim()&&<button className="compose-pill steer" type="submit" aria-label={t("追加问题")} disabled={sending}><ArrowUp size={14}/>{t("追加")}</button>}
          {chat?.status==='running'?<button type="button" className="compose-pill stop" aria-label={t("打断当前任务")} onClick={()=>sid&&api('/studio/chat/'+sid+'/cancel',{}).then(()=>api<Chat>('/studio/chat/'+sid).then(setChat)).catch(e=>setError(String(e)))}><Square size={12}/>{t("打断")}</button>:<button className="send-button" aria-label={t("发送消息")} disabled={!text.trim()||!enabled||busy}><ArrowUp size={18}/></button>}
        </div>
      </form>
      {!enabled && onOpenApiSettings && (
        <div className="byok-callout">
          <span>{t('请先配置您自己的 OpenAI 兼容 API Key 与 Base URL 以启用对话式 Agent（任务工作台与 3D 视图无需 API 即可使用）。')}</span>
          <button type="button" className="inline-3d-btn" onClick={onOpenApiSettings}><KeyRound size={12}/>{t('配置 API')}</button>
        </div>
      )}
      <p className="compose-note">{chat?.status==='running'?t("Enter 实时追加问题，或点击「打断」立即停止当前轮次"):enabled?t("Enter 发送 · Shift + Enter 换行"):t("点击上方「配置 API」填写您的 API Key 与 Base URL")}</p>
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
