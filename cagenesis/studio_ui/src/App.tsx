import {t,t as t_,locale,PreferenceControls,usePreferences} from './i18n';
import {useCallback, useEffect, useState, useRef, CSSProperties} from 'react';
import {PanelLeftClose, PanelLeftOpen, GripVertical, Bookmark, FlaskConical, History, KeyRound, Layers3, MessageSquare, Plus, Sparkles, WandSparkles, X, Box, SlidersHorizontal, Target, Activity, ShieldCheck, GitBranch} from 'lucide-react';
import {api, BindingViewTarget, Meta, Task, Job, Result, Candidate, Pocket, ShortlistItem, ShortlistPayload, STATUS, isRunning, ChatSummary} from './studio/api';
import TaskForm from './studio/TaskForm';
import ChatPanel from './studio/ChatPanel';
import Results from './studio/Results';
import Molecule from './studio/Molecule';
import BindingModal from './studio/BindingModal';
import ShortlistPanel from './studio/ShortlistPanel';
import ApiSettingsModal from './studio/ApiSettingsModal';
import Brand from './Brand';
import HistoryEntry from './studio/HistoryEntry';

const ICONS: Record<Task, typeof Sparkles> = {de_novo:Sparkles, property:SlidersHorizontal, predict:Activity, pocket:Box, joint:Layers3, cp_llr_edit:ShieldCheck, scaffold_hop:GitBranch, edit:WandSparkles, mask_edit:WandSparkles, adafo:Target};
type Mode = 'agent' | 'task' | 'shortlist';
const storedMode = ():Mode => {
  const m = localStorage.getItem('cagenesis-mode');
  return m === 'task' || m === 'shortlist' ? m : 'agent';
};

const VALID_TASKS: Task[] = ['de_novo','property','predict','pocket','joint','cp_llr_edit','scaffold_hop','edit','adafo'];

export default function App() {
  usePreferences();
  const lsKey = useCallback((k: string) => `cagenesis-${k}`, []);

  const initialQueryTask = (() => {
    const q = new URLSearchParams(location.search).get('task') as Task | null;
    return q && VALID_TASKS.includes(q) ? q : null;
  })();

  const [capacity,setCapacity]=useState<{ready:boolean;reason:string;workers:number;running:number;queued:number}|null>(null);
  useEffect(()=>{const poll=()=>api<typeof capacity>('/studio/capacity').then(setCapacity).catch(()=>{});poll();const id=setInterval(poll,5000);return()=>clearInterval(id);},[]);
  const [meta, setMeta] = useState<Meta|null>(null);
  const [mode, setMode] = useState<Mode>(() => initialQueryTask ? 'task' : storedMode());
  const [task, setTask] = useState<Task>(() => initialQueryTask || 'de_novo');
  const [jobs, setJobs] = useState<Job[]>([]);
  const [chats, setChats] = useState<ChatSummary[]>([]);
  const [chatId, setChatId] = useState(() => localStorage.getItem(lsKey('chat')) || '');
  const [activeIds, setActiveIds] = useState<Record<'agent'|'task',string>>(() => ({
    agent:localStorage.getItem(lsKey('agent-job')) || '',
    task:localStorage.getItem(lsKey('task-job')) || '',
  }));
  const [job, setJob] = useState<Job|null>(null);
  const [result, setResult] = useState<Result|null>(null);
  const [candidate, setCandidate] = useState<Candidate|null>(null);
  const [bindingView, setBindingView] = useState<BindingViewTarget|null>(null);
  const [shortlist, setShortlist] = useState<ShortlistItem[]>([]);
  const [pockets, setPockets] = useState<Pocket[]>([]);
  const [pocket, setPocket] = useState(() => localStorage.getItem(lsKey('pocket')) || '');
  const [selectedSmiles, setSelectedSmiles] = useState('');
  const [sidebarQuery, setSidebarQuery] = useState('');
  const [apiModalOpen, setApiModalOpen] = useState(false);
  const [error, setError] = useState('');
  const [sideOpen, setSideOpen] = useState(false);
  const [sidebarCollapsed,setSidebarCollapsed]=useState(()=>localStorage.getItem('cagenesis-sidebar-collapsed')==='true');
  const [compact,setCompact]=useState(()=>matchMedia('(max-width:1100px)').matches);
  const [split,setSplit]=useState(()=>{const v=Number(localStorage.getItem('cagenesis-workspace-split')||50);return Number.isFinite(v)?Math.max(30,Math.min(70,v)):50;});
  const [resizing,setResizing]=useState(false);
  const [splitLimits,setSplitLimits]=useState([30,70]);
  const grid=useRef<HTMLDivElement>(null);
  const navigationVisible=compact?sideOpen:!sidebarCollapsed;
  const toggleSidebar=()=>compact?setSideOpen(v=>!v):setSidebarCollapsed(v=>!v);
  useEffect(()=>{const media=matchMedia('(max-width:1100px)'),update=()=>setCompact(media.matches);media.addEventListener('change',update);return()=>media.removeEventListener('change',update);},[]);
  useEffect(()=>{localStorage.setItem('cagenesis-sidebar-collapsed',String(sidebarCollapsed));},[sidebarCollapsed]);
  useEffect(()=>{const id=setTimeout(()=>localStorage.setItem('cagenesis-workspace-split',String(split)),200);return()=>clearTimeout(id);},[split]);
  useEffect(()=>{const el=grid.current!;const observer=new ResizeObserver(()=>{if(matchMedia('(max-width:900px)').matches)return;const minimum=Math.min(45,Math.max(30,310/el.clientWidth*100));setSplitLimits([minimum,100-minimum]);setSplit(v=>Math.max(minimum,Math.min(100-minimum,v)));});observer.observe(el);return()=>observer.disconnect();},[]);
  const resizeAt=(x:number)=>{const r=grid.current!.getBoundingClientRect(),minimum=Math.min(45,Math.max(30,310/r.width*100));setSplit(Math.max(minimum,Math.min(100-minimum,(x-r.left)/r.width*100)));};
  const activeId = mode === 'shortlist' ? '' : activeIds[mode];
  const pinnedSmiles = new Set(shortlist.map(x => x.smiles));

  const refreshMeta = useCallback(() => {
    api<Meta>('/studio/meta').then(setMeta).catch(e => setError(t("服务连接失败：")+String(e)));
  }, []);
  const refreshPockets = useCallback(() => {
    api<Pocket[]>('/studio/pockets').then(setPockets).catch(e => setError(String(e)));
  }, []);
  const refreshShortlist = useCallback(() => {
    api<ShortlistItem[]>('/studio/shortlist').then(setShortlist).catch(() => {});
  }, []);
  const pinMolecule = useCallback((payload: ShortlistPayload) => {
    api<ShortlistItem>('/studio/shortlist', payload).then(() => refreshShortlist()).catch(e => setError(String(e)));
  }, [refreshShortlist]);
  const selectJob = useCallback((j:Job, target:'agent'|'task') => {
    setActiveIds(ids => ({...ids, [target]:j.id}));
    localStorage.setItem(lsKey(`${target}-job`), j.id);
    setSideOpen(false);
  }, [lsKey]);
  const agentJob = useCallback((j:Job) => selectJob(j, 'agent'), [selectJob]);
  const taskJob = useCallback((j:Job) => selectJob(j, 'task'), [selectJob]);
  const agentSelection = useCallback((sid:string,id:string) => {const value=`selection:${sid}:${id}`;setActiveIds(ids=>({...ids,agent:value}));localStorage.setItem(lsKey('agent-job'),value);},[lsKey]);
  const selectChat = useCallback((id:string) => {
    if (id !== chatId) {
      setActiveIds(ids => ({...ids, agent:''}));
      localStorage.removeItem(lsKey('agent-job'));
    }
    setChatId(id);
    localStorage.setItem(lsKey('chat'), id);
    setSideOpen(false);
  }, [chatId, lsKey]);
  function newChat() {
    selectChat('');
    setSelectedSmiles('');
    setActiveIds(ids => ({...ids, agent:''}));
    localStorage.removeItem(lsKey('agent-job'));
  }
  function changeMode(next:Mode) {
    setMode(next);
    localStorage.setItem('cagenesis-mode', next);
    setSideOpen(false);
  }

  useEffect(() => {
    refreshMeta();
    refreshPockets();
    refreshShortlist();
  }, [refreshMeta, refreshPockets, refreshShortlist]);
  useEffect(() => {localStorage.setItem(lsKey('pocket'), pocket);}, [pocket, lsKey]);
  useEffect(() => {
    let live = true;
    async function poll() {
      try {
        const [runs, conversations] = await Promise.all([api<Job[]>('/studio/jobs'), api<ChatSummary[]>('/studio/chats')]);
        if (live) {setJobs(runs); setChats(conversations);}
      } catch (e) {if (live) setError(String(e));}
    }
    poll();
    const timer = setInterval(poll, 4000);
    return () => {live=false; clearInterval(timer);};
  }, []);
  useEffect(() => {
    let live = true;
    setJob(null); setResult(null); setCandidate(null);
    if (!activeId) return;
    async function poll() {
      try {
        if(activeId.startsWith('selection:')){const [,sid,ident]=activeId.split(':');const r=await api<Result>(`/studio/chat/${sid}/selections/${ident}/result`);if(live)setResult(r);clearInterval(timer);return;}
        const j = await api<Job>('/studio/jobs/'+activeId);
        if (!live) return;
        setJob(j);
        if (j.status === 'done') {
          const r = await api<Result>(`/studio/jobs/${activeId}/result`);
          if (live) setResult(r);
          clearInterval(timer);
        } else if (!isRunning(j.status)) clearInterval(timer);
      } catch (e) {
        if (live) {setError(String(e)); clearInterval(timer);}
      }
    }
    const timer = setInterval(poll, 1500);
    poll();
    return () => {live=false; clearInterval(timer);};
  }, [activeId]);

  function refreshHistory(){
    Promise.all([api<Job[]>('/studio/jobs'),api<ChatSummary[]>('/studio/chats')]).then(([runs,conversations])=>{setJobs(runs);setChats(conversations);}).catch(e=>setError(String(e)));
  }
  function deleteHistoryJob(id:string){
    setJobs(list=>list.filter(j=>j.id!==id));
    setActiveIds(ids=>{const next={...ids};for(const key of ['agent','task'] as ('agent'|'task')[])if(next[key]===id){next[key]='';localStorage.removeItem(lsKey(`${key}-job`));}return next;});
    if(activeId===id){setJob(null);setResult(null);setCandidate(null);}
    refreshHistory();
  }
  const taskMeta = meta?.tasks.find(tk => tk.id === task);
  const running = jobs.filter(j => isRunning(j.status)).length;

  return <div className={`site-shell ${navigationVisible&&!compact?'workspace-expanded':'workspace-collapsed'}`}>
    <header className="topbar">
      <Brand className="studio-brand" studio/>
      <div className="header-status">
        <span className={meta?.model_ready?'status-dot ready':'status-dot'}/>
        {meta?.model_ready?t("模型在线"):t("本地工具模式")}
        {running > 0 && <span className="queue-pill">{running} {t("个任务进行中")}</span>}
      </div>
      <nav>
        <button
          type="button"
          className={`api-config-btn ${meta?.agent_ready?'ready':'needs-setup'}`}
          onClick={() => setApiModalOpen(true)}
          title={t("配置您自己的 OpenAI 兼容 API Key 与 Base URL")}
        >
          <KeyRound size={15}/>
          <span>{meta?.agent_ready ? (meta.llm_model || t('API 已配置')) : t('配置 API')}</span>
        </button>
        <PreferenceControls/>
      </nav>
    </header>

    {compact&&sideOpen && <button className="sidebar-scrim" aria-label={t("关闭导航")} onClick={() => setSideOpen(false)}/>}
    {!navigationVisible && <div className="workspace-rail"><button className="icon-button" aria-controls="workspace-navigation" aria-expanded={false} aria-label={t("展开工作区")} title={t("展开工作区")} onClick={toggleSidebar}><PanelLeftOpen size={18}/></button></div>}
    <aside id="workspace-navigation" className={`sidebar ${mode==='task'?'task-sidebar':''} ${navigationVisible?'open':''}`} hidden={!navigationVisible}>
      <div className="workspace-title"><span>{t("工作区")}</span><button className="icon-button" aria-controls="workspace-navigation" aria-expanded={true} aria-label={t("收起工作区")} title={t("收起工作区")} onClick={toggleSidebar}><PanelLeftClose size={18}/></button></div>
      {mode !== 'task' ? <>
        <button className="new-chat-button" onClick={() => {newChat(); changeMode('agent');}}><Plus size={18}/>{t("新建对话")}</button>
        <div className="sidebar-label"><span><MessageSquare size={13}/>{t("我的对话")}</span><span>{chats.length}</span></div>
        {chats.length > 3 && <input className="sidebar-search" value={sidebarQuery} onChange={e=>setSidebarQuery(e.target.value)} placeholder={t("按靶点或关键词筛选对话…")} aria-label={t("筛选对话")}/>}
        <div className="conversation-history">
          {chats.length === 0 && <p className="sidebar-empty">{t("对话记录会保存在这里。")}</p>}
          {chats.filter(c => !sidebarQuery.trim() || c.title.toLowerCase().includes(sidebarQuery.trim().toLowerCase())).map(c => <HistoryEntry key={c.id} kind="chat" id={c.id} title={c.title} pinned={c.pinned} status={c.status} active={chatId===c.id&&mode==='agent'}
            icon={<MessageSquare size={15}/>} subtitle={new Date(c.updated_at*1000).toLocaleDateString(locale(),{month:'short',day:'numeric'})+' · '+t(STATUS[c.status]||'对话')}
            onSelect={()=>{selectChat(c.id);changeMode('agent');}} onChanged={refreshHistory} onDeleted={()=>{setChats(list=>list.filter(x=>x.id!==c.id));if(chatId===c.id)newChat();refreshHistory();}}/>)}
        </div>
      </> : <div className="task-sidebar-sections">
        <div className="sidebar-label"><span>{t("选择任务")}</span><span>{meta?.tasks.length||0}</span></div>
        <div className="task-nav">{meta?.tasks.map(tk => {
          const Icon=ICONS[tk.id]||Sparkles;
          return <button key={tk.id} className={task === tk.id?'active':''} onClick={() => {setTask(tk.id);setSideOpen(false);}}>
            <Icon size={16}/><span>{t_(tk.title)}</span><small>{tk.tag}</small>
          </button>;
        })}</div>
      <div className="sidebar-label history-label"><span><History size={13}/>{t("任务历史")}</span><span>{jobs.length}</span></div>
      <div className="job-history">
        {jobs.length===0&&<p className="sidebar-empty">{t("还没有运行任务。")}</p>}
        {jobs.map(j=><HistoryEntry key={j.id} kind="jobs" id={j.id} title={j.title||t(meta?.tasks.find(tk=>tk.id===j.request.task)?.title||j.request.task)} pinned={j.pinned} status={j.status} active={activeId===j.id}
          icon={<span className={`history-dot ${j.status}`}/>} subtitle={new Date(j.created_at*1000).toLocaleDateString(locale(),{month:'short',day:'numeric'})+' · '+t(STATUS[j.status])+(j.status==='done'?t(' · {0} 个',[j.count]):'')}
          onSelect={()=>selectJob(j,'task')} onChanged={refreshHistory} onDeleted={()=>deleteHistoryJob(j.id)}/>)}
      </div></div>}
    </aside>

    <main className="main-content">
      <div className="page-heading"><h1>{t("工作台")}</h1></div>
      <div className="workspace-toolbar">
        <div className="mode-cards" role="tablist" aria-label={t("工作模式")}>
          <button role="tab" aria-label={t("对话模式")} aria-selected={mode === 'agent'} aria-controls="agent-workspace" className={`mode-card ${mode === 'agent'?'active':''}`} onClick={() => changeMode('agent')}><MessageSquare size={17}/>{t("对话设计")}</button>
          <button role="tab" aria-label={t("任务模式")} aria-selected={mode === 'task'} aria-controls="task-workspace" className={`mode-card ${mode === 'task'?'active':''}`} onClick={() => changeMode('task')}><FlaskConical size={17}/>{t("任务工作台")}</button>
          <button role="tab" aria-label={t("候选对比")} aria-selected={mode === 'shortlist'} aria-controls="shortlist-workspace" className={`mode-card ${mode === 'shortlist'?'active':''}`} onClick={() => {changeMode('shortlist');refreshShortlist();}}><Bookmark size={16}/>{t("候选对比")}{shortlist.length>0&&<span className="count-badge">{shortlist.length}</span>}</button>
        </div>
        {mode === 'task' && <button className="mobile-task-picker icon-button" title={t("更换任务")} aria-label={t("更换任务")} onClick={() => setSideOpen(true)}><SlidersHorizontal size={17}/></button>}
      </div>
      {error && <div role="alert" className="error global-error">{error}<button className="icon-button" aria-label={t("关闭错误提示")} onClick={() => setError('')}><X size={15}/></button></div>}
      {capacity && (!capacity.ready || capacity.running > 0 || capacity.queued > 0) && <div className={`capacity-banner ${capacity.ready?'':'paused'}`} role="status"><span className="status-dot"/><span>{capacity.ready?t('计算服务就绪'):t(capacity.reason)}</span><span>{t('运行 {0} / {1} · 等待 {2}',[capacity.running,capacity.workers,capacity.queued])}</span></div>}
      <div id="shortlist-workspace" role="tabpanel" aria-label={t("候选对比工作台")} hidden={mode !== 'shortlist'}>
        {mode === 'shortlist' && <ShortlistPanel
          items={shortlist}
          pockets={pockets}
          onRefresh={refreshShortlist}
          onInspectBinding={setBindingView}
          onSendToAgent={s => {setSelectedSmiles(s); changeMode('agent');}}
          onQuickEdit={s => {setSelectedSmiles(s); setTask('cp_llr_edit'); changeMode('task');}}
        />}
      </div>
      <div ref={grid} className={`workspace-grid ${mode}`} hidden={mode === 'shortlist'} data-resizing={resizing} style={{'--workspace-split':`${split}%`} as CSSProperties}>
        <div className="control-column">
          <div id="agent-workspace" role="tabpanel" aria-label={t("对话设计区域")} hidden={mode !== 'agent'}>{meta && <ChatPanel
            sessionId={chatId} onSession={selectChat} onNew={newChat}
            pockets={pockets} pocket={pocket} setPocket={setPocket} onRefresh={refreshPockets} onJob={agentJob} onSelection={agentSelection}
            selectedSmiles={selectedSmiles} setSelectedSmiles={setSelectedSmiles} tasks={meta.tasks} enabled={meta.agent_ready}
            onInspectBinding={setBindingView} onPin={pinMolecule} onOpenApiSettings={() => setApiModalOpen(true)}/>}</div>
          <div id="task-workspace" role="tabpanel" aria-label={t("任务参数区域")} hidden={mode !== 'task'}>{meta && taskMeta && <TaskForm
            key={task} task={taskMeta} meta={meta} pockets={pockets} pocket={pocket} setPocket={setPocket}
            onRefresh={refreshPockets} onJob={taskJob} initialSmiles={selectedSmiles}/>}</div>
        </div>
        <div className="workspace-resizer" role="separator" aria-label={t('调整工作面板与结果面板的宽度')} aria-orientation="vertical" aria-valuemin={Math.round(splitLimits[0])} aria-valuemax={Math.round(splitLimits[1])} aria-valuenow={Math.round(split)} tabIndex={0}
          onPointerDown={e=>{if(e.button!==0)return;e.preventDefault();e.currentTarget.setPointerCapture(e.pointerId);setResizing(true);resizeAt(e.clientX);}}
          onPointerMove={e=>{if(resizing)resizeAt(e.clientX);}}
          onPointerUp={e=>{setResizing(false);if(e.currentTarget.hasPointerCapture(e.pointerId))e.currentTarget.releasePointerCapture(e.pointerId);}}
          onPointerCancel={()=>setResizing(false)}
          onDoubleClick={()=>setSplit(50)}
          onKeyDown={e=>{if(['ArrowLeft','ArrowRight','Home'].includes(e.key)){e.preventDefault();setSplit(v=>e.key==='Home'?50:Math.max(splitLimits[0],Math.min(splitLimits[1],v+(e.key==='ArrowRight'?2:-2))));}}}><GripVertical size={15}/></div>
        <Results
          result={result}
          job={job}
          onSelect={setCandidate}
          onRefresh={() => {if(activeId) api<Job>('/studio/jobs/'+activeId).then(setJob);}}
          onSendToAgent={s => {setSelectedSmiles(s); changeMode('agent');}}
          onQuickEdit={s => {setSelectedSmiles(s); setTask('cp_llr_edit'); changeMode('task');}}
          onPin={pinMolecule}
          pinnedSmiles={pinnedSmiles}
        />
      </div>
      <footer className="page-footer"><span>{t("CAGenesis · 内核 CAGenMol-2 · 计算结果用于科研探索，不等同于实验活性。")}</span></footer>
    </main>
    {candidate && <Molecule
      key={candidate.smiles}
      candidate={candidate}
      seedSmiles={result?.seed_smiles}
      seedComputed={result?.seed_computed}
      pocket={pockets.find(p => p.pocket_id === result?.pocket_id)}
      onClose={() => setCandidate(null)}
      onUse={s => {setSelectedSmiles(s);changeMode('agent');}}
      onQuickEdit={s => {setSelectedSmiles(s);setTask('cp_llr_edit');changeMode('task');}}
      onPin={pinMolecule}
      isPinned={pinnedSmiles.has(candidate.smiles)}
    />}
    {bindingView && <BindingModal target={bindingView} onClose={() => setBindingView(null)} />}
    {apiModalOpen && <ApiSettingsModal onClose={() => setApiModalOpen(false)} onSaved={() => refreshMeta()} />}
  </div>;
}
