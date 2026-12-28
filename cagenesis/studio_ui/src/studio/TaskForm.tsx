import {t} from '../i18n';
import {useEffect,useState} from 'react';
import {ArrowUpRight,Settings2,Upload,Loader2,ShieldCheck} from 'lucide-react';
import {api,Task,TaskMeta,Slot,SLOTS,LABELS,DESC,Target,Request,Job,Meta,Pocket} from './api';
import PocketInput from './PocketInput';
import SubstructurePicker2D from './SubstructurePicker2D';

const SAMPLE_LEADS = [
  {label:'阿司匹林', smi:'CC(=O)Oc1ccccc1C(=O)O'},
  {label:'布洛芬', smi:'CC(C)Cc1ccc(C(C)C(=O)O)cc1'},
  {label:'吲哚先导', smi:'COc1ccc2c(c1)c(CC(=O)O)c(C)n2C(=O)c1ccc(Cl)cc1'},
];

export default function TaskForm({task,meta,pockets,pocket,setPocket,onRefresh,onJob,initialSmiles}:{task:TaskMeta;meta:Meta;pockets:Pocket[];pocket:string;setPocket:(s:string)=>void;onRefresh:()=>void;onJob:(j:Job)=>void;initialSmiles:string}){
  const id:Task=task.id;
  const [smiles,setSmiles]=useState(initialSmiles);
  const [props,setProps]=useState<Partial<Record<Slot,Target>>>(
    ['property','joint'].includes(id) ? {qed:{mode:'range',lo:.65,hi:.92}}
    : id==='cp_llr_edit' ? {logp:{mode:'fixed',value:2.2},qed:{mode:'fixed',value:.8}}
    : id==='scaffold_hop' ? {qed:{mode:'fixed',value:.78},sa:{mode:'fixed',value:2.6}}
    : {}
  );
  const [n,setN]=useState(id==='cp_llr_edit'||id==='scaffold_hop'?8:4);
  const [pool,setPool]=useState(id==='cp_llr_edit'||id==='scaffold_hop'?24:12);
  const [seed,setSeed]=useState(42);
  const [temp,setTemp]=useState(id==='cp_llr_edit'||id==='scaffold_hop'?1.0:.7);
  const [cfg,setCfg]=useState(1.5);
  const [filter,setFilter]=useState(true);
  const [docking,setDocking]=useState('none');
  const [property,setProperty]=useState<Slot>('qed');
  const [target,setTarget]=useState(.8);
  const [iterations,setIterations]=useState(3);
  const [similarity,setSimilarity]=useState(id==='cp_llr_edit'?.35:.2);
  const [children,setChildren]=useState(4);
  const [coreMode,setCoreMode]=useState<'murcko'|'smarts'|'both'|'none'>('murcko');
  const [coreSmarts,setCoreSmarts]=useState('');
  const [nWindows,setNWindows]=useState(4);
  const [busy,setBusy]=useState(false);
  const [error,setError]=useState('');

  useEffect(()=>{if(initialSmiles)setSmiles(initialSmiles);},[initialSmiles]);

  const needPocket=['pocket','joint','adafo'].includes(id);
  const optionalPocket=['cp_llr_edit','scaffold_hop'].includes(id);
  const needMol=['predict','edit','cp_llr_edit','scaffold_hop','adafo'].includes(id);
  const conditions=['property','joint','predict','cp_llr_edit','scaffold_hop','adafo'].includes(id);

  async function submit(e:React.FormEvent){
    e.preventDefault();setBusy(true);setError('');
    try{
      const hasPocket=Boolean((needPocket||optionalPocket)&&pocket);
      const req:Request={
        task:id,
        n,
        pool_size:pool,
        seed,
        temperature:temp,
        cfg_scale:cfg,
        filter,
        docking:hasPocket?(id==='adafo'&&docking==='none'?'fast':docking):'none',
      };
      if(needMol)req.smiles=smiles.split(/[\n\r]+/).map(s=>s.trim()).filter(Boolean);
      if(hasPocket)req.pocket_id=pocket;
      if(conditions)req.properties=props;
      if(id==='edit')Object.assign(req,{edit_property:property,target});
      if(id==='edit'||id==='adafo')Object.assign(req,{iterations,similarity,children});
      if(id==='cp_llr_edit'){
        Object.assign(req,{protect_core_mode:coreMode,n_windows:nWindows,similarity});
        if((coreMode==='smarts'||coreMode==='both')&&coreSmarts.trim())req.core_smarts=coreSmarts.trim();
      }
      onJob(await api<Job>('/studio/tasks',req));
    }catch(e){setError(String(e));}finally{setBusy(false);}
  }

  function loadMolecules(file:File){
    file.text().then(text=>{
      if(text.length>200000)throw Error(t("文件过大，请最多提交 100 条 SMILES"));
      setSmiles(text.split(/\r?\n/).map(l=>l.trim().split(/\s+/)[0]).filter(Boolean).join('\n'));
    }).catch(e=>setError(String(e)));
  }

  return <form className="task-form" onSubmit={submit}>
    <div className="task-form-head">
      <span className="task-tag-pill">{task.tag}</span>
      <h2>{t(task.title)}</h2>
      <p className="muted form-description">{t(task.description)}</p>
    </div>

    {(needPocket||optionalPocket)&&(
      <div className="field-group">
        {optionalPocket&&<p className="small muted">{t('蛋白口袋为可选项：附加 3D 口袋后自动启用 P1 空间互补条件与对接评分。')}</p>}
        <PocketInput pockets={pockets} value={pocket} onChange={setPocket} onRefresh={onRefresh}/>
      </div>
    )}

    {needMol&&(
      <div className="field-group">
        <div className="field-label">
          <label htmlFor="smiles">{id==='adafo'?t("起始 SMILES（可选）"):id==='predict'?t("分子 SMILES · 每行一个"):t("起始分子 SMILES")}</label>
          <div className="sample-lead-pills">
            {SAMPLE_LEADS.map(s=>(
              <button key={s.label} type="button" className="text-button" onClick={()=>setSmiles(s.smi)}>{t(s.label)}</button>
            ))}
          </div>
        </div>
        <textarea id="smiles" value={smiles} onChange={e=>setSmiles(e.target.value)} rows={id==='predict'?4:2} placeholder={id==='adafo'?t("留空从新分子出发；填入 SMILES 则围绕该分子局部优化"):t("例如 CC(=O)Oc1ccccc1C(=O)O")}/>
        {id==='predict'&&<label className="upload-inline"><Upload size={14}/> {t("导入 .smi / .txt（首列 SMILES）")}<input type="file" accept=".smi,.txt" onChange={e=>e.target.files?.[0]&&loadMolecules(e.target.files[0])}/></label>}
      </div>
    )}

    {id==='cp_llr_edit'&&(
      <div className="field-group cpmic-box">
        <div className="field-label"><b><ShieldCheck size={14}/> {t('核心保护与 Pure LLR 投影（CP-MIC）')}</b></div>
        <div className="input-row">
          <label>{t('核心保护模式')}
            <select value={coreMode} onChange={e=>setCoreMode(e.target.value as typeof coreMode)}>
              <option value="murcko">{t('Bemis–Murcko 骨架硬保护')}</option>
              <option value="smarts">{t('自定义 SMARTS 子结构保护')}</option>
              <option value="both">{t('Murcko + SMARTS 双重保护')}</option>
              <option value="none">{t('无限制（全分子 Pure LLR 定位）')}</option>
            </select>
          </label>
          <label>{t('Pure LLR 候选窗口数')}
            <input type="number" min={1} max={5} value={nWindows} onChange={e=>setNWindows(+e.target.value)}/>
          </label>
        </div>
        {(coreMode==='smarts'||coreMode==='both')&&(
          <label>{t('保护子结构 SMARTS')}
            <input value={coreSmarts} onChange={e=>setCoreSmarts(e.target.value)} placeholder={t('例如 c1ccc2[nH]ccc2c1（吲哚核心）')} required/>
          </label>
        )}
        {smiles.trim().length>=2&&(
          <SubstructurePicker2D
            smiles={smiles}
            compact
            onSmartsChange={s=>{
              setCoreSmarts(s);
              if(coreMode!=='smarts'&&coreMode!=='both') setCoreMode('smarts');
            }}
          />
        )}
        <label>{t('最低 Tanimoto 相似度')}
          <input type="number" step=".05" min={0} max={1} value={similarity} onChange={e=>setSimilarity(+e.target.value)}/>
        </label>
      </div>
    )}

    {conditions&&(
      <div className="field-group">
        <div className="field-label">
          <b>{id==='predict'?t("已知性质（可选）"):t("5D Fourier 性质目标")}</b>
          <button type="button" className="text-button" onClick={()=>setProps({})}>{t("全部清除")}</button>
        </div>
        {id==='predict'&&<p className="small muted">{t("留空时预测全部性质；已知值会作为条件，不计为模型预测。")}</p>}
        {SLOTS.map(k=>(
          <div className="property-field" key={k}>
            <div className="prop-name"><strong>{LABELS[k]}</strong><small>{t(DESC[k])}</small></div>
            <select aria-label={t("{0} 条件类型", [LABELS[k]])} value={props[k]?.mode||'unset'} onChange={e=>{
              const mode=e.target.value;
              setProps(p=>{
                const next={...p};
                if(mode==='unset')delete next[k];
                else{
                  const defaults:Record<Slot,number>={qed:.75,sa:2.8,logp:2.2,mw:350,mr:95};
                  next[k]=mode==='fixed'?{mode,value:defaults[k]}:{mode:'range',lo:Math.max(meta.bounds[k][0],defaults[k]*.8),hi:Math.min(meta.bounds[k][1],defaults[k]*1.2)};
                }
                return next;
              });
            }}>
              <option value="unset">{t("不指定")}</option>
              <option value="fixed">{t("固定值")}</option>
              {id!=='predict'&&<option value="range">{t("区间")}</option>}
            </select>
            {props[k]&&(
              <div className="prop-values">
                {props[k]?.mode==='fixed'?
                  <input aria-label={t("{0} 目标值", [LABELS[k]])} type="number" min={meta.bounds[k][0]} max={meta.bounds[k][1]} step="any" value={props[k]?.value??''} required onChange={e=>setProps({...props,[k]:{mode:'fixed',value:+e.target.value}})}/>
                  :
                  <><input aria-label={t("{0} 最小值", [LABELS[k]])} type="number" min={meta.bounds[k][0]} max={meta.bounds[k][1]} step="any" value={props[k]?.lo??''} required onChange={e=>setProps({...props,[k]:{...props[k]!,lo:+e.target.value}})}/><span>–</span><input aria-label={t("{0} 最大值", [LABELS[k]])} type="number" min={meta.bounds[k][0]} max={meta.bounds[k][1]} step="any" value={props[k]?.hi??''} required onChange={e=>setProps({...props,[k]:{...props[k]!,hi:+e.target.value}})}/></>
                }
              </div>
            )}
          </div>
        ))}
      </div>
    )}

    {id==='edit'&&(
      <div className="input-row">
        <label>{t("编辑性质")}<select value={property} onChange={e=>{const k=e.target.value as Slot;setProperty(k);setTarget({qed:.8,sa:2.5,logp:2,mw:350,mr:100}[k]);}}>{SLOTS.map(k=><option key={k} value={k}>{LABELS[k]} · {t(DESC[k])}</option>)}</select></label>
        <label>{t("目标值")}<input aria-label={t("编辑目标值")} type="number" step="any" min={meta.bounds[property][0]} max={meta.bounds[property][1]} value={target} onChange={e=>setTarget(+e.target.value)}/></label>
      </div>
    )}

    {(id==='edit'||id==='adafo')&&(
      <div className="input-row">
        <label>{t("优化轮数")}<input type="number" min={1} max={10} value={iterations} onChange={e=>setIterations(+e.target.value)}/></label>
        <label>{t("最低相似度")}<input type="number" step=".05" min={0} max={1} value={similarity} onChange={e=>setSimilarity(+e.target.value)}/></label>
      </div>
    )}

    {((needPocket)||(optionalPocket&&pocket))&&(
      <label>{t("分子对接")}
        <select value={id==='adafo'&&docking==='none'?'fast':docking} onChange={e=>setDocking(e.target.value)}>
          {id!=='adafo'&&<option value="none">{t("不对接 · 仅生成候选")}</option>}
          <option value="fast">{t("快速对接 · QVina")}</option>
          <option value="full">{t("完整评分 · QVina / Smina / GNINA")}</option>
        </select>
      </label>
    )}

    {id!=='predict'&&(
      <div className="input-row">
        <label>{t("返回候选数")}<input aria-label={t("返回候选数")} type="number" min={1} max={100} value={n} onChange={e=>setN(+e.target.value)}/></label>
        <label>{t("生成候选池")}<input aria-label={t("生成候选池")} type="number" min={1} max={256} value={pool} onChange={e=>setPool(+e.target.value)}/></label>
      </div>
    )}

    <details className="advanced">
      <summary><Settings2 size={15}/> {t("高级参数")}</summary>
      <div className="input-row">
        <label>{t("随机种子")}<input type="number" min={0} max={2147483647} value={seed} onChange={e=>setSeed(+e.target.value)}/></label>
        <label>{t("采样温度")}<input type="number" step=".1" min={.2} max={1.5} value={temp} onChange={e=>setTemp(+e.target.value)}/></label>
      </div>
      <div className="input-row">
        <label>{t("条件引导强度 (CFG)")}<input type="number" step=".1" min={1} max={4} value={cfg} onChange={e=>setCfg(+e.target.value)}/></label>
        {(id==='edit'||id==='adafo')&&<label>{t("每轮子代 / 母体")}<input type="number" min={1} max={12} value={children} onChange={e=>setChildren(+e.target.value)}/></label>}
      </div>
      <label className="check-label"><input type="checkbox" checked={filter} onChange={e=>setFilter(e.target.checked)}/>{t("启用药化结构过滤")}</label>
    </details>

    {error&&<div role="alert" className="error">{error}</div>}
    <button className="button primary full run-button" disabled={busy} type="submit">
      {busy?<Loader2 className="spin" size={17}/>:<ArrowUpRight size={18}/>}
      {t("运行")}{t(task.title)}
    </button>
  </form>;
}
