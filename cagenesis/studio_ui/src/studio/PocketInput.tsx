import {t} from '../i18n';
import {useState,useEffect,useRef} from 'react';
import {Upload,Check,Loader2,ChevronDown,Box} from 'lucide-react';
import {api,Pocket} from './api';
import {fileExtension,STRUCTURE_EXTENSIONS,uploadAttachment} from './attachments';
export default function PocketInput({pockets,value,onChange,onRefresh,droppedFile,onDropConsumed,onBusy,disabled=false}:{pockets:Pocket[];value:string;onChange:(s:string)=>void;onRefresh:()=>void;droppedFile?:File;onDropConsumed?:()=>void;onBusy?:(busy:boolean)=>void;disabled?:boolean}){
  const [open,setOpen]=useState(false),[mode,setMode]=useState('pdb_id'),[pdb,setPdb]=useState('4CI1'),[token,setToken]=useState(''),[filename,setFilename]=useState(''),[ligand,setLigand]=useState(''),[chain,setChain]=useState(''),[resseq,setResseq]=useState(''),[manual,setManual]=useState(false),[center,setCenter]=useState(''),[error,setError]=useState(''),[busy,setBusy]=useState(false),[uploading,setUploading]=useState(false),[dragging,setDragging]=useState(false),[size,setSize]=useState(20);
  const seenDrop=useRef<File>(),inFlight=useRef(false);
  useEffect(()=>{if(droppedFile&&seenDrop.current!==droppedFile){seenDrop.current=droppedFile;onDropConsumed?.();void upload(droppedFile);}},[droppedFile]);
  async function upload(f:File){
    if(inFlight.current||disabled)return;
    setOpen(true);setError('');
    if(!STRUCTURE_EXTENSIONS.includes(fileExtension(f))){setError(t('请选择 PDB、CIF 或 mmCIF 结构文件'));return;}
    if(f.size>20*1024*1024){setError(t('文件不能超过 20 MB'));return;}
    inFlight.current=true;setBusy(true);setUploading(true);onBusy?.(true);onChange('');setToken('');setFilename('');
    setMode(fileExtension(f)==='pdb'?'upload_pdb':'upload_cif');
    try{
      const data=await uploadAttachment<{upload_token:string}>('/upload',f);
      setToken(data.upload_token);setFilename(f.name);
    }catch(e){setError(String(e));}finally{inFlight.current=false;setBusy(false);setUploading(false);onBusy?.(false);}
  }
  function drop(e:React.DragEvent){
    if(!Array.from(e.dataTransfer.types).includes('Files'))return;
    e.preventDefault();e.stopPropagation();setDragging(false);
    if(e.dataTransfer.files.length!==1){setError(t('每次只能附加一个蛋白结构'));return;}
    void upload(e.dataTransfer.files[0]);
  }
  async function prepare(){if(inFlight.current||disabled)return;inFlight.current=true;setError('');setBusy(true);onBusy?.(true);try{let coords: number[]|undefined;if(manual){coords=center.split(/[,，\s]+/).filter(Boolean).map(Number);if(coords.length!==3||coords.some(n=>!Number.isFinite(n)))throw Error(t("中心需要三个数值，例如 12.4, -3.2, 8.1"));}const r=await api<Pocket>('/pocket',{mode:manual?'manual_box':mode,pdb_id:mode==='pdb_id'?pdb:undefined,upload_token:mode!=='pdb_id'?token:undefined,lig_resname:ligand||undefined,lig_chain:chain||undefined,lig_resseq:resseq||undefined,center:coords,box_size:size});onRefresh();onChange(r.pocket_id);setOpen(false);}catch(e){setError(String(e));}finally{inFlight.current=false;setBusy(false);onBusy?.(false);}}
  const selected=pockets.find(p=>p.pocket_id===value);
  return <div className="pocket-control"><fieldset disabled={busy||disabled}><div className="pocket-heading"><Box size={16}/><b>{t("蛋白口袋")}</b><span className="muted small">PDB / mmCIF</span></div><select aria-label={t("选择已准备的口袋")} value={value} onChange={e=>onChange(e.target.value)}><option value="">{t("未附加口袋")}</option>{pockets.map(p=><option key={p.pocket_id} value={p.pocket_id}>{p.key} · {p.ligand_resname||t("手动中心")} · {p.n_pocket_atoms} atoms</option>)}</select>{selected&&<div className="pocket-ready"><Check size={14}/> {selected.key} {t("已就绪 · 中心")}{selected.center.map(n=>n.toFixed(1)).join(', ')}</div>}
    <button type="button" className="text-button" onClick={()=>setOpen(!open)}>{open?t("收起"):t("添加蛋白结构")}<ChevronDown size={14}/></button>{open&&<div className="pocket-fields"><div className="segmented"><button type="button" className={mode==='pdb_id'?'active':''} onClick={()=>setMode('pdb_id')}>{t("PDB 编号")}</button><button type="button" className={mode!=='pdb_id'?'active':''} onClick={()=>setMode('upload_pdb')}>{t("本地文件")}</button></div>{mode==='pdb_id'?<label>PDB ID<input value={pdb} maxLength={4} onChange={e=>setPdb(e.target.value.toUpperCase())}/></label>:<label className={`upload-zone ${dragging?'dragging':''}`} onDragOver={e=>{if(Array.from(e.dataTransfer.types).includes('Files')){e.preventDefault();e.stopPropagation();setDragging(true);}}} onDragEnter={e=>{if(Array.from(e.dataTransfer.types).includes('Files'))e.stopPropagation();}} onDragLeave={e=>{e.stopPropagation();setDragging(false);}} onDrop={drop}><Upload size={20}/><span>{filename||t("选择或拖入 .pdb / .cif / .mmcif")}</span><input type="file" accept=".pdb,.cif,.mmcif" onChange={e=>{if(e.target.files?.[0])void upload(e.target.files[0]);e.target.value='';}}/></label>}
    {filename&&token&&<p className="pocket-uploaded">{t("结构已上传，确认配体或中心后准备口袋")}</p>}<div className="input-row"><label>{t("配体残基名（可选）")}<input value={ligand} placeholder={t("例如 SAH")} onChange={e=>setLigand(e.target.value)}/></label><label>{t("链（可选）")}<input value={chain} placeholder="A" onChange={e=>setChain(e.target.value)}/></label></div><label>{t("配体残基编号（可选）")}<input value={resseq} placeholder={t("例如 1429")} onChange={e=>setResseq(e.target.value)}/></label><p className="small muted">{t("默认以最大配体的中心定义口袋。有多个配体时，可指定残基与链，或直接指定坐标。")}</p><label className="check-label"><input type="checkbox" checked={manual} onChange={e=>setManual(e.target.checked)}/>{t("手动指定口袋中心")}</label>{manual&&<label>{t("中心 X, Y, Z（Å）")}<input value={center} placeholder="12.4, -3.2, 8.1" onChange={e=>setCenter(e.target.value)}/></label>}<label>{t("对接盒边长（Å）")}<input type="number" min={8} max={40} value={size} onChange={e=>setSize(+e.target.value)}/></label><button type="button" className="button primary full" disabled={busy||(mode!=='pdb_id'&&!token)} onClick={prepare}>{busy?<Loader2 size={16} className="spin"/>:<Box size={16}/>} {uploading?t("正在上传结构…"):busy?t("正在解析与编码口袋…"):t("准备口袋")}</button>{error&&<div className="error" role="alert">{error}</div>}<p className="small muted">{t("输入的是蛋白三维结构。CAGenesis 不执行序列折叠。通过 PDB ID 获取结构需要联网。")}</p></div>}
  </fieldset></div>;
}
