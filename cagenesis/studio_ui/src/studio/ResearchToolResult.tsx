import {t} from '../i18n';
import {Bookmark,Box,Download,FileDown,ZoomIn} from 'lucide-react';
import {BindingViewTarget,ChatEvent,Pocket,ShortlistPayload} from './api';

function formatBytes(n?:number):string{
  if(!n||n<=0)return '';
  if(n<1024)return `${n} B`;
  if(n<1024*1024)return `${(n/1024).toFixed(1)} KB`;
  return `${(n/(1024*1024)).toFixed(2)} MB`;
}

export const TOOL_NAMES:Record<string,string>={
  ask_clarification:'等待必要信息',
  update_plan:'更新执行计划',
  search_pdb:'检索 PDB 共晶结构',
  inspect_pdb:'解析 PDB 配体与结构',
  prepare_pocket:'自主准备与编码 3D 口袋',
  list_pockets:'查看已准备口袋',
  lookup_compound:'联网查证化合物结构',
  lookup_alphafold:'检索 AlphaFold 结构',
  analyze_molecules:'RDKit 分子性质与警报分析',
  dock_candidates:'QuickVina / 共识分子对接',
  compare_selectivity:'双口袋选择性对比 (ΔΔG)',
  assess_synthesizability:'逆合成拆解与可合成性评估',
  list_jobs:'查看历史任务记录',
  read_artifact:'读取历史产物分页',
  get_capabilities:'检查算力与工具状态',
  inspect_candidates:'验证与筛选分子',
  compile_control_state:'CAGenesis 控制编译 (SCT + 分诊)',
  review_progress:'复盘并调整策略',
  search_web:'检索蛋白与文献',
  read_research_source:'核对研究来源',
  search_literature:'前沿文献检索 (PubMed / OA PMC)',
  read_paper_fulltext:'阅读 OA 论文全文与 SAR 表格',
  search_disease_targets:'Open Targets 疾病靶点与药物情报',
  search_clinical_trials:'ClinicalTrials.gov 临床管线检索',
  check_prior_art:'PubChem 新颖性与专利初筛',
  read_document:'阅读研究文档',
  execute_python:'隔离 Python 计算',
  predict_admet:'预测 ADMET 性质',
  inspect_edit_sites:'检查 SAFE 位点与核心骨架',
  inspect_binding_target:'检查结合位点',
  run_boltz2_validation:'Boltz-2 协同折叠与亲和力验证',
  render_molecules:'RDKit 2D 分子结构绘制',
  plot_properties:'性质与多目标可视化绘图',
  export_deliverable:'生成可下载交付文档',
  import_molecules:'解析导入分子结构文件',
};

export default function ResearchToolResult({event,pockets,onInspectBinding,onPin,onZoomImage}:{event:ChatEvent;pockets?:Pocket[];onInspectBinding?:(target:BindingViewTarget)=>void;onPin?:(item:ShortlistPayload)=>void;onZoomImage?:(img:{src:string;title?:string;downloadUrl?:string})=>void}){
  const result=event.result;
  const name=event.name||'';
  const scientific=['predict_admet','run_boltz2_validation','dock_candidates','compare_selectivity','assess_synthesizability','analyze_molecules','search_literature','read_paper_fulltext','search_disease_targets','search_clinical_trials','check_prior_art','render_molecules','plot_properties','export_deliverable','import_molecules'].includes(name);
  const sources=scientific?[]:result?.results||result?.pages||(result?.url&&name!=='lookup_compound'&&name!=='inspect_pdb'?[result]:[]);
  const matchedPocket = (pockets||[]).find(p=>p.pocket_id===(result?.pocket_id||event.pocket_id||event.arguments?.pocket_id));
  return <div className="research-tool-result">
    {(event.arguments?.query||event.arguments?.pdb_id||event.arguments?.uniprot_id||event.arguments?.pmcid)&&(
      <p className="tool-query">{event.arguments.query||event.arguments.pdb_id||event.arguments.uniprot_id||event.arguments.pmcid}{event.arguments.lig_resname?` · ${event.arguments.lig_resname}`:''}{event.arguments.condition?` · ${event.arguments.condition}`:''}</p>
    )}
    {event.arguments?.code&&<details><summary>{t('查看代码')}</summary><pre>{event.arguments.code}</pre></details>}
    {result?.question&&<p className="tool-query">{result.question}</p>}
    {result?.observation&&<p className="tool-query">{result.observation}</p>}
    {result?.action&&<p className="small">{result.action}{result.reason?` · ${result.reason}`:''}</p>}

    {result?.artifact&&(
      result.artifact.mime?.startsWith('image/')?(
        <div className="artifact-preview-card">
          <img
            src={result.artifact.url}
            alt={result.artifact.title||result.artifact.filename}
            loading="lazy"
            onClick={()=>onZoomImage?.({src:result.artifact!.url,title:result.artifact!.title||result.artifact!.filename,downloadUrl:result.artifact!.url})}
          />
          <div className="artifact-preview-bar">
            <div className="artifact-meta">
              <b>{result.artifact.title||result.artifact.filename}</b>
              <span className="small muted">{result.artifact.filename}{result.artifact.size_bytes?` · ${formatBytes(result.artifact.size_bytes)}`:''}{result.rendered_count!=null?` · ${result.rendered_count} ${t('个分子')}`:''}</span>
            </div>
            <div className="artifact-bar-actions">
              {onZoomImage&&<button type="button" className="inline-3d-btn" onClick={()=>onZoomImage({src:result.artifact!.url,title:result.artifact!.title||result.artifact!.filename,downloadUrl:result.artifact!.url})}><ZoomIn size={12}/>{t('放大')}</button>}
              <a className="inline-3d-btn" href={result.artifact.url} download={result.artifact.filename}><Download size={12}/>{t('下载')}</a>
            </div>
          </div>
        </div>
      ):(
        <div className="artifact-file-card">
          <div className="artifact-file-icon"><FileDown size={18}/></div>
          <div className="artifact-meta">
            <b>{result.artifact.title||result.artifact.filename}</b>
            <span className="small muted">{result.artifact.filename} · {(result.artifact.filename.split('.').pop()||'file').toUpperCase()}{result.artifact.size_bytes?` · ${formatBytes(result.artifact.size_bytes)}`:''}</span>
          </div>
          <a className="inline-3d-btn" href={result.artifact.url} download={result.artifact.filename}><Download size={12}/>{t('下载文件')}</a>
        </div>
      )
    )}

    {name==='import_molecules'&&result?.results&&(
      <details className="research-sources">
        <summary>{result.name||t('导入分子文件')} · {result.valid_count??result.results.length}/{result.total_parsed??result.results.length} {t('有效')}</summary>
        <table>
          <thead><tr><th>#</th><th>{t('名称')}</th><th>SMILES</th><th>MW</th><th>QED</th>{onPin&&<th/>}</tr></thead>
          <tbody>
            {result.results.slice(0,10).map((row:any,i:number)=>(
              <tr key={i}>
                <td>{i+1}</td>
                <td className="small">{row.name||`Mol-${i+1}`}</td>
                <td><code>{(row.smiles||'').slice(0,28)}{(row.smiles||'').length>28?'…':''}</code></td>
                <td>{row.mw!=null?Number(row.mw).toFixed(1):'—'}</td>
                <td>{row.qed!=null?Number(row.qed).toFixed(2):'—'}</td>
                {onPin&&<td>{row.smiles&&<button type="button" className="inline-3d-btn" onClick={()=>onPin({smiles:row.smiles,label:row.name||`Import-${i+1}`,tag:'backup'})}><Bookmark size={11}/>{t('收藏')}</button>}</td>}
              </tr>
            ))}
          </tbody>
        </table>
      </details>
    )}

    {name==='prepare_pocket'&&result?.pocket_id&&(
      <div className="tool-brief">
        <span>{result.key}</span>
        <span>ID {result.pocket_id}</span>
        {result.ligand_resname&&<span>{t('配体')} {result.ligand_resname}</span>}
        {result.n_pocket_atoms!=null&&<span>{result.n_pocket_atoms} atoms</span>}
        {result.reused&&<span>{t('复用已有口袋')}</span>}
        {onInspectBinding&&(result.reference_ligand_url||matchedPocket?.reference_ligand_url)&&(
          <button type="button" className="inline-3d-btn" onClick={()=>onInspectBinding({
            mode:'cocrystal',
            title:`${result.key} · ${result.ligand_resname||t('共晶结合位点')}`,
            subtitle:t('实验共晶结构'),
            smiles:result.ligand_smiles||matchedPocket?.ligand_smiles||undefined,
            receptorPdbUrl:result.receptor_pdb_url||matchedPocket?.receptor_pdb_url||`/api/pocket/${result.pocket_id}/receptor`,
            referenceLigandUrl:result.reference_ligand_url||matchedPocket?.reference_ligand_url||`/api/studio/pockets/${result.pocket_id}/reference-ligand`,
            interactionsUrl:result.interactions_url||matchedPocket?.interactions_url||`/api/studio/pockets/${result.pocket_id}/interactions`,
            pymolUrl:result.pymol_url||matchedPocket?.pymol_url||`/api/studio/pockets/${result.pocket_id}/pymol.pml`,
            center:result.center||matchedPocket?.center,
            boxSize:result.box_size||matchedPocket?.box_size,
          })}><Box size={12}/>{t('3D 结合口袋')}</button>
        )}
      </div>
    )}

    {name==='search_literature'&&result?.results&&(
      <details className="research-sources">
        <summary>{result.source||'NCBI PubMed'} · {result.results.length} {t('篇')} {result.total_hits!=null?`(${t('共 {0} 篇匹配',[result.total_hits])})`:''}</summary>
        {result.results.map((art,i)=>(
          <div key={i}>
            <a href={art.url} target="_blank" rel="noopener noreferrer">{art.title}</a>
            <div className="tool-brief">
              {art.pub_date&&<span>{art.pub_date}</span>}
              {art.journal&&<span>{art.journal}</span>}
              {art.pmcid&&<span>{art.pmcid} · OA</span>}
            </div>
            {art.text&&<details><summary>{t('查看摘要')}</summary><p>{art.text}</p></details>}
          </div>
        ))}
      </details>
    )}

    {name==='read_paper_fulltext'&&result?.pmcid&&(
      <div className="research-sources">
        <div>
          <a href={result.url} target="_blank" rel="noopener noreferrer">{result.pmcid} · {result.title}</a>
          <div className="tool-brief">
            <span>{result.sections?.length||0} {t('章节')}</span>
            <span>{result.tables?.length||0} {t('表格')}</span>
            {(result.mentioned_pdb_ids||[]).length>0&&<span>PDB: {(result.mentioned_pdb_ids||[]).slice(0,4).join(', ')}</span>}
            {(result.mentioned_nct_ids||[]).length>0&&<span>NCT: {(result.mentioned_nct_ids||[]).slice(0,3).join(', ')}</span>}
          </div>
        </div>
      </div>
    )}

    {name==='search_disease_targets'&&result&&(
      <details className="research-sources">
        <summary>Open Targets v4 · {result.disease_name||result.symbol} · {(result.targets?.length||result.clinical_drugs?.length||0)} {t('条记录')}</summary>
        {result.targets&&result.targets.length>0&&(
          <table>
            <thead><tr><th>{t('靶点')}</th><th>{t('证据分')}</th><th>{t('小分子可成药')}</th></tr></thead>
            <tbody>
              {result.targets.slice(0,8).map((tg,i)=>(
                <tr key={i}>
                  <td><a href={tg.url} target="_blank" rel="noopener noreferrer"><b>{tg.symbol}</b></a> <span className="small muted">{tg.name}</span></td>
                  <td>{tg.score.toFixed(3)}</td>
                  <td>{tg.sm_tractable?t('可成药'):'—'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
        {result.clinical_drugs&&result.clinical_drugs.length>0&&(
          <table>
            <thead><tr><th>{t('药物 / 代号')}</th><th>ChEMBL</th><th>{t('最高阶段')}</th></tr></thead>
            <tbody>
              {result.clinical_drugs.slice(0,8).map((dr,i)=>(
                <tr key={i}>
                  <td><b>{dr.name}</b></td>
                  <td><code>{dr.chembl_id}</code></td>
                  <td>{dr.max_stage||'—'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </details>
    )}

    {name==='search_clinical_trials'&&result?.results&&(
      <details className="research-sources">
        <summary>ClinicalTrials.gov v2 · {result.results.length} {t('项试验')}</summary>
        <table>
          <thead><tr><th>NCT</th><th>{t('分期 / 状态')}</th><th>{t('干预药物')}</th><th>{t('更新')}</th></tr></thead>
          <tbody>
            {result.results.slice(0,8).map((tr,i)=>(
              <tr key={i}>
                <td><a href={tr.url} target="_blank" rel="noopener noreferrer"><code>{tr.nct_id}</code></a></td>
                <td>{(tr.phases||[]).join('/')||'—'} · {tr.status||'—'}</td>
                <td className="small">{(tr.interventions||[]).slice(0,3).join('; ')||tr.title}</td>
                <td className="small">{tr.last_update||'—'}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </details>
    )}

    {name==='check_prior_art'&&result?.novelty_status&&(
      <details className="research-sources">
        <summary>PubChem Prior-Art · <b>{result.novelty_status}</b>{result.max_rdkit_tanimoto!=null?` · Max Tanimoto ${result.max_rdkit_tanimoto.toFixed(3)}`:''}</summary>
        {(result.hits||[]).length>0&&(
          <table>
            <thead><tr><th>CID / {t('名称')}</th><th>Tanimoto</th><th>{t('关联专利数')}</th><th>{t('示例专利号')}</th></tr></thead>
            <tbody>
              {(result.hits||[]).slice(0,5).map((h,i)=>(
                <tr key={i}>
                  <td><a href={h.url} target="_blank" rel="noopener noreferrer">CID {h.cid}</a> · {h.name.slice(0,26)}</td>
                  <td>{h.rdkit_tanimoto!=null?h.rdkit_tanimoto.toFixed(3):'—'}</td>
                  <td>{h.patent_count!=null?h.patent_count:t('未查得')}</td>
                  <td className="small"><code>{(h.sample_patents||[]).slice(0,3).join(', ')||'—'}</code></td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </details>
    )}

    {name==='inspect_pdb'&&result?.pdb_id&&(
      <div className="research-sources">
        <div>
          <a href={result.url} target="_blank" rel="noopener noreferrer">{result.pdb_id}{result.resolution_angstrom?` · ${result.resolution_angstrom} Å`:''}</a>
          {result.title&&<p className="small">{result.title}</p>}
        </div>
        {(result.ligands||[]).length>0&&(
          <div className="tool-brief">
            {(result.ligands||[]).slice(0,5).map((l,i)=>(
              <span key={i}>{l.resname}{l.heavy_atoms?` (${l.heavy_atoms}HA)`:''}{l.is_cofactor?` · ${t('辅因子')}`:''}</span>
            ))}
          </div>
        )}
      </div>
    )}

    {name==='lookup_compound'&&result?.smiles&&(
      <div className="research-sources">
        <div>
          {result.url?<a href={result.url} target="_blank" rel="noopener noreferrer">{result.descriptors?.formula||event.arguments?.query}</a>:<b>{event.arguments?.query}</b>}
          <code>{result.smiles}</code>
        </div>
        {result.descriptors&&(
          <div className="tool-brief">
            {result.descriptors.mw!=null&&<span>MW {Number(result.descriptors.mw).toFixed(1)}</span>}
            {result.descriptors.logp!=null&&<span>logP {Number(result.descriptors.logp).toFixed(2)}</span>}
            {result.descriptors.qed!=null&&<span>QED {Number(result.descriptors.qed).toFixed(2)}</span>}
            {result.descriptors.sa!=null&&<span>SA {Number(result.descriptors.sa).toFixed(2)}</span>}
            {onPin&&<button type="button" className="inline-3d-btn" onClick={()=>onPin({smiles:result.smiles!,label:event.arguments?.query||String(result.descriptors?.formula||'Ref'),tag:'reference'})}><Bookmark size={11}/>{t('收藏为参照药')}</button>}
          </div>
        )}
        {result.filter_note&&<p className="small muted">{result.filter_note}</p>}
      </div>
    )}

    {name==='dock_candidates'&&result?.results&&result.results.length>0&&(
      <div className="research-sources">
        <div className="tool-brief">
          <span>{result.pocket_key||result.pocket_id}</span>
          <span>{result.mode==='full'?'QVina+Smina+GNINA':'QuickVina 2'}</span>
          {result.elapsed_seconds!=null&&<span>{result.elapsed_seconds}s</span>}
        </div>
        <table>
          <thead><tr><th>SMILES</th><th>QVina</th>{result.mode==='full'&&<th>Smina</th>}<th>H-bonds</th><th>{t('关键残基')}</th>{onInspectBinding&&<th>3D</th>}</tr></thead>
          <tbody>
            {result.results.slice(0,8).map((row,i)=>(
              <tr key={i}>
                <td><code>{(row.smiles||'').slice(0,26)}{(row.smiles||'').length>26?'…':''}</code></td>
                <td>{row.qvina!=null?row.qvina.toFixed(2):'—'}</td>
                {result.mode==='full'&&<td>{row.smina!=null?row.smina.toFixed(2):'—'}</td>}
                <td>{row.n_hbonds??'—'}</td>
                <td className="small">{(row.key_residues||[]).slice(0,3).join(', ')||'—'}</td>
                {onInspectBinding&&(
                  <td>
                    {row.pose_url?(
                      <button type="button" className="inline-3d-btn" onClick={()=>onInspectBinding({
                        mode:'docked',
                        title:`${result.pocket_key||t('对接')} · #${(row.index??i)+1}`,
                        subtitle:result.mode==='full'?'QVina+Smina+GNINA':'QuickVina 2',
                        smiles:row.smiles,
                        receptorPdbUrl:matchedPocket?.receptor_pdb_url||(result.pocket_id?`/api/pocket/${result.pocket_id}/receptor`:undefined),
                        poseSdfUrl:row.pose_url,
                        referenceLigandUrl:matchedPocket?.reference_ligand_url||(result.pocket_id?`/api/studio/pockets/${result.pocket_id}/reference-ligand`:undefined),
                        complexUrl:row.complex_url,
                        interactionsUrl:row.interactions_url||undefined,
                        pymolUrl:row.pymol_url||undefined,
                        center:matchedPocket?.center,
                        boxSize:matchedPocket?.box_size,
                        metrics:[
                          ...(row.qvina!=null?[{label:'QVina',value:`${row.qvina.toFixed(2)} kcal/mol`}]:[]),
                          ...(row.smina!=null?[{label:'Smina',value:`${row.smina.toFixed(2)}`}]:[]),
                          ...(row.n_hbonds!=null?[{label:'H-bonds',value:String(row.n_hbonds)}]:[]),
                        ],
                      })}><Box size={12}/>{t('3D 姿态')}</button>
                    ):'—'}
                  </td>
                )}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    )}

    {name==='compare_selectivity'&&result?.results&&result.results.length>0&&(
      <div className="research-sources">
        <div className="tool-brief">
          <span>{t('主靶点')} {result.primary_key}</span>
          <span>vs {t('对照')} {result.offtarget_key}</span>
          {result.elapsed_seconds!=null&&<span>{result.elapsed_seconds}s</span>}
        </div>
        <table>
          <thead><tr><th>SMILES</th><th>{result.primary_key}</th><th>{result.offtarget_key}</th><th>ΔΔG ↓</th><th>{t('主靶点特异残基')}</th>{onInspectBinding&&<th>3D</th>}</tr></thead>
          <tbody>
            {result.results.slice(0,8).map((row,i)=>{
              const pPocket=(pockets||[]).find(p=>p.pocket_id===result.primary_pocket_id);
              const oPocket=(pockets||[]).find(p=>p.pocket_id===result.offtarget_pocket_id);
              return <tr key={i}>
                <td><code>{(row.smiles||'').slice(0,22)}{(row.smiles||'').length>22?'…':''}</code></td>
                <td>{row.primary_qvina!=null?row.primary_qvina.toFixed(2):'—'}</td>
                <td>{row.offtarget_qvina!=null?row.offtarget_qvina.toFixed(2):'—'}</td>
                <td><b className={row.delta_ddg!=null?(row.delta_ddg<=-0.5?'ddg-good':row.delta_ddg>=0.5?'ddg-bad':''):''}>{row.delta_ddg!=null?`${row.delta_ddg>=0?'+':''}${row.delta_ddg.toFixed(2)}`:'—'}</b></td>
                <td className="small">{row.differential_contacts_available===false?t('分析不可用'):((row.primary_only_residues||[]).slice(0,3).join(', ')||'—')}</td>
                {onInspectBinding&&(
                  <td>
                    <div className="tool-brief">
                      {row.primary_pose_url&&<button type="button" className="inline-3d-btn" onClick={()=>onInspectBinding({
                        mode:'docked',title:`${result.primary_key} (${t('主靶点')})`,subtitle:'Selectivity Primary',smiles:row.smiles,
                        receptorPdbUrl:pPocket?.receptor_pdb_url||(result.primary_pocket_id?`/api/pocket/${result.primary_pocket_id}/receptor`:undefined),
                        poseSdfUrl:row.primary_pose_url||undefined,referenceLigandUrl:pPocket?.reference_ligand_url||undefined,
                        complexUrl:row.primary_complex_url||undefined,interactionsUrl:row.primary_interactions_url||undefined,pymolUrl:row.primary_pymol_url||undefined,
                      })}><Box size={11}/>{result.primary_key}</button>}
                      {row.offtarget_pose_url&&<button type="button" className="inline-3d-btn" onClick={()=>onInspectBinding({
                        mode:'docked',title:`${result.offtarget_key} (${t('对照')})`,subtitle:'Selectivity Off-target',smiles:row.smiles,
                        receptorPdbUrl:oPocket?.receptor_pdb_url||(result.offtarget_pocket_id?`/api/pocket/${result.offtarget_pocket_id}/receptor`:undefined),
                        poseSdfUrl:row.offtarget_pose_url||undefined,referenceLigandUrl:oPocket?.reference_ligand_url||undefined,
                        complexUrl:row.offtarget_complex_url||undefined,interactionsUrl:row.offtarget_interactions_url||undefined,pymolUrl:row.offtarget_pymol_url||undefined,
                      })}><Box size={11}/>{result.offtarget_key}</button>}
                    </div>
                  </td>
                )}
              </tr>;
            })}
          </tbody>
        </table>
      </div>
    )}

    {name==='assess_synthesizability'&&result?.results&&result.results.length>0&&(
      <details className="research-sources" open>
        <summary>BRICS {t('逆合成与复杂度评估')} · {result.results.length} {t('个分子')}</summary>
        <table>
          <thead><tr><th>SMILES</th><th>SA</th><th>{t('难度')}</th><th>{t('手性/桥环')}</th><th>BRICS</th><th>{t('砌块 / 警示')}</th></tr></thead>
          <tbody>
            {result.results.slice(0,8).map((row,i)=>(
              <tr key={i}>
                <td><code>{(row.smiles||'').slice(0,22)}{(row.smiles||'').length>22?'…':''}</code></td>
                <td>{row.sa!=null?row.sa.toFixed(2):'—'}</td>
                <td><span className={`sl-badge ${row.complexity_tier==='easy'?'ok':row.complexity_tier==='challenging'?'warn':''}`}>{row.complexity_tier||'—'}</span></td>
                <td className="small">{row.chiral_centers??0} / {row.bridgehead_atoms??0}</td>
                <td>{row.n_brics_disconnections??0}</td>
                <td className="small">{row.commercial_bb_summary||((row.difficulty_flags||[]).slice(0,2).join('; ')||t('常规合成复杂度'))}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </details>
    )}

    {name==='analyze_molecules'&&result?.results&&result.results.length>0&&(
      <div className="research-sources">
        <div className="tool-brief">
          <span>{result.valid_count}/{result.count} {t('有效')}</span>
          {result.unique_scaffolds!=null&&<span>{result.unique_scaffolds} {t('类骨架')}</span>}
        </div>
      </div>
    )}

    {name==='list_pockets'&&result?.pockets&&(
      <div className="tool-brief">
        {result.pockets.length===0?<span>{t('当前暂无已准备口袋')}</span>:result.pockets.slice(0,5).map(p=>(
          <span key={p.pocket_id}>{p.key}{p.ligand_resname?` · ${p.ligand_resname}`:''} ({p.pocket_id})</span>
        ))}
      </div>
    )}

    {name==='compile_control_state'&&result?.recommended_5d&&Object.keys(result.recommended_5d).length>0&&(
      <div className="tool-brief">
        {Object.entries(result.recommended_5d).map(([k,v])=><span key={k}>SCT {k.toUpperCase()}→{v}</span>)}
        {result.unique_scaffolds!=null&&<span>{result.unique_scaffolds} {t('类骨架')}</span>}
      </div>
    )}

    {name==='inspect_edit_sites'&&result?.tokens&&result.tokens.length>0&&(
      <div className="inspect-token-strip">
        {result.tokens.slice(0,36).map(tok=>(
          <span key={tok.index} className={`tok-mini${tok.is_core?' core':''}${tok.is_alert?' alert':''}`} title={`#${tok.index} ${tok.token}`}>
            {tok.token}
          </span>
        ))}
      </div>
    )}

    {result?.edit_options?.length?<div className="research-sources">{result.edit_options.map((option,i)=>{
      const smi = option.smiles || option.source?.smiles || option.request?.smiles?.[0] || '';
      return <div key={i}><code>{smi}</code><span className="small"> · {option.property} {option.current.toFixed(3)} → {option.target.toFixed(3)}</span></div>;
    })}</div>:null}

    {(name==='predict_admet'||name==='run_boltz2_validation')&&result?.results?.map((row,i)=><details key={i} className="research-sources" open={i===0}><summary>{row.smiles} · {row.status}</summary>{row.values&&<table><tbody>{Object.entries(row.values).map(([key,value])=><tr key={key}><td>{key}</td><td>{typeof value==='number'?value.toPrecision(4):'—'}</td><td>{result.endpoints?.[key]?.units}</td></tr>)}</tbody></table>}{row.affinity_pred_value!==undefined&&<p>log₁₀ IC₅₀ (μM): {row.affinity_pred_value.toFixed(3)}</p>}{row.affinity_probability_binary!==undefined&&<p>{t('预测结合概率')}：{row.affinity_probability_binary.toFixed(3)}</p>}<div className="tool-brief">{row.complex_url&&onInspectBinding&&<button type="button" className="inline-3d-btn" onClick={()=>onInspectBinding({
      mode:'boltz2',
      title:`Boltz-2 · #${i+1}`,
      subtitle:t('协同折叠复合物'),
      smiles:row.smiles,
      complexUrl:row.complex_url,
      interactionsUrl:row.interactions_url||row.complex_url?.replace('/complex/','/interactions/'),
      pymolUrl:row.pymol_url||row.complex_url?.replace('/complex/','/pymol/')+'.pml',
      metrics:[
        ...(row.affinity_pred_value!=null?[{label:'log₁₀ IC₅₀',value:row.affinity_pred_value.toFixed(3)}]:[]),
        ...(row.affinity_probability_binary!=null?[{label:t('结合概率'),value:row.affinity_probability_binary.toFixed(3)}]:[]),
      ],
    })}><Box size={12}/>{t('3D 协同折叠')}</button>}{row.complex_url&&<a href={row.complex_url}>{t("下载预测复合物")}</a>}</div>{row.reason&&<p>{row.reason}</p>}</details>)}
    {result?.export_url&&<a href={result.export_url}>{t("导出预测与来源")}</a>}
    {result?.caveat&&<p className="small muted">{result.caveat}</p>}
    {result?.notice&&<p className="small muted">{result.notice}</p>}
    {result?.hint&&<p className="small muted">{result.hint}</p>}
    {sources.length>0&&<div className="research-sources">{sources.map((s,i)=><div key={i}><a href={s.url} target="_blank" rel="noopener noreferrer">{s.page?t('{0} · 第 {1} 页',[result?.name,s.page]):s.section?t('{0} · 第 {1} 段',[result?.name,s.section]):s.pdb_id?`${s.pdb_id}${s.resolution_angstrom?` (${s.resolution_angstrom} Å)`:''}${s.recommended_ligand?` · ${s.recommended_ligand}`:''} — ${s.title||''}`:s.title||s.source}</a>{s.text&&<details><summary>{t('查看摘录')}</summary><p>{s.text}</p></details>}</div>)}</div>}
    {result?.stdout!==undefined&&<details open><summary>{t('计算输出')} · {result.elapsed_seconds}s</summary><pre>{result.stdout||t('没有标准输出')}</pre>{result.stderr&&<pre className="error">{result.stderr}</pre>}{result.exit_code!==0&&<p className="error">{t('执行未正常完成，请查看错误信息')}</p>}</details>}
    {result?.warnings?.map((w,i)=><p className="small" key={i}>{w}</p>)}
  </div>;
}
