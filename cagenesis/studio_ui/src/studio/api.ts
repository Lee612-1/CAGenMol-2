import {authHeaders} from '../authClient';
import {t} from '../i18n';

export type Slot = 'qed' | 'sa' | 'logp' | 'mw' | 'mr';
export type Task = 'de_novo' | 'property' | 'predict' | 'pocket' | 'joint' | 'cp_llr_edit' | 'scaffold_hop' | 'edit' | 'adafo' | 'mask_edit';
export const SLOTS: Slot[] = ['qed', 'sa', 'logp', 'mw', 'mr'];
export const LABELS: Record<Slot,string> = {qed:'QED',sa:'SA',logp:'logP',mw:'MW',mr:'MR'};
export const DESC: Record<Slot,string> = {qed:'类药性 · 越高越好',sa:'合成难度 · 越低越容易',logp:'脂溶性',mw:'分子量 · Da',mr:'摩尔折射率'};

export interface Target {mode:'fixed'|'range'; value?:number; lo?:number; hi?:number}
export interface Request {
  task:Task;
  smiles?:string[];
  pocket_id?:string|null;
  properties?:Partial<Record<Slot,Target>>;
  n?:number;
  pool_size?:number;
  seed?:number;
  temperature?:number;
  cfg_scale?:number;
  filter?:boolean;
  docking?:string;
  edit_property?:Slot;
  target?:number;
  iterations?:number;
  children?:number;
  similarity?:number;
  protect_core_mode?:'murcko'|'smarts'|'both'|'none';
  core_smarts?:string|null;
  n_windows?:number;
}

export interface TaskMeta {id:Task;title:string;en:string;description:string;tag:string}
export interface ChatSummary {id:string;title:string;pinned?:boolean;status:string;updated_at:number}
export interface LocalApiConfig {
  configured:boolean;
  has_api_key:boolean;
  api_key_hint:string;
  base_url:string;
  base_host:string;
  model:string;
  reasoning_effort:string;
  config_path:string;
  workspace:string;
}
export interface Meta {standalone?:boolean;shared:boolean;guest_enabled?:boolean;queue_size:number;tasks:TaskMeta[];agent_ready:boolean;pocket_ready:boolean;model_ready:boolean;llm_model:string;llm_base_host?:string;model?:string;bounds:Record<Slot,[number,number]>}
export interface Pocket {
  pocket_id:string;
  key:string;
  center:number[];
  box_size:number[];
  n_pocket_atoms:number;
  ligand_smiles?:string;
  ligand_resname?:string;
  ligand_chain?:string;
  ligand_resseq?:string;
  receptor_pdb_url:string;
  has_reference_ligand?:boolean;
  reference_ligand_url?:string|null;
  interactions_url?:string|null;
  pymol_url?:string|null;
  candidates?:{resname:string;chain:string;resseq:string;n_heavy:number}[];
}

export interface BindingInteraction {
  type:'hbond'|'salt_bridge'|'halogen_bond'|'pi_stack'|'cation_pi'|'hydrophobic'|'clash'|'covalent_proximity';
  geometry?:string;
  chain:string;
  resseq:string;
  resname:string;
  residue_label:string;
  protein_atom:string;
  ligand_atom:string;
  distance:number;
  p_xyz:[number,number,number];
  l_xyz:[number,number,number];
}

export interface PocketResidue {
  chain:string;
  resseq:string;
  resname:string;
  label:string;
  min_dist:number;
  interactions:string[];
}

export interface BindingAnalysis {
  source_kind:'cocrystal'|'docking'|'boltz2';
  ligand_center:[number,number,number];
  summary:{
    hbond:number;
    salt_bridge:number;
    halogen_bond:number;
    pi_stack:number;
    cation_pi:number;
    hydrophobic:number;
    clash:number;
    covalent_proximity?:number;
    pocket_residues:number;
    total_interactions?:number;
    displayed_interactions?:number;
    truncated?:boolean;
  };
  interactions:BindingInteraction[];
  pocket_residues:PocketResidue[];
  caveat:string;
}

export interface BindingViewTarget {
  mode:'docked'|'cocrystal'|'boltz2';
  title:string;
  subtitle?:string;
  smiles?:string;
  receptorPdbUrl?:string;
  poseSdfUrl?:string;
  referenceLigandUrl?:string;
  complexUrl?:string;
  interactionsUrl?:string;
  pymolUrl?:string;
  center?:number[];
  boxSize?:number[];
  metrics?:{label:string;value:string}[];
}

export interface ShortlistItem {
  id:string;
  smiles:string;
  label:string;
  tag:'reference'|'lead'|'backup'|'rejected';
  note:string;
  computed:ComputedDesc & {tpsa?:number;hbd?:number;hba?:number;rotatable_bonds?:number;fsp3?:number;rings?:number;ro5_violations?:number;structural_alerts?:string[];alert_screen_status?:'passed'|'flagged'|'unavailable'};
  source_job_id?:string|null;
  source_rank?:number|null;
  pocket_id?:string|null;
  pocket_key?:string|null;
  pose_url?:string|null;
  complex_url?:string|null;
  interactions_url?:string|null;
  pymol_url?:string|null;
  docking?:Record<string,number|null>;
  admet?:Record<string,number|null>;
  boltz2?:Record<string,number|null>;
  confidence?:number|null;
  created_at:number;
  updated_at:number;
}

export interface ShortlistPayload {
  smiles:string;
  label?:string;
  tag?:ShortlistItem['tag'];
  note?:string;
  source_job_id?:string;
  source_rank?:number;
  pocket_id?:string;
  pocket_key?:string;
  pose_url?:string;
  complex_url?:string;
  interactions_url?:string;
  pymol_url?:string;
  docking?:Record<string,number|null>;
  confidence?:number|null;
}
export interface Job {id:string;title?:string;pinned?:boolean;status:string;request:Request;created_at:number;count:number;error?:string;progress:{stage:string;detail:string;fraction:number;current:number;total:number}}

export interface TokenSaliency {
  index:number;
  token:string;
  llr:number;
  is_core:boolean;
  is_alert:boolean;
  selected:boolean;
}

export interface EditWindow {
  span:[number,number];
  tokens:string[];
  mean_llr?:number;
  llr?:number;
  alert_bonus?:number;
  selection_score?:number;
}

export interface SaliencyPayload {
  operator?:string;
  job_id?:string;
  parent_smiles?:string;
  parent_scaffold?:string;
  protect_core_mode?:string;
  target_props?:Record<string,number>;
  top_windows?:EditWindow[];
  token_saliency?:TokenSaliency[];
  saliency_svg?:string;
  core_preserved?:number;
  accepted_unique?:number;
  total_tokens?:number;
  core_tokens?:number;
  alert_tokens?:number;
}

export type ComputedDesc = Record<Slot,number> & {formula:string;scaffold:string};

export interface Candidate {
  rank:number;
  smiles:string;
  computed:ComputedDesc;
  predicted:Record<Slot,{value:number;std:number|null;confidence:number|null;observed:boolean}>;
  similarity?:number|null;
  parent_smiles?:string;
  parent_computed?:ComputedDesc;
  core_preserved?:boolean|null;
  murcko_preserved?:boolean|null;
  smarts_preserved?:boolean|null;
  novel_scaffold?:boolean;
  pose_url?:string;
  complex_url?:string;
  interactions_url?:string;
  pymol_url?:string;
  docking?:Record<string,number|null>;
  edit?:{property:Slot;baseline:number;target:number;value:number;delta:number;closer:boolean;changed:boolean};
  cp_llr?:{protect_core_mode:string;core_preserved:boolean|null;murcko_preserved?:boolean|null;smarts_preserved?:boolean|null;changed:boolean};
  scaffold_hop?:{novel_scaffold:boolean;parent_scaffold?:string;changed:boolean};
}

export interface Result {
  selection?:boolean;
  export_base?:string;
  assessment?:{checked:number;accepted:number;delivered:number;target:number|null;missing:number;rejection_counts:Record<string,number>};
  job_id:string;
  task:Task;
  request:Request;
  candidates:Candidate[];
  warnings:string[];
  stats:{delivered:number;elapsed_seconds:number;unique_scaffolds:number};
  trajectory:Record<string,unknown>[];
  pocket_id?:string;
  seed_smiles?:string;
  seed_computed?:ComputedDesc;
  provenance:Record<string,string|number>;
}

export interface ResearchDocument {id:string;name:string;bytes:number;page_count:number;truncated:boolean;created:number;format?:string;locator?:'page'|'section'}
export interface ChatImage {id:string;name:string;mime:string;width:number;height:number;bytes:number;url:string;created:number}
export interface ArtifactMeta {id:string;kind:string;filename:string;mime:string;size_bytes:number;url:string;title?:string;caption?:string;created?:number;turn_id?:string}
export interface ChatMessage {id?:string;turn_id?:string;rewindable?:boolean;role:string;content:string;time:number;steering?:boolean;documents?:ResearchDocument[];images?:ChatImage[]}
export interface ResearchEvidence {index?:number;complex_url?:string;pose_url?:string;interactions_url?:string|null;pymol_url?:string|null;key_residues?:string[];interaction_summary?:BindingAnalysis['summary']|null;smiles?:string;status?:string;values?:Record<string,number|null>;reason?:string;affinity_pred_value?:number;affinity_probability_binary?:number;title?:string;url?:string;source?:string;text?:string;page?:number;section?:number;pdb_id?:string;resolution_angstrom?:number|null;recommended_ligand?:string|null;qvina?:number|null;smina?:number|null;gnina_cnnscore?:number|null;n_hbonds?:number|null;qed?:number|null;sa?:number|null;logp?:number|null;mw?:number|null;formula?:string;valid?:boolean;structural_alerts?:string[];pmid?:string|null;pmcid?:string|null;has_fulltext?:boolean;journal?:string;pub_date?:string;authors?:string;nct_id?:string;phases?:string[];sponsor?:string;interventions?:string[];last_update?:string;summary?:string;primary_qvina?:number|null;offtarget_qvina?:number|null;delta_ddg?:number|null;favors_primary?:boolean;differential_contacts_available?:boolean;primary_only_residues?:string[]|null;offtarget_only_residues?:string[]|null;primary_pose_url?:string|null;primary_complex_url?:string|null;primary_interactions_url?:string|null;primary_pymol_url?:string|null;offtarget_pose_url?:string|null;offtarget_complex_url?:string|null;offtarget_interactions_url?:string|null;offtarget_pymol_url?:string|null;complexity_tier?:string;chiral_centers?:number;bridgehead_atoms?:number;spiro_atoms?:number;n_brics_disconnections?:number;difficulty_flags?:string[];commercial_bb_summary?:string;building_blocks?:{building_block_smiles:string;in_pubchem?:boolean;has_vendors?:boolean;url?:string|null}[]}
export interface ToolResult extends ResearchEvidence {
  export_url?:string;
  caveat?:string;
  endpoints?:Record<string,{units:string}>;
  results?:ResearchEvidence[];
  pages?:ResearchEvidence[];
  name?:string;
  stdout?:string;
  stderr?:string;
  exit_code?:number;
  elapsed_seconds?:number;
  warnings?:string[];
  question?:string;
  missing?:string[];
  observation?:string;
  action?:string;
  reason?:string;
  hint?:string;
  filter_note?:string;
  edit_options?:{smiles?:string;source?:{smiles?:string};request?:{smiles?:string[]};property:string;current:number;target:number}[];
  notice?:string;
  recommended_5d?:Record<string,number>;
  applied_5d?:Record<string,number>;
  archive_size?:number;
  passing_count?:number;
  unique_scaffolds?:number;
  tokens?:{index:number;token:string;is_core?:boolean;is_alert?:boolean}[];
  pocket_id?:string;
  key?:string;
  ligand_resname?:string|null;
  ligand_smiles?:string|null;
  n_pocket_atoms?:number;
  reused?:boolean;
  receptor_pdb_url?:string;
  reference_ligand_url?:string|null;
  interactions_url?:string|null;
  pymol_url?:string|null;
  center?:number[];
  box_size?:number[];
  docking_id?:string;
  ligands?:{resname:string;name?:string;chains?:string[];is_cofactor?:boolean;heavy_atoms?:number}[];
  pockets?:{pocket_id:string;key:string;ligand_resname?:string|null;n_pocket_atoms?:number}[];
  jobs?:{job_id:string;task:string;status:string;count:number}[];
  count?:number;
  valid_count?:number;
  pocket_key?:string;
  mode?:string;
  descriptors?:Record<string,number|string>;
  total_hits?:number;
  pmcid?:string;
  sections?:{heading:string;text:string}[];
  tables?:string[];
  mentioned_pdb_ids?:string[];
  mentioned_nct_ids?:string[];
  mentioned_chembl_ids?:string[];
  disease_name?:string;
  symbol?:string;
  targets?:{ensembl_id:string;symbol:string;name:string;score:number;sm_tractable?:boolean;url?:string}[];
  clinical_drugs?:{name:string;chembl_id:string;drug_type?:string;max_stage?:string;indications?:string[]}[];
  chemical_probes?:{id?:string;chembl_id?:string;mechanism?:string;high_quality?:boolean}[];
  novelty_status?:string;
  max_rdkit_tanimoto?:number;
  hits?:{cid:number;url:string;name:string;smiles?:string;rdkit_tanimoto?:number|null;patent_count:number|null;patent_lookup_status?:string;sample_patents:string[]}[];
  primary_pocket_id?:string;
  primary_key?:string;
  offtarget_pocket_id?:string;
  offtarget_key?:string;
  vendors_checked?:boolean;
  artifact?:ArtifactMeta;
  artifacts?:ArtifactMeta[];
  rendered_count?:number;
  invalid_smiles?:string[];
  total_parsed?:number;
  imported_count?:number;
}
export interface ChatEvent {selection_id?:string;pocket_id?:string;reused?:boolean;id:string;job_deleted?:boolean;name?:string;status:string;job_id?:string;request?:Request;arguments?:{query?:string;code?:string;document_id?:string;source?:string;id?:string;pdb_id?:string;lig_resname?:string;uniprot_id?:string;pocket_id?:string;pmcid?:string;condition?:string};result?:ToolResult;error?:string;time:number}

export interface TriageItem {
  smiles:string;
  source_job_id:string;
  source_rank:number;
  confidence:number|null;
  surrogate:number;
  surrogate_mode:string;
  target_oracle?:string;
  priority:number;
  qed:number;
  logp:number;
  mw:number;
  scaffold:string;
}

export interface CagenesisState {
  updated_at?:number;
  stale?:boolean;
  error?:string|null;
  archive_size:number;
  rdkit_pass_count?:number;
  admet_pass_count?:number;
  passing_count:number;
  unique_scaffolds:number;
  passing_scaffolds:number;
  primary_bottleneck?:{constraint:string;n_measured:number;n_pass:number;n_fail:number;pass_rate:number;shifts:string[]}|null;
  recommended_5d:Record<string,number>;
  applied_5d?:Record<string,number>;
  sct_diagnostics:{constraint:string;mode:string;n_measured?:number;n_pass:number;n_fail:number;shifts:string[];deltas:Record<string,{good_mean:number;bad_mean:number;delta:number}>}[];
  steering_trajectory:{step:number;time:number;n_archive:number;n_pass:number;recommended?:Record<string,number>;applied?:Record<string,number>;targets?:Record<string,number>}[];
  triage:{q_admet:TriageItem[];q_3d:TriageItem[];advisory?:boolean;surrogate_samples:number;ridge_active:boolean};
  latest_saliency?:SaliencyPayload|null;
}

export interface Workflow {
  goal:string;
  target_count?:number|null;
  steps:{label:string;status:string}[];
  note:string;
  status:string;
  stop_reason?:string;
  selection_id?:string;
  input_revision:number;
  constraints:{allowed_elements:string[];required_elements:string[];forbidden_elements:string[];property_ranges:Record<string,{lo?:number;hi?:number;lo_exclusive?:boolean;hi_exclusive?:boolean}>;admet_ranges?:Record<string,{lo?:number;hi?:number;lo_exclusive?:boolean;hi_exclusive?:boolean}>;binding?:{pocket_id:string;affinity_pred_value?:{lo?:number;hi?:number;lo_exclusive?:boolean;hi_exclusive?:boolean}|null;affinity_probability_binary?:{lo?:number;hi?:number;lo_exclusive?:boolean;hi_exclusive?:boolean}|null;use_msa_server?:boolean;protein_chains?:string[]}|null;required_smarts:string[];forbidden_smarts:string[];min_similarity?:number;max_similarity?:number;scaffold_policy?:string;distinct_murcko?:boolean;max_pairwise_similarity?:number;reference_smiles?:string};
  assessment?:{checked:number;delivered:number;target:number;missing:number;satisfied:boolean;rejection_counts:Record<string,number>;near_misses?:{smiles:string;failures:string[];property_gaps:{property:string;value:number;lo?:number;hi?:number}[]}[]};
  review?:{action:string;observation:string;reason:string;edit_options?:{smiles?:string;source?:{smiles?:string};property:string;current:number;target:number}[]};
}

export interface Chat {
  workflow?:Workflow;
  cagenesis?:CagenesisState;
  active_pocket_id?:string|null;
  input_revision?:number;
  budget?:{gpu_jobs:number;max_gpu_jobs:number;tool_calls:number;max_tool_calls:number;generated_pool?:number;max_generated_pool?:number};
  id:string;
  status:string;
  error?:string;
  streaming_text?:string;
  document_ids?:string[];
  image_ids?:string[];
  can_undo?:boolean;
  can_redo?:boolean;
  checkpoint_count?:number;
  artifacts?:ArtifactMeta[];
  messages:ChatMessage[];
  events:ChatEvent[];
}

export async function api<T>(path:string,body?:unknown,method='POST'):Promise<T> {
  const r = await fetch('/api'+path, body===undefined?{}:{method,headers:{'Content-Type':'application/json',...(await authHeaders())},body:JSON.stringify(body)});
  if(!r.ok){const e=await r.json().catch(()=>({detail:r.statusText}));throw new Error(typeof e.detail==='string'?t(e.detail): Array.isArray(e.detail)?e.detail.map((x:{msg:string})=>t(x.msg.replace(/^Value error, /,''))).join('；'):JSON.stringify(e.detail));}
  return r.json();
}

export const svgUrl=(s:string)=>'/api/studio/molecule.svg?smiles='+encodeURIComponent(s);
export const sdfUrl=(s:string)=>'/api/studio/molecule.sdf?smiles='+encodeURIComponent(s);
export const fmt=(n:number|null|undefined,d=2)=>n==null?'—':Number(n).toFixed(d);
export const isRunning=(s?:string)=>s==='running'||s==='queued';
export const STATUS:Record<string,string>={queued:'排队中',running:'运行中',done:'已完成',error:'未完成',cancelled:'已停止'};
export function meanConfidence(c:Candidate):number|null{
  const vals=SLOTS.map(k=>c.predicted?.[k]?.confidence).filter((v):v is number=>typeof v==='number'&&Number.isFinite(v));
  return vals.length?vals.reduce((a,b)=>a+b,0)/vals.length:null;
}
