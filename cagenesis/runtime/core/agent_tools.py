"""Agent tool schemas and execution policy, independent of the model's decisions."""
import asyncio
import json
import math
import re
from typing import Literal
from pydantic import Field, field_validator, model_validator
from .studio_schema import StrictModel, TaskRequest
from . import agent_documents, agent_research, agent_frontier_research, agent_sandbox, agent_chem_tools, agent_artifacts, auth, visitors
from .agent_workflow import UpdatePlan, InspectCandidates
from .agent_decisions import AskClarification, ReviewProgress
from .boltz2 import run_validation as run_boltz2_validation
from . import agent_admet, agent_mask, boltz2
from .model_process import cancellable

WEB_TOOLS = frozenset({
    'search_web',
    'read_research_source',
    'search_literature',
    'read_paper_fulltext',
    'search_disease_targets',
    'search_clinical_trials',
    'check_prior_art',
    'search_pdb',
    'inspect_pdb',
    'lookup_compound',
    'lookup_alphafold',
    'prepare_pocket',
})

READ_ONLY_TOOLS = frozenset({
    'search_web',
    'read_research_source',
    'search_literature',
    'read_paper_fulltext',
    'search_disease_targets',
    'search_clinical_trials',
    'check_prior_art',
    'search_pdb',
    'inspect_pdb',
    'lookup_compound',
    'lookup_alphafold',
    'list_pockets',
    'list_jobs',
    'read_artifact',
    'import_molecules',
    'get_capabilities',
    'analyze_molecules',
    'assess_synthesizability',
    'inspect_edit_sites',
    'inspect_binding_target',
    'read_document',
})


class ADMETPrediction(StrictModel):
    job_ids: list[str] = Field(default_factory=list, max_length=4, description='Owned completed CAGenMol jobs; predicts unmeasured unique rows (up to 32 per call; use offset for >32).')
    smiles: list[str] = Field(default_factory=list, max_length=32, description='Optional explicit starting/reference molecules, labelled provided_input. Generated candidates should use job_ids to retain provenance.')
    offset: int = Field(0, ge=0, le=512, description='Optional pagination offset when predicting >32 unique molecules from large jobs.')
    limit: int = Field(32, ge=1, le=32, description='Maximum molecules to predict in this batch (1–32).')

    @field_validator('job_ids')
    @classmethod
    def jobs(cls, values):
        return InspectCandidates.identifiers(values)

    @field_validator('smiles')
    @classmethod
    def structures(cls, values):
        from .studio_chem import canonical
        return [canonical(value) for value in values]

    @model_validator(mode='after')
    def nonempty(self):
        if not self.job_ids and not self.smiles: raise ValueError('需要来源任务或起始分子')
        return self


class InspectEditSites(StrictModel):
    smiles: str = Field(min_length=2, max_length=2000)


class CompileControlState(StrictModel):
    reason: str = Field('', max_length=240, description='Optional short reason for compiling SCT 5D steering targets and Dual-Queue Triage priorities.')


class SearchPDB(StrictModel):
    query: str = Field(min_length=2, max_length=300, description='English target name, mutation, or co-crystal drug query, e.g. "KRAS G12D MRTX1133" or "EGFR T790M osimertinib".')
    limit: int = Field(5, ge=1, le=8)
    has_ligand: bool = Field(True, description='Prefer structures containing bound small-molecule ligands.')


class InspectPDB(StrictModel):
    pdb_id: str = Field(pattern=r'^[A-Za-z0-9]{4}$', description='4-character RCSB/PDBe ID, e.g. 7RPZ or 6JX0.')


class PreparePocket(StrictModel):
    pdb_id: str | None = Field(None, pattern=r'^[A-Za-z0-9]{4}$', description='4-character PDB ID (recommended for co-crystal pockets, e.g. 7RPZ).')
    uniprot_id: str | None = Field(None, pattern=r'^[A-Za-z0-9]{6,10}(?:-\d{1,3})?$', description='Optional UniProt ID for AlphaFold DB apo structure when no crystal PDB exists; requires site_residues or center.')
    lig_resname: str | None = Field(None, max_length=120, description='Optional bound ligand 3-letter CCD code (e.g. 6IC) OR drug name (e.g. MRTX1133); omit to auto-select the largest non-cofactor ligand.')
    lig_chain: str | None = Field(None, pattern=r'^[A-Za-z0-9]$', description='Optional single-character PDB chain ID.')
    lig_resseq: str | None = Field(None, max_length=10, description='Optional ligand residue sequence number.')
    site_residues: list[str] = Field(default_factory=list, max_length=32, description='Optional pocket-defining residues (e.g. ["A:12","A:61","A:68","A:95"]) for apo crystal or AlphaFold structures.')
    center: list[float] | None = Field(None, min_length=3, max_length=3, description='Optional explicit [x, y, z] binding-site center in Angstroms.')
    box_size: float = Field(20.0, ge=8.0, le=40.0)
    cutoff: float = Field(10.0, ge=6.0, le=16.0)

    @field_validator('center')
    @classmethod
    def finite_center(cls, values):
        if values is not None and any(not math.isfinite(float(v)) for v in values):
            raise ValueError('center 必须是 3 个有限数值')
        return values

    @model_validator(mode='after')
    def valid_source(self):
        if not self.pdb_id and not self.uniprot_id:
            raise ValueError('prepare_pocket 必须提供 pdb_id 或 uniprot_id')
        if self.uniprot_id and not self.pdb_id and not self.site_residues and self.center is None:
            raise ValueError('AlphaFold 预测结构没有共晶配体，必须提供 site_residues 或 center 坐标')
        return self


class ListPockets(StrictModel):
    pass


class ListJobs(StrictModel):
    limit: int = Field(16, ge=1, le=32)


class ReadArtifact(StrictModel):
    kind: Literal['job', 'admet', 'boltz2']
    id: str = Field(pattern=r'^[a-f0-9]{12}$', description='12-hex job_id, prediction_id, or validation_id.')
    offset: int = Field(0, ge=0, le=512)
    limit: int = Field(12, ge=1, le=24)


class GetCapabilities(StrictModel):
    pass


class LookupCompound(StrictModel):
    query: str = Field(min_length=2, max_length=160, description='Drug or compound name, code, PubChem CID, or ChEMBL ID (e.g. "MRTX1133", "Osimertinib", "Sotorasib", "CHEMBL3353410").')
    include_bioactivity: bool = Field(False, description='Also fetch known ChEMBL target IC50/Ki/Kd records when useful for baseline context.')


class LookupAlphaFold(StrictModel):
    uniprot_id: str = Field(pattern=r'^[A-Za-z0-9]{6,10}(?:-\d{1,3})?$', description='UniProt accession, e.g. P01116.')


class AnalyzeMolecules(StrictModel):
    smiles: list[str] = Field(min_length=1, max_length=32, description='1–32 SMILES strings to analyze with RDKit (descriptors, scaffolds, Ro5, structural alerts, Tanimoto, SMARTS).')
    reference_smiles: str | None = Field(None, max_length=2000, description='Optional reference SMILES for Morgan Tanimoto similarity.')
    smarts_queries: list[str] = Field(default_factory=list, max_length=8, description='Optional SMARTS patterns to test against each molecule.')


class DockCandidates(StrictModel):
    pocket_id: str = Field(pattern=r'^[a-f0-9]{12}$', description='Owned prepared pocket_id.')
    job_ids: list[str] = Field(default_factory=list, max_length=4, description='Owned completed CAGenMol job IDs whose candidates should be docked.')
    smiles: list[str] = Field(default_factory=list, max_length=12, description='Optional reference/co-crystal SMILES to dock for baseline comparison.')
    mode: Literal['fast', 'full'] = Field('fast', description='fast = QuickVina 2 (~1-2s/mol); full = QVina + Smina/Vinardo + GNINA CNN consensus.')
    max_candidates: int = Field(12, ge=1, le=16)

    @field_validator('job_ids')
    @classmethod
    def jobs(cls, values):
        return InspectCandidates.identifiers(values)

    @model_validator(mode='after')
    def nonempty(self):
        if not self.job_ids and not self.smiles:
            raise ValueError('dock_candidates 需要至少提供 job_ids 或 smiles')
        return self


class CompareSelectivity(StrictModel):
    primary_pocket_id: str = Field(pattern=r'^[a-f0-9]{12}$', description='Owned primary target pocket_id (e.g. mutant KRAS G12D 7RPZ or EGFR T790M 6JX0).')
    offtarget_pocket_id: str = Field(pattern=r'^[a-f0-9]{12}$', description='Owned off-target / wild-type pocket_id (e.g. KRAS WT 4OBE or EGFR WT 1M17).')
    job_ids: list[str] = Field(default_factory=list, max_length=4, description='Optional owned CAGenMol job_ids.')
    smiles: list[str] = Field(default_factory=list, max_length=8, description='Optional explicit reference/candidate SMILES (max 8).')
    mode: Literal['fast', 'full'] = Field('fast')
    max_candidates: int = Field(6, ge=1, le=8)

    @field_validator('job_ids')
    @classmethod
    def valid_jobs(cls, values):
        return InspectCandidates.identifiers(values)

    @model_validator(mode='after')
    def nonempty_and_distinct(self):
        if self.primary_pocket_id == self.offtarget_pocket_id:
            raise ValueError('primary_pocket_id 与 offtarget_pocket_id 不能相同')
        if not self.job_ids and not self.smiles:
            raise ValueError('compare_selectivity 需要至少提供 job_ids 或 smiles')
        return self


class AssessSynthesizability(StrictModel):
    smiles: list[str] = Field(default_factory=list, max_length=12, description='1–12 SMILES strings to evaluate via RDKit BRICS retrosynthetic disconnections and synthetic complexity.')
    job_ids: list[str] = Field(default_factory=list, max_length=4, description='Optional owned CAGenMol job_ids.')
    check_vendors: bool = Field(True, description='When web access is enabled, check whether disconnected BRICS building blocks are indexed with commercial vendors in PubChem.')

    @field_validator('job_ids')
    @classmethod
    def valid_jobs(cls, values):
        return InspectCandidates.identifiers(values)

    @model_validator(mode='after')
    def nonempty(self):
        if not self.job_ids and not self.smiles:
            raise ValueError('assess_synthesizability 需要至少提供 smiles 或 job_ids')
        return self


class BoltzCandidate(StrictModel):
    """A candidate must retain its generating job and rank for auditability."""
    smiles: str = Field(min_length=2, max_length=2000)
    source_job_id: str = Field(pattern=r'^[a-f0-9]{12}$')
    source_rank: int = Field(ge=1, le=256)


class InspectBindingTarget(StrictModel):
    pocket_id: str = Field(pattern=r'^[a-f0-9]{12}$')


class Boltz2Validation(StrictModel):
    pocket_id: str = Field(pattern=r'^[a-f0-9]{12}$')
    candidates: list[BoltzCandidate] = Field(min_length=1, max_length=8)
    use_msa_server: bool = Field(False, description='Use Boltz/ColabFold MSA service; false uses explicit single-sequence mode.')
    timeout_s: int = Field(840, ge=60, le=840, description='Total batch wall-time budget, not per ligand.')
    protein_chains: list[str] = Field(default_factory=list, max_length=8, description='Optional explicit original PDB chain IDs from inspect_binding_target. Empty models all observed chains. A subset must retain all pocket-contact chains and changes the biological context.')

    @field_validator('protein_chains')
    @classmethod
    def chain_ids(cls, values):
        if any(not re.fullmatch(r'[A-Za-z0-9 ]', v) for v in values):
            raise ValueError('PDB chain IDs must be single characters')
        return list(dict.fromkeys(values))


class Search(StrictModel):
    query: str = Field(min_length=2, max_length=300, description='Scientific search terms, preferably English names or gene symbols.')
    scope: Literal['all', 'proteins', 'literature', 'structures'] = 'all'
    limit: int = Field(4, ge=1, le=5)
    organism_id: int | None = Field(9606, ge=1, le=100000000, description='UniProt taxonomy ID; 9606 is human; null searches all organisms.')


class SearchLiterature(StrictModel):
    query: str = Field(min_length=2, max_length=300, description='English literature query, e.g. "KRAS G12D inhibitor SAR" or "pancreatic cancer novel target small molecule".')
    year_from: int | None = Field(None, ge=1980, le=2030, description='Optional start publication year (e.g. 2024 for latest literature).')
    year_to: int | None = Field(None, ge=1980, le=2030, description='Optional end publication year.')
    sort: Literal['date', 'relevance'] = Field('date', description='Sort by newest publication date (default) or relevance.')
    open_access_only: bool = Field(False, description='Set true to return only Open-Access PMC articles whose full text & SAR tables can be read via read_paper_fulltext.')
    limit: int = Field(6, ge=1, le=10)


class ReadPaperFulltext(StrictModel):
    pmcid: str = Field(pattern=r'^(?:PMC)?\d{1,10}$', description='Open-Access PMC identifier (e.g. PMC13897395) returned by search_literature.')
    section_query: str | None = Field(None, max_length=200, description='Optional keywords to prioritize matching sections/tables, e.g. "SAR IC50 binding Asp12".')
    max_chars: int = Field(14000, ge=3000, le=18000)


class SearchDiseaseTargets(StrictModel):
    query: str = Field(min_length=2, max_length=200, description='English disease name (when kind=disease, e.g. "pancreatic ductal adenocarcinoma") or gene symbol (when kind=target, e.g. "KRAS", "WRN", "PRMT5").')
    kind: Literal['disease', 'target'] = 'disease'
    limit: int = Field(8, ge=1, le=12)


class SearchClinicalTrials(StrictModel):
    query: str = Field(min_length=2, max_length=240, description='Target, drug name, or mechanism query, e.g. "KRAS G12D" or "PRMT5 MTA-cooperative".')
    condition: str | None = Field(None, max_length=160, description='Optional disease/indication filter, e.g. "pancreatic cancer".')
    phase: Literal['EARLY_PHASE1', 'PHASE1', 'PHASE2', 'PHASE3', 'PHASE4'] | None = None
    recruiting_only: bool = Field(False, description='Filter to active/recruiting trials only.')
    limit: int = Field(6, ge=1, le=10)


class CheckPriorArt(StrictModel):
    smiles: str = Field(min_length=2, max_length=2000, description='SMILES string to screen against PubChem 2D similarity and PatentID prior-art filings.')
    threshold: int = Field(85, ge=75, le=100, description='PubChem 2D Tanimoto similarity threshold (%) for prior-art analog screening (default 85).')
    max_hits: int = Field(5, ge=1, le=8)

    @field_validator('smiles')
    @classmethod
    def valid_smi(cls, value):
        from .studio_chem import canonical
        return canonical(value)


class ReadSource(StrictModel):
    source: Literal['uniprot', 'pubmed', 'pmc', 'pdb']
    id: str = Field(min_length=1, max_length=24, pattern=r'^[A-Za-z0-9-]+$')


class ReadDocument(StrictModel):
    document_id: str = Field(pattern=r'^[a-f0-9]{12}$')
    query: str = Field('', max_length=200, description='Optional exact keywords to locate relevant pages/sections; empty reads consecutive sections.')
    page_start: int = Field(1, ge=1, le=150, description='PDF page or Word/text extraction section, starting at 1. Non-PDF sections are not original page numbers.')
    max_pages: int = Field(3, ge=1, le=4)


class RenderMolecules(StrictModel):
    smiles: list[str] = Field(min_length=1, max_length=16, description='1–16 SMILES strings to draw locally with RDKit as a single crisp 2D figure or aligned SAR grid.')
    labels: list[str] | None = Field(None, max_length=16, description='Optional display names matching each SMILES (e.g. ["Daraxonrasib", "Zoldonrasib", "MRTX1133"]).')
    legends: list[str] | None = Field(None, max_length=16, description='Optional second-line annotation per molecule (defaults to MW, logP, QED, SA).')
    highlight_smarts: str | None = Field(None, max_length=160, description='Optional substructure SMARTS to highlight in teal across the rendered molecules.')
    align_to_smarts: str | None = Field(None, max_length=160, description='Optional common core SMARTS/SMILES to 2D-align every molecule.')
    title: str | None = Field(None, max_length=120, description='Optional figure title banner.')
    cols: int = Field(3, ge=1, le=4, description='Columns per row in the grid (default 3).')
    format: Literal['png', 'svg'] = Field('png', description='Output image format (png recommended for inline viewing & PDF embedding).')


class PlotProperties(StrictModel):
    kind: Literal['scatter', 'bar', 'histogram', 'pareto', 'radar'] = Field(..., description='Chart type: scatter, bar, histogram, pareto (highlights non-dominated front), or radar.')
    title: str = Field(min_length=2, max_length=120)
    points: list[dict[str, object]] | None = Field(None, max_length=400, description='Explicit rows of numeric properties + label, e.g. [{"label":"Lead-1","qvina":-11.2,"qed":0.77,"sa":2.08}].')
    job_ids: list[str] | None = Field(None, max_length=6, description='Optional owned job IDs to pull candidate properties & docking scores from automatically.')
    x_field: str | None = Field(None, max_length=60)
    y_field: str | None = Field(None, max_length=60)
    color_field: str | None = Field(None, max_length=60)
    label_field: str = Field('label', max_length=60)
    x_label: str | None = Field(None, max_length=80)
    y_label: str | None = Field(None, max_length=80)
    radar_fields: list[str] | None = Field(None, max_length=8, description='Numeric columns for radar chart (3–8 fields).')
    higher_x_better: bool = False
    higher_y_better: bool = True
    format: Literal['png', 'svg'] = 'png'


class ExportDeliverable(StrictModel):
    kind: Literal['md', 'html', 'pdf', 'csv', 'tsv', 'json', 'sdf', 'smi', 'pymol'] = Field(..., description='Deliverable format: md, html, pdf, csv, tsv, json, sdf (3D conformers), smi, or pymol (.pml).')
    filename: str = Field(min_length=1, max_length=80, description='Output filename, e.g. "kras_g12d_report.pdf" or "leads_3d.sdf".')
    title: str | None = Field(None, max_length=140)
    content: str | None = Field(None, max_length=120000, description='Markdown/text/PyMOL body for md, html, pdf, pymol, or smi.')
    rows: list[dict[str, object]] | None = Field(None, max_length=2000, description='Tabular rows for csv, tsv, or json.')
    smiles: list[str] | None = Field(None, max_length=500, description='SMILES list for 3D sdf or smi export.')
    labels: list[str] | None = Field(None, max_length=500, description='Compound names matching smiles.')
    properties: list[dict[str, object]] | None = Field(None, max_length=500, description='Optional per-molecule SD tags for sdf export.')
    embed_artifact_ids: list[str] | None = Field(None, max_length=8, description='Optional PNG artifact IDs from render_molecules/plot_properties to embed into pdf/html/md reports.')


class ImportMolecules(StrictModel):
    document_id: str = Field(pattern=r'^[a-f0-9]{12}$', description='Attached SDF, MOL, SMI, CSV, or TSV document ID.')
    limit: int = Field(32, ge=1, le=64)


class PythonCode(StrictModel):
    code: str = Field(min_length=1, max_length=12000, description='Python standard library only. Read optional JSON at /input/data.json; print results. No network, filesystem writes, subprocesses, pip, GPU, NumPy or RDKit.')
    data_json: str = Field('null', max_length=24000, description='Optional JSON input copied into this execution only. No server paths or other user files.')

    @field_validator('data_json')
    @classmethod
    def valid_json(cls, value):
        try:
            data = json.loads(value, parse_constant=lambda _: (_ for _ in ()).throw(ValueError('Non-finite JSON number')))
            json.dumps(data, allow_nan=False)
        except (ValueError, RecursionError):
            raise ValueError('data_json must contain bounded valid JSON') from None
        return value


SPECS = {
    'ask_clarification': (AskClarification, '仅在用户真实需求存在无法合理默认推断的歧义（或需要用户私有结构文件）时提出一个简短问题并等待。不要把联网查 PDB、查化合物 SMILES 或准备蛋白口袋推给用户——请直接调用 search_pdb / lookup_compound / prepare_pocket 自行完成！'),
    'update_plan': (UpdatePlan, '创建或更新可持久化的执行计划：明确目标、步骤、硬性分子条件及目标数量。多步骤任务和所有分子生成/编辑前必须规划；不要求用户批准日常步骤。本轮硬条件不能自行放宽，用户补充要求后可更新。'),
    'search_pdb': (SearchPDB, '联网检索 RCSB PDB 与 PDBe 共晶/冷冻电镜蛋白结构，自动返回分辨率、蛋白链与结合配体列表（含 3 字母 CCD 编号、药物化学名、是否内源辅因子及 SMILES）。用于自主选择最佳靶点共晶结构（如 KRAS G12D -> 7RPZ）。'),
    'inspect_pdb': (InspectPDB, '检查指定 4 位 PDB ID 的详细结构信息、分辨率、链与全部结合小分子配体（含 3 字母 CCD 编号、非辅因子推荐配体与 SMILES），便于精准调用 prepare_pocket。'),
    'prepare_pocket': (PreparePocket, '自主从 PDBe/RCSB/AlphaFold DB 下载 3D 蛋白结构、自动解析共晶配体（支持直接传 3 字母 CCD 如 6IC 或药物名如 MRTX1133，自动避开 GDP/ATP 等辅因子；apo/AlphaFold 可用 site_residues 或 center 定义位点）、切分口袋并完成 DrugCLIP 编码，返回立即可用的 pocket_id 与共晶配体 SMILES。无需让用户在网页手动准备口袋！'),
    'list_pockets': (ListPockets, '列出当前工作区已准备好、可直接复用的全部 3D 蛋白口袋（含 pocket_id、PDB 编号、配体名称与 SMILES）。'),
    'list_jobs': (ListJobs, '列出当前工作区已运行的历史 CAGenMol 生成/编辑任务及候选数，便于跨轮次或上下文压缩后恢复证据。'),
    'read_artifact': (ReadArtifact, '分页读取已保存的 job / admet / boltz2 完整产物切片，避免上下文压缩丢失候选细节。'),
    'get_capabilities': (GetCapabilities, '查看当前服务器的实时 GPU/磁盘容量、DrugCLIP/ADMET-AI/Boltz-2/对接可用性及已准备口袋清单。'),
    'lookup_compound': (LookupCompound, '联网查询 PubChem 与 ChEMBL，将药物通用名/研发代号/CID/ChEMBL ID（如 MRTX1133、Osimertinib、Sotorasib）解析为精确规范 SMILES、RDKit 描述符、结构警报提示（如共价弹头）及可选靶点活性数据。'),
    'lookup_alphafold': (LookupAlphaFold, '查询 AlphaFold DB 中指定 UniProt 编号的预测蛋白结构可用性、pLDDT 与序列长度（当靶点缺乏共晶 PDB 时使用）。'),
    'analyze_molecules': (AnalyzeMolecules, '本地高速 RDKit 药物化学分析：计算 1–32 条 SMILES 的五维描述符、TPSA、HBD/HBA、旋转键、Fsp3、Ro5 违规、Bemis-Murcko 骨架、结构警报、与参考分子的 Tanimoto 相似度及 SMARTS 匹配。'),
    'inspect_candidates': (InspectCandidates, '对已完成且属于当前账户的来源任务，按当前计划筛选全部候选，去重、排序并导出通过结果及失败缺口。没有来源任务时先 run_cagenmol；母体 ADMET 预测不创建生成任务。'),
    'review_progress': (ReviewProgress, '仅在已有候选评估且目标未达标时，依据失败条件选择继续生成、性质编辑、核心保护编辑、骨架跃迁、局部 mask、口袋优化或停止。首批生成或修改母体无需复盘。'),
    'compile_control_state': (CompileControlState, '编译当前存档的 CAGenesis 控制状态：基于通过/失败候选的统计对比计算 SCT 五维 Fourier 引导坐标（logP/MW/QED/SA/MR），并结合原生置信度 c(x) 与局域 Ridge+Tanimoto-kNN 代理输出双队列分诊清单（Q_ADMET 与 Q_3D）。'),
    'predict_admet': (ADMETPrediction, '批量运行 ADMET-AI，返回有单位、模型版本及来源的原始预测（hERG/AMES/DILI、溶解度、渗透、代谢/CYP等）。先测母体或按 Q_ADMET 队列批量预测；不能用 QED 代替 ADMET。'),
    'dock_candidates': (DockCandidates, '对已准备口袋中的来源任务候选或共晶参考配体执行独立 QuickVina 2（fast）或 QVina+Smina+GNINA 共识（full）分子对接，返回结合自由能（kcal/mol）、氢键数与参考对比，不消耗完整演化轮次。'),
    'compare_selectivity': (CompareSelectivity, '双口袋选择性对比面板：将同一批候选或参照药平行对接到主靶点口袋（如 KRAS G12D / EGFR T790M）与对照/脱靶口袋（如野生型 WT），计算 ΔΔG_QVina、差异接触残基并提供双侧 3D 结合视图。'),
    'assess_synthesizability': (AssessSynthesizability, '评估候选分子的合成可行性与逆合成拆解：基于 RDKit BRICS 逆合成断键、手性中心/桥环/螺环/大环复杂度诊断，并在联网模式下核查拆解砌块在 PubChem 的商业可获得性。'),
    'inspect_edit_sites': (InspectEditSites, '读取起始分子的 SAFE token 位置、Murcko 核心标记（is_core）、警报标记（is_alert）与指纹。推荐优先使用 run_cagenmol(task=cp_llr_edit) 自动执行 Pure LLR 单前向定位+核心保护编辑。'),
    'run_cagenmol': (TaskRequest, '运行真实冻结 80M CAGenMol-2 的十类白盒任务：de_novo、property（5D Fourier 引导）、predict（P4 性质+置信度读出）、pocket（P1 3D 口袋）、joint、cp_llr_edit（单前向 Pure LLR + 硬核心保护 CP-MIC）、scaffold_hop（3D 生物电子等排骨架跃迁）、edit（AdaFO-S）、adafo（口袋对接演化）与 mask_edit。若起始/目标结构有意保留共价弹头（如丙烯酰胺）导致默认结构过滤拦截，可设 filter=false。'),
    'inspect_binding_target': (InspectBindingTarget, '检查已准备口袋的蛋白链、观察到的残基数及口袋接触链，便于准确配置 Boltz-2 验证范围。'),
    'run_boltz2_validation': (Boltz2Validation, '使用已准备的蛋白口袋和带来源标记的候选运行 Boltz-2 协同折叠与亲和力验证（每次最多 8 个、配体 ≤56 重原子）。只能在候选通过结构/ADMET 验证后使用；结果均为计算代理。'),
    'search_web': (Search, '联网检索 UniProt 蛋白/靶点、文献与 RCSB/PDBe 结构（scope=all/proteins/literature/structures），返回来源链接和摘要。'),
    'read_research_source': (ReadSource, '根据已知 UniProt / PMID / PMCID / PDB 编号读取蛋白注释、文献摘要或晶体结构详情。'),
    'search_literature': (SearchLiterature, '按年份与最新日期检索 NCBI PubMed / Open-Access PMC 前沿生物医学与药物化学文献，返回精确发表日期、PMID/PMCID、摘要与全文可用性（追最新靶点、新药机制与 SAR 首选）。'),
    'read_paper_fulltext': (ReadPaperFulltext, '读取 Open-Access PMC 论文的完整结构化正文与 Markdown 格式 SAR/数据表格，并自动提取文中提到的 PDB ID、NCT 临床试验号与 ChEMBL 编号。'),
    'search_disease_targets': (SearchDiseaseTargets, '查询 Open Targets Platform v4：按疾病检索遗传/临床证据排序的前沿与高可成药靶点（kind=disease），或按靶点查询小分子成药性、高质量化学探针与在研临床药物（kind=target）。'),
    'search_clinical_trials': (SearchClinicalTrials, '检索 ClinicalTrials.gov v2 最新临床管线（按最近更新排序），返回 NCT 编号、分期（Phase I–IV）、招募状态、申办方与在研药物名称/代号。'),
    'check_prior_art': (CheckPriorArt, '基于 PubChem 2D 相似性与 PatentID 专利交叉索引，对参考药或新生成/骨架跃迁候选进行初步新颖性与在先专利（Prior-Art）筛查，返回最近似公开化合物的 RDKit Tanimoto 相似度与关联专利号（WO/US/EP/CN）。'),
    'read_document': (ReadDocument, '读取附加的 PDF、Word、化学数据（SDF/MOL/SMI）或文本文件，按关键词或页/段检索。'),
    'import_molecules': (ImportMolecules, '从附加的 SDF、MOL、SMI、CSV 或 TSV 文件直接解析并验证分子集合，返回规范 SMILES、立体化学、RDKit 描述符与原始属性列。'),
    'render_molecules': (RenderMolecules, '使用本地 RDKit 绘制 1–16 个分子的高清 2D 化学结构图或对齐的 SAR 对比网格（支持高亮指定 SMARTS 子结构、2D 核心对齐与自定义图例），自动在界面内嵌展示并支持下载 PNG/SVG。任何时候用户想看化学结构，必须调用本工具，严禁贴外部 PubChem/RCSB 图片链接！'),
    'plot_properties': (PlotProperties, '使用本地 Matplotlib 生成科研级图表（scatter 散点、pareto 帕累托前沿、bar 柱状对比、histogram 分布、radar 多维雷达图），自动在界面内嵌展示并支持下载 PNG/SVG。'),
    'export_deliverable': (ExportDeliverable, '生成可供用户一键下载的正式科研交付文件：Markdown / HTML / PDF 报告（可内嵌已生成的结构图与图表）、CSV/TSV 表格、JSON、3D SDF 分子库、SMILES 列表或 PyMOL 脚本。'),
    'execute_python': (PythonCode, '在无网络、只读、无子进程的隔离环境执行简单 Python 标准库数值计算（8 秒 CPU，无 RDKit/NumPy；分子计算请改用 analyze_molecules，画图用 render_molecules / plot_properties）。'),
}


def schemas(allow_web: bool = True, allow_code: bool = True):
    return [
        dict(type='function', function=dict(name=name, description=description, parameters=model.model_json_schema()))
        for name, (model, description) in SPECS.items()
        if (name != 'execute_python' or agent_sandbox.ready())
        and (allow_web or name not in WEB_TOOLS)
        and (allow_code or name != 'execute_python')
        and (name != 'predict_admet' or agent_admet.ready())
        and (name != 'run_boltz2_validation' or boltz2.enabled())
    ]


def validate(name, arguments):
    if name not in SPECS:
        raise ValueError('未知工具')
    if len(arguments) > 48000:
        raise ValueError('工具参数过大')
    return SPECS[name][0].model_validate_json(arguments)


def validation_feedback(error):
    """Give the model actionable schema locations without echoing payloads."""
    details = []
    for item in error.errors(include_input=False, include_context=False, include_url=False)[:8]:
        location = '.'.join(str(part) for part in item['loc'])[:160] or 'arguments'
        details.append(f"{location}: {item['msg'][:300]}")
    return '; '.join(details)[:1500]


async def execute(name, args, attached_ids):
    if name == 'read_document':
        if args.document_id not in attached_ids:
            raise ValueError('请先将此文档附加到当前对话')
        await asyncio.to_thread(auth.consume, visitors.owner(), 'agent_tools')
        return await asyncio.to_thread(agent_documents.read, args.document_id, args.query, args.page_start, args.max_pages)
    if name == 'import_molecules':
        if args.document_id not in attached_ids:
            raise ValueError('请先将此分子文件附加到当前对话')
        await asyncio.to_thread(auth.consume, visitors.owner(), 'agent_tools')
        return await asyncio.to_thread(agent_documents.import_molecules, args.document_id, limit=args.limit)
    if name == 'render_molecules':
        await asyncio.to_thread(auth.consume, visitors.owner(), 'agent_tools')
        d = args.model_dump()
        d['fmt'] = d.pop('format')
        return await asyncio.to_thread(agent_artifacts.render_molecules, **d)
    if name == 'plot_properties':
        await asyncio.to_thread(auth.consume, visitors.owner(), 'agent_tools')
        d = args.model_dump()
        d['fmt'] = d.pop('format')
        return await asyncio.to_thread(agent_artifacts.plot_properties, **d)
    if name == 'export_deliverable':
        await asyncio.to_thread(auth.consume, visitors.owner(), 'agent_tools')
        return await asyncio.to_thread(agent_artifacts.export_deliverable, **args.model_dump())
    if name == 'list_pockets':
        return await asyncio.to_thread(agent_chem_tools.list_owned_pockets)
    if name == 'list_jobs':
        return await asyncio.to_thread(agent_chem_tools.list_owned_jobs, args.limit)
    if name == 'read_artifact':
        return await asyncio.to_thread(agent_chem_tools.read_artifact, kind=args.kind, ident=args.id, offset=args.offset, limit=args.limit)
    if name == 'get_capabilities':
        return await asyncio.to_thread(agent_chem_tools.get_capabilities)
    if name == 'analyze_molecules':
        return await asyncio.to_thread(
            agent_chem_tools.analyze_molecules,
            smiles=args.smiles,
            reference_smiles=args.reference_smiles,
            smarts_queries=args.smarts_queries,
        )
    if name == 'run_boltz2_validation':
        # Boltz-2 already charges the 'jobs' quota in studio_agent.py; do not double-debit agent_tools.
        try:
            return await cancellable(
                run_boltz2_validation,
                pocket_id=args.pocket_id,
                candidates=[item.model_dump() for item in args.candidates],
                owner=visitors.owner(),
                use_msa_server=args.use_msa_server,
                timeout_s=args.timeout_s,
                protein_chains=args.protein_chains,
            )
        except boltz2.Boltz2ResourceError as exc:
            return dict(
                status='unavailable',
                tool='boltz-2',
                resource_unavailable=True,
                reason=str(exc)[:1500],
                results=[],
            )
    await asyncio.to_thread(auth.consume, visitors.owner(), 'agent_tools')
    if name == 'search_web':
        return await agent_research.search(**args.model_dump())
    if name == 'read_research_source':
        return await agent_research.read(args.source, args.id)
    if name == 'search_literature':
        return await agent_frontier_research.search_literature(**args.model_dump())
    if name == 'read_paper_fulltext':
        return await agent_frontier_research.read_paper_fulltext(**args.model_dump())
    if name == 'search_disease_targets':
        return await agent_frontier_research.search_disease_targets(**args.model_dump())
    if name == 'search_clinical_trials':
        return await agent_frontier_research.search_clinical_trials(**args.model_dump())
    if name == 'check_prior_art':
        return await agent_frontier_research.check_prior_art(**args.model_dump())
    if name == 'search_pdb':
        return await agent_research.search_pdb(**args.model_dump())
    if name == 'inspect_pdb':
        return await agent_research.inspect_pdb(args.pdb_id)
    if name == 'lookup_compound':
        return await agent_research.lookup_compound(**args.model_dump())
    if name == 'lookup_alphafold':
        return await agent_research.lookup_alphafold(args.uniprot_id)
    if name == 'prepare_pocket':
        return await asyncio.to_thread(agent_chem_tools.prepare_pocket, **args.model_dump())
    if name == 'dock_candidates':
        return await cancellable(agent_chem_tools.dock_candidates, **args.model_dump())
    if name == 'compare_selectivity':
        return await cancellable(agent_chem_tools.compare_selectivity, **args.model_dump())
    if name == 'assess_synthesizability':
        return await agent_chem_tools.assess_synthesizability(**args.model_dump())
    if name == 'execute_python':
        return await agent_sandbox.execute('python', code=args.code, data=json.loads(args.data_json))
    if name == 'inspect_binding_target':
        return await asyncio.to_thread(boltz2.inspect_target, args.pocket_id)
    if name == 'predict_admet':
        return await cancellable(agent_admet.run, job_ids=args.job_ids, smiles=args.smiles, offset=args.offset, limit=args.limit)
    if name == 'inspect_edit_sites':
        return await asyncio.to_thread(agent_mask.inspect, args.smiles)
    raise ValueError('未知工具')
