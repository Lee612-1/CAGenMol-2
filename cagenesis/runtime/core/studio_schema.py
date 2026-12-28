"""Bounded, validated protocol shared by forms and the LLM tool caller."""
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator, field_validator

Slot = Literal['logp', 'mw', 'qed', 'sa', 'mr']
Descriptor = Literal['logp','mw','qed','sa','mr','tpsa','hbd','hba','rotatable_bonds','rings','aromatic_rings','heavy_atoms','formal_charge']
Task = Literal['de_novo', 'property', 'predict', 'pocket', 'joint', 'edit', 'cp_llr_edit', 'scaffold_hop', 'adafo', 'mask_edit']
BOUNDS = {'logp': (-5, 10), 'mw': (30, 1000), 'qed': (0, 1), 'sa': (1, 10), 'mr': (5, 300)}
TASKS = [
    dict(id='de_novo', title='从零生成', en='De novo generation', description='无先导探索新分子空间，生成多样且符合药化规范的候选结构。', tag='GENERATE'),
    dict(id='property', title='性质条件生成', en='Fourier property steering', description='通过 5D 连续 Fourier 属性槽（P2）精准引导生成目标性质分子。', tag='STEER'),
    dict(id='predict', title='性质与置信度预测', en='Heteroscedastic readout (P4)', description='单次前向预测五维描述符、标准差 σ 与校准置信度 c(x)，支持已知槽推断。', tag='MEASURE'),
    dict(id='pocket', title='三维口袋生成', en='3D pocket conditioning (P1)', description='联合蛋白 3D 结合口袋编码（DrugCLIP）直接生成空间互补配体。', tag='POCKET'),
    dict(id='joint', title='口袋+性质联合生成', en='Joint pocket + property design', description='在同一冻结模型中同时激活 3D 口袋（P1）与 5D 连续属性前缀（P2）。', tag='JOINT'),
    dict(id='cp_llr_edit', title='核心保护 Pure LLR 编辑', en='Core-projected Pure LLR (CP-MIC)', description='单前向对比显著性（Pure LLR）自动定位待改位点，硬保护 Bemis–Murcko 或 SMARTS 核心骨架。', tag='CP-MIC'),
    dict(id='scaffold_hop', title='3D 骨架跃迁', en='Bioisosteric scaffold hopping', description='互补骨架掩码（保留外围药效团）生成新颖生物电子等排核心，可选 3D 口袋对齐。', tag='HOP'),
    dict(id='edit', title='定向性质编辑 (AdaFO-S)', en='AdaFO-S saliency editing', description='多轮显著性引导局部片段重写，在保持相似度的同时将目标性质推向设定值。', tag='REFINE'),
    dict(id='adafo', title='口袋演化优化 (AdaFO)', en='AdaFO pocket optimization', description='结合置信度解掩码与多轮对接反馈（Pareto 选择）实现无梯度 3D 先导优化。', tag='OPTIMIZE'),
]

class StrictModel(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)

class NumericRange(StrictModel):
    lo: float | None = None
    hi: float | None = None
    lo_exclusive: bool = Field(False, description='True for strictly greater than lo; false includes the bound.')
    hi_exclusive: bool = Field(False, description='True for strictly less than hi; false includes the bound.')

    @model_validator(mode='after')
    def valid(self):
        if self.lo is None and self.hi is None: raise ValueError('范围至少需要一个边界')
        if self.lo is not None and self.hi is not None and self.lo > self.hi: raise ValueError('范围需要 lo <= hi')
        if (self.lo_exclusive and self.lo is None) or (self.hi_exclusive and self.hi is None): raise ValueError('严格范围必须提供对应边界')
        if self.lo == self.hi and (self.lo_exclusive or self.hi_exclusive): raise ValueError('严格范围不能为空')
        return self

    def contains(self, value):
        return not ((self.lo is not None and (value < self.lo or (self.lo_exclusive and value == self.lo))) or
                    (self.hi is not None and (value > self.hi or (self.hi_exclusive and value == self.hi))))

class BindingConstraints(StrictModel):
    pocket_id: str = Field(pattern=r'^[a-f0-9]{12}$')
    affinity_pred_value: NumericRange | None = Field(None, description='Boltz log10(IC50 in micromolar); smaller predicts stronger binding. Not experimental activity.')
    affinity_probability_binary: NumericRange | None = Field(None, description='Boltz binder/decoy prediction, bounded 0–1; not a calibrated biological success probability.')
    use_msa_server: bool = False
    protein_chains: list[str] = Field(default_factory=list, max_length=8, description='Exact target scope; [] means all prepared observed chains. Changing chains changes the goal evidence.')

    @field_validator('protein_chains')
    @classmethod
    def chain_ids(cls, values):
        import re
        if any(not re.fullmatch(r'[A-Za-z0-9 ]', v) for v in values):
            raise ValueError('蛋白链 ID 必须是单字符')
        return sorted(set(values))

    @model_validator(mode='after')
    def required_bound(self):
        if self.affinity_pred_value is None and self.affinity_probability_binary is None:
            raise ValueError('结合目标至少需要一个明确预测阈值')
        if self.affinity_probability_binary and any(v is not None and not 0 <= v <= 1
                for v in (self.affinity_probability_binary.lo, self.affinity_probability_binary.hi)):
            raise ValueError('结合概率边界应在 0–1 之间')
        return self


class MolecularConstraints(StrictModel):
    allowed_elements: list[str] = Field(default_factory=list, max_length=20, description='Allowed heavy elements only; [] means unrestricted. H is always excluded from the check. C/N/O whitelist does NOT require all three to be present.')
    required_elements: list[str] = Field(default_factory=list, max_length=20, description='Every listed heavy element must be present; use only if user explicitly requires presence.')
    forbidden_elements: list[str] = Field(default_factory=list, max_length=20)
    property_ranges: dict[Descriptor, NumericRange] = Field(default_factory=dict, description='Hard RDKit bounds: five model descriptors plus TPSA, HBD/HBA, rotatable bonds, rings/aromatic rings, heavy atoms, formal charge. Independent of model predictions.')
    admet_ranges: dict[str, NumericRange] = Field(default_factory=dict, max_length=12, description='Hard ADMET-AI predicted endpoint bounds, e.g. hERG hi=0.5 (probability), Solubility_AqSolDB lo=-5 (log mol/L). Missing predictions never pass. These are model-based criteria, not experimental safety.')
    binding: BindingConstraints | None = Field(None, description='Optional explicit Boltz target and predicted bounds. Chemical/ADMET eligibility alone cannot satisfy a binding goal; missing or failed binding predictions remain incomplete.')

    @field_validator('admet_ranges')
    @classmethod
    def admet_endpoints(cls, values):
        from .admet_endpoints import ENDPOINTS
        if any(key not in ENDPOINTS for key in values): raise ValueError('不支持的 ADMET 终点，请使用已提供的标准字段名称')
        for key, bound in values.items():
            if ENDPOINTS[key]['task_type'] == 'classification' and any(v is not None and not 0 <= v <= 1 for v in (bound.lo, bound.hi)):
                raise ValueError('ADMET 分类概率边界应在 0–1 之间')
        return values

    required_smarts: list[str] = Field(default_factory=list, max_length=4, description='Each SMARTS substructure must match.')
    forbidden_smarts: list[str] = Field(default_factory=list, max_length=4, description='No listed SMARTS may match.')
    reference_smiles: str | None = Field(None, max_length=2000)
    min_similarity: float | None = Field(None, ge=0, le=1)
    max_similarity: float | None = Field(None, ge=0, le=1, description='Optional upper Tanimoto similarity bound vs reference_smiles (e.g. 0.40 for scaffold hopping).')
    exclude_reference: bool = Field(False, description='Require a genuinely different canonical SMILES from reference_smiles for an editing goal.')
    scaffold_policy: Literal['any', 'preserve', 'novel'] = Field('any', description='Scaffold requirement vs reference_smiles: preserve exact Bemis-Murcko core, require a novel ring-bearing Murcko scaffold, or any.')
    distinct_murcko: bool = Field(False, description='Portfolio-level diversity: delivered molecules must have pairwise distinct Bemis-Murcko scaffolds.')
    max_pairwise_similarity: float | None = Field(None, ge=0.1, le=1.0, description='Optional portfolio-level pairwise Morgan Tanimoto ceiling (e.g. 0.55 for diverse hit series).')

    @field_validator('allowed_elements', 'required_elements', 'forbidden_elements')
    @classmethod
    def elements(cls, values):
        from rdkit import Chem
        symbols = {Chem.GetPeriodicTable().GetElementSymbol(i) for i in range(2,119)}
        if any(v not in symbols for v in values): raise ValueError('元素必须是有效重原子符号，如 C、N、O；H 不属于重原子')
        return sorted(set(values))

    @field_validator('required_smarts', 'forbidden_smarts')
    @classmethod
    def patterns(cls, values):
        from rdkit import Chem
        for value in values:
            if not 1 <= len(value) <= 120 or '$' in value: raise ValueError('SMARTS 最多120字符，不支持递归查询')
            mol = Chem.MolFromSmarts(value)
            if mol is None or mol.GetNumAtoms() > 32: raise ValueError('SMARTS 无效或超过32个原子')
        return values

    @model_validator(mode='after')
    def consistent(self):
        required, forbidden, allowed = map(set, (self.required_elements, self.forbidden_elements, self.allowed_elements))
        if required & forbidden or (allowed and not required <= allowed): raise ValueError('元素条件相互矛盾')
        if allowed and not allowed - forbidden: raise ValueError('没有允许使用的重原子')
        if self.exclude_reference and not self.reference_smiles: raise ValueError('排除母体需要 reference_smiles')
        if (self.min_similarity is not None or self.max_similarity is not None or self.scaffold_policy != 'any') and not self.reference_smiles:
            raise ValueError('相似度或骨架策略约束需要 reference_smiles')
        if self.min_similarity is not None and self.max_similarity is not None and self.min_similarity > self.max_similarity:
            raise ValueError('min_similarity 不能大于 max_similarity')
        if self.reference_smiles:
            from .studio_chem import canonical
            self.reference_smiles = canonical(self.reference_smiles)
        return self

class ChatSteer(StrictModel):
    message: str = Field(min_length=1, max_length=8000)

class Target(StrictModel):
    mode: Literal['fixed', 'range'] = 'fixed'
    value: float | None = None
    lo: float | None = None
    hi: float | None = None

    @model_validator(mode='after')
    def valid(self):
        if self.mode == 'fixed' and self.value is None:
            raise ValueError('固定目标需要 value')
        if self.mode == 'range' and (self.lo is None or self.hi is None or self.lo > self.hi):
            raise ValueError('范围需要 lo <= hi')
        return self

class TaskRequest(StrictModel):
    task: Task
    smiles: list[str] = Field(default_factory=list, max_length=100, description='预测可提供多条 SMILES；编辑必须提供一条；AdaFO 可提供一条起始分子。')
    pocket_id: str | None = Field(None, pattern=r'^[a-f0-9]{12}$')
    properties: dict[Slot, Target] = Field(default_factory=dict)
    n: int = Field(4, ge=1, le=100, description='最多返回的候选数；预测任务返回全部输入')
    pool_size: int = Field(12, ge=1, le=256)
    seed: int = Field(42, ge=0, le=2147483647)
    temperature: float = Field(0.7, ge=0.2, le=1.5)
    cfg_scale: float = Field(1.5, ge=1, le=4)
    filter: bool = True
    docking: Literal['none', 'fast', 'full'] = 'none'
    edit_property: Slot = 'qed'
    target: float | None = None
    iterations: int = Field(3, ge=1, le=10)
    children: int = Field(4, ge=1, le=12)
    similarity: float = Field(0.2, ge=0, le=1, description='优化结果与起始分子的最小 Morgan Tanimoto 相似度')

    mask_indices: list[int] = Field(default_factory=list, max_length=192, description='mask_edit only: zero-based SAFE token positions from inspect_edit_sites.')
    mask_fingerprint: str | None = Field(None, pattern=r'^[a-f0-9]{64}$')
    preserve_smarts: list[str] = Field(default_factory=list, max_length=4)
    edit_rationale: str = Field('', max_length=500, description='Brief testable design hypothesis for this local edit; do not claim predicted improvement before measurement.')
    protect_core_mode: Literal['murcko', 'smarts', 'both', 'none'] = Field('murcko', description='cp_llr_edit only: hard core protection subspace (murcko scaffold, custom SMARTS, both, or unrestricted).')
    core_smarts: str | None = Field(None, max_length=120, description='cp_llr_edit only: optional SMARTS substructure protected when protect_core_mode is smarts or both.')
    n_windows: int = Field(4, ge=1, le=5, description='cp_llr_edit only: number of top separated Pure LLR non-core edit windows to refill.')

    @field_validator('mask_indices')
    @classmethod
    def masks(cls, values):
        if any(i < 0 for i in values) or len(set(values)) != len(values): raise ValueError('mask 索引不能为负数或重复')
        return sorted(values)

    @field_validator('preserve_smarts')
    @classmethod
    def protected(cls, values):
        return MolecularConstraints.patterns(values)

    @model_validator(mode='after')
    def valid(self):
        if self.task in ('predict', 'edit', 'mask_edit', 'cp_llr_edit', 'scaffold_hop') and not self.smiles:
            raise ValueError('此任务需要 SMILES')
        if self.task in ('edit', 'adafo', 'mask_edit', 'cp_llr_edit', 'scaffold_hop') and len(self.smiles) > 1:
            raise ValueError('局部优化只接受一条起始 SMILES')
        if self.smiles and self.task not in ('predict', 'edit', 'adafo', 'mask_edit', 'cp_llr_edit', 'scaffold_hop'):
            raise ValueError('此生成任务不使用起始分子；局部修改请使用 cp_llr_edit、scaffold_hop、edit 或 adafo')
        if self.task in ('pocket', 'joint', 'adafo') and not self.pocket_id:
            raise ValueError('请先准备蛋白口袋')
        if self.task not in ('pocket', 'joint', 'adafo', 'cp_llr_edit', 'scaffold_hop') and self.pocket_id:
            raise ValueError('此任务不使用蛋白口袋')
        if self.task in ('property', 'joint') and not self.properties:
            raise ValueError('请至少设置一个性质目标')
        if self.task in ('de_novo', 'pocket', 'edit') and self.properties:
            raise ValueError('此任务不接受 properties；定向编辑请使用 edit_property 和 target')
        if self.task == 'predict' and any(t.mode != 'fixed' for t in self.properties.values()):
            raise ValueError('预测的已知性质必须为固定值')
        if self.task == 'mask_edit':
            if not self.mask_indices or not self.mask_fingerprint or not self.edit_rationale.strip():
                raise ValueError('mask_edit 需要检查后的 mask_indices、mask_fingerprint 和修改理由')
            if self.n > self.pool_size: raise ValueError('局部 mask 返回数量不能超过尝试数量')
        elif self.mask_indices or self.mask_fingerprint or self.preserve_smarts:
            raise ValueError('mask 参数仅用于 mask_edit')
        if self.task == 'cp_llr_edit':
            if self.protect_core_mode in ('smarts', 'both') and not self.core_smarts:
                raise ValueError('选择 SMARTS 核心保护时必须提供 core_smarts')
            if self.core_smarts:
                MolecularConstraints.patterns([self.core_smarts])
        if self.task == 'edit' and self.target is None:
            raise ValueError('定向编辑需要 target')
        if self.docking != 'none' and not self.pocket_id:
            raise ValueError('对接需要蛋白口袋')
        if self.task == 'adafo' and self.docking == 'none':
            self.docking = 'fast'
        for key, t in self.properties.items():
            for v in ([t.value] if t.mode == 'fixed' else [t.lo, t.hi]):
                if not BOUNDS[key][0] <= v <= BOUNDS[key][1]:
                    raise ValueError(f'{key} 目标应在 {BOUNDS[key]} 范围内')
        if self.target is not None and not BOUNDS[self.edit_property][0] <= self.target <= BOUNDS[self.edit_property][1]:
            raise ValueError('编辑目标超出性质范围')
        if self.smiles:
            from .studio_chem import canonical
            self.smiles = [canonical(s) for s in self.smiles]
        if self.task == 'cp_llr_edit' and self.core_smarts and self.protect_core_mode in ('smarts', 'both'):
            from rdkit import Chem
            parent = Chem.MolFromSmiles(self.smiles[0])
            if not parent.HasSubstructMatch(Chem.MolFromSmarts(self.core_smarts), useChirality=True):
                raise ValueError('core_smarts 不匹配起始分子，请核对需要保护的核心子结构')
        if self.task == 'mask_edit' and self.preserve_smarts:
            # Reject impossible preservation before queue admission, quota
            # reservation or loading the generator. The worker checks again.
            from rdkit import Chem
            parent = Chem.MolFromSmiles(self.smiles[0])
            for index, pattern in enumerate(self.preserve_smarts):
                if not parent.HasSubstructMatch(Chem.MolFromSmarts(pattern), useChirality=True):
                    raise ValueError(f'preserve_smarts[{index}] 不匹配起始分子；请核对需要保留的结构')
        return self

class HistoryUpdate(StrictModel):
    title: str | None = Field(None, min_length=1, max_length=80)
    pinned: bool | None = None

    @field_validator('title')
    @classmethod
    def clean_title(cls, value):
        if value is None: return value
        value = ''.join(c for c in value if ord(c) >= 32 and ord(c) != 127).strip()
        if not value: raise ValueError('名称不能为空')
        return value

class ChatRequest(StrictModel):
    language: Literal['zh','en','ja'] = 'zh'
    session_id: str | None = Field(None, pattern=r'^[a-f0-9]{12}$')
    message: str = Field(min_length=1, max_length=8000)
    pocket_id: str | None = Field(None, pattern=r'^[a-f0-9]{12}$')
    selected_smiles: str | None = Field(None, max_length=2000)
    document_ids: list[str] = Field(default_factory=list, max_length=8)
    image_ids: list[str] = Field(default_factory=list, max_length=4)
    allow_web: bool = True
    allow_code: bool = True
    resume_only: bool = False

    @field_validator('document_ids', 'image_ids')
    @classmethod
    def document_tokens(cls, values):
        import re
        if any(not re.fullmatch('[a-f0-9]{12}', value) for value in values):
            raise ValueError('无效的附件编号')
        return list(dict.fromkeys(values))


class ChatUndo(StrictModel):
    steps: int = Field(1, ge=1, le=20)


class ChatRewind(StrictModel):
    message_id: str = Field(min_length=4, max_length=64)
    new_message: str | None = Field(None, min_length=1, max_length=8000)
    regenerate: bool = False
    language: Literal['zh', 'en', 'ja'] | None = None
    pocket_id: str | None = Field(None, pattern=r'^[a-f0-9]{12}$')
    selected_smiles: str | None = Field(None, max_length=2000)
    document_ids: list[str] | None = Field(None, max_length=8)
    image_ids: list[str] | None = Field(None, max_length=4)
    allow_web: bool | None = None
    allow_code: bool | None = None
