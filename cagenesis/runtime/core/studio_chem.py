"""Local RDKit depictions, descriptors, chirality-aware fingerprints, and Pure LLR 2D SVG."""
from functools import lru_cache
import itertools
from typing import Dict, List, Optional, Sequence, Set, Tuple
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Crippen, Descriptors, QED, rdMolDescriptors
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Contrib.SA_Score import sascorer


def canonical(smiles: str) -> str:
    if not isinstance(smiles, str) or not smiles.strip() or len(smiles) > 2000:
        raise ValueError('请提供长度不超过 2000 字符的 SMILES')
    m = Chem.MolFromSmiles(smiles.strip())
    if m is None or not 2 <= m.GetNumHeavyAtoms() <= 120:
        raise ValueError('SMILES 无效，或重原子数不在 2–120 范围内')
    if len(Chem.GetMolFrags(m)) != 1:
        raise ValueError('请提供单个连通分子；盐请先去除对离子')
    return Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)


@lru_cache(maxsize=4096)
def descriptors(smiles: str) -> dict:
    m = Chem.MolFromSmiles(smiles)
    scaf = MurckoScaffold.GetScaffoldForMol(m)
    scaf_smi = Chem.MolToSmiles(scaf, canonical=True, isomericSmiles=False) if scaf and scaf.GetNumHeavyAtoms() else ''
    return dict(
        logp=float(Crippen.MolLogP(m)),
        mw=float(Descriptors.MolWt(m)),
        qed=float(QED.qed(m)),
        sa=float(sascorer.calculateScore(m)),
        mr=float(Crippen.MolMR(m)),
        formula=rdMolDescriptors.CalcMolFormula(m),
        scaffold=scaf_smi,
    )


@lru_cache(maxsize=4096)
def morgan_fp(smiles: str):
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    return AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048, useChirality=True)


def similarity(a: str, b: str) -> float:
    fp1, fp2 = morgan_fp(a), morgan_fp(b)
    if fp1 is None or fp2 is None:
        return 0.0
    return float(DataStructs.TanimotoSimilarity(fp1, fp2))


def select_diverse_portfolio(
    candidates: Sequence[Tuple[dict, float, str]],
    k: int,
    max_tanimoto: Optional[float] = 0.55,
    require_distinct_scaffold: bool = True,
) -> List[dict]:
    """Select up to k diversity-compatible candidates maximizing cardinality then score."""
    if k <= 0 or not candidates:
        return []
    ordered = sorted(candidates, key=lambda x: -x[1])
    items = []
    for row, sc, scaf in ordered:
        fp = morgan_fp(row['smiles'])
        if fp is None:
            continue
        items.append((row, float(sc), scaf if scaf else '__ACYCLIC__', fp))
    n = len(items)
    if n == 0:
        return []
    if n <= 18:
        compat = [[True] * n for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                ok = True
                if require_distinct_scaffold and items[i][2] == items[j][2]:
                    ok = False
                elif max_tanimoto is not None and DataStructs.TanimotoSimilarity(items[i][3], items[j][3]) > max_tanimoto:
                    ok = False
                compat[i][j] = compat[j][i] = ok
        best_subset: Tuple[int, ...] = ()
        best_key = (-1, -1e18)
        for sz in range(min(k, n), 0, -1):
            found = False
            for comb in itertools.combinations(range(n), sz):
                if all(compat[a][b] for ia, a in enumerate(comb) for b in comb[ia + 1:]):
                    key = (sz, sum(items[i][1] for i in comb))
                    if key > best_key:
                        best_key = key
                        best_subset = comb
                        found = True
            if found:
                break
        return [items[i][0] for i in best_subset]

    selected, sel_fps, sel_scafs = [], [], set()
    for row, _, scaf_key, fp in items:
        if len(selected) >= k:
            break
        if require_distinct_scaffold and scaf_key in sel_scafs:
            continue
        if max_tanimoto is not None and sel_fps and max(DataStructs.BulkTanimotoSimilarity(fp, sel_fps)) > max_tanimoto:
            continue
        selected.append(row)
        sel_fps.append(fp)
        if require_distinct_scaffold:
            sel_scafs.add(scaf_key)
    return selected


@lru_cache(maxsize=2048)
def depiction(smiles: str) -> str:
    m = Chem.MolFromSmiles(canonical(smiles))
    d = rdMolDraw2D.MolDraw2DSVG(480, 320)
    d.drawOptions().clearBackground = False
    d.drawOptions().padding = .12
    d.DrawMolecule(m)
    d.FinishDrawing()
    return d.GetDrawingText()


def depiction_saliency(
    safe_smiles: str,
    atom_llr: Dict[int, float],
    core_atoms: Sequence[int] = (),
    selected_atoms: Sequence[int] = (),
    alert_atoms: Sequence[int] = (),
) -> str:
    """Render 2D RDKit SVG highlighting Pure LLR conflict/compatibility & locked Murcko core."""
    m = Chem.MolFromSmiles(safe_smiles)
    if m is None:
        return ''
    rdMolDraw2D.PrepareMolForDrawing(m)
    d = rdMolDraw2D.MolDraw2DSVG(520, 280)
    opts = d.drawOptions()
    opts.clearBackground = False
    opts.padding = 0.14
    opts.fillHighlights = True
    opts.highlightBondWidthMultiplier = 10

    core_set: Set[int] = set(core_atoms)
    sel_set: Set[int] = set(selected_atoms)
    alert_set: Set[int] = set(alert_atoms)
    noncore_vals = [abs(v) for a, v in atom_llr.items() if a not in core_set]
    scale = max(0.75, max(noncore_vals, default=1.0))

    atom_colors: Dict[int, Tuple[float, float, float, float]] = {}
    atom_radii: Dict[int, float] = {}
    hl_atoms: List[int] = []

    for idx in range(m.GetNumAtoms()):
        if idx in core_set:
            # Calm muted teal for locked core atoms
            atom_colors[idx] = (0.06, 0.56, 0.50, 0.20)
            atom_radii[idx] = 0.36
            hl_atoms.append(idx)
        elif idx in sel_set or idx in alert_set:
            # Crisp editorial coral for selected Pure LLR edit sites
            atom_colors[idx] = (0.88, 0.18, 0.30, 0.38 if idx in sel_set else 0.28)
            atom_radii[idx] = 0.48
            hl_atoms.append(idx)
        elif idx in atom_llr:
            norm = max(-1.0, min(1.0, atom_llr[idx] / scale))
            if norm > 0.15:
                atom_colors[idx] = (0.88, 0.22, 0.32, 0.14 + 0.22 * norm)
                atom_radii[idx] = 0.38
                hl_atoms.append(idx)
            elif norm < -0.15:
                atom_colors[idx] = (0.04, 0.48, 0.85, 0.12 + 0.18 * abs(norm))
                atom_radii[idx] = 0.36
                hl_atoms.append(idx)

    hl_bonds: List[int] = []
    bond_colors: Dict[int, Tuple[float, float, float, float]] = {}
    for bond in m.GetBonds():
        b_idx = bond.GetIdx()
        a1, a2 = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if a1 in core_set and a2 in core_set:
            hl_bonds.append(b_idx)
            bond_colors[b_idx] = (0.06, 0.56, 0.50, 0.22)
        elif a1 in sel_set and a2 in sel_set:
            hl_bonds.append(b_idx)
            bond_colors[b_idx] = (0.88, 0.18, 0.30, 0.34)

    d.DrawMolecule(
        m,
        highlightAtoms=hl_atoms,
        highlightAtomColors=atom_colors,
        highlightBonds=hl_bonds,
        highlightBondColors=bond_colors,
        highlightAtomRadii=atom_radii,
    )
    d.FinishDrawing()
    return d.GetDrawingText()


@lru_cache(maxsize=512)
def conformer(smiles: str) -> str:
    m = Chem.AddHs(Chem.MolFromSmiles(canonical(smiles)))
    p = AllChem.ETKDGv3()
    p.randomSeed = 42
    p.maxIterations = 250
    if AllChem.EmbedMolecule(m, p) < 0:
        p.useRandomCoords = True
        if AllChem.EmbedMolecule(m, p) < 0:
            raise ValueError('此分子的三维构象生成失败，二维结构仍可查看')
    if AllChem.MMFFHasAllMoleculeParams(m):
        AllChem.MMFFOptimizeMolecule(m, maxIters=200)
    m.SetProp('_Name', 'RDKit ETKDG conformer (not a docking pose)')
    return Chem.MolToMolBlock(m) + '\n$$$$\n'
