"""Pocket preparation for PDB-ID, AlphaFold, uploaded PDB/mmCIF, and manual/residue boxes.

Turns any supported 3D receptor input into the standard pocket record consumed by
CAGenMol-2, QuickVina/Smina/GNINA docking, and Boltz-2:

    {key, pdb_id, receptor_pdb, ligand_smiles, ligand_resname,
     ligand_center[3], box_size[3], pocket_emb(128,), pocket_atoms_h(L,512)}

Pocket parsing (multi-mirror fetch / CIF conversion / cofactor-aware ligand
selection / drug-name resolution / atom carving) is pure-python; neural encoding
crosses the env boundary to DrugCLIP via `PocketClient`.
"""
from __future__ import annotations

import os
import pickle
import sys
import uuid
import re
import time
import urllib.request
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import httpx
import numpy as np

from .config import settings
from .pocket_client import PocketClient

# reuse the campaign's pure-python PDB helpers + the pocket carver
sys.path.insert(0, str(settings.paths.scripts_dir))
sys.path.insert(0, str(settings.paths.tools_dir))
from prep_target_from_pdb import (          # noqa: E402
    _ligand_smiles as _legacy_ligand_smiles,
    _iter_atom_lines,
    _atom_element,
    _SKIP_HET,
)
from pocket_from_protein import pocket_from_pdb  # noqa: E402

# Endogenous cofactors / nucleotides that are common in crystal structures alongside
# allosteric or orthosteric small-molecule inhibitors (e.g., GDP in KRAS 7RPZ).
_COMMON_COFACTORS = {
    "GDP", "GTP", "GNP", "GCP", "GSP",
    "ATP", "ADP", "AMP", "ANP", "ACP", "AGS",
    "NAD", "NAP", "NDP", "NAI", "NHD", "FAD", "FMN",
    "SAH", "SAM", "HEM", "HEC", "HEA", "COA", "ACO",
    "PLP", "TPP", "UD1", "UDP", "UTP", "CTP", "CDP",
    "BTN", "THP", "BOG", "LDA", "OLC", "CLR", "PLM",
}

_ALLOWED_DOWNLOAD_PREFIXES = (
    "https://www.ebi.ac.uk/pdbe/",
    "https://files.rcsb.org/download/",
    "https://data.rcsb.org/rest/v1/",
    "https://alphafold.ebi.ac.uk/",
    "https://pubchem.ncbi.nlm.nih.gov/rest/pug/",
)


def _http_proxy() -> Optional[str]:
    return os.environ.get("CAGEN_WEB_HTTP_PROXY") or os.environ.get("CAGEN_LLM_HTTP_PROXY") or None


def _http_client(timeout_s: float = 20.0) -> httpx.Client:
    return httpx.Client(
        proxy=_http_proxy(),
        trust_env=False,
        follow_redirects=False,
        timeout=httpx.Timeout(timeout_s, connect=6.0),
        headers={"User-Agent": "CAGenMol/2 structure-prep"},
    )


def _download_bounded(url: str, dest: str, *, limit: int = 20 * 1024**2, timeout_s: float = 20.0) -> str:
    if not url.startswith(_ALLOWED_DOWNLOAD_PREFIXES):
        raise ValueError("unsupported structure host")
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    temp = dest + ".part"
    started = time.monotonic()
    try:
        with _http_client(timeout_s=timeout_s) as client:
            with client.stream("GET", url) as resp:
                resp.raise_for_status()
                size = 0
                with open(temp, "wb") as output:
                    for chunk in resp.iter_bytes(65536):
                        if time.monotonic() - started > 60:
                            raise ValueError("结构下载超时，请稍后重试或上传结构文件")
                        if not chunk:
                            continue
                        size += len(chunk)
                        if size > limit:
                            raise ValueError("结构文件不能超过 20 MB")
                        output.write(chunk)
        if size < 100:
            raise ValueError("结构文件为空或无效")
        os.replace(temp, dest)
        return dest
    except ValueError:
        raise
    except (httpx.HTTPError, OSError) as exc:
        raise ValueError(f"无法下载结构文件 ({type(exc).__name__})") from exc
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def _fetch_pdb(pdb_id: str, directory: str) -> str:
    """Bound RCSB PDB download (preserves exact urllib contract for unit tests)."""
    if not re.fullmatch(r"[A-Za-z0-9]{4}", pdb_id):
        raise ValueError("invalid PDB id")
    os.makedirs(directory, exist_ok=True)
    dest = os.path.join(directory, pdb_id.upper() + ".pdb")
    temp = dest + ".part"
    limit = 20 * 1024**2
    started = time.monotonic()
    try:
        with urllib.request.urlopen(
            "https://files.rcsb.org/download/" + pdb_id.upper() + ".pdb", timeout=20
        ) as source, open(temp, "wb") as output:
            size = 0
            while True:
                if time.monotonic() - started > 60:
                    raise ValueError("PDB 下载超时，请上传结构文件")
                chunk = source.read(65536)
                if not chunk:
                    break
                size += len(chunk)
                if size > limit:
                    raise ValueError("PDB 文件不能超过 20 MB")
                output.write(chunk)
        if size < 100:
            raise ValueError("PDB 文件为空或无效")
        os.replace(temp, dest)
        return dest
    except OSError as exc:
        raise ValueError("无法下载 PDB，请稍后重试或上传结构文件") from exc
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def _fetch_structure(pdb_id: str, directory: str) -> str:
    """Fast multi-mirror PDB/mmCIF structure download with certifi TLS and CIF->PDB fallback."""
    if not re.fullmatch(r"[A-Za-z0-9]{4}", pdb_id):
        raise ValueError("invalid PDB id")
    code_up = pdb_id.upper()
    code_lo = pdb_id.lower()
    os.makedirs(directory, exist_ok=True)
    pdb_dest = os.path.join(directory, f"{code_up}.pdb")
    cif_dest = os.path.join(directory, f"{code_up}.cif")

    # 1. PDBe legacy PDB mirror (typically <1s, avoids slow RCSB .pdb & broken OS CA store)
    try:
        return _download_bounded(
            f"https://www.ebi.ac.uk/pdbe/entry-files/download/pdb{code_lo}.ent",
            pdb_dest,
            timeout_s=15.0,
        )
    except Exception:
        pass

    # 2. RCSB mmCIF (typically ~0.45s, supports CIF-only large/modern entries) -> convert to PDB
    for cif_url in (
        f"https://files.rcsb.org/download/{code_up}.cif",
        f"https://www.ebi.ac.uk/pdbe/entry-files/download/{code_lo}.cif",
    ):
        try:
            _download_bounded(cif_url, cif_dest, timeout_s=18.0)
            return cif_to_pdb(cif_dest, pdb_dest)
        except Exception:
            continue

    # 3. Final fallback to legacy RCSB .pdb download
    return _fetch_pdb(code_up, directory)


def _fetch_alphafold(uniprot_id: str, directory: str) -> Tuple[str, str]:
    """Download predicted AlphaFold DB structure for a UniProt accession (apo model)."""
    acc = (uniprot_id or "").strip().upper()
    if not re.fullmatch(r"[A-Z0-9]{6,10}(?:-\d{1,3})?", acc):
        raise ValueError("invalid UniProt accession for AlphaFold DB")
    os.makedirs(directory, exist_ok=True)
    with _http_client(timeout_s=15.0) as client:
        r = client.get(f"https://alphafold.ebi.ac.uk/api/prediction/{acc}")
        r.raise_for_status()
        rows = r.json()
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"AlphaFold DB 中未找到 {acc} 的预测结构")
    pdb_url = rows[0].get("pdbUrl") or ""
    if not pdb_url.startswith("https://alphafold.ebi.ac.uk/files/"):
        raise ValueError(f"AlphaFold DB 未提供 {acc} 的可下载 PDB 文件")
    dest = os.path.join(directory, f"AF-{acc}.pdb")
    _download_bounded(pdb_url, dest, timeout_s=20.0)
    return dest, f"AF-{acc}"


def _write_receptor_model0(pdb_path: str, out_path: str) -> str:
    """Protein-only receptor from model 0 (stops at ENDMDL, strips altloc B+)."""
    n = 0
    with open(pdb_path, "r", encoding="utf-8", errors="replace") as src, open(out_path, "w", encoding="utf-8") as out:
        for line in src:
            if line.startswith("ENDMDL"):
                break
            rec = line[0:6].strip()
            if rec != "ATOM":
                continue
            altloc = line[16:17] if len(line) > 16 else " "
            if altloc not in (" ", "A"):
                continue
            out.write(line)
            n += 1
        out.write("END\n")
    if n == 0:
        raise ValueError("结构文件中未找到有效的蛋白 ATOM 坐标")
    return out_path


# ---- ligand enumeration (multi-ligand chooser, model 0 only) ----------------
def enumerate_ligands(pdb_path: str) -> List[Dict]:
    """All plausible bound ligands in model 0 (non-water/ion/buffer HETATM residues
    with >=6 heavy atoms). Non-cofactor drug-like ligands are ranked before common
    endogenous cofactors (GDP/ATP/NAD/etc.), then largest first."""
    groups: Dict[Tuple[str, str, str], List] = defaultdict(list)
    with open(pdb_path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("ENDMDL"):
                break
            rec = line[0:6].strip()
            if rec != "HETATM":
                continue
            resname = line[17:20].strip()
            if resname in _SKIP_HET:
                continue
            altloc = line[16:17] if len(line) > 16 else " "
            if altloc not in (" ", "A"):
                continue
            chain = line[21:22].strip()
            resseq = line[22:26].strip()
            elem = _atom_element(line)
            if elem == "H":
                continue
            try:
                x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
            except ValueError:
                continue
            groups[(resname, chain, resseq)].append((x, y, z))
    out = []
    for (resname, chain, resseq), coords in groups.items():
        if len(coords) < 6:
            continue
        c = np.mean(np.asarray(coords, dtype=np.float32), axis=0)
        out.append({
            "resname": resname,
            "chain": chain,
            "resseq": resseq,
            "n_heavy": len(coords),
            "is_cofactor": resname.upper() in _COMMON_COFACTORS,
            "center": (float(c[0]), float(c[1]), float(c[2])),
        })
    out.sort(key=lambda d: (1 if d["is_cofactor"] else 0, -d["n_heavy"]))
    return out


def _chemcomp_info(resname: str) -> Dict[str, Optional[str]]:
    """Fetch canonical SMILES and chemical name for a PDB CCD code via certifi httpx."""
    code = (resname or "").strip().upper()
    if not re.fullmatch(r"[A-Za-z0-9]{1,5}", code):
        return {"name": None, "smiles": None}
    try:
        with _http_client(timeout_s=10.0) as client:
            r = client.get(f"https://data.rcsb.org/rest/v1/core/chemcomp/{code}")
            if r.status_code != 200:
                return {"name": None, "smiles": None}
            data = r.json()
        name = (data.get("chem_comp") or {}).get("name")
        pref = smi = None
        for e in data.get("pdbx_chem_comp_descriptor", []) or []:
            t, d = e.get("type", ""), e.get("descriptor")
            if not d:
                continue
            if t == "SMILES_CANONICAL" and pref is None:
                pref = d
            elif t == "SMILES" and smi is None:
                smi = d
        return {"name": name, "smiles": pref or smi}
    except Exception:
        return {"name": None, "smiles": None}


def _ligand_smiles_fast(resname: str, het_lines: List[str], pdb_id: str) -> Optional[str]:
    info = _chemcomp_info(resname)
    if info.get("smiles"):
        return info["smiles"]
    try:
        from rdkit import Chem
        block = "".join(het_lines) + "END\n"
        m = Chem.MolFromPDBBlock(block, removeHs=True, sanitize=True)
        if m is not None:
            return Chem.MolToSmiles(m)
    except Exception:
        pass
    try:
        return _legacy_ligand_smiles(resname, het_lines, pdb_id)
    except Exception:
        return None


def _pdbe_ligand_names(pdb_id: Optional[str]) -> Dict[str, str]:
    """Return {CCD_ID: molecule_name} from PDBe molecules API."""
    if not pdb_id or not re.fullmatch(r"[A-Za-z0-9]{4}", pdb_id):
        return {}
    try:
        with _http_client(timeout_s=10.0) as client:
            r = client.get(f"https://www.ebi.ac.uk/pdbe/api/pdb/entry/molecules/{pdb_id.lower()}")
            if r.status_code != 200:
                return {}
            data = r.json().get(pdb_id.lower(), [])
        out: Dict[str, str] = {}
        for ent in data:
            names = ent.get("molecule_name") or []
            label = names[0] if names else ""
            for cid in ent.get("chem_comp_ids") or []:
                out[str(cid).upper()] = str(label)
        return out
    except Exception:
        return {}


def _inchikey_parts(smiles: str) -> Tuple[Optional[str], Optional[str]]:
    try:
        from rdkit import Chem
        from rdkit.Chem.inchi import MolToInchiKey
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None, None
        ik = MolToInchiKey(mol)
        if not ik:
            return None, None
        return ik, ik.split("-")[0]
    except Exception:
        return None, None


def _pubchem_smiles_for_name(query: str) -> Optional[str]:
    q = (query or "").strip()
    if not q or len(q) > 120:
        return None
    try:
        from urllib.parse import quote
        url = (
            "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
            f"{quote(q, safe='')}/property/IsomericSMILES,CanonicalSMILES,ConnectivitySMILES/JSON"
        )
        with _http_client(timeout_s=10.0) as client:
            r = client.get(url)
            if r.status_code != 200:
                return None
            props = (r.json().get("PropertyTable") or {}).get("Properties") or []
        if not props:
            return None
        p = props[0]
        return p.get("SMILES") or p.get("IsomericSMILES") or p.get("CanonicalSMILES") or p.get("ConnectivitySMILES")
    except Exception:
        return None


def _resolve_ligand_choice(
    candidates: List[Dict],
    *,
    pdb_id: Optional[str],
    lig_resname: Optional[str],
    lig_chain: Optional[str],
    lig_resseq: Optional[str],
) -> Tuple[Optional[Dict], str]:
    """Resolve requested ligand strictly without silent fallback across explicit chain/resseq."""
    if not candidates:
        return None, "none"
    explicit_loc = bool(lig_chain or lig_resseq)
    filtered = [
        c for c in candidates
        if (not lig_chain or c["chain"].upper() == lig_chain.upper())
        and (not lig_resseq or str(c["resseq"]).strip() == str(lig_resseq).strip())
    ]
    if explicit_loc and not filtered:
        return None, "location_mismatch"
    pool = filtered if explicit_loc else candidates
    if not lig_resname:
        return pool[0], "auto_largest_non_cofactor"

    q = lig_resname.strip()
    q_up = q.upper()
    exact = [c for c in pool if c["resname"].upper() == q_up]
    if exact:
        return exact[0], "exact_ccd"

    if len(q) >= 4:
        pdbe_names = _pdbe_ligand_names(pdb_id)
        patt = re.compile(r"(?<![A-Za-z0-9])" + re.escape(q) + r"(?![A-Za-z0-9])", re.IGNORECASE)
        name_hits = [c for c in pool if patt.search(pdbe_names.get(c["resname"].upper()) or "")]
        if len({c["resname"] for c in name_hits}) == 1 and name_hits:
            return name_hits[0], "pdbe_name"

    if len(q) >= 4:
        ref_smi = _pubchem_smiles_for_name(q)
        ref_full, ref_conn = _inchikey_parts(ref_smi) if ref_smi else (None, None)
        if ref_full:
            full_hits, conn_hits = [], []
            for c in pool:
                cc = _chemcomp_info(c["resname"])
                if not cc.get("smiles"):
                    continue
                c_full, c_conn = _inchikey_parts(cc["smiles"])
                if c_full == ref_full:
                    full_hits.append(c)
                elif ref_conn and c_conn == ref_conn:
                    conn_hits.append(c)
            if len({c["resname"] for c in full_hits}) == 1 and full_hits:
                return full_hits[0], "inchikey_exact"
            if len({c["resname"] for c in conn_hits}) == 1 and conn_hits:
                return conn_hits[0], "inchikey_connectivity"
    return None, "not_found"


def _center_from_residues(pdb_path: str, site_residues: Sequence[str]) -> Tuple[List[float], List[str]]:
    """Compute geometric centroid of protein atoms matching strictly validated residues.

    Fails closed if residue syntax is malformed, if fewer than 80% of requested
    residues exist, or if an unqualified residue matches multiple chains.
    """
    wanted: List[Tuple[Optional[str], str, str]] = []
    for raw in site_residues:
        tok = str(raw).strip()
        if not tok:
            continue
        m = re.fullmatch(r"(?:([A-Za-z0-9])\s*[:_]\s*)?(-?\d+)", tok)
        if not m:
            raise ValueError(f"site_residues 项 '{tok}' 格式无效，请使用 'A:12' 或 '61' 形式")
        wanted.append((m.group(1).upper() if m.group(1) else None, m.group(2), tok))
    if not wanted:
        raise ValueError("site_residues 不能为空，请提供如 ['A:12', 'A:61', 'A:68']")

    per_req_chains: Dict[int, set] = {i: set() for i in range(len(wanted))}
    per_req_coords: Dict[int, List[Tuple[float, float, float]]] = {i: [] for i in range(len(wanted))}
    with open(pdb_path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("ENDMDL"):
                break
            if not line.startswith("ATOM  "):
                continue
            altloc = line[16:17] if len(line) > 16 else " "
            if altloc not in (" ", "A"):
                continue
            chain = line[21:22].strip().upper()
            resseq = line[22:26].strip()
            elem = _atom_element(line)
            if elem == "H":
                continue
            try:
                xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
            except ValueError:
                continue
            for idx, (w_ch, w_num, _) in enumerate(wanted):
                if resseq == w_num and (w_ch is None or chain == w_ch):
                    per_req_chains[idx].add(chain)
                    per_req_coords[idx].append(xyz)

    missing = [wanted[i][2] for i in range(len(wanted)) if not per_req_coords[i]]
    ambiguous = [
        f"{wanted[i][2]} (匹配多条链: {','.join(sorted(per_req_chains[i]))})"
        for i in range(len(wanted))
        if wanted[i][0] is None and len(per_req_chains[i]) > 1
    ]
    if ambiguous:
        raise ValueError("未指定链号的残基匹配到多条链，请显式指定链号（如 A:12）：" + "；".join(ambiguous[:5]))
    if len(missing) > max(0, len(wanted) // 5) or len(missing) == len(wanted):
        raise ValueError(f"部分或全部指定残基在受体中不存在：{missing}；请核对链号与 PDB 残基编号")

    coords = [pt for pts in per_req_coords.values() for pt in pts]
    matched = sorted({
        f"{ch}:{wanted[i][1]}"
        for i in range(len(wanted))
        for ch in per_req_chains[i]
    })
    center = np.mean(np.asarray(coords, dtype=np.float32), axis=0)
    return [float(center[0]), float(center[1]), float(center[2])], matched


# ---- CIF -> PDB -------------------------------------------------------------
def cif_to_pdb(cif_path: str, out_pdb: str) -> str:
    """Convert an mmCIF to PDB. Tries gemmi, then Biopython, then obabel."""
    try:
        import gemmi
        st = gemmi.read_structure(cif_path)
        st.setup_entities()
        st.write_pdb(out_pdb)
        return out_pdb
    except Exception:
        pass
    try:
        from Bio.PDB import MMCIFParser, PDBIO
        parser = MMCIFParser(QUIET=True)
        structure = parser.get_structure("x", cif_path)
        io = PDBIO()
        io.set_structure(structure)
        io.save(out_pdb)
        return out_pdb
    except Exception:
        pass
    import shutil, subprocess
    obabel = shutil.which("obabel")
    if obabel:
        subprocess.run([obabel, cif_path, "-O", out_pdb], check=True,
                       capture_output=True, timeout=120)
        if os.path.getsize(out_pdb) > 500:
            return out_pdb
    raise RuntimeError("CIF->PDB conversion failed (install gemmi or biopython, "
                       "or ensure obabel is on PATH)")


# ---- main entry --------------------------------------------------------------
class PocketPreparer:
    """Prepares pockets and persists the record to <work_root>/pockets/<id>.pkl."""

    def __init__(self, client: Optional[PocketClient] = None):
        self.client = client or PocketClient()
        self.pockets_dir = settings.paths.work_root / "pockets"
        self.pockets_dir.mkdir(parents=True, exist_ok=True)

    def _resolve_pdb(self, mode: str, pdb_id: Optional[str],
                     upload_path: Optional[str], workdir: str,
                     uniprot_id: Optional[str] = None) -> Tuple[str, str]:
        """Return (pdb_path, key)."""
        if mode == "pdb_id":
            if not pdb_id:
                raise ValueError("mode=pdb_id 需要提供 4 位 PDB ID")
            path = _fetch_structure(pdb_id.upper(), workdir)
            return path, pdb_id.upper()
        if mode == "alphafold":
            if not uniprot_id:
                raise ValueError("mode=alphafold 需要提供 UniProt 编号")
            return _fetch_alphafold(uniprot_id, workdir)
        if mode == "upload_pdb":
            return upload_path, os.path.splitext(os.path.basename(upload_path))[0]
        if mode == "upload_cif":
            out = os.path.join(workdir, "converted.pdb")
            return cif_to_pdb(upload_path, out), \
                os.path.splitext(os.path.basename(upload_path))[0]
        if mode == "manual_box":
            if uniprot_id and not upload_path and not pdb_id:
                return _fetch_alphafold(uniprot_id, workdir)
            src = upload_path or (_fetch_structure(pdb_id.upper(), workdir) if pdb_id else None)
            if src is None:
                raise ValueError("manual_box needs an uploaded structure, a pdb_id, or a uniprot_id")
            key = (pdb_id.upper() if pdb_id
                   else os.path.splitext(os.path.basename(src))[0])
            if src.lower().endswith((".cif", ".mmcif")):
                out = os.path.join(workdir, "converted.pdb")
                src = cif_to_pdb(src, out)
            return src, key
        raise ValueError(f"unknown mode {mode}")

    def prepare(
        self, mode: str, *,
        pdb_id: Optional[str] = None,
        uniprot_id: Optional[str] = None,
        upload_path: Optional[str] = None,
        lig_resname: Optional[str] = None,
        lig_chain: Optional[str] = None,
        lig_resseq: Optional[str] = None,
        center: Optional[Sequence[float]] = None,
        site_residues: Optional[Sequence[str]] = None,
        box_size: float = 20.0,
        cutoff: float = 10.0,
    ) -> Dict:
        """Prepare a pocket. Returns a dict with the record + UI metadata
        (candidates list, pocket_id handle). Raises on unrecoverable input."""
        pocket_id = uuid.uuid4().hex[:12]
        workdir = str(self.pockets_dir / pocket_id)
        os.makedirs(workdir, exist_ok=True)
        try:
            pdb_path, key = self._resolve_pdb(mode, pdb_id, upload_path, workdir, uniprot_id=uniprot_id)
            candidates = enumerate_ligands(pdb_path)

            ligand_smiles = None
            ligand_resname = None
            ligand_chain_sel = None
            ligand_resseq_sel = None
            match_basis = "manual_center" if center is not None else "site_residues" if site_residues else ""
            matched_residues: List[str] = []
            if center is not None:
                box_center = [float(v) for v in center]
            elif site_residues:
                box_center, matched_residues = _center_from_residues(pdb_path, site_residues)
            else:
                chosen, match_basis = _resolve_ligand_choice(
                    candidates,
                    pdb_id=pdb_id,
                    lig_resname=lig_resname,
                    lig_chain=lig_chain,
                    lig_resseq=lig_resseq,
                )
                if chosen is None and (lig_resname or lig_chain or lig_resseq):
                    avail = ", ".join(
                        f"{c['resname']}(chain {c['chain']}, resseq {c['resseq']}, {c['n_heavy']} heavy{' cofactor' if c.get('is_cofactor') else ''})"
                        for c in candidates[:6]
                    ) or "none"
                    raise ValueError(
                        f"未在结构 {key} 中匹配到指定配体/链（lig_resname={lig_resname}, chain={lig_chain}, resseq={lig_resseq}）。可用结合配体：{avail}"
                    )
                if chosen is None:
                    raise ValueError(
                        f"结构 {key} 中未检测到可自动定义口袋的小分子配体（如 apo 结构或 AlphaFold 模型）；请提供 site_residues（如 ['A:12','A:61']）或手动 center 坐标。"
                    )
                box_center = list(chosen["center"])
                ligand_resname = chosen["resname"]
                ligand_chain_sel = chosen["chain"]
                ligand_resseq_sel = chosen["resseq"]
                het_lines = []
                with open(pdb_path, "r", encoding="utf-8", errors="replace") as fh:
                    for line in fh:
                        if line.startswith("ENDMDL"):
                            break
                        if (line.startswith("HETATM")
                                and line[17:20].strip() == chosen["resname"]
                                and line[21:22].strip() == chosen["chain"]
                                and line[22:26].strip() == chosen["resseq"]):
                            het_lines.append(line)
                try:
                    ligand_smiles = _ligand_smiles_fast(chosen["resname"], het_lines, pdb_id or key)
                except Exception:
                    ligand_smiles = None

            receptor_pdb = _write_receptor_model0(pdb_path, os.path.join(workdir, "receptor.pdb"))
            ligand_pdb_path = None
            if ligand_resname and het_lines:
                ligand_pdb_path = os.path.join(workdir, "ligand.pdb")
                with open(ligand_pdb_path, "w", encoding="utf-8") as lfh:
                    lfh.writelines(het_lines)
                    lfh.write("END\n")
            atoms, coords = pocket_from_pdb(receptor_pdb, box_center, cutoff=cutoff)
            if not atoms:
                raise ValueError(
                    f"在中心 {box_center} 周围 {cutoff} Å 内未找到蛋白口袋原子；请检查中心坐标、残基编号或增大 cutoff"
                )

            enc = self.client.encode_pocket(atoms, coords)
            record = {
                "key": key,
                "pdb_id": key,
                "receptor_pdb": os.path.abspath(receptor_pdb),
                "ligand_pdb": os.path.abspath(ligand_pdb_path) if ligand_pdb_path else None,
                "ligand_sdf": None,
                "ligand_smiles": ligand_smiles,
                "ligand_resname": ligand_resname,
                "ligand_chain": ligand_chain_sel,
                "ligand_resseq": ligand_resseq_sel,
                "match_basis": match_basis,
                "site_residues": matched_residues or None,
                "ligand_center": [float(v) for v in box_center],
                "box_size": [float(box_size)] * 3,
                "cutoff": float(cutoff),
                "pocket_emb": np.asarray(enc["pocket_emb"], dtype=np.float32),
                "pocket_atoms_h": np.asarray(enc["pocket_atoms_h"], dtype=np.float32),
                "prepared_at": round(time.time(), 1),
            }
            pkl_dest = self.pockets_dir / f"{pocket_id}.pkl"
            pkl_tmp = self.pockets_dir / f"{pocket_id}.{uuid.uuid4().hex[:6]}.tmp"
            with open(pkl_tmp, "wb") as f:
                pickle.dump(record, f)
            os.replace(pkl_tmp, pkl_dest)
        except Exception:
            import shutil as _shutil
            _shutil.rmtree(workdir, ignore_errors=True)
            raise

        return {
            "pocket_id": pocket_id,
            "record": record,
            "n_pocket_atoms": len(atoms),
            "candidates": candidates,
            "receptor_pdb": record["receptor_pdb"],
            "matched_residues": matched_residues,
            "match_basis": match_basis,
        }

    def load(self, pocket_id: str) -> Dict:
        if not re.fullmatch(r"[a-f0-9]{12}", pocket_id):
            raise FileNotFoundError("invalid pocket id")
        p = self.pockets_dir / f"{pocket_id}.pkl"
        if not p.exists():
            raise FileNotFoundError(f"unknown pocket_id {pocket_id}")
        with open(p, "rb") as f:
            return pickle.load(f)


def ensure_reference_ligand_pdb(record: Dict) -> Optional[str]:
    """Return path to the co-crystal ligand PDB in the exact receptor frame, reconstructing it if needed."""
    existing = record.get("ligand_pdb")
    if existing and os.path.isfile(existing):
        return existing
    resname = (record.get("ligand_resname") or "").strip()
    receptor_pdb = record.get("receptor_pdb")
    if not resname or not receptor_pdb or not os.path.isfile(receptor_pdb):
        return None
    workdir = os.path.dirname(os.path.abspath(receptor_pdb))
    cached = os.path.join(workdir, "ligand.pdb")
    if os.path.isfile(cached) and os.path.getsize(cached) > 20:
        return cached
    key = (record.get("key") or "").strip()
    candidates_pdb = [
        os.path.join(workdir, f"{key}.pdb"),
        os.path.join(workdir, "converted.pdb"),
    ]
    source_pdb = next((p for p in candidates_pdb if os.path.isfile(p)), None)
    if not source_pdb:
        # Fallback: any non-receptor PDB file in the pocket's workdir
        for fn in os.listdir(workdir):
            if fn.endswith(".pdb") and fn not in ("receptor.pdb", "ligand.pdb"):
                source_pdb = os.path.join(workdir, fn)
                break
    if not source_pdb:
        return None

    lig_chain = (record.get("ligand_chain") or "").strip()
    lig_resseq = (record.get("ligand_resseq") or "").strip()
    groups: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    with open(source_pdb, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("ENDMDL"):
                break
            if not line.startswith("HETATM"):
                continue
            if line[17:20].strip() != resname:
                continue
            altloc = line[16:17] if len(line) > 16 else " "
            if altloc not in (" ", "A"):
                continue
            ch = line[21:22].strip()
            rs = line[22:26].strip()
            if lig_chain and ch != lig_chain:
                continue
            if lig_resseq and rs != lig_resseq:
                continue
            groups[(ch, rs)].append(line)
    if not groups:
        return None
    chosen_lines = None
    if len(groups) == 1:
        chosen_lines = next(iter(groups.values()))
    else:
        center = np.asarray(record.get("ligand_center") or [0.0, 0.0, 0.0], dtype=np.float64)
        best_dist = float("inf")
        for lines in groups.values():
            pts = []
            for ln in lines:
                try:
                    pts.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
                except ValueError:
                    pass
            if pts:
                d = float(np.linalg.norm(np.mean(pts, axis=0) - center))
                if d < best_dist:
                    best_dist = d
                    chosen_lines = lines
    if not chosen_lines:
        return None
    tmp = cached + f".{uuid.uuid4().hex[:6]}.tmp"
    with open(tmp, "w", encoding="utf-8") as out:
        out.writelines(chosen_lines)
        out.write("END\n")
    os.replace(tmp, cached)
    return cached
