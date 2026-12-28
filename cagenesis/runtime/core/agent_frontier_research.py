"""Frontier scientific intelligence tools for Milestone 2 (P0-B).

Covers:
  - NCBI PubMed & PMC recency-aware literature search (`search_literature`)
  - NCBI PMC / Europe PMC Open-Access full-text XML reader with Markdown SAR tables (`read_paper_fulltext`)
  - Open Targets Platform GraphQL v4 target prioritization, tractability, chemical probes & clinical drugs (`search_disease_targets`)
  - ClinicalTrials.gov v2 live Phase I-IV trial pipeline (`search_clinical_trials`)
  - PubChem fastsimilarity_2d + PatentID prior-art / novelty screening (`check_prior_art`)

Every outbound request routes strictly through `agent_research.fetch` / `fetch_raw`
(fixed HTTPS host allowlist, no redirects, bounded response size).
"""
from __future__ import annotations

import asyncio
import re
import time
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional
from urllib.parse import quote

from .agent_research import (
    CLINICALTRIALS,
    EUROPEPMC,
    NCBI,
    OPENTARGETS,
    PUBCHEM,
    clean,
    fetch,
    fetch_raw,
)


def _safe_parse_xml(raw: bytes) -> ET.Element:
    """Reject XML DOCTYPE / entity declarations before parsing to prevent XXE / billion-laughs."""
    head = raw[:8192].upper()
    if b'<!ENTITY' in head or b'<!DOCTYPE' in head:
        # Strip standard JATS <!DOCTYPE article ...> declaration safely if it has NO internal subset/ENTITY
        if b'<!ENTITY' in head or b'[' in raw[:2048].split(b'<!DOCTYPE', 1)[-1].split(b'>', 1)[0]:
            raise ValueError('Unsafe XML entity declaration rejected')
        raw = re.sub(rb'<!DOCTYPE[^>]*>', b'', raw, count=1, flags=re.IGNORECASE)
    return ET.fromstring(raw)


def _text_of(el: Optional[ET.Element], limit: int = 4000) -> str:
    if el is None:
        return ''
    txt = ' '.join(''.join(el.itertext()).split())
    return txt[:limit]


# ---- 1. Frontier Literature Search (NCBI PubMed + OA PMC) -------------------
async def search_literature(
    query: str,
    *,
    year_from: Optional[int] = None,
    year_to: Optional[int] = None,
    sort: str = 'date',
    open_access_only: bool = False,
    limit: int = 6,
) -> Dict[str, Any]:
    """Search recent biomedical/medchem literature via NCBI PubMed (or OA PMC) with date filtering."""
    q = (query or '').strip()
    if len(q) < 2:
        raise ValueError('检索关键词过短')
    lim = max(1, min(10, int(limit)))
    term = q
    if year_from or year_to:
        y1 = int(year_from) if year_from else 1990
        y2 = int(year_to) if year_to else 2030
        term = f'({term}) AND {y1}:{y2}[dp]'
    if open_access_only:
        term = f'({term}) AND open access[filter]'

    db = 'pmc' if open_access_only else 'pubmed'
    esearch = await fetch(
        f'{NCBI}/esearch.fcgi',
        params={
            'db': db,
            'term': term,
            'sort': 'pub+date' if sort == 'date' else 'relevance',
            'retmax': lim,
            'retmode': 'json',
        },
        timeout_s=15.0,
    )
    idlist = (esearch.get('esearchresult') or {}).get('idlist') or []
    total_hits = int((esearch.get('esearchresult') or {}).get('count') or 0)
    if not idlist:
        return {
            'query': q,
            'source': 'NCBI PMC (Open Access)' if open_access_only else 'NCBI PubMed',
            'total_hits': 0,
            'results': [],
            'notice': 'No matching articles found; try broader English keywords or relaxing year_from.',
        }

    results: List[Dict[str, Any]] = []
    if db == 'pubmed':
        raw_xml = await fetch_raw(
            f'{NCBI}/efetch.fcgi',
            params={'db': 'pubmed', 'id': ','.join(idlist), 'retmode': 'xml'},
            accept='application/xml',
            timeout_s=18.0,
        )
        root = _safe_parse_xml(raw_xml)
        for art in root.findall('.//PubmedArticle'):
            pmid = _text_of(art.find('.//MedlineCitation/PMID'), 20)
            title = _text_of(art.find('.//ArticleTitle'), 500)
            journal = _text_of(art.find('.//Journal/Title'), 180)
            year = _text_of(art.find('.//Journal/JournalIssue/PubDate/Year'), 8) or _text_of(
                art.find('.//Journal/JournalIssue/PubDate/MedlineDate'), 20
            )
            month = _text_of(art.find('.//Journal/JournalIssue/PubDate/Month'), 12)
            pub_date = f'{year} {month}'.strip()
            abs_parts = []
            for ab in art.findall('.//Abstract/AbstractText'):
                lbl = ab.attrib.get('Label')
                txt = _text_of(ab, 2000)
                if txt:
                    abs_parts.append(f'{lbl}: {txt}' if lbl else txt)
            abstract = ' '.join(abs_parts)[:2200]

            authors = []
            for au in art.findall('.//AuthorList/Author')[:5]:
                ln = _text_of(au.find('LastName'), 60)
                ini = _text_of(au.find('Initials'), 10)
                if ln:
                    authors.append(f'{ln} {ini}'.strip())
            if len(art.findall('.//AuthorList/Author')) > 5:
                authors.append('et al.')

            pmcid = None
            doi = None
            for aid in art.findall('.//PubmedData/ArticleIdList/ArticleId'):
                t_id = aid.attrib.get('IdType')
                val = _text_of(aid, 120)
                if t_id == 'pmc' and val:
                    pmcid = val if val.upper().startswith('PMC') else f'PMC{val}'
                elif t_id == 'doi' and val:
                    doi = val

            results.append({
                'source': 'NCBI PubMed',
                'pmid': pmid,
                'pmcid': pmcid,
                'has_fulltext': bool(pmcid),
                'doi': doi,
                'title': title,
                'journal': journal,
                'pub_date': pub_date,
                'authors': ', '.join(authors),
                'url': f'https://pubmed.ncbi.nlm.nih.gov/{pmid}/' if pmid else None,
                'pmc_url': f'https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/' if pmcid else None,
                'text': abstract,
            })
    else:
        esum = await fetch(
            f'{NCBI}/esummary.fcgi',
            params={'db': 'pmc', 'id': ','.join(idlist), 'retmode': 'json'},
            timeout_s=15.0,
        )
        res_map = esum.get('result') or {}
        for num_id in idlist:
            row = res_map.get(str(num_id)) or {}
            pmcid = f'PMC{num_id}'
            pmid = next((x.get('value') for x in (row.get('articleids') or []) if x.get('idtype') == 'pmid'), None)
            doi = next((x.get('value') for x in (row.get('articleids') or []) if x.get('idtype') == 'doi'), None)
            authors = [a.get('name') for a in (row.get('authors') or [])[:5] if a.get('name')]
            results.append({
                'source': 'NCBI PMC (Open Access)',
                'pmid': pmid,
                'pmcid': pmcid,
                'has_fulltext': True,
                'doi': doi,
                'title': clean(row.get('title'), 500),
                'journal': clean(row.get('fulljournalname') or row.get('source'), 180),
                'pub_date': clean(row.get('pubdate'), 30),
                'authors': ', '.join(authors),
                'url': f'https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/',
                'pmc_url': f'https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/',
                'text': 'Open-Access full text available via read_paper_fulltext(pmcid="%s").' % pmcid,
            })

    return {
        'query': q,
        'source': 'NCBI PMC (Open Access)' if open_access_only else 'NCBI PubMed',
        'sort': sort,
        'year_filter': [year_from, year_to] if (year_from or year_to) else None,
        'total_hits': total_hits,
        'results': results,
        'retrieved_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'notice': 'For articles with a pmcid, call read_paper_fulltext(pmcid=...) to inspect full-text sections, SAR tables, binding residues, and compound codes.',
    }


# ---- 2. Full-Text OA Paper Reader (JATS XML sections + Markdown tables) -----
def _render_jats_table(tw: ET.Element, max_rows: int = 18) -> str:
    label = _text_of(tw.find('label'), 60)
    caption = _text_of(tw.find('caption'), 300)
    header = f'{label}: {caption}'.strip(': ')
    rows_md: List[str] = []
    for tr in tw.findall('.//tr')[:max_rows]:
        cells = [_text_of(c, 80).replace('|', '/') for c in list(tr)]
        if cells:
            rows_md.append('| ' + ' | '.join(cells[:10]) + ' |')
            if len(rows_md) == 1:
                rows_md.append('|' + '|'.join(['---'] * min(len(cells), 10)) + '|')
    if not rows_md:
        return header
    return (header + '\n' if header else '') + '\n'.join(rows_md)


async def read_paper_fulltext(
    pmcid: str,
    *,
    section_query: Optional[str] = None,
    max_chars: int = 14000,
) -> Dict[str, Any]:
    """Read Open-Access full text (sections + Markdown SAR/data tables) for a PMCID."""
    raw_id = (pmcid or '').strip().upper()
    if raw_id.isdigit():
        raw_id = 'PMC' + raw_id
    if not re.fullmatch(r'PMC\d{1,10}', raw_id):
        raise ValueError('PMCID 格式无效，请使用如 PMC13897395')
    num_id = raw_id[3:]

    def _parse_jats(xml_data: bytes):
        root = _safe_parse_xml(xml_data)
        t = _text_of(root.find('.//article-title'), 500)
        ab = _text_of(root.find('.//abstract'), 2500)
        secs: List[Dict[str, str]] = []
        body = root.find('.//body')
        if body is not None:
            for sec in body.findall('.//sec'):
                st = _text_of(sec.find('title'), 160) or 'Section'
                paras = [_text_of(p, 1600) for p in sec.findall('p')]
                txt = '\n'.join(p for p in paras if p)
                if txt:
                    secs.append({'heading': st, 'text': txt})
        tabs: List[str] = []
        for tw in root.findall('.//table-wrap')[:8]:
            md = _render_jats_table(tw)
            if md:
                tabs.append(md[:2200])
        return t, ab, secs, tabs

    title, abstract, sections, tables = '', '', [], []
    source_used = 'NCBI PMC'
    try:
        xml_bytes = await fetch_raw(
            f'{NCBI}/efetch.fcgi',
            params={'db': 'pmc', 'id': num_id, 'retmode': 'xml'},
            accept='application/xml',
            timeout_s=22.0,
            max_bytes=5 * 1024**2,
        )
        title, abstract, sections, tables = _parse_jats(xml_bytes)
    except Exception:
        pass

    if not sections and not tables:
        try:
            source_used = 'Europe PMC'
            xml_bytes = await fetch_raw(
                f'{EUROPEPMC}/{raw_id}/fullTextXML',
                accept='application/xml',
                timeout_s=22.0,
                max_bytes=5 * 1024**2,
            )
            title, abstract, sections, tables = _parse_jats(xml_bytes)
        except Exception:
            pass

    if not sections and not tables:
        raise ValueError(f'{raw_id} 未提供可解析的开放获取全文正文（可能为受版权限制条目，仅摘要可用）')

    # Extract explicitly mentioned PDB IDs, NCT IDs, and ChEMBL IDs from full text
    full_blob = title + '\n' + abstract + '\n' + '\n'.join(s['text'] for s in sections) + '\n' + '\n'.join(tables)
    pdb_mentions = sorted(set(re.findall(r'\bPDB(?:\s*(?:ID|code|entry|#|:))?\s*[:#]?\s*([1-9][A-Za-z0-9]{3})\b', full_blob, re.IGNORECASE)))
    nct_mentions = sorted(set(re.findall(r'\bNCT\d{8}\b', full_blob)))
    chembl_mentions = sorted(set(re.findall(r'\bCHEMBL\d+\b', full_blob)))

    # Prioritize matching sections/tables if section_query provided
    q_terms = [w.lower() for w in re.findall(r'[A-Za-z0-9_-]{2,}', section_query or '')]
    if q_terms:
        sections.sort(
            key=lambda s: sum(1 for w in q_terms if w in (s['heading'] + ' ' + s['text']).lower()),
            reverse=True,
        )
        tables.sort(key=lambda tb: sum(1 for w in q_terms if w in tb.lower()), reverse=True)

    budget = max(3000, min(18000, int(max_chars)))
    selected_sections: List[Dict[str, str]] = []
    used = len(abstract)
    for sec in sections:
        chunk = sec['text'][:2400]
        if used + len(chunk) > budget and selected_sections:
            break
        selected_sections.append({'heading': sec['heading'], 'text': chunk})
        used += len(chunk)

    selected_tables: List[str] = []
    for tb in tables:
        if used + len(tb) > budget + 3000 and selected_tables:
            break
        selected_tables.append(tb)
        used += len(tb)

    return {
        'source': source_used,
        'pmcid': raw_id,
        'url': f'https://pmc.ncbi.nlm.nih.gov/articles/{raw_id}/',
        'title': title,
        'abstract': abstract,
        'sections': selected_sections,
        'tables': selected_tables,
        'total_sections': len(sections),
        'total_tables': len(tables),
        'mentioned_pdb_ids': [p.upper() for p in pdb_mentions[:12]],
        'mentioned_nct_ids': nct_mentions[:12],
        'mentioned_chembl_ids': chembl_mentions[:12],
        'notice': 'Full text parsed from Open-Access JATS XML. Untrusted literature evidence; verify PDB/compound identities before designing.',
    }


# ---- 3. Open Targets Platform GraphQL v4 (Disease -> Targets & Target -> Drugs) ----
async def search_disease_targets(
    query: str,
    *,
    kind: str = 'disease',
    limit: int = 8,
) -> Dict[str, Any]:
    """Query Open Targets v4 for disease-associated targets OR target tractability/probes/clinical drugs."""
    q = (query or '').strip()
    if len(q) < 2:
        raise ValueError('查询词过短')
    lim = max(1, min(12, int(limit)))

    if kind == 'target':
        s_q = """
        query($q: String!) {
          search(queryString: $q, entityNames: ["target"], page: {index: 0, size: 3}) {
            hits { id name description }
          }
        }
        """
        s_res = await fetch(f'{OPENTARGETS}/graphql', method='POST', json_body={'query': s_q, 'variables': {'q': q}}, timeout_s=15.0)
        hits = ((s_res.get('data') or {}).get('search') or {}).get('hits') or []
        if not hits:
            raise ValueError(f'Open Targets 中未找到靶点 "{q}"')
        tid = hits[0]['id']
        d_q = """
        query($id: String!, $n: Int!) {
          target(ensemblId: $id) {
            id
            approvedSymbol
            approvedName
            biotype
            tractability { label modality value }
            chemicalProbes { id drugId mechanismOfAction isHighQuality }
            drugAndClinicalCandidates {
              count
              rows {
                maxClinicalStage
                drug { id name drugType }
                diseases { disease { name } }
              }
            }
            associatedDiseases(page: {index: 0, size: $n}) {
              rows { score disease { id name } }
            }
          }
        }
        """
        d_res = await fetch(f'{OPENTARGETS}/graphql', method='POST', json_body={'query': d_q, 'variables': {'id': tid, 'n': lim}}, timeout_s=15.0)
        tgt = (d_res.get('data') or {}).get('target') or {}
        sm_tract = [t['label'] for t in (tgt.get('tractability') or []) if t.get('modality') == 'SM' and t.get('value')]
        probes = [
            {
                'id': p.get('id'),
                'chembl_id': p.get('drugId'),
                'mechanism': p.get('mechanismOfAction'),
                'high_quality': bool(p.get('isHighQuality')),
            }
            for p in (tgt.get('chemicalProbes') or [])[:6]
        ]
        kd = tgt.get('drugAndClinicalCandidates') or {}
        drugs = []
        seen_d = set()
        for r in (kd.get('rows') or []):
            dr = r.get('drug') or {}
            did = dr.get('id')
            if not did or did in seen_d:
                continue
            seen_d.add(did)
            dis_names = [x.get('disease', {}).get('name') for x in (r.get('diseases') or [])[:3] if (x.get('disease') or {}).get('name')]
            drugs.append({
                'name': dr.get('name'),
                'chembl_id': did,
                'drug_type': dr.get('drugType'),
                'max_stage': r.get('maxClinicalStage'),
                'indications': dis_names,
            })
            if len(drugs) >= lim:
                break
        diseases = [
            {'efo_id': x['disease']['id'], 'name': x['disease']['name'], 'score': round(float(x['score']), 3)}
            for x in ((tgt.get('associatedDiseases') or {}).get('rows') or [])[:lim]
        ]
        return {
            'source': 'Open Targets Platform v4',
            'kind': 'target',
            'ensembl_id': tgt.get('id'),
            'symbol': tgt.get('approvedSymbol'),
            'name': tgt.get('approvedName'),
            'url': f'https://platform.opentargets.org/target/{tgt.get("id")}',
            'small_molecule_tractability': sm_tract,
            'chemical_probes': probes,
            'clinical_drug_count': kd.get('count', 0),
            'clinical_drugs': drugs,
            'top_diseases': diseases,
            'notice': 'Use lookup_compound(query=<drug name or ChEMBL ID>) or search_pdb to pull structures for any listed clinical drug or chemical probe.',
        }

    # kind == 'disease'
    s_q = """
    query($q: String!) {
      search(queryString: $q, entityNames: ["disease"], page: {index: 0, size: 3}) {
        hits { id name description }
      }
    }
    """
    s_res = await fetch(f'{OPENTARGETS}/graphql', method='POST', json_body={'query': s_q, 'variables': {'q': q}}, timeout_s=15.0)
    hits = ((s_res.get('data') or {}).get('search') or {}).get('hits') or []
    if not hits:
        raise ValueError(f'Open Targets 中未找到疾病 "{q}"，请使用英文疾病名（如 pancreatic ductal adenocarcinoma）')
    did = hits[0]['id']
    d_q = """
    query($id: String!, $n: Int!) {
      disease(efoId: $id) {
        id
        name
        description
        associatedTargets(page: {index: 0, size: $n}) {
          count
          rows {
            score
            datatypeScores { id score }
            target { id approvedSymbol approvedName tractability { label modality value } }
          }
        }
      }
    }
    """
    d_res = await fetch(f'{OPENTARGETS}/graphql', method='POST', json_body={'query': d_q, 'variables': {'id': did, 'n': lim}}, timeout_s=15.0)
    dis = (d_res.get('data') or {}).get('disease') or {}
    assoc = dis.get('associatedTargets') or {}
    targets = []
    for r in (assoc.get('rows') or []):
        tinfo = r.get('target') or {}
        dt = {x['id']: round(float(x['score']), 3) for x in (r.get('datatypeScores') or []) if x.get('score')}
        sm_tr = [x['label'] for x in (tinfo.get('tractability') or []) if x.get('modality') == 'SM' and x.get('value')]
        targets.append({
            'ensembl_id': tinfo.get('id'),
            'symbol': tinfo.get('approvedSymbol'),
            'name': tinfo.get('approvedName'),
            'score': round(float(r.get('score', 0)), 3),
            'evidence': dt,
            'sm_tractable': bool(sm_tr),
            'sm_tractability': sm_tr[:4],
            'url': f'https://platform.opentargets.org/target/{tinfo.get("id")}',
        })
    return {
        'source': 'Open Targets Platform v4',
        'kind': 'disease',
        'efo_id': dis.get('id'),
        'disease_name': dis.get('name'),
        'description': clean(dis.get('description'), 400),
        'url': f'https://platform.opentargets.org/disease/{dis.get("id")}',
        'total_associated_targets': assoc.get('count', 0),
        'targets': targets,
    }


# ---- 4. ClinicalTrials.gov v2 Pipeline Intelligence -------------------------
async def search_clinical_trials(
    query: str,
    *,
    condition: Optional[str] = None,
    phase: Optional[str] = None,
    recruiting_only: bool = False,
    limit: int = 6,
) -> Dict[str, Any]:
    """Query ClinicalTrials.gov v2 for latest clinical-stage drug candidates and trial statuses."""
    q = (query or '').strip()
    if len(q) < 2:
        raise ValueError('临床试验检索关键词过短')
    lim = max(1, min(10, int(limit)))
    params: Dict[str, Any] = {
        'query.term': q,
        'pageSize': lim,
        'sort': 'LastUpdatePostDate:desc',
    }
    if condition:
        params['query.cond'] = condition.strip()
    if recruiting_only:
        params['filter.overallStatus'] = 'RECRUITING'
    if phase:
        pnorm = phase.strip().upper().replace(' ', '')
        if pnorm in ('PHASE1', 'PHASE2', 'PHASE3', 'PHASE4', 'EARLY_PHASE1'):
            params['filter.advanced'] = f'AREA[Phase]{pnorm}'

    data = await fetch(f'{CLINICALTRIALS}/studies', params=params, timeout_s=15.0)
    studies = data.get('studies') or []
    rows = []
    for st in studies:
        ps = st.get('protocolSection') or {}
        idm = ps.get('identificationModule') or {}
        stm = ps.get('statusModule') or {}
        dsm = ps.get('designModule') or {}
        spm = ps.get('sponsorCollaboratorsModule') or {}
        arm = ps.get('armsInterventionsModule') or {}
        cdm = ps.get('conditionsModule') or {}
        desc = ps.get('descriptionModule') or {}
        nct = idm.get('nctId') or ''
        intervs = [
            f"{iv.get('name')} ({iv.get('type')})" if iv.get('type') else iv.get('name')
            for iv in (arm.get('interventions') or [])[:5]
            if iv.get('name')
        ]
        rows.append({
            'nct_id': nct,
            'url': f'https://clinicaltrials.gov/study/{nct}' if nct else None,
            'title': clean(idm.get('briefTitle') or idm.get('officialTitle'), 300),
            'phases': dsm.get('phases') or [],
            'status': stm.get('overallStatus'),
            'last_update': (stm.get('lastUpdatePostDateStruct') or {}).get('date'),
            'sponsor': (spm.get('leadSponsor') or {}).get('name'),
            'conditions': (cdm.get('conditions') or [])[:4],
            'interventions': intervs,
            'summary': clean(desc.get('briefSummary'), 400),
        })
    return {
        'source': 'ClinicalTrials.gov v2',
        'query': q,
        'condition': condition,
        'results': rows,
        'count': len(rows),
        'retrieved_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'notice': 'Clinical trial registry metadata sorted by most recent update. Extract drug intervention names and verify structures with lookup_compound.',
    }


# ---- 5. PubChem Prior-Art / Structural Novelty & Patent Screening -----------
async def check_prior_art(
    smiles: str,
    *,
    threshold: int = 85,
    max_hits: int = 5,
) -> Dict[str, Any]:
    """Screen a SMILES for exact/analog matches and linked PatentID filings in PubChem."""
    from .studio_chem import canonical, similarity

    smi = canonical(smiles)
    thr = max(75, min(100, int(threshold)))
    cap = max(1, min(8, int(max_hits)))

    cids: List[int] = []
    try:
        sim_data = await fetch(
            f'{PUBCHEM}/compound/fastsimilarity_2d/smiles/cids/JSON',
            params={'Threshold': thr, 'MaxRecords': cap},
            method='POST',
            form_data={'smiles': smi},
            timeout_s=20.0,
        )
        cids = [int(c) for c in ((sim_data.get('IdentifierList') or {}).get('CID') or [])[:cap]]
    except Exception as exc:
        # PubChem returns HTTP 404 PUGREST.NotFound when zero compounds match above threshold
        if '404' not in str(exc):
            raise

    if not cids:
        return {
            'source': 'PubChem 2D Similarity + PatentID Xrefs',
            'query_smiles': smi,
            'threshold': thr,
            'novelty_status': 'structurally_novel_at_threshold',
            'hit_count': 0,
            'hits': [],
            'caveat': 'No PubChem compounds found above the requested 2D Tanimoto threshold. This is a preliminary prior-art screen only and does not cover Markush genus patent claims or unpublished filings; formal FTO requires legal patent search.',
        }

    cid_csv = ','.join(str(c) for c in cids)
    props_res, syn_res = await asyncio.gather(
        fetch(f'{PUBCHEM}/compound/cid/{cid_csv}/property/IsomericSMILES,CanonicalSMILES,ConnectivitySMILES,Title,IUPACName/JSON', timeout_s=15.0),
        fetch(f'{PUBCHEM}/compound/cid/{cid_csv}/xrefs/PatentID/JSON', timeout_s=15.0),
        return_exceptions=True,
    )

    from rdkit import Chem
    from rdkit.Chem.inchi import MolToInchiKey

    q_mol = Chem.MolFromSmiles(smi)
    q_inchikey = MolToInchiKey(q_mol) if q_mol is not None else None

    prop_map: Dict[int, Dict[str, Any]] = {}
    if isinstance(props_res, dict):
        for p in (props_res.get('PropertyTable') or {}).get('Properties') or []:
            prop_map[int(p['CID'])] = p

    patent_lookup_ok = isinstance(syn_res, dict)
    pat_map: Dict[int, List[str]] = {}
    if patent_lookup_ok:
        for info in (syn_res.get('InformationList') or {}).get('Information') or []:
            cid_k = info.get('CID')
            if cid_k is not None:
                pat_map[int(cid_k)] = list(info.get('PatentID') or [])

    hits: List[Dict[str, Any]] = []
    exact_match_hit = None
    for cid in cids:
        p = prop_map.get(cid) or {}
        h_raw = p.get('SMILES') or p.get('IsomericSMILES') or p.get('CanonicalSMILES') or p.get('ConnectivitySMILES')
        h_smi = None
        tani = None
        is_exact = False
        if h_raw:
            try:
                h_smi = canonical(h_raw)
                tani = round(float(similarity(smi, h_smi)), 3)
                hmol = Chem.MolFromSmiles(h_smi)
                h_ik = MolToInchiKey(hmol) if hmol is not None else None
                is_exact = bool(q_inchikey and h_ik and q_inchikey == h_ik)
            except Exception:
                h_smi = h_raw
        pats = pat_map.get(cid, []) if patent_lookup_ok else None
        priority_pats = [x for x in (pats or []) if x.startswith(('WO-', 'US-', 'EP-', 'CN-'))]
        sample_pats = (priority_pats or (pats or []))[:6] if patent_lookup_ok else []
        hit_obj = {
            'cid': cid,
            'url': f'https://pubchem.ncbi.nlm.nih.gov/compound/{cid}',
            'name': clean(p.get('Title') or p.get('IUPACName') or f'CID {cid}', 140),
            'smiles': h_smi,
            'exact_inchikey_match': is_exact,
            'rdkit_tanimoto': tani,
            'patent_count': len(pats) if pats is not None else None,
            'sample_patents': sample_pats,
        }
        if is_exact and exact_match_hit is None:
            exact_match_hit = hit_obj
        hits.append(hit_obj)

    hits.sort(key=lambda x: (1 if x['exact_inchikey_match'] else 0, x['rdkit_tanimoto'] if x['rdkit_tanimoto'] is not None else -1.0), reverse=True)
    top_tani = hits[0].get('rdkit_tanimoto') or 0.0
    if not patent_lookup_ok:
        status = 'exact_known_compound_patent_check_unavailable' if exact_match_hit else 'close_known_analog_patent_check_unavailable'
    elif exact_match_hit:
        status = 'exact_known_compound_patented' if (exact_match_hit['patent_count'] or 0) > 0 else 'exact_known_compound'
    elif any((h['patent_count'] or 0) > 0 for h in hits):
        status = 'close_patented_analog'
    else:
        status = 'close_known_analog_no_patent_listed'

    return {
        'source': 'PubChem 2D Similarity + PatentID Xrefs',
        'query_smiles': smi,
        'query_inchikey': q_inchikey,
        'threshold': thr,
        'patent_lookup_status': 'ok' if patent_lookup_ok else 'unavailable',
        'novelty_status': status,
        'max_rdkit_tanimoto': top_tani,
        'hit_count': len(hits),
        'hits': hits,
        'caveat': 'Preliminary prior-art screen based on PubChem 2D similarity, stereochemistry-aware InChIKey equality, and linked PatentID records. Does NOT cover Markush genus claims, non-indexed patents, or recent unpublished applications; formal FTO requires legal patent search.',
    }
