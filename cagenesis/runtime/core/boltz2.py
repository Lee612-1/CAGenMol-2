"""Optional, bounded Boltz-2 structure/affinity predictions for verified candidates."""
from __future__ import annotations
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import re
import shutil
import subprocess
import threading
import time
import uuid
from .config import settings
from .studio_chem import canonical
from .model_process import exclusive, model_env, run_process

AA3 = dict(zip('ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL MSE'.split(), 'ARNDCQEGHILKMFPSTWYVM'))
BOLTZ_SEMANTICS = {
    'affinity_pred_value': 'predicted log10(IC50 in micromolar); lower indicates stronger predicted binding',
    'affinity_probability_binary': 'predicted binder-vs-decoy probability; not a probability of clinical success',
}

class Boltz2ValidationError(ValueError):
    pass


class Boltz2ResourceError(Boltz2ValidationError):
    """An admission/runtime refusal, distinct from invalid scientific input."""
    pass


def enabled():
    return os.environ.get('CAGEN_BOLTZ2_ENABLED', '0') == '1'


def executable():
    return os.environ.get('CAGEN_BOLTZ2_BIN', 'boltz')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024**2), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _chain_sequences(pdb_path, limit=1024):
    """Use observed residues from the first coordinate model; SEQRES may contain gaps."""
    chains, seen = {}, set()
    for raw in Path(pdb_path).read_text().splitlines():
        if raw.startswith('ENDMDL'):
            break
        if not raw.startswith(('ATOM  ', 'HETATM')):
            continue
        name, chain = raw[17:20].strip(), raw[21:22]
        if raw[16:17] not in (' ', 'A') or (raw.startswith('HETATM') and name != 'MSE'):
            continue
        if name not in AA3:
            raise Boltz2ValidationError('nonstandard protein residue requires explicit preparation')
        residue = (chain, raw[22:27])
        if residue not in seen:
            seen.add(residue)
            chains.setdefault(chain, []).append(AA3[name])
    if not chains:
        raise Boltz2ValidationError('receptor PDB has no standard protein residues')
    if limit is not None and sum(map(len, chains.values())) > limit:
        raise Boltz2ValidationError('prepared receptor exceeds the 1024-residue service limit')
    return {chain: ''.join(aa) for chain, aa in chains.items()}


def _pocket_contacts(receptor, chains, center, limit=16):
    if len(center) != 3 or any(not math.isfinite(float(v)) for v in center):
        raise Boltz2ValidationError('invalid pocket center')
    residues, distances = {}, {}
    for line in receptor.read_text().splitlines():
        if line.startswith('ENDMDL'): break
        if not line.startswith(('ATOM  ', 'HETATM')) or line[16:17] not in (' ', 'A'): continue
        if line[17:20].strip() not in AA3: continue
        if line.startswith('HETATM') and line[17:20].strip() != 'MSE': continue
        chain = line[21:22]
        if chain not in chains: continue
        key = (chain, line[22:27])
        known = residues.setdefault(chain, {})
        known.setdefault(key, len(known)+1)
        xyz = [float(line[start:start+8]) for start in (30,38,46)]
        distance = sum((a-float(b))**2 for a,b in zip(xyz,center))
        if distance <= 36:
            distances[key] = min(distance, distances.get(key, float('inf')))
    if not distances:
        raise Boltz2ValidationError('no observed protein residue lies within 6 Å of this pocket center')
    return [[f'P{list(chains).index(key[0])}', residues[key[0]][key]]
            for key in sorted(distances, key=distances.get)[:limit]]


def _prepare_template(receptor, destination, chains):
    """Give Boltz an explicit observed sequence; retain coordinates and an ID map."""
    residues = {chain: {} for chain in chains}
    for line in receptor.read_text().splitlines():
        if line.startswith('ENDMDL'): break
        if not line.startswith(('ATOM  ', 'HETATM')) or line[16:17] not in (' ', 'A'): continue
        chain, name = line[21:22], line[17:20].strip()
        if chain not in residues or name not in AA3: continue
        if line.startswith('HETATM') and name != 'MSE': continue
        residue = residues[chain].setdefault(line[22:27], {'name': name, 'atoms': {}})
        residue['atoms'].setdefault(line[12:16], line)
    lines, mapping = [], []
    for chain, entries in residues.items():
        names = [entry['name'] for entry in entries.values()]
        for start in range(0, len(names), 13):
            lines.append(f'SEQRES {start//13+1:3d} {chain} {len(names):4d}  '+ ' '.join(names[start:start+13]))
    serial = 0
    for chain, entries in residues.items():
        for number, (original, entry) in enumerate(entries.items(), 1):
            mapping.append(dict(chain=chain, original_residue=original.strip(), template_residue=number, name=entry['name']))
            for line in entry['atoms'].values():
                serial += 1
                lines.append(f'{line[:6]}{serial:5d}{line[11:16]} {line[17:22]}{number:4d} {line[27:]}')
        serial += 1
        lines.append(f'TER   {serial:5d}      {entry["name"]:3s} {chain}{number:4d}')
    lines.append('END')
    destination.write_text('\n'.join(lines)+'\n')
    destination.with_suffix('.mapping.json').write_text(json.dumps(dict(
        sequence_scope='observed residues only; unresolved sequence is not inferred',
        coordinates='unchanged from prepared receptor', residues=mapping), indent=2)+'\n')
    return destination.resolve()


def make_input(receptor_pdb, smiles, destination, *, use_msa_server=False, pocket_center=None, protein_chains=None):
    receptor = Path(receptor_pdb).resolve()
    if not receptor.is_file() or receptor.suffix.lower() != '.pdb':
        raise Boltz2ValidationError('a prepared PDB receptor is required; raw mmCIF must be prepared first')
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    all_chains = _chain_sequences(receptor, limit=None)
    if protein_chains:
        if not set(protein_chains) <= all_chains.keys():
            raise Boltz2ValidationError('selected protein chain is absent from this receptor')
        if pocket_center is not None:
            contacts = _pocket_contacts(receptor,all_chains,pocket_center,limit=None)
            touching = {list(all_chains)[int(chain[1:])] for chain,_ in contacts}
            if not touching <= set(protein_chains):
                raise Boltz2ValidationError('chain selection omits a chain contacting the prepared pocket')
    chains = {key: seq for key, seq in all_chains.items() if not protein_chains or key in protein_chains}
    if sum(map(len, chains.values())) > 1024:
        raise Boltz2ValidationError('prepared receptor exceeds the 1024-residue service limit')
    template = _prepare_template(receptor, destination.with_name(destination.stem+'_receptor.pdb'), chains)
    payload = dict(version=1, sequences=[{'protein': dict(id=f'P{i}', sequence=seq,
        **({} if use_msa_server else {'msa': 'empty'}))} for i, seq in enumerate(chains.values())],
        templates=[{'pdb': str(template)}], properties=[{'affinity': {'binder': 'L'}}])
    payload['sequences'].append({'ligand': {'id':'L', 'smiles':canonical(smiles)}})
    if pocket_center is not None:
        payload['constraints'] = [{'pocket': dict(binder='L', contacts=_pocket_contacts(receptor,chains,pocket_center),
                                                  max_distance=6.0, force=False)}]
    destination.write_text(json.dumps(payload, indent=2)+'\n')
    return payload


def inspect_target(pocket_id):
    from . import visitors
    visitors.require('pockets',pocket_id)
    with (settings.paths.work_root/'pockets'/(pocket_id+'.pkl')).open('rb') as handle:
        record=pickle.load(handle)
    receptor=Path(record['receptor_pdb'])
    chains=_chain_sequences(receptor,limit=None)
    contacts=_pocket_contacts(receptor,chains,record['ligand_center'],limit=None)
    touching={list(chains)[int(chain[1:])] for chain,_ in contacts}
    return dict(pocket_id=pocket_id,boltz_enabled=enabled(),protein_chains=[
        dict(id=k,observed_residues=len(v),contacts_pocket=k in touching) for k,v in chains.items()],
        total_observed_residues=sum(map(len,chains.values())),service_residue_limit=1024,
        pocket_contact_chains=sorted(touching),
        notice='The full receptor is the default. An explicit chain selection must include every chain within 6 Å of the prepared pocket. Omitting other partners changes the modeled biological context; record that scope and do not claim full-complex validation.')


def _affinity_file(out_dir, stem=None):
    pattern = f'boltz_results_{stem}/predictions/{stem}/affinity_{stem}.json' if stem else 'boltz_results_*/predictions/*/affinity_*.json'
    files = list(Path(out_dir).glob(pattern))
    if len(files) != 1:
        raise Boltz2ValidationError('expected exactly one matching affinity JSON output')
    return files[0]


def _read_affinity(path):
    data = json.loads(Path(path).read_text())
    values = {k: data.get(k) for k in BOLTZ_SEMANTICS}
    if any(isinstance(v, bool) or not isinstance(v, (int,float)) or not math.isfinite(v) for v in values.values()):
        raise Boltz2ValidationError('affinity output is missing finite required fields')
    if not 0 <= values['affinity_probability_binary'] <= 1:
        raise Boltz2ValidationError('affinity probability is outside [0,1]')
    return values


def _source_is_owned_and_exact(candidate, owner):
    from .jobs import job_manager
    from . import visitors
    job = job_manager.get(candidate.get('source_job_id'))
    if job is None or job.status.value != 'done' or not visitors.owns(job.owner_id) or (visitors.SHARED and job.owner_id != owner):
        return False, 'source job is missing, incomplete, or not owned by this workspace'
    row = next((r for r in (job.result or {}).get('candidates',[]) if r.get('rank') == candidate.get('source_rank')), None)
    if row is None:
        return False, 'source rank is absent from the completed job'
    if canonical(row.get('smiles','')) != canonical(candidate.get('smiles','')):
        return False, 'candidate SMILES does not match its source job/rank'
    return True, None


def gpu_preflight(gpu, *, running=False, own_pid=None):
    if not re.fullmatch(r'GPU-[a-fA-F0-9-]+', gpu):
        raise Boltz2ValidationError('Boltz requires an explicitly assigned GPU UUID')
    query = lambda cols: subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu='+cols,'--format=csv,noheader,nounits'], text=True, timeout=5)
    free, utilization = map(int, next(csv.reader(query('memory.free,utilization.gpu').splitlines())))
    if free < (16384 if running else 32768):
        raise Boltz2ResourceError('GPU memory reserve would fall below 16 GiB')
    apps = subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True,timeout=5)
    other = {r[1].strip() for r in csv.reader(apps.splitlines()) if len(r)>=2 and r[0].strip()==gpu and r[1].strip()!=str(own_pid)}
    shared = os.environ.get('CAGEN_BOLTZ2_ALLOW_IDLE_SHARED', '0') == '1'
    if other and shared:
        # Account for each foreign PID; total GPU utilization includes our own work.
        index = query('index').strip()
        samples = 1 if running else 3
        monitor = subprocess.check_output(['nvidia-smi','pmon','-i',index,'-s','um','-c',str(samples),'-d','1'],text=True,timeout=8)
        seen = {pid: 0 for pid in other}
        for line in monitor.splitlines():
            fields = line.split()
            if len(fields) < 5 or fields[0].startswith('#') or fields[1] not in other: continue
            if fields[3] != '0' or fields[4] != '0':
                raise Boltz2ResourceError('a shared GPU process is active; validation deferred/stopped')
            seen[fields[1]] += 1
        if any(count < samples for count in seen.values()):
            raise Boltz2ResourceError('cannot confirm that every shared GPU process is idle')
    elif other:
        raise Boltz2ResourceError('another compute process is using the assigned GPU; validation deferred/stopped')
    if not running and utilization > 10:
        raise Boltz2ResourceError('assigned GPU is computing; validation deferred')
    mem = dict(line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines())
    if int(mem['MemAvailable'].split()[0]) < 32768*1024:
        raise Boltz2ResourceError('server RAM reserve is below 32 GiB')
    min_disk_gib = max(1, int(os.environ.get('CAGEN_DISK_MIN_FREE_GIB', '20')))
    if shutil.disk_usage(settings.paths.work_root).free < min_disk_gib*1024**3:
        raise Boltz2ResourceError(f'server disk reserve is below {min_disk_gib} GiB')
    return dict(gpu_uuid=gpu, free_mib=free, utilization=utilization, idle_sharing=shared,
                admitted_idle_pids=sorted(other))


def prepared_cache():
    cache = Path(os.environ.get('CAGEN_BOLTZ2_CACHE', '/nonexistent')).resolve()
    manifest = cache / 'manifest.json'
    if not manifest.is_file() or not (cache/'mols').is_dir():
        raise Boltz2ValidationError('Boltz model cache has not been prepared and pinned')
    data = json.loads(manifest.read_text())
    if data.get('boltz_version') != '2.2.1':
        raise Boltz2ValidationError('unsupported Boltz package version')
    for name in ('mols.tar','boltz2_conf.ckpt','boltz2_aff.ckpt'):
        if not (cache/name).is_file() or sha256(cache/name) != data.get('sha256',{}).get(name):
            raise Boltz2ValidationError('Boltz cache checksum mismatch or missing model')
    return cache, data


def run_validation(*, pocket_id, candidates, owner, use_msa_server=False, timeout_s=900, cancel=None, protein_chains=None):
    if not enabled():
        return dict(status='unavailable', tool='boltz-2', reason='Boltz-2 is not enabled; no prediction was run.', results=[])
    if not re.fullmatch('[a-f0-9]{12}', pocket_id) or not 1 <= len(candidates) <= 8:
        raise Boltz2ValidationError('invalid pocket or candidate count')
    from . import visitors
    visitors.require('pockets', pocket_id)
    with (settings.paths.work_root/'pockets'/(pocket_id+'.pkl')).open('rb') as handle:
        record = pickle.load(handle)  # trusted, server-prepared artifact only
    for item in candidates:
        ok, reason = _source_is_owned_and_exact(item, owner)
        if not ok:
            raise Boltz2ValidationError(reason)
    gpu = os.environ.get('CAGEN_BOLTZ2_GPU', '')
    lock_root = Path(os.environ.get('CAGEN_MODEL_LOCK_DIR', str(settings.paths.work_root.parent/'.model-locks')))
    if not re.fullmatch(r'GPU-[a-fA-F0-9-]+',gpu):
        raise Boltz2ValidationError('a dedicated GPU UUID must be configured')
    cancel = cancel or threading.Event()
    timeout_s = max(60,min(840,int(timeout_s)))  # total batch, within the chat wall limit
    started = time.monotonic()
    with exclusive(lock_root/('boltz-'+gpu+'.lock')):
        resources = gpu_preflight(gpu)
        cache, manifest = prepared_cache()
        exe = shutil.which(executable())
        if not exe:
            raise Boltz2ValidationError('Boltz executable is missing')
        ident = uuid.uuid4().hex[:12]
        root = settings.paths.work_root/'boltz2'/ident
        root.mkdir(parents=True)
        visitors.claim('boltz2',ident)
        rows = []
        for index, candidate in enumerate(candidates):
            if cancel.is_set():
                raise InterruptedError('模型任务已取消')
            row = dict(candidate, status='failed')
            try:
                from rdkit import Chem
                if Chem.RemoveHs(Chem.MolFromSmiles(candidate['smiles'])).GetNumAtoms() > 56:
                    raise Boltz2ValidationError('ligand exceeds the service 56-atom affinity limit')
                inp = root/f'candidate_{index:02d}.yaml'
                out = root/f'candidate_{index:02d}_out'
                if record.get('ligand_center') is None:
                    raise Boltz2ValidationError('prepared pocket has no binding-site center')
                make_input(record['receptor_pdb'],candidate['smiles'],inp,use_msa_server=use_msa_server,
                           pocket_center=record['ligand_center'],protein_chains=protein_chains)
                cmd = [exe,'predict',str(inp),'--model','boltz2','--out_dir',str(out),'--cache',str(cache),
                       '--accelerator','gpu','--devices','1','--seed','42','--recycling_steps','3',
                       '--sampling_steps','200','--diffusion_samples','1','--max_parallel_samples','1',
                       '--sampling_steps_affinity','200','--diffusion_samples_affinity','5',
                       '--num_workers','0','--preprocessing-threads','2','--no_kernels']
                if use_msa_server: cmd.append('--use_msa_server')
                remaining = timeout_s-(time.monotonic()-started)
                if remaining <= 0: raise TimeoutError('total Boltz batch time budget exhausted')
                gpu_preflight(gpu)  # cache hashing/preparation can outlast a change in GPU ownership
                run_process(cmd,cwd=root,log=inp.with_suffix('.log'),env=model_env(gpu),cancel=cancel,timeout_s=remaining,
                            health_check=lambda pid: gpu_preflight(gpu,running=True,own_pid=pid))
                affinity = _affinity_file(out,inp.stem)
                structure = affinity.parent/(inp.stem+'_model_0.cif')
                confidence = affinity.parent/('confidence_'+inp.stem+'_model_0.json')
                if not structure.is_file() or not structure.stat().st_size or not confidence.is_file():
                    raise Boltz2ValidationError('missing predicted complex or confidence output')
                conf = json.loads(confidence.read_text())
                row.update(status='ok', **_read_affinity(affinity),
                           confidence={k:conf.get(k) for k in ('confidence_score','ptm','iptm','ligand_iptm')},
                           structure_file=str(structure.relative_to(root)),
                           complex_url=f'/api/studio/predictions/boltz2/{ident}/complex/{index}',
                           interactions_url=f'/api/studio/predictions/boltz2/{ident}/interactions/{index}',
                           pymol_url=f'/api/studio/predictions/boltz2/{ident}/pymol/{index}.pml',
                           input_sha256=sha256(inp))
            except (ValueError, RuntimeError, TimeoutError, OSError) as exc:
                if isinstance(exc,InterruptedError): raise
                row['reason'] = str(exc)[:300]
                if isinstance(exc, Boltz2ResourceError):
                    row['error_code'] = 'resource_unavailable'
            rows.append(row)
            resource_failure = row.get('error_code') == 'resource_unavailable'
            if resource_failure:
                rows.extend(dict(item, status='not_run', error_code='resource_unavailable',
                                 reason='Batch stopped after a resource refusal') for item in candidates[index+1:])
            result = dict(status='ok' if len(rows)==len(candidates) and all(r['status']=='ok' for r in rows) else 'partial' if any(r['status']=='ok' for r in rows) else 'failed',
                tool='boltz-2', validation_id=ident, results=rows, semantics=BOLTZ_SEMANTICS, export_url=f'/api/studio/predictions/boltz2/{ident}/export',
                elapsed_seconds=round(time.monotonic()-started,2),
                provenance=dict(**manifest, resources=resources, seed=42, receptor_sha256=sha256(record['receptor_pdb']),
                                msa_mode='external_server' if use_msa_server else 'single_sequence', sequence_source='observed PDB residues',
                                selected_protein_chains=protein_chains or 'all observed chains',
                                pocket_condition='up to 16 observed residues within 6 Å of the prepared ligand center; soft conditioning'),
                caveat='Computational structure/affinity predictions, not experimental binding. Single-sequence MSA mode and incomplete observed protein sequences can reduce accuracy.')
            if resource_failure:
                result.update(resource_unavailable=True, reason=row['reason'])
            (root/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False))
            if resource_failure:
                break
        return result
