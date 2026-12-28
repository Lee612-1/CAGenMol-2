"""Run in the independently configured ADMET-AI Python environment, on CPU."""
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sys
import time


def main():
    if version('admet-ai') != '2.0.1':
        raise RuntimeError('This adapter is pinned to ADMET-AI 2.0.1; validate other versions before enabling')
    import torch
    from rdkit import Chem
    from admet_ai import ADMETModel
    from admet_ai.constants import DEFAULT_MODELS_DIR, DEFAULT_ADMET_PATH
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if torch.cuda.is_available():
        raise RuntimeError('ADMET worker requires CPU isolation')
    source, dest = map(Path, sys.argv[1:3])
    smiles = json.loads(source.read_text())
    started = time.monotonic()
    model = ADMETModel(num_workers=0, drugbank_path=None)
    predictions = model.predict(smiles=smiles)
    # Match by molecule identity, never by row position (invalids may be dropped).
    rows = []
    for smi, values in predictions.iterrows():
        row = json.loads(values.to_json())  # NaN becomes null, never a passing result.
        rows.append(dict(smiles=Chem.MolToSmiles(Chem.MolFromSmiles(smi)), values=row))
    import pandas as pd
    metadata = pd.read_csv(DEFAULT_ADMET_PATH).fillna('')
    fields = ['id', 'name', 'category', 'task_type', 'units', 'url']
    endpoints = {r['id']: {k: r[k] for k in fields if k != 'id'}
                 for r in metadata.to_dict('records') if r['id'] in predictions.columns}
    hashes = {}
    for path in sorted(Path(DEFAULT_MODELS_DIR).rglob('*')):
        if path.is_file():
            digest = hashlib.sha256()
            with path.open('rb') as handle:
                for chunk in iter(lambda: handle.read(1024**2), b''):
                    digest.update(chunk)
            hashes[str(path.relative_to(DEFAULT_MODELS_DIR))] = digest.hexdigest()
    provenance = dict(model='ADMET-AI', version=version('admet-ai'),
                      chemprop=version('chemprop'), checkpoint_sha256=hashes,
                      device='cpu', num_threads=2, num_workers=0,
                      endpoint_metadata_sha256=hashlib.sha256(Path(DEFAULT_ADMET_PATH).read_bytes()).hexdigest())
    dest.write_text(json.dumps(dict(rows=rows, endpoints=endpoints, provenance=provenance,
                                   elapsed_seconds=round(time.monotonic()-started, 3)), allow_nan=False))


if __name__ == '__main__':
    main()
