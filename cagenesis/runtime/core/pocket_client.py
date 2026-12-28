"""Client for the DrugCLIP pocket-encode service (crosses the env boundary).

The generation/docking backend runs in the `genmol` env (torch 2.6) and cannot
import the DrugCLIP encoder (torch 1.13 + unicore). This client uses bounded JSON
with `services/drugclip_service.py`, which runs in the `drugclip` env. It is
intentionally separate from the research script's legacy pickle protocol.

Protocol: each message = 4-byte big-endian length + UTF-8 JSON body (max 8 MiB).
Ops:
  {"op": "encode_pocket", "atoms": [str], "coords": [[x,y,z]]}
     -> {"pocket_emb": ndarray(128,), "pocket_atoms_h": ndarray(L,512)}
  {"op": "encode_mols", "smiles": [str]}  -> {"embs": ndarray(N,128)}
  {"op": "ping"}                          -> {"ok": True}

Pocket *parsing* (pocket_from_pdb) is pure-python and runs on the genmol side;
only the neural encode crosses the socket.
"""
from __future__ import annotations

import json
import socket
import struct
import numpy as np
from typing import Dict, List, Sequence

from .config import settings


class PocketServiceError(RuntimeError):
    pass


def _recv_n(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise PocketServiceError("connection closed mid-message")
        buf.extend(chunk)
    return bytes(buf)


def _roundtrip(payload: dict, host: str, port: int, timeout: float) -> dict:
    try:
        with socket.create_connection((host, port), timeout=timeout) as sock:
            sock.settimeout(timeout)
            body = json.dumps(payload,allow_nan=False).encode('utf-8')
            if len(body)>8*1024**2:raise PocketServiceError('pocket request too large')
            sock.sendall(struct.pack(">I", len(body)) + body)
            (n,) = struct.unpack(">I", _recv_n(sock, 4))
            if not 0<n<=8*1024**2:raise PocketServiceError('invalid pocket response length')
            resp = json.loads(_recv_n(sock, n))
            if not isinstance(resp,dict):raise PocketServiceError('invalid pocket response')
    except (OSError, socket.timeout, ValueError) as e:
        raise PocketServiceError(
            f"cannot reach drugclip service at {host}:{port} ({e}); "
            f"start it with demo/backend/services/run_drugclip_service.sh") from e
    if isinstance(resp, dict) and resp.get("error"):
        raise PocketServiceError(resp["error"])
    for name in ('pocket_emb','pocket_atoms_h','embs'):
        if name in resp:resp[name]=np.asarray(resp[name],dtype=np.float32)
    return resp


class PocketClient:
    def __init__(self, host: str = None, port: int = None, timeout: float = None):
        self.host = host or settings.drugclip.host
        self.port = port or settings.drugclip.port
        self.timeout = timeout or settings.drugclip.connect_timeout_s

    def ping(self) -> bool:
        try:
            r = _roundtrip({"op": "ping"}, self.host, self.port, 5.0)
            return bool(r.get("ok"))
        except PocketServiceError:
            return False

    def encode_pocket(self, atoms: Sequence[str], coords: Sequence[Sequence[float]]) -> Dict:
        """Return {'pocket_emb': (128,), 'pocket_atoms_h': (L,512)} float32 ndarrays."""
        r = _roundtrip(
            {"op": "encode_pocket",
             "atoms": list(atoms),
             "coords": [list(map(float, c)) for c in coords]},
            self.host, self.port, self.timeout)
        if "pocket_emb" not in r:
            raise PocketServiceError(f"unexpected response keys: {list(r)}")
        return r

    def encode_mols(self, smiles: List[str]):
        r = _roundtrip({"op": "encode_mols", "smiles": list(smiles)},
                       self.host, self.port, self.timeout)
        return r["embs"]
