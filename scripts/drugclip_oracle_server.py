"""Standalone DrugCLIP encoder server.

Runs in the **drugclip** conda env. Speaks length-prefixed pickle over a
plain TCP socket (so we don't have to install pyzmq in either env).
Receives requests {"op": "encode_mols", "smiles": [...]} and returns
{"embs": [[...], ...]} where each emb is the 128-d L2-normalised molecule
embedding produced by `DrugCLIPEncoder.encode_mols_batch`. Rows whose
RDKit/3D-embedding step failed come back as all-zero vectors (the trainer
filters them via the upstream `valid_mask` already).

Single-threaded by design — the trainer only ever has one in-flight batch.
GPU memory ≈ 2 GB.

Launch with:
    CUDA_VISIBLE_DEVICES=7 conda run -n drugclip python \\
        CAGenMolv2/scripts/drugclip_oracle_server.py \\
        --checkpoint /path/to/checkpoint_best.pt \\
        --dict_dir   /path/to/DrugCLIP/data \\
        --port 5556
"""

import argparse
import os
import pickle
import socket
import sys
import time
import traceback
from typing import List

import numpy as np


def _recv_n(sock, n: int) -> bytes:
    out = b""
    while len(out) < n:
        chunk = sock.recv(min(65536, n - len(out)))
        if not chunk:
            raise ConnectionError("client closed mid-message")
        out += chunk
    return out


def _send(sock, payload: bytes):
    sock.sendall(len(payload).to_bytes(4, "big") + payload)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True,
                    help="DrugCLIP checkpoint_best.pt")
    ap.add_argument("--dict_dir", required=True,
                    help="DrugCLIP/data directory holding dict_mol.txt / dict_pkt.txt")
    ap.add_argument("--repo", default=None,
                    help="DrugCLIP repository root (defaults to env DRUGCLIP_REPO)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5556)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch_size", type=int, default=32,
                    help="DrugCLIP encoder batch — controls GPU memory")
    args = ap.parse_args()

    if args.repo:
        os.environ["DRUGCLIP_REPO"] = args.repo

    # tools/drugclip_encoder.py is the shared encoder wrapper.
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.join(here, "..", "tools"))
    from drugclip_encoder import DrugCLIPEncoder

    print(f"==> loading DrugCLIP ckpt {args.checkpoint}")
    enc = DrugCLIPEncoder(
        checkpoint=args.checkpoint, dict_dir=args.dict_dir, device=args.device,
    )
    print(f"==> ready (batch={args.batch_size})")

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((args.host, args.port))
    srv.listen(8)
    print(f"==> listening on tcp://{args.host}:{args.port}")

    while True:
        try:
            conn, addr = srv.accept()
            print(f"    [+] client {addr}")
            conn.settimeout(600)
            while True:
                try:
                    hdr = conn.recv(4)
                    if len(hdr) < 4:
                        break
                    rest = b""
                    while len(hdr) < 4:
                        more = conn.recv(4 - len(hdr))
                        if not more:
                            break
                        hdr += more
                    if len(hdr) < 4:
                        break
                    L = int.from_bytes(hdr, "big")
                    body = _recv_n(conn, L)
                    req = pickle.loads(body)
                    if req.get("op") == "bye":
                        print(f"    [x] client {addr} disconnected")
                        break
                    if req.get("op") != "encode_mols":
                        _send(conn, pickle.dumps({"error": f"bad op {req.get('op')}"}))
                        continue
                    smis: List[str] = req["smiles"]
                    if not smis:
                        _send(conn, pickle.dumps({"embs": np.zeros((0, 128), dtype=np.float32)}))
                        continue
                    t0 = time.time()
                    # Per-mol prep first (some SMILES fail at the 3D-embed step)
                    atom_list, coord_list, idx_map = [], [], []
                    for i, smi in enumerate(smis):
                        ac = enc._smiles_to_atoms_coords(smi)
                        if ac is None:
                            continue
                        atom_list.append(ac[0]); coord_list.append(ac[1])
                        idx_map.append(i)
                    embs_full = np.zeros((len(smis), 128), dtype=np.float32)
                    if atom_list:
                        embs = enc.encode_mols_batch(
                            atom_list, coord_list, batch_size=args.batch_size,
                        )
                        for k, i in enumerate(idx_map):
                            embs_full[i] = embs[k]
                    dt = time.time() - t0
                    print(f"    encoded {len(idx_map)}/{len(smis)} mols "
                          f"in {dt:.2f}s ({len(idx_map)/max(dt, 1e-3):.0f} mol/s)")
                    _send(conn, pickle.dumps({"embs": embs_full}))
                except ConnectionError:
                    break
                except Exception as e:
                    print(f"    ERROR while handling request: {e}")
                    traceback.print_exc()
                    try:
                        _send(conn, pickle.dumps({"error": str(e)}))
                    except Exception:
                        break
            try:
                conn.close()
            except Exception:
                pass
        except KeyboardInterrupt:
            print("==> shutdown")
            break
        except Exception as e:
            print(f"    accept error: {e}")
            time.sleep(1)


if __name__ == "__main__":
    main()
