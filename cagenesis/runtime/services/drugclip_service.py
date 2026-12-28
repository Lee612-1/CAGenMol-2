"""DrugCLIP encode service for the demo backend (runs in the `drugclip` env).

The demo uses a bounded, length-prefixed JSON protocol (no network pickle
deserialization), and provides the `encode_pocket` op to turn a parsed pocket
(atoms + coords, computed cheaply on the genmol side) into the model inputs:

    {"op": "encode_pocket", "atoms": [str], "coords": [[x,y,z], ...]}
      -> {"pocket_emb": ndarray(128,) f32, "pocket_atoms_h": ndarray(L,512) f32}
    {"op": "encode_mols", "smiles": [str]}  -> {"embs": ndarray(N,128) f32}
    {"op": "ping"}                          -> {"ok": True}
    {"op": "bye"}                           -> closes connection

Launch (drugclip env, one GPU):
    CUDA_VISIBLE_DEVICES=0 conda run -n drugclip python \
        demo/backend/services/drugclip_service.py \
        --checkpoint <checkpoint_best.pt> --dict_dir <DrugCLIP/data> --port 5556
"""
import argparse
import os
import json
import socket
import sys
import time
import traceback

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
    if len(payload)>8*1024**2:raise ValueError('response too large')
    sock.sendall(len(payload).to_bytes(4, "big") + payload)

def _read_request(sock):
    length=int.from_bytes(_recv_n(sock,4),'big')
    if not 0<length<=8*1024**2:raise ValueError('invalid request length')
    request=json.loads(_recv_n(sock,length))
    if not isinstance(request,dict):raise ValueError('invalid request')
    return request

def _encode_response(value):
    return json.dumps(value,default=lambda obj:obj.tolist(),allow_nan=False,separators=(',',':')).encode('utf-8')


def _handle(req: dict, enc, batch_size: int) -> dict:
    op = req.get("op")
    if op == "ping":
        return {"ok": True}
    if op == "encode_mols":
        smis = req.get("smiles") or []
        if not smis:
            return {"embs": np.zeros((0, 128), dtype=np.float32)}
        atom_list, coord_list, idx_map = [], [], []
        for i, smi in enumerate(smis):
            ac = enc._smiles_to_atoms_coords(smi)
            if ac is None:
                continue
            atom_list.append(ac[0]); coord_list.append(ac[1]); idx_map.append(i)
        embs_full = np.zeros((len(smis), 128), dtype=np.float32)
        if atom_list:
            embs = enc.encode_mols_batch(atom_list, coord_list, batch_size=batch_size)
            for k, i in enumerate(idx_map):
                embs_full[i] = embs[k]
        return {"embs": embs_full}
    if op == "encode_pocket":
        atoms = list(req["atoms"])
        coords = [list(map(float, c)) for c in req["coords"]]
        if not atoms:
            raise ValueError("encode_pocket: empty atoms")
        emb = np.asarray(enc.encode_pocket(atoms, coords), dtype=np.float32)   # (128,)
        atoms_h, _mask = enc.encode_pocket_atoms(atoms, coords)                # (L,512),(L,)
        atoms_h = np.asarray(atoms_h, dtype=np.float32)
        return {"pocket_emb": emb, "pocket_atoms_h": atoms_h}
    return {"error": f"bad op {op}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--dict_dir", required=True)
    ap.add_argument("--repo", default=None, help="DrugCLIP repo root (or env DRUGCLIP_REPO)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5556)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch_size", type=int, default=32)
    args = ap.parse_args()

    if args.repo:
        os.environ["DRUGCLIP_REPO"] = args.repo

    here = os.path.dirname(os.path.abspath(__file__))
    # repo tools dir: demo/backend/services -> repo/tools
    tools = os.path.abspath(os.path.join(here, "..", "..", "..", "tools"))
    sys.path.insert(0, tools)
    from drugclip_encoder import DrugCLIPEncoder

    if os.environ.get('CAGEN_DRUGCLIP_GPU_MIB'):
        import torch
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(int(os.environ['CAGEN_DRUGCLIP_GPU_MIB'])*1024**2/total)

    print(f"==> loading DrugCLIP ckpt {args.checkpoint}")
    enc = DrugCLIPEncoder(checkpoint=args.checkpoint, dict_dir=args.dict_dir,
                          device=args.device)
    print(f"==> ready (batch={args.batch_size})")

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((args.host, args.port))
    srv.listen(8)
    print(f"==> listening on tcp://{args.host}:{args.port} "
          f"(ops: ping, encode_mols, encode_pocket)")

    while True:
        try:
            conn, addr = srv.accept()
            conn.settimeout(30)
            while True:
                try:
                    req = _read_request(conn)
                    if req.get("op") == "bye":
                        break
                    t0 = time.time()
                    resp = _handle(req, enc, args.batch_size)
                    if req.get("op") in ("encode_pocket", "encode_mols"):
                        print(f"    {req.get('op')} in {time.time()-t0:.2f}s")
                    _send(conn, _encode_response(resp))
                except ConnectionError:
                    break
                except Exception as e:
                    print(f"    ERROR: {e}")
                    traceback.print_exc()
                    try:
                        _send(conn, _encode_response({"error": str(e)}))
                    except Exception:
                        break
                    break  # invalid frames are never reused as another request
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
