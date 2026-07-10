"""Reusable Python module for DrugCLIP pocket + molecule encoding.

Designed to be imported by the dataset-building scripts and by the inference
helper. Both for encoding pockets and molecules into 128-d embeddings.

Usage:
    enc = DrugCLIPEncoder(
        checkpoint="/path/to/checkpoint_best.pt",
        dict_dir="/path/to/DrugCLIP/data",
        device="cuda",
    )
    pkt_emb = enc.encode_pocket(atoms, coords)        # [128]
    mol_emb = enc.encode_mol(smiles)                  # [128]
    score   = enc.score(pkt_emb, mol_emb)             # scalar cosine

The pocket and mol forwards mirror BindingAffinityModel.forward at
`/home/lyt/cagenmolv2/DrugCLIP/unimol/models/drugclip.py:148-180` but only run
the relevant single-modality branch.

Requires the drugclip conda env: unicore, torch 1.13, rdkit, biopython.
"""

import os
import sys
from typing import List, Optional, Sequence

import numpy as np

DRUGCLIP_REPO = os.environ.get("DRUGCLIP_REPO", "/home/liyanting/cagenmolv2/DrugCLIP")


def _ensure_drugclip_on_path():
    if DRUGCLIP_REPO not in sys.path:
        sys.path.insert(0, DRUGCLIP_REPO)


def _build_pair_features(distance, edge_type):
    """Replica of DrugCLIP's `get_dist_features`.

    DrugCLIP wraps Uni-Mol's pair-feature head; the simplest faithful path is
    to ask the wrapped model to compute it. See drugclip.py:130-131. Here we
    use the GBF / projection of the loaded pocket_model.
    """
    raise NotImplementedError("_build_pair_features should be replaced by "
                              "model.pocket_model.gbf / .gbf_proj when called")


class DrugCLIPEncoder:
    """Frozen DrugCLIP encoder for pockets and molecules.

    Both encoders return L2-normalized 128-d embeddings (after `pocket_project`
    / `mol_project`). Pocket and mol embeddings are compatible: cosine
    similarity is `pkt @ mol`.
    """

    def __init__(self, checkpoint: str, dict_dir: str, device: str = "cuda"):
        _ensure_drugclip_on_path()
        import torch
        from unimol.models.drugclip import BindingAffinityModel
        from unicore.data import Dictionary
        from unicore import checkpoint_utils

        self.device = device
        self.mol_dict = Dictionary.load(os.path.join(dict_dir, "dict_mol.txt"))
        self.pkt_dict = Dictionary.load(os.path.join(dict_dir, "dict_pkt.txt"))
        # Add [MASK] sentinel — DrugCLIP's training pipeline appended one;
        # without it the embedding table shapes mismatch the checkpoint.
        self.mol_dict.add_symbol("[MASK]", is_special=True)
        self.pkt_dict.add_symbol("[MASK]", is_special=True)
        self.pkt_symbols = [self.pkt_dict.symbols[i] for i in range(len(self.pkt_dict))]
        self.mol_symbols = [self.mol_dict.symbols[i] for i in range(len(self.mol_dict))]

        state = checkpoint_utils.load_checkpoint_to_cpu(checkpoint)
        # Newer checkpoints use 'cfg' (omegaconf), older ones use 'args' (Namespace).
        if "cfg" in state and state["cfg"] is not None:
            args = state["cfg"].model
        else:
            args = state["args"]
        model = BindingAffinityModel(args, self.mol_dict, self.pkt_dict)
        model.load_state_dict(state["model"], strict=False)
        # Force `mode = 'infer'` on the submodels so UniMolModel.forward returns
        # the (encoder_rep, encoder_pair_rep) tuple cleanly.
        try:
            model.mol_model.args.mode = "infer"
            model.pocket_model.args.mode = "infer"
        except AttributeError:
            pass
        model.eval()
        model.to(device)
        self.model = model
        self._torch = torch

    # ---- tokenization --------------------------------------------------------

    @staticmethod
    def _pair_feature(distance, edge_type, model, kind: str):
        """Match drugclip.py's GBF computation for either 'pocket' or 'mol'."""
        sub = model.pocket_model if kind == "pocket" else model.mol_model
        gbf_feature = sub.gbf(distance, edge_type)
        return sub.gbf_proj(gbf_feature)

    def _tokens_distance_edge(
        self,
        atoms: Sequence[str],
        coords: Sequence[Sequence[float]],
        symbols: Sequence[str],
        max_atoms: int = 511,
    ):
        torch = self._torch
        symbol_to_id = {s: i for i, s in enumerate(symbols)}
        unk = symbol_to_id.get("[UNK]", 3)
        cls = symbol_to_id["[CLS]"]
        sep = symbol_to_id["[SEP]"]
        pad = symbol_to_id["[PAD]"]

        take = min(len(atoms), max_atoms)
        atoms = list(atoms)[:take]
        coords = np.asarray(coords[:take], dtype=np.float32)
        tok = [symbol_to_id.get(a.upper(), unk) for a in atoms]
        full = [cls] + tok + [sep]
        L = len(full)
        dist = np.zeros((L, L), dtype=np.float32)
        if take:
            diff = coords[:, None, :] - coords[None, :, :]
            d = np.sqrt((diff * diff).sum(axis=-1))
            dist[1:1 + take, 1:1 + take] = d
        tok_arr = np.asarray(full, dtype=np.int64)
        edge = tok_arr[:, None] * len(symbols) + tok_arr[None, :]
        return full, dist, edge, pad

    # ---- pocket encoding -----------------------------------------------------

    def encode_pocket(self, atoms, coords) -> np.ndarray:
        """Single pocket -> [128] (cpu numpy)."""
        return self.encode_pockets_batch([atoms], [coords])[0]

    def encode_pocket_atoms(self, atoms, coords):
        """Single pocket -> ([L, 512] cpu numpy per-atom hidden, [L] bool mask).

        This is the Uni-Mol encoder's per-atom output BEFORE CLS pooling and
        BEFORE the 512->128 CLIP projection — i.e. the richest pocket repr
        DrugCLIP exposes. Use this for the new attention-pool adapter.

        The returned tensor includes only the *atom* rows: the [CLS] / [SEP]
        slots are dropped, and the mask is all-True (no internal padding).
        """
        hs, mask = self.encode_pocket_atoms_batch([atoms], [coords])
        L = int(mask[0].sum())
        return hs[0, :L], mask[0, :L]

    def encode_pocket_atoms_batch(self, atoms_list, coords_list, batch_size: int = 8):
        """List of pockets -> ([N, L_max, 512] per-atom hiddens, [N, L_max] bool mask).

        L_max is the max number of atoms across the input (excluding CLS/SEP);
        rows shorter than that are zero-padded with mask=False.
        """
        torch = self._torch
        N = len(atoms_list)
        per_pocket = []      # list of np arrays [L_i, 512]
        per_pocket_L = []
        with torch.no_grad():
            for i in range(0, N, batch_size):
                tok_list, dist_list, edge_list = [], [], []
                pad = None
                for a, c in zip(atoms_list[i:i + batch_size], coords_list[i:i + batch_size]):
                    tok, dist, edge, pad = self._tokens_distance_edge(a, c, self.pkt_symbols)
                    tok_list.append(tok); dist_list.append(dist); edge_list.append(edge)
                L_max_b = max(len(t) for t in tok_list)
                B = len(tok_list)
                tok_t = torch.full((B, L_max_b), pad, dtype=torch.long)
                dist_t = torch.zeros((B, L_max_b, L_max_b), dtype=torch.float32)
                edge_t = torch.full((B, L_max_b, L_max_b), pad, dtype=torch.long)
                for b, (tok, dist, edge) in enumerate(zip(tok_list, dist_list, edge_list)):
                    L = len(tok)
                    tok_t[b, :L] = torch.tensor(tok, dtype=torch.long)
                    dist_t[b, :L, :L] = torch.from_numpy(dist)
                    edge_t[b, :L, :L] = torch.from_numpy(edge)
                tok_t = tok_t.to(self.device); dist_t = dist_t.to(self.device); edge_t = edge_t.to(self.device)
                src_coord = torch.zeros((B, L_max_b, 3), device=self.device)
                fwd_out = self.model.pocket_model(
                    src_tokens=tok_t,
                    src_distance=dist_t,
                    src_coord=src_coord,
                    src_edge_type=edge_t,
                    features_only=True,
                )
                encoder_rep = fwd_out[0]              # [B, L_max_b, D=512]
                # Drop CLS (position 0) and SEP (last position). The encoder
                # internally truncates `atoms` to <= 511 (max_atoms), so we
                # must use the same cap here.
                for b in range(B):
                    n_atoms = min(len(atoms_list[i + b]), 511)
                    # tok layout per row: [CLS] + atoms + [SEP], so atom slice
                    # is [1 : 1+n_atoms]; the encoder's own L_max_b already
                    # accounts for that.
                    a_slice = encoder_rep[b, 1:1 + n_atoms].cpu().numpy()
                    per_pocket.append(a_slice)
                    per_pocket_L.append(n_atoms)
        L_max = max(per_pocket_L) if per_pocket_L else 0
        D = per_pocket[0].shape[1] if per_pocket else 0
        hs = np.zeros((N, L_max, D), dtype=np.float32)
        mask = np.zeros((N, L_max), dtype=bool)
        for i, (h, L) in enumerate(zip(per_pocket, per_pocket_L)):
            hs[i, :L] = h
            mask[i, :L] = True
        return hs, mask

    def encode_pockets_batch(self, atoms_list, coords_list, batch_size: int = 32) -> np.ndarray:
        """List of pockets -> [N, 128]."""
        torch = self._torch
        N = len(atoms_list)
        out = np.zeros((N, 128), dtype=np.float32)
        with torch.no_grad():
            for i in range(0, N, batch_size):
                tok_list, dist_list, edge_list = [], [], []
                pad = None
                for a, c in zip(atoms_list[i:i + batch_size], coords_list[i:i + batch_size]):
                    tok, dist, edge, pad = self._tokens_distance_edge(a, c, self.pkt_symbols)
                    tok_list.append(tok); dist_list.append(dist); edge_list.append(edge)
                L_max = max(len(t) for t in tok_list)
                B = len(tok_list)
                tok_t = torch.full((B, L_max), pad, dtype=torch.long)
                dist_t = torch.zeros((B, L_max, L_max), dtype=torch.float32)
                edge_t = torch.full((B, L_max, L_max), pad, dtype=torch.long)
                for b, (tok, dist, edge) in enumerate(zip(tok_list, dist_list, edge_list)):
                    L = len(tok)
                    tok_t[b, :L] = torch.tensor(tok, dtype=torch.long)
                    dist_t[b, :L, :L] = torch.from_numpy(dist)
                    edge_t[b, :L, :L] = torch.from_numpy(edge)
                tok_t = tok_t.to(self.device); dist_t = dist_t.to(self.device); edge_t = edge_t.to(self.device)

                # Use UniMolModel's full forward (features_only=True) so it
                # internally builds the right pair-attention mask shape.
                src_coord = torch.zeros((B, L_max, 3), device=self.device)
                fwd_out = self.model.pocket_model(
                    src_tokens=tok_t,
                    src_distance=dist_t,
                    src_coord=src_coord,
                    src_edge_type=edge_t,
                    features_only=True,
                )
                rep = fwd_out[0][:, 0, :]                # encoder_rep, CLS slot
                emb = self.model.pocket_project(rep)
                emb = torch.nn.functional.normalize(emb, dim=-1)
                out[i:i + B] = emb.cpu().numpy()
        return out

    # ---- mol encoding --------------------------------------------------------

    @staticmethod
    def _smiles_to_atoms_coords(smiles: str, max_atoms: int = 128):
        from rdkit import Chem
        from rdkit.Chem import AllChem
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or mol.GetNumAtoms() == 0 or mol.GetNumAtoms() > max_atoms:
            return None
        try:
            mol = Chem.AddHs(mol)
            params = AllChem.ETKDGv3()
            params.randomSeed = 42
            if AllChem.EmbedMolecule(mol, params) < 0:
                return None
            AllChem.MMFFOptimizeMolecule(mol, maxIters=200)
            mol = Chem.RemoveHs(mol)
        except Exception:
            return None
        try:
            conf = mol.GetConformer()
        except ValueError:
            return None
        atoms = [a.GetSymbol() for a in mol.GetAtoms()]
        coords = [[float(conf.GetAtomPosition(i).x),
                   float(conf.GetAtomPosition(i).y),
                   float(conf.GetAtomPosition(i).z)] for i in range(mol.GetNumAtoms())]
        return atoms, coords

    def encode_mol(self, smiles: str) -> Optional[np.ndarray]:
        ac = self._smiles_to_atoms_coords(smiles)
        if ac is None:
            return None
        atoms, coords = ac
        return self.encode_mols_batch([atoms], [coords])[0]

    def encode_mols_batch(self, atoms_list, coords_list, batch_size: int = 32) -> np.ndarray:
        torch = self._torch
        N = len(atoms_list)
        out = np.zeros((N, 128), dtype=np.float32)
        with torch.no_grad():
            for i in range(0, N, batch_size):
                tok_list, dist_list, edge_list = [], [], []
                pad = None
                for a, c in zip(atoms_list[i:i + batch_size], coords_list[i:i + batch_size]):
                    tok, dist, edge, pad = self._tokens_distance_edge(a, c, self.mol_symbols)
                    tok_list.append(tok); dist_list.append(dist); edge_list.append(edge)
                L_max = max(len(t) for t in tok_list)
                B = len(tok_list)
                tok_t = torch.full((B, L_max), pad, dtype=torch.long)
                dist_t = torch.zeros((B, L_max, L_max), dtype=torch.float32)
                edge_t = torch.full((B, L_max, L_max), pad, dtype=torch.long)
                for b, (tok, dist, edge) in enumerate(zip(tok_list, dist_list, edge_list)):
                    L = len(tok)
                    tok_t[b, :L] = torch.tensor(tok, dtype=torch.long)
                    dist_t[b, :L, :L] = torch.from_numpy(dist)
                    edge_t[b, :L, :L] = torch.from_numpy(edge)
                tok_t = tok_t.to(self.device); dist_t = dist_t.to(self.device); edge_t = edge_t.to(self.device)

                src_coord = torch.zeros((B, L_max, 3), device=self.device)
                fwd_out = self.model.mol_model(
                    src_tokens=tok_t,
                    src_distance=dist_t,
                    src_coord=src_coord,
                    src_edge_type=edge_t,
                    features_only=True,
                )
                rep = fwd_out[0][:, 0, :]
                emb = self.model.mol_project(rep)
                emb = torch.nn.functional.normalize(emb, dim=-1)
                out[i:i + B] = emb.cpu().numpy()
        return out

    # ---- convenience ---------------------------------------------------------

    @staticmethod
    def score(pkt_emb: np.ndarray, mol_emb: np.ndarray) -> float:
        """Cosine similarity of two unit-normalized 128-d embeddings."""
        return float(np.dot(pkt_emb, mol_emb))
