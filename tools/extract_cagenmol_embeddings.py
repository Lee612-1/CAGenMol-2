"""Extract frozen 768-d molecule embeddings from CAGenMolv2's BERT backbone.

Pipeline:
  1. SAFE-encode each SMILES, wrap with the **mol-only** prefix (so no
     property leaks: every scalar slot is UNK).
  2. Forward the wrapped batch through the BERT backbone (frozen, eval,
     no grad).
  3. Pool over the molecule region only — positions
     `PREFIX_LEN_MOLONLY .. L − SUFFIX_LEN` per row — with mean pooling.
     The prefix carries UNK condition tokens and the suffix is `<eom><eos>`;
     both would dilute the molecule signal if included.

Disk cache:
  Embeddings are keyed by SHA1 over the input SMILES so re-runs are
  instant. The cache file is an npz with keys `keys` (SHA1 hex strings)
  and `emb` (float32 [N, 768]).

Usage as a CLI:
    python tools/extract_cagenmol_embeddings.py \\
        --ckpt /home/lyt/cagenmolv2/cagenmol_upload_files/60000.ckpt \\
        --smiles_csv runs/eval_60k/proppred/data/test.csv \\
        --out runs/eval_60k/admet_molnet/_emb_cache/proppred_test.npz \\
        --batch_size 64

Usage as a library:
    from tools.extract_cagenmol_embeddings import EmbedCache
    cache = EmbedCache(ckpt_path, cache_dir)
    emb = cache.get(smiles_list)         # [N, 768] np.ndarray
"""

import argparse
import hashlib
import os
import sys
import time
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import torch


def _sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


class EmbedCache:
    """Frozen-backbone embedding cache keyed by SHA1(smiles).

    Loads the Sampler once, then `get(smiles_list)` returns a [N, 768]
    np.ndarray, hitting disk for keys already computed and only running
    the GPU forward on the new ones. After every batch the cache file is
    re-written so interrupted runs don't lose work.
    """

    def __init__(self, ckpt_path: str, cache_path: Optional[str] = None,
                 device: str = "cuda", mode: str = "mean",
                 cond_mode: str = "none", max_seq_len: int = 128):
        """cond_mode controls what the BERT sees as conditioning input:
            "none"   — all property slots UNK (encoder injects unk_emb).
                       Pure structural representation of the molecule.
            "rdkit5" — compute logp/mw/qed/sa/mr per molecule via RDKit
                       and inject them through the scalar encoder. The
                       molecule "feels" its own labels — only useful as
                       an ablation since at inference time on novel
                       molecules we'd have to compute these labels anyway.

        mode controls how the per-row hidden sequence is reduced:
            "mean"     — mean over PREFIX_LEN_MOLONLY .. attn_sum - SUFFIX_LEN
                         (safe-token region only). Single [768] vector.
            "cls"      — first token. Single [768] vector.
            "mean_all" — mean over every attention_mask=1 position
                         (prefix + safe + suffix). Single [768] vector.
            "seq"      — return the per-row hidden sequence padded to
                         `max_seq_len` plus the valid-length array. Used
                         by attention-pool downstream heads. Cached in
                         fp16 to halve disk usage."""
        from genmol.sampler import Sampler
        print(f"==> loading Sampler {ckpt_path}")
        self.sampler = Sampler(ckpt_path)
        self.sampler.model.eval()
        self.sampler.model.to(device)
        self.device = device
        self.mode = mode
        self.cond_mode = cond_mode
        self.max_seq_len = int(max_seq_len)
        self.cache_path = cache_path
        # Vector cache: {mean, cls, mean_all} share an in-memory dict
        # backed by a .npz file (fits comfortably in RAM at 768-dim).
        self._mem: dict = {}              # sha1 -> [768] float32
        # Sequence cache (mode='seq'): a memmap-backed directory because
        # the fp16 [N, max_seq_len, 768] tensor can easily exceed RAM.
        # In-memory we only keep `sha1 -> row_idx` (~16 bytes per entry).
        # On disk:
        #   <dir>/meta.npz   (keys, lens, max_seq_len, n_rows, capacity)
        #   <dir>/data.f16   (raw fp16 bytes, [capacity, max_seq_len, 768])
        self._seq_idx: dict = {}          # sha1 -> int row index
        self._seq_lens: List[int] = []    # parallel to row index
        self._seq_keys: List[str] = []    # parallel to row index (for save)
        self._seq_memmap = None           # np.memmap [capacity, max_seq_len, 768] fp16
        self._seq_capacity = 0
        if cache_path:
            if mode == "seq":
                self._seq_dir = cache_path if cache_path.endswith(".d") else cache_path + ".d"
                os.makedirs(self._seq_dir, exist_ok=True)
                self._open_seq_cache_dir(initial_capacity=4096)
            elif os.path.exists(cache_path):
                d = np.load(cache_path, allow_pickle=False)
                if "emb" not in d.files:
                    print(f"   cache_path {cache_path} is not a vector cache; ignoring")
                else:
                    for k, v in zip(d["keys"], d["emb"]):
                        self._mem[str(k)] = np.asarray(v, dtype=np.float32)
                    print(f"   cache loaded: {len(self._mem)} entries from {cache_path}")
            else:
                os.makedirs(os.path.dirname(cache_path), exist_ok=True)

        # Lazy: only build the static UNK condition once (only used in cond_mode='none').
        self._cached_unk = None

    # ----- Vector cache save (mean / cls / mean_all) -----
    def _save(self):
        if not self.cache_path:
            return
        if self.mode == "seq":
            self._save_seq_meta()
            return
        if not self._mem:
            return
        target = self.cache_path
        tmp_stem = target + ".tmp"
        keys = list(self._mem.keys())
        emb = np.stack([self._mem[k] for k in keys], axis=0)
        np.savez(tmp_stem, keys=np.asarray(keys), emb=emb.astype(np.float32))
        tmp_real = tmp_stem if tmp_stem.endswith(".npz") else tmp_stem + ".npz"
        os.replace(tmp_real, target)

    # ----- Seq cache (memmap-backed directory) -----
    def _seq_meta_path(self):
        return os.path.join(self._seq_dir, "meta.npz")

    def _seq_data_path(self):
        return os.path.join(self._seq_dir, "data.f16")

    def _open_seq_cache_dir(self, initial_capacity: int):
        """Load existing seq cache directory or initialize a fresh one.
        Constant RAM regardless of cache size — only the row-index dict
        lives in memory; sequences are memmap'd from data.f16."""
        meta = self._seq_meta_path()
        data = self._seq_data_path()
        if os.path.exists(meta) and os.path.exists(data):
            md = np.load(meta, allow_pickle=False)
            L_cached = int(md["max_seq_len"])
            if L_cached != self.max_seq_len:
                print(f"   seq cache max_seq_len mismatch "
                      f"({L_cached} vs {self.max_seq_len}); wiping")
                os.remove(meta); os.remove(data)
            else:
                capacity = int(md["capacity"])
                n_rows = int(md["n_rows"])
                self._seq_capacity = capacity
                self._seq_memmap = np.memmap(
                    data, dtype=np.float16, mode="r+",
                    shape=(capacity, self.max_seq_len, self.sampler.model.config.model.hidden_size),
                )
                keys = list(md["keys"])
                lens = list(md["lens"])
                for i, (k, n) in enumerate(zip(keys[:n_rows], lens[:n_rows])):
                    self._seq_idx[str(k)] = i
                self._seq_keys = [str(k) for k in keys[:n_rows]]
                self._seq_lens = [int(n) for n in lens[:n_rows]]
                print(f"   seq cache loaded (memmap): {n_rows} entries / "
                      f"capacity {capacity}  from {self._seq_dir}")
                return
        # Fresh init
        H = self.sampler.model.config.model.hidden_size
        self._seq_capacity = int(initial_capacity)
        # `np.memmap` with mode='w+' creates and zeros the file.
        self._seq_memmap = np.memmap(
            data, dtype=np.float16, mode="w+",
            shape=(self._seq_capacity, self.max_seq_len, H),
        )
        # No rows yet; meta will be written on first _save_seq_meta.

    def _grow_seq_capacity(self, new_capacity: int):
        """Extend the memmap to a larger capacity in place."""
        H = self._seq_memmap.shape[2]
        self._seq_memmap.flush()
        del self._seq_memmap
        # Extend the file with zero-fill.
        with open(self._seq_data_path(), "r+b") as f:
            f.seek(new_capacity * self.max_seq_len * H * 2 - 1)
            f.write(b"\x00")
        self._seq_capacity = new_capacity
        self._seq_memmap = np.memmap(
            self._seq_data_path(), dtype=np.float16, mode="r+",
            shape=(self._seq_capacity, self.max_seq_len, H),
        )

    def _append_seq_rows(self, keys: List[str], seqs_np: np.ndarray,
                         lens_np: np.ndarray):
        """seqs_np: [B, max_seq_len, 768] fp16. lens_np: [B] int."""
        n_new = len(keys)
        n_cur = len(self._seq_keys)
        if n_cur + n_new > self._seq_capacity:
            grow_to = max(self._seq_capacity * 2, n_cur + n_new + 1024)
            self._grow_seq_capacity(grow_to)
        self._seq_memmap[n_cur:n_cur + n_new] = seqs_np
        for i, (k, n) in enumerate(zip(keys, lens_np)):
            row_idx = n_cur + i
            self._seq_keys.append(k)
            self._seq_lens.append(int(n))
            self._seq_idx[k] = row_idx

    def _save_seq_meta(self):
        if not self.cache_path:
            return
        self._seq_memmap.flush()
        meta = self._seq_meta_path()
        tmp = meta + ".tmp"
        np.savez(tmp,
                 keys=np.asarray(self._seq_keys),
                 lens=np.asarray(self._seq_lens, dtype=np.int32),
                 max_seq_len=np.int32(self.max_seq_len),
                 n_rows=np.int32(len(self._seq_keys)),
                 capacity=np.int32(self._seq_capacity))
        tmp_real = tmp if tmp.endswith(".npz") else tmp + ".npz"
        os.replace(tmp_real, meta)

    def _build_unk_cond(self, B: int):
        """UNK condition (no pocket, every scalar mask=0) for a batch.
        Returns (pocket_cond, scalar_cond, has_pocket). Built once per
        device/dtype to avoid re-allocating each batch."""
        cached = self._cached_unk
        if cached is not None and cached[0].shape[0] == B:
            return cached
        device = self.device
        model = self.sampler.model
        n_scalars = model.n_scalars
        props = torch.zeros(B, n_scalars, device=device)
        mask = torch.zeros(B, n_scalars, device=device)
        has_pocket = torch.zeros(B, dtype=torch.bool, device=device)
        pocket_emb = torch.zeros(B, model.pocket_dim, device=device)
        kwargs = {}
        if getattr(model, "pocket_adapter_type", "linear") == "attn":
            kwargs["pocket_atoms_h"] = torch.zeros(
                B, 1, model.pocket_atom_dim, device=device,
            )
            kwargs["pocket_atoms_mask"] = torch.zeros(
                B, 1, dtype=torch.bool, device=device,
            )
        pocket_cond, scalar_cond = model.build_prefix(
            props, mask, has_pocket, pocket_emb,
            pocket_mask=torch.zeros(B, device=device), **kwargs,
        )
        self._cached_unk = (pocket_cond, scalar_cond, has_pocket)
        return self._cached_unk

    def _rdkit_props_batch(self, mols, n_scalars: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute (props [B, n_scalars], mask [B, n_scalars]) from a
        list of RDKit Mol objects (None -> all zeros, mask=0).

        Fills the first 5 slots (logp/mw/qed/sa/mr per the SCALAR_KEYS
        order). The 6th `user_prop` slot stays UNK."""
        from rdkit.Chem import Crippen, Descriptors, QED, RDConfig
        global _SASCORER
        try:
            _SASCORER  # type: ignore[used-before-assignment]
        except NameError:
            sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
            import sascorer  # noqa: F401
            _SASCORER = sascorer  # type: ignore[assignment]
        B = len(mols)
        props = torch.zeros(B, n_scalars, device=self.device)
        mask = torch.zeros(B, n_scalars, device=self.device)
        for i, mol in enumerate(mols):
            if mol is None:
                continue
            try:
                vals = [
                    float(Crippen.MolLogP(mol)),
                    float(Descriptors.MolWt(mol)),
                    float(QED.qed(mol)),
                    float(_SASCORER.calculateScore(mol)),
                    float(Crippen.MolMR(mol)),
                ]
            except Exception:
                continue
            if any(v != v for v in vals):
                continue
            for j, v in enumerate(vals):
                if j < n_scalars - 1:    # leave the `user_prop` slot UNK
                    props[i, j] = v
                    mask[i, j] = 1.0
        return props, mask

    @torch.no_grad()
    def _forward_batch(self, smiles_list: List[str]) -> np.ndarray:
        """Run the BERT forward on a batch of fresh SMILES; return [B, 768].

        Bad SMILES are replaced with a placeholder ('C') for the tokenize
        step, then their output row is zeroed out — this is the standard
        chemprop/molfeat behavior on parse failures."""
        from genmol.mixed_sequence import PREFIX_LEN_MOLONLY, SUFFIX_LEN
        from rdkit import Chem
        valid_flags = []
        mols = []
        clean_smiles = []
        for s in smiles_list:
            mol = Chem.MolFromSmiles(s) if s else None
            if mol is None or mol.GetNumAtoms() == 0:
                valid_flags.append(False)
                mols.append(None)
                clean_smiles.append("C")    # placeholder; output gets zeroed
            else:
                valid_flags.append(True)
                mols.append(mol)
                clean_smiles.append(s)
        input_ids, attention_mask = self.sampler._tokenize_and_wrap(
            clean_smiles, layout="molonly",
        )
        input_ids = input_ids.to(self.device)
        attention_mask = attention_mask.to(self.device)
        B = input_ids.shape[0]
        if self.cond_mode == "rdkit5":
            model = self.sampler.model
            n_scalars = model.n_scalars
            props, mask = self._rdkit_props_batch(mols, n_scalars)
            has_pocket = torch.zeros(B, dtype=torch.bool, device=self.device)
            pocket_emb = torch.zeros(B, model.pocket_dim, device=self.device)
            kwargs = {}
            if getattr(model, "pocket_adapter_type", "linear") == "attn":
                kwargs["pocket_atoms_h"] = torch.zeros(
                    B, 1, model.pocket_atom_dim, device=self.device,
                )
                kwargs["pocket_atoms_mask"] = torch.zeros(
                    B, 1, dtype=torch.bool, device=self.device,
                )
            pocket_cond, scalar_cond = model.build_prefix(
                props, mask, has_pocket, pocket_emb,
                pocket_mask=torch.zeros(B, device=self.device), **kwargs,
            )
        else:
            pocket_cond, scalar_cond, has_pocket = self._build_unk_cond(B)
        model = self.sampler.model
        out = model.backbone(
            input_ids, attention_mask=attention_mask,
            pocket_cond=pocket_cond, scalar_cond=scalar_cond,
            has_pocket=has_pocket,
            pocket_positions=model.pocket_positions,
            scalar_positions_molonly=model.scalar_positions_molonly,
            scalar_positions_pocket=model.scalar_positions_pocket,
        )
        seq = out["sequence_output"].float()       # [B, L, H]
        attn_sum = attention_mask.sum(dim=1)        # [B], unwrapped lengths
        H = seq.shape[-1]
        # ---- "seq" mode: return padded sequences + lengths ----
        if self.mode == "seq":
            L_max = self.max_seq_len
            # Trim or pad to L_max along the sequence axis.
            if seq.shape[1] >= L_max:
                seq_trim = seq[:, :L_max]
            else:
                pad = torch.zeros(B, L_max - seq.shape[1], H,
                                   device=seq.device, dtype=seq.dtype)
                seq_trim = torch.cat([seq, pad], dim=1)
            lens = attn_sum.clamp(max=L_max).to(torch.int32).cpu().numpy()
            seqs_np = seq_trim.cpu().numpy().astype(np.float16)
            for i, v in enumerate(valid_flags):
                if not v:
                    seqs_np[i] = 0
                    lens[i] = 0
            return seqs_np, lens
        # ---- Pure-vector modes ----
        if self.mode == "cls":
            res = seq[:, 0].cpu().numpy()
        elif self.mode == "mean_all":
            mask_f = attention_mask.unsqueeze(-1).float()    # [B, L, 1]
            num = (seq * mask_f).sum(dim=1)                  # [B, H]
            denom = mask_f.sum(dim=1).clamp(min=1.0)
            res = (num / denom).cpu().numpy()
        else:    # "mean" (safe-token region)
            out_emb = torch.zeros(B, H, device=seq.device, dtype=seq.dtype)
            for b in range(B):
                lo = PREFIX_LEN_MOLONLY
                hi = int(attn_sum[b].item()) - SUFFIX_LEN
                if hi <= lo:
                    out_emb[b] = seq[b, 0]
                else:
                    out_emb[b] = seq[b, lo:hi].mean(dim=0)
            res = out_emb.cpu().numpy()
        for i, v in enumerate(valid_flags):
            if not v:
                res[i] = 0.0
        return res

    def get(self, smiles_list: List[str], batch_size: int = 64):
        """Return embeddings for every input SMILES (in order).

        For mode in {mean, cls, mean_all}: returns [N, 768] float32 ndarray.
        For mode='seq': returns (seqs [N, max_seq_len, 768] float16, lens [N] int32).
        Uses the on-disk cache; only forwards SMILES that aren't already in it.
        """
        keys = [_sha1(s) for s in smiles_list]
        if self.mode == "seq":
            miss_idx = [i for i, k in enumerate(keys) if k not in self._seq_idx]
        else:
            miss_idx = [i for i, k in enumerate(keys) if k not in self._mem]
        if miss_idx:
            print(f"   embed[{self.mode}]: {len(miss_idx)} new / {len(smiles_list)} total")
            t0 = time.time()
            n_save_every = max(8, batch_size * 16)
            n_since_save = 0
            for j in range(0, len(miss_idx), batch_size):
                idxs = miss_idx[j:j+batch_size]
                batch_smi = [smiles_list[i] for i in idxs]
                out = self._forward_batch(batch_smi)
                if self.mode == "seq":
                    seqs_np, lens_np = out
                    batch_keys = [keys[i] for i in idxs]
                    self._append_seq_rows(batch_keys, seqs_np, lens_np)
                else:
                    for i, e in zip(idxs, out):
                        self._mem[keys[i]] = e.astype(np.float32)
                n_since_save += len(idxs)
                if n_since_save >= n_save_every:
                    self._save(); n_since_save = 0
                if (j // batch_size) % 20 == 0:
                    elapsed = time.time() - t0
                    rate = (j + len(idxs)) / max(elapsed, 1e-3)
                    print(f"   {j+len(idxs)}/{len(miss_idx)}  ({rate:.0f} mol/s, "
                          f"{elapsed:.1f}s)")
            self._save()
            print(f"   embedded {len(miss_idx)} new mols in {time.time()-t0:.1f}s")
        if self.mode == "seq":
            # Slice the memmap by row index. The result is a regular
            # in-memory fp16 ndarray that the caller consumes.
            row_idxs = np.asarray([self._seq_idx[k] for k in keys], dtype=np.int64)
            seqs = np.asarray(self._seq_memmap[row_idxs])
            lens = np.asarray([self._seq_lens[i] for i in row_idxs],
                              dtype=np.int32)
            return seqs, lens
        return np.stack([self._mem[k] for k in keys], axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--smiles_csv", required=True,
                    help="CSV with a 'smiles' column (or specify --smiles_col)")
    ap.add_argument("--smiles_col", default="smiles")
    ap.add_argument("--out", required=True, help="output .npz")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--mode", default="mean",
                    choices=["mean", "cls", "mean_all", "seq"])
    ap.add_argument("--cond_mode", default="none", choices=["none", "rdkit5"],
                    help="none: all 5 prop slots UNK. rdkit5: inject "
                         "logp/mw/qed/sa/mr (RDKit-computed) as conditions.")
    ap.add_argument("--max_seq_len", type=int, default=128,
                    help="Only used with --mode seq. BERT sequences padded "
                         "/ truncated to this length and stored as fp16.")
    args = ap.parse_args()

    df = pd.read_csv(args.smiles_csv)
    smiles = df[args.smiles_col].tolist()
    print(f"==> {len(smiles)} SMILES from {args.smiles_csv}")

    cache = EmbedCache(args.ckpt, cache_path=args.out, mode=args.mode,
                       cond_mode=args.cond_mode,
                       max_seq_len=args.max_seq_len)
    out = cache.get(smiles, batch_size=args.batch_size)
    if args.mode == "seq":
        seqs, lens = out
        print(f"==> done.  seqs shape = {seqs.shape}  lens shape = {lens.shape}  "
              f"cache -> {args.out}")
    else:
        print(f"==> done.  embeddings shape = {out.shape}  cache -> {args.out}")


if __name__ == "__main__":
    main()
