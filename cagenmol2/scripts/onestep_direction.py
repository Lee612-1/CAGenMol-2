"""One-step directional test: for each seed, take EXACTLY ONE saliency-
guided (or random-span) edit and ask only 'did the property move in the
requested direction?' -- no target-distance threshold, no hill-climb, no
seed fallback. This isolates the raw directional tendency of a single
model edit under the two masking policies.
"""
import os, sys, argparse, random
import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "scripts"))

import eval_propopt_v2 as V2
from eval_propopt_v3 import SaliencyEFO
DIST_STD = V2.DIST_STD


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(REPO, "ckpt", "generator.ckpt"))
    ap.add_argument("--out_dir", default="runs/eval_100k/propopt_v3/onestep")
    ap.add_argument("--n_seeds", type=int, default=60)
    ap.add_argument("--props", nargs="+", default=["qed", "sa", "logp"])
    ap.add_argument("--directions", nargs="+", default=["up", "down"])
    ap.add_argument("--delta", type=float, default=1.0, help="only sets target for conditioning")
    ap.add_argument("--mask_lo", type=float, default=0.06)
    ap.add_argument("--mask_hi", type=float, default=0.20)
    ap.add_argument("--softmax_temp", type=float, default=0.5)
    ap.add_argument("--randomness", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    from genmol.sampler import Sampler
    print("loading", args.ckpt)
    sampler = Sampler(args.ckpt)
    seeds = V2._de_novo_seeds(sampler, args.n_seeds, args.softmax_temp, args.randomness, 40)
    print(f"{len(seeds)} seeds")

    def one_edit(prop, target, s0, method, rng_seed):
        """Return the property of the single forced edit, or None."""
        if method == "saliency":
            ed = SaliencyEFO(sampler, prop, target, s0,
                             mask_lo=args.mask_lo, mask_hi=args.mask_hi,
                             softmax_temp=args.softmax_temp, randomness=args.randomness,
                             confidence_guided=True, contrastive=True,
                             sal_temp=0.0, seed=rng_seed)
        else:
            ed = V2.PropOptEFO(sampler, prop, target, s0,
                               mask_lo=args.mask_lo, mask_hi=args.mask_hi,
                               softmax_temp=args.softmax_temp, randomness=args.randomness,
                               confidence_guided=True, seed=rng_seed)
        frac = ed._mask_frac_for_parent(s0)
        kids = ed._mutate([s0], [frac])          # exactly one child
        kids = [k for k in kids if k]
        return kids[0] if kids else None

    print(f"\n{'config':14s} {'method':9s} {'n':>3s} {'valid':>5s} {'DIRonly%':>8s} {'dir>=0.5s%':>10s} {'|Δ|/σ':>6s} {'sim':>5s}")
    summ = {}
    for prop in args.props:
        sigma = DIST_STD[prop]
        for direction in args.directions:
            sign = 1.0 if direction == "up" else -1.0
            cfg = f"{prop}_{direction}"
            summ[cfg] = {}
            for method in ["random", "saliency"]:
                nval = ndir = nhalf = 0; adl = []; sims = []
                for i, s0 in enumerate(seeds):
                    p0 = V2._rdkit_prop(s0, prop)
                    if p0 is None:
                        continue
                    target = p0 + sign * args.delta * sigma
                    child = one_edit(prop, target, s0, method, args.seed + i)
                    p1 = V2._rdkit_prop(child, prop) if child else None
                    if p1 is None:
                        continue
                    nval += 1
                    d = p1 - p0
                    ndir += int((d > 0) if direction == "up" else (d < 0))
                    nhalf += int((d >= 0.5*sigma) if direction == "up" else (d <= -0.5*sigma))
                    adl.append(abs(d)/sigma); sims.append(V2._tanimoto(s0, child))
                n = len(seeds)
                do = 100*ndir/nval if nval else 0
                dh = 100*nhalf/nval if nval else 0
                mad = float(np.mean(adl)) if adl else 0
                msim = float(np.mean(sims)) if sims else 0
                summ[cfg][method] = dict(n=n, valid=nval, dir_only=do, dir_half=dh,
                                         abs_delta_sigma=mad, sim=msim)
                print(f"{cfg:14s} {method:9s} {n:3d} {nval:5d} {do:8.1f} {dh:10.1f} {mad:6.2f} {msim:5.2f}")
            print()

    def cmean(metric, method):
        v = [summ[c][method][metric] for c in summ if method in summ[c]]
        return float(np.mean(v)) if v else 0
    print("=== cross-config mean ===")
    for m in ["random", "saliency"]:
        print(f"  {m:9s}  DIRonly={cmean('dir_only',m):.1f}%  dir>=0.5s={cmean('dir_half',m):.1f}%  "
              f"|Δ|/σ={cmean('abs_delta_sigma',m):.2f}  sim={cmean('sim',m):.2f}")

    import json
    with open(os.path.join(args.out_dir, "onestep_summary.json"), "w") as f:
        json.dump({"summary": summ, "args": vars(args)}, f, indent=2)
    print("\n==>", os.path.join(args.out_dir, "onestep_summary.json"))


if __name__ == "__main__":
    main()
