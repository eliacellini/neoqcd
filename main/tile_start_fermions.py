"""Start configurations for a larger lattice from thermalised configurations of a smaller one, tiled
periodically, and a check of how much a run started from them has forgotten the tiling
(doc/fermions.md section 5h, "16^4 ensemble").

tile
----
The configurations of one or more checkpoints of main_hmc.py (`--source`, same lattice, gauge group
and couplings) are pooled in checkpoint order, then replica order. `--batch` of them are picked:
`--select first` takes the first ones; `--select zero-charge` sorts the pool by |Q| rounded to the
nearest integer (stable, so the pool order breaks ties) and takes the first ones, Q being the clover
charge after `--cooling-steps` sweeps of Wilson cooling (`_gauge.topological_charge`, 60 as in the
SNF paper). Each pick is repeated `--tile` times in every direction, U'(n) = U(n mod extent), and the
batch is written with `io.save_state` at trajectory 0 with the couplings of the sources and
extra.tiled = {sources (prefix, trajectory, batch, sha256 of the .pt), picks (source, replica),
charges of the picks, tile, select, cooling_steps}. `main_hmc.py --start-config` takes it like any
checkpoint of the larger lattice.

Why the tiled field is a valid start: a periodic gauge field repeated periodically is a gauge field
of the larger lattice in which every plaquette is a plaquette of the source, so its gauge action
density is the source's. The fermion boundary phase is not stored in the links: the half-lattice
operator multiplies a copy of the time links at t = 0 by the sign when it gathers them
(`lattice.fermion_boundary_links` in `fast.HalfLatticeWilson._gather_links`, also used by the fused
kernels), and checkpoints hold the bare links, so the tiled field carries no boundary sign and the
larger lattice gets its own antiperiodic time boundary. The tiled field is not an equilibrium field
of the larger lattice: it is exactly periodic with the small period, its cooled charge is
tile^D times the source's (a source with Q = 1 gives Q = 16 on 16^4, far in the tail there; hence
`--select zero-charge`), and its fermion weight is that of a special point. HMC removes all of
this; `inspect` measures how far.

inspect
-------
For every configuration of a checkpoint (`--config`): the mean plaquette, the cooled charge Q
(`--cooling-steps`, 0 = skip) and the translation correlation of the local plaquette field at the
tile period P (`--period`, default half the time extent),

    C_mu = cov_x(p(x), p(x + P e_mu)) / var_x(p(x)),   p(x) = sum_planes Re tr U_p(x) / (N n_planes),

1 for a tiled field and 0 within about V^-1/2 once the periodicity is forgotten (C is gauge
invariant), and the Polyakov loop along every direction mu averaged over its slice,

    P_mu = < (1/N) tr prod_{t=0}^{n_mu - 1} U_mu(x + t e_mu) >_{x_mu = 0}   (gauge links only),

which tells an ordered (small-box, high-temperature-like) field from a disordered one: a tiled
field's loop along mu is the square of the source's (L(x)^2 for the source loop L(x)), so a source
whose loops are ordered gives an ordered tiled start that the run must disorder. The result is
printed and written as JSON (`--json`).
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from neoqcd.fermions import _gauge  # noqa: E402
from neoqcd.fermions.io import load_state, save_state  # noqa: E402
from neoqcd.fermions.lattice import Geometry  # noqa: E402

SELECTIONS = ("first", "zero-charge")
COUPLINGS = ("beta", "kappa", "mass", "fermions", "time_sign")


def checkpoint_prefix(path):
    """A run directory names <dir>/checkpoint; a prefix or a .pt / .json file names that prefix."""
    path = Path(path)
    if path.is_dir():
        path = path / "checkpoint"
    elif path.suffix in (".pt", ".json"):
        path = path.with_suffix("")
    return path.resolve()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def tile_links(U, tile):
    """(B, D, lattice..., N, N) -> the same field repeated `tile` times along every lattice direction."""
    D = U.shape[1]
    return U.repeat((1, 1) + (int(tile),) * D + (1, 1))


def charges(U, cooling_steps, device, chunk=None):
    """Cooled clover charge of every configuration, (B,) numpy float64 (`chunk` at a time on `device`;
    default: 2^18 sites at a time, i.e. 4 configurations of 16^4, 64 of 8^4)."""
    if chunk is None:
        chunk = max(1, (1 << 18) // int(np.prod(U.shape[2:2 + U.shape[1]])))
    out = []
    for start in range(0, U.shape[0], int(chunk)):
        part = U[start:start + int(chunk)].to(device)
        out.append(_gauge.topological_charge(part, cooling_steps=cooling_steps).double().cpu())
        del part
    return torch.cat(out).numpy()


def pick(Q, batch, select):
    """Indices of the pool taken by --select: the first `batch`, or (zero-charge) the first `batch`
    of the pool sorted by |round(Q)|, stable."""
    if select == "first":
        return list(range(batch))
    order = np.argsort(np.abs(np.rint(np.asarray(Q, dtype=np.float64))), kind="stable")
    return [int(i) for i in order[:batch]]


def plaquette_density(U, D, N):
    """p(x) = sum over planes of Re tr U_p(x) / (N n_planes), (B, lattice) float64."""
    fields = _gauge.plaquette_fields(U, D)
    return sum(fields).double() / (N * len(fields))


def translation_correlation(p, period):
    """C_mu (module doc) of a (B, lattice) field for every direction: (B, D) numpy."""
    B, D = p.shape[0], p.dim() - 1
    dims = tuple(range(1, D + 1))
    q = p - p.mean(dim=dims, keepdim=True)
    var = (q * q).mean(dim=dims)
    out = [((q * torch.roll(q, int(period), dims=1 + mu)).mean(dim=dims) / var) for mu in range(D)]
    return torch.stack(out, 1).cpu().numpy()


def polyakov_loops(U, D, N):
    """P_mu (module doc) of every configuration and direction: (B, D) complex numpy."""
    out = []
    for mu in range(D):
        links = U[:, mu].movedim(1 + mu, 1)  # (B, n_mu, the other directions..., N, N)
        loop = links[:, 0]
        for t in range(1, links.shape[1]):
            loop = loop @ links[:, t]
        tr = torch.diagonal(loop, dim1=-2, dim2=-1).sum(-1) / N
        out.append(tr.reshape(tr.shape[0], -1).mean(1))
    return torch.stack(out, 1).cpu().numpy()


def run_tile(args):
    if args.tile < 1:
        raise SystemExit("--tile must be >= 1")
    sources, pool = [], []
    first_meta = None
    for path in args.source:
        prefix = checkpoint_prefix(path)
        U, meta, _ = load_state(prefix, device="cpu")
        if first_meta is None:
            first_meta = meta
        elif meta["geometry"] != first_meta["geometry"] or any(meta.get(k) != first_meta.get(k) for k in COUPLINGS):
            raise SystemExit(f"--source {prefix}: lattice or couplings differ from the first source")
        sources.append({"checkpoint": str(prefix), "trajectory": int(meta["trajectory"]), "batch": int(U.shape[0]),
                        "sha256_pt": sha256(prefix.with_suffix(".pt"))})
        pool.extend((len(sources) - 1, r, U[r]) for r in range(U.shape[0]))
    if args.batch < 1 or args.batch > len(pool):
        raise SystemExit(f"--batch {args.batch}: the sources hold {len(pool)} configurations")
    links = torch.stack([u for _, _, u in pool])
    Q = None
    if args.select == "zero-charge":
        Q = charges(links, args.cooling_steps, args.device)
    chosen = pick(Q, args.batch, args.select)
    g = first_meta["geometry"]
    big = Geometry(g["D"], g["T"] * args.tile, g["L"] * args.tile, g["N"])
    U = tile_links(links[chosen], args.tile)
    tiled ={"sources": sources, "picks": [[pool[i][0], pool[i][1]] for i in chosen], "tile": int(args.tile),
             "select": args.select, "cooling_steps": int(args.cooling_steps) if Q is not None else None,
             "charges": None if Q is None else [float(Q[i]) for i in chosen],
             "pool_charges": None if Q is None else [float(q) for q in Q]}
    save_state(args.out, U, geometry=big, beta=first_meta["beta"], fermions=first_meta["fermions"], trajectory=0,
               time_sign=first_meta.get("time_sign", -1.0), kappa=first_meta.get("kappa"),
               mass=first_meta.get("mass"), extra={"tiled": tiled})
    for b, i in enumerate(chosen):
        q = "" if Q is None else f", cooled charge {Q[i]:+.3f} -> {Q[i] * args.tile ** g['D']:+.2f} tiled"
        print(f"configuration {b}: source {pool[i][0]} replica {pool[i][1]}{q}", flush=True)
    if Q is not None:
        print(f"pool charges (rounded): {np.rint(Q).astype(int).tolist()}", flush=True)
    print(f"wrote {args.out} ({big.lattice}, batch {U.shape[0]})", flush=True)
    return {"out": str(args.out), "tiled": tiled}


def run_inspect(args):
    U, meta, _ = load_state(checkpoint_prefix(args.config), device=args.device)
    g = meta["geometry"]
    D, N = g["D"], g["N"]
    period = args.period if args.period is not None else g["T"] // 2
    p = plaquette_density(U, D, N)
    C = translation_correlation(p, period)
    P = polyakov_loops(U, D, N)
    #  o---o---o---o   p(x) against p(x + P e_mu): 1 while the copies are still copies
    #  |   |   |   |
    #  o---o---o---o
    out = {"config": str(checkpoint_prefix(args.config)), "trajectory": meta.get("trajectory"),
           "lattice": meta.get("lattice"), "period": int(period),
           "plaquette": p.mean(dim=tuple(range(1, D + 1))).cpu().numpy().tolist(),
           "translation_correlation": C.tolist(),
           "translation_correlation_mean": C.mean(1).tolist(),
           "noise_level": float(1.0 / np.sqrt(np.prod(meta["lattice"]))),
           "polyakov_re": P.real.tolist(), "polyakov_im": P.imag.tolist(),
           "polyakov_abs_mean": float(np.abs(P).mean())}
    if args.cooling_steps > 0:
        out["cooling_steps"] = int(args.cooling_steps)
        out["charge"] = charges(U, args.cooling_steps, args.device).tolist()
    for b in range(U.shape[0]):
        q = f", Q {out['charge'][b]:+.3f}" if "charge" in out else ""
        print(f"configuration {b}: plaquette {out['plaquette'][b]:.6f}, C(period {period}) per direction "
              f"{np.array2string(C[b], precision=3)}, |P| per direction {np.array2string(np.abs(P[b]), precision=3)}"
              f"{q}", flush=True)
    print(f"mean C {C.mean():.4f} (noise level ~{out['noise_level']:.4f}), mean |P| {out['polyakov_abs_mean']:.4f}, "
          f"mean Re P per direction {np.array2string(P.real.mean(0), precision=4)}", flush=True)
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1))
    return out


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="mode", required=True)
    t = sub.add_parser("tile", help="tile thermalised configurations to a larger lattice")
    t.add_argument("--source", nargs="+", required=True, help="checkpoints (prefix, file or run directory)")
    t.add_argument("--tile", type=int, default=2, help="repeats per direction")
    t.add_argument("--batch", type=int, required=True, help="configurations to write")
    t.add_argument("--select", choices=SELECTIONS, default="first")
    t.add_argument("--cooling-steps", type=int, default=60)
    t.add_argument("--out", required=True, help="checkpoint prefix of the tiled batch")
    i = sub.add_parser("inspect", help="plaquette, cooled charge and tiling memory of a checkpoint")
    i.add_argument("--config", required=True)
    i.add_argument("--period", type=int, default=None, help="translation of the correlation (default T/2)")
    i.add_argument("--cooling-steps", type=int, default=60, help="0: no charge")
    i.add_argument("--json", default=None)
    for q in (t, i):
        q.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    return run_tile(args) if args.mode == "tile" else run_inspect(args)


if __name__ == "__main__":
    main()
