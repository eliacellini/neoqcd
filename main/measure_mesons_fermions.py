"""Pion correlators and the PCAC quark mass on stored N_f = 2 Wilson configurations.

For every ensemble (--ensemble NAME=PREFIX[,PREFIX...]: checkpoints written by `io.save_state`, e.g.
main_hmc.py's <out>/checkpoint) every gauge field of every checkpoint batch is one configuration,
and the configurations are taken as single configurations of independent chains. On each one,
--n-sources point sources (times spread evenly over T, t_k = floor(k T / n), spatial points drawn
from --source-seed; the same sites on every configuration) give the propagators
(`mesons.PointPropagator`, 12 solves per source batched over the configurations of a checkpoint,
the fast even-odd solver, by default the fused hop and mixed precision) and the zero-momentum
correlators C_PP(tau), C_AP(tau) and tr S(y; y) (`mesons.meson_correlators`, `mesons.local_trace`;
conventions, normalisations and the time orientation in the module doc and doc/fermions.md section
5i). The kappa and time boundary are those of the checkpoints unless --kappa is given.

Analysis (`mesons.analyse_correlators`): per chain the mean over its sources, then the delete-one
jackknife over chains for C_PP, C_AP, the cosh effective mass m_eff(tau), the PCAC mass
m_PCAC(tau) (symmetric derivative, bare, unimproved) and their window averages, the reflection
checks C_PP(tau) = C_PP(T - tau), C_AP(tau) = -C_AP(T - tau), and the source-group check (first half
of the sources against the second half, paired by chain). The plaquette of every configuration
is recorded (it identifies the ensemble).

Sources are the outer loop: all configurations get source k before source k + 1, and the outputs
are rewritten after every source, so a run stopped by --deadline (epoch seconds; no new source is
started when the last source's duration would cross deadline - --reserve) keeps the complete
sources. Outputs in --out: results.json (arguments, per ensemble the checkpoints, couplings,
plaquettes, sources, solver statistics, times and the analysis) and <NAME>.npz (pp, ap
(configurations, sources, T) in the physical time tau of each source; trace_re, trace_im
(configurations, sources); residual, iterations (sources, 12, configurations); sites).
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

from neoqcd.fermions import mesons
from neoqcd.fermions._gauge import mean_plaquette, plaquette_fields
from neoqcd.fermions.io import atomic_json_save, load_state, source_info, write_npz
from neoqcd.fermions.lattice import Geometry


def parse_ensemble(text):
    name, _, paths = text.partition("=")
    prefixes = [p for p in paths.split(",") if p]
    if not name or not prefixes or "/" in name:
        raise argparse.ArgumentTypeError(f"--ensemble needs NAME=PREFIX[,PREFIX...], got {text!r}")
    return name, prefixes


def parse_window(text):
    if text is None:
        return None
    lo, hi = (int(v) for v in text.split(","))
    return lo, hi


def source_sites(geometry, n, seed):
    """n sites: t_k = floor(k T / n), spatial coordinates uniform from a seeded generator."""
    #  [: :]  one generator, one draw per source, the same sites on every configuration
    rng = np.random.default_rng(int(seed))
    sites = []
    for k in range(int(n)):
        xs = rng.integers(0, geometry.L, size=geometry.D - 1)
        sites.append(((k * geometry.T) // n,) + tuple(int(v) for v in xs))
    return sites


def load_ensemble(prefixes):
    """Links of every checkpoint (CPU) and the common geometry, beta, kappa and time sign."""
    parts, metas = [], []
    for p in prefixes:
        U, meta, _ = load_state(p, device="cpu")
        if meta.get("fermions") != "wilson":
            raise ValueError(f"{p}: fermions {meta.get('fermions')!r}, the meson measurement is for Wilson runs")
        parts.append(U)
        metas.append(meta)
    keys = ("geometry", "beta", "kappa", "time_sign")
    for m, p in zip(metas[1:], prefixes[1:]):
        for k in keys:
            if m[k] != metas[0][k]:
                raise ValueError(f"{p}: {k} = {m[k]} differs from {prefixes[0]} ({metas[0][k]})")
    g = metas[0]["geometry"]
    return parts, metas, Geometry(g["D"], g["T"], g["L"], g["N"])


def plaquettes(parts, geometry, device):
    out = []
    for U in parts:
        for i in range(U.shape[0]):
            Ud = U[i:i + 1].to(device)
            out.append(float(mean_plaquette(plaquette_fields(Ud, geometry.D), geometry.N)[0].item()))
            del Ud
    return out


def sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def measure(name, prefixes, args, results, out_dir):
    parts, metas, geo = load_ensemble(prefixes)
    kappa = float(metas[0]["kappa"]) if args.kappa is None else float(args.kappa)
    time_sign = float(metas[0]["time_sign"])
    batches = [U.shape[0] for U in parts]
    n_cfg = sum(batches)
    if n_cfg < 2:
        raise ValueError(f"ensemble {name}: {n_cfg} configuration(s); the jackknife over chains needs two")
    sites = source_sites(geo, args.n_sources, args.source_seed)
    T, n_src, n_comp = geo.T, len(sites), geo.spin * geo.N
    plaq = plaquettes(parts, geo, args.device)
    entry = {
        "checkpoints": prefixes, "trajectories": [m["trajectory"] for m in metas], "batches": batches,
        "geometry": {"D": geo.D, "T": geo.T, "L": geo.L, "N": geo.N}, "beta": metas[0]["beta"],
        "kappa": kappa, "kappa_checkpoint": metas[0]["kappa"], "time_sign": time_sign, "configurations": n_cfg,
        "plaquette": {"mean": float(np.mean(plaq)), "err": float(np.std(plaq, ddof=1) / math.sqrt(n_cfg)),
                      "per_config": plaq},
        "sources": [], "complete": False, "seconds": {}, "solver": {},
    }
    results["ensembles"][name] = entry
    print(f"=== {name}: {n_cfg} configurations from {len(prefixes)} checkpoint(s) {geo.lattice}, beta "
          f"{entry['beta']}, kappa {kappa}, time_sign {time_sign:+g}, plaquette {entry['plaquette']['mean']:.6f}"
          f"({entry['plaquette']['err'] * 1e6:.0f}e-6); sources {sites}", flush=True)
    pp = np.full((n_cfg, n_src, T), np.nan)
    ap = np.full((n_cfg, n_src, T), np.nan)
    tr = np.full((n_cfg, n_src), np.nan, dtype=np.complex128)
    residual = np.full((n_src, n_comp, n_cfg), np.nan)
    iterations = np.zeros((n_src, n_comp, n_cfg), dtype=np.int64)
    imag, kernels, loops, solves = 0.0, set(), 0, 0
    t_start, last = time.time(), None
    for k, site in enumerate(sites):
        if args.deadline and last is not None and time.time() + last > args.deadline - args.reserve:
            print(f"=== {name}: deadline, stopping after {k} source(s)", flush=True)
            break
        t0 = time.time()
        offset = 0
        for U in parts:
            chunk = U.shape[0] if args.chunk <= 0 else args.chunk
            for i in range(0, U.shape[0], chunk):
                Uc = U[i:i + chunk].to(args.device)
                P = mesons.PointPropagator(Uc, kappa, geo, time_sign, method=args.method, precision=args.precision,
                                           kernel=args.kernel, tol=args.tol, max_iter=args.max_iter,
                                           check_every=args.check_every, inner_tol=args.inner_tol)
                prop, info = P.propagator(site)
                c = mesons.meson_correlators(prop, site)
                sl = slice(offset + i, offset + i + Uc.shape[0])
                pp[sl, k] = c["PP"].cpu().numpy()
                ap[sl, k] = c["AP"].cpu().numpy()
                tr[sl, k] = mesons.local_trace(prop, site).cpu().numpy()
                residual[k, :, sl] = info["residual"].cpu().numpy()
                iterations[k, :, sl] = info["iterations"].cpu().numpy()
                imag = max(imag, c["imag"])
                kernels.add(P.resolved_kernel)
                loops += P.stats["loop_iterations"]
                solves += P.stats["solves"]
                del prop, P, Uc, c
            offset += U.shape[0]
        sync(args.device)
        last = time.time() - t0
        n_done = k + 1
        entry["sources"] = [list(s) for s in sites[:n_done]]
        entry["seconds"] = {"total": time.time() - t_start, "per_source": (time.time() - t_start) / n_done}
        entry["solver"] = {
            "method": args.method, "precision": args.precision, "kernel": sorted(kernels), "tol": args.tol,
            "batched_solves": solves, "loop_iterations": loops,
            "iterations_mean": float(iterations[:n_done].mean()), "iterations_max": int(iterations[:n_done].max()),
            "residual_max": float(np.nanmax(residual[:n_done])), "imag_max": imag,
        }
        entry["complete"] = n_done == n_src
        entry["analysis"] = mesons.analyse_correlators(
            pp[:, :n_done], ap[:, :n_done], trace=tr[:, :n_done].real,
            meff_window=parse_window(args.meff_window), pcac_window=parse_window(args.pcac_window))
        # atomic: rewritten after every source, a kill during the write keeps the previous sources
        write_npz(out_dir / f"{name}.npz", dict(
            pp=pp[:, :n_done], ap=ap[:, :n_done], trace_re=tr[:, :n_done].real, trace_im=tr[:, :n_done].imag,
            residual=residual[:n_done], iterations=iterations[:n_done], sites=np.array(sites[:n_done]),
            plaquette=np.array(plaq)))
        atomic_json_save(results, out_dir / "results.json")
        a = entry["analysis"]
        print(f"=== {name}: source {k} {site} done in {last:.1f} s (mean CG {iterations[k].mean():.0f}, "
              f"max residual {np.nanmax(residual[k]):.1e}); m_eff window {a['m_eff_window']['value']} "
              f"+- {a['m_eff_window']['err']}, m_PCAC window {a['m_pcac_window']['value']} "
              f"+- {a['m_pcac_window']['err']}", flush=True)
    return entry


def report(name, entry):
    a = entry.get("analysis")
    if a is None:
        return
    print(f"--- {name}: {a['chains']} chains x {a['sources_per_chain']} sources, T = {a['T']}")
    print("tau  C_PP              C_AP              m_eff            m_PCAC")
    for t in range(a["T"] // 2 + 1):
        row = f"{t:3d}  {a['C_PP']['mean'][t]:.6e}({a['C_PP']['err'][t]:.1e})  "
        row += f"{a['C_AP']['mean'][t]:+.6e}({a['C_AP']['err'][t]:.1e})  "
        if t < a["T"] // 2:
            v, e = a["m_eff"]["value"][t], a["m_eff"]["err"][t]
            row += f"{v if v is None else round(v, 5)} +- {e if e is None else round(e, 5)}  "
        if t >= 1:
            v, e = a["m_pcac"]["value"][t - 1], a["m_pcac"]["err"][t - 1]
            row += f"   {v if v is None else round(v, 5)} +- {e if e is None else round(e, 5)}"
        print(row)
    print(f"m_eff window {a['meff_window']}: {a['m_eff_window']}; m_PCAC window {a['pcac_window']}: "
          f"{a['m_pcac_window']}; reflection max |pull| PP {a['reflection']['PP_even']['max_abs_pull']:.2f}, "
          f"AP {a['reflection']['AP_odd']['max_abs_pull']:.2f}; C_PP min {a['C_PP_min']:.3e}")
    if "source_groups" in a:
        g = a["source_groups"]
        print(f"source groups: C_PP max |pull| {g['C_PP_rel_diff']['max_abs_pull']:.2f}, m_eff diff "
              f"{g['m_eff_window_diff']}, m_PCAC diff {g['m_pcac_window_diff']}")
    sys.stdout.flush()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ensemble", type=parse_ensemble, action="append", required=True,
                   help="NAME=PREFIX[,PREFIX...] (repeatable): checkpoints of one ensemble")
    p.add_argument("--kappa", type=float, default=None, help="valence kappa (default: the checkpoints')")
    p.add_argument("--n-sources", type=int, default=4)
    p.add_argument("--source-seed", type=int, default=0)
    p.add_argument("--method", choices=mesons.METHODS, default="fast")
    p.add_argument("--precision", choices=mesons.PRECISIONS, default="mixed")
    p.add_argument("--kernel", choices=("fast", "auto", "cuda", "cpu"), default="auto",
                   help="hop of the fast method: torch ('fast') or the fused kernel of fused.py")
    p.add_argument("--tol", type=float, default=1e-10, help="CG tolerance on the even-odd normal equation")
    p.add_argument("--max-iter", type=int, default=20000)
    p.add_argument("--check-every", type=int, default=10)
    p.add_argument("--inner-tol", type=float, default=1e-6)
    p.add_argument("--chunk", type=int, default=0, help="gauge fields per solve batch (0: a whole checkpoint)")
    p.add_argument("--meff-window", default=None, help="tau range lo,hi of the m_eff average (default T/4,T/2-1)")
    p.add_argument("--pcac-window", default=None, help="tau range lo,hi of the m_PCAC average (default T/4,T/2)")
    p.add_argument("--deadline", type=float, default=0.0, help="epoch seconds; 0 = none")
    p.add_argument("--reserve", type=float, default=60.0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    if args.n_sources < 1:
        p.error("--n-sources must be at least 1")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {"args": {k: v for k, v in vars(args).items() if k != "ensemble"},
               "ensemble_args": [[n, ps] for n, ps in args.ensemble], "ensembles": {},
               "run": {"script": "main/measure_mesons_fermions.py", "argv": list(sys.argv[1:] if argv is None else argv),
                       "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "torch": torch.__version__, **source_info()}}
    for name, prefixes in args.ensemble:
        entry = measure(name, prefixes, args, results, out_dir)
        report(name, entry)
    atomic_json_save(results, out_dir / "results.json")
    print(f"=== results in {out_dir / 'results.json'}")
    return results


if __name__ == "__main__":
    main()
