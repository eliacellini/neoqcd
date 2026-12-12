"""Pseudofermion noise in the work: the first measurements of doc/pseudofermion_flow.md, section 4
(measurement code of neoqcd.fermions.pf_noise; nothing here builds a sampler, a term or a flow).

Ensembles (beta, kappa_0 = 5.6, 0.153, N_f = 2 Wilson, antiperiodic in time): --hmc4, a 4^4 checkpoint
of main/main_hmc.py (B independent chains, each one configuration), and --config8, the 8^4 checkpoint
(w8f, 16 chains). Maps (note, section 4): (k) kappa jump kappa_0 -> kappa_0 + dk at fixed U (--dks);
(l) one signed stout layer U' = T(U) with its exact log-Jacobian (--rhos); on 4^4 also (s) a single-link
rotation (--thetas, dense only). For each map, K (--K) refreshes per configuration with the same eta for
every estimator: plain (fixed phi), the UV filter at level 1 (a1, a2) = (1, 0) and level 2 (1, 1/2),
and on the focus maps (--focus-dk, --focus-rho) the Hasenbusch split for each --kappa-heavy and, on 8^4,
the filter points of --scan8. 4^4 adds the dense determinant (M1): the exact spectrum of every
estimator, ESS_marg, the predicted 1 + C, the per-sample check of the CG works against the dense ones
(first refresh), the exact factor S_ex dense against its loop formula, the leading-order kappa
coefficient tr_e[(2 - D_hat^-1 - D_hat^-dag)^2], and the dense (a1, a2) scan (--scan4-a1, --scan4-a2).
Sections (--sections): appendix (note Appendix A against dense 4^4 and 6^4 matrices), m4, m8, blocks
(8^4 with --block-size blocks: the block and Schur factors of the DD split, existing classes, for the
focus kappa jump, the global layer and the layer masked to links at block distance d = 1, 2), and the
scaling summary (M4) at the end. Every section is guarded: an exception is logged with its traceback
and the next section runs; results are written after every section.

Outputs in --out: results.json (everything, values and bootstrap errors), table.csv (one row per
volume, map and estimator), scan4.csv, scan8.csv, appendix.csv, blocks.csv, raw_4x4.npz /
raw_8x8.npz (the works dS[c, k] and the gauge parts, for re-analysis), log.txt.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from neoqcd.fermions import pf_noise as pfn  # noqa: E402
from neoqcd.fermions._gauge import mean_plaquette, plaquette_fields  # noqa: E402
from neoqcd.fermions.algebra import expi, random_algebra  # noqa: E402
from neoqcd.fermions.ddhmc import BlockDecomposition  # noqa: E402
from neoqcd.fermions.hmc import WilsonGaugeAction  # noqa: E402
from neoqcd.fermions.io import atomic_json_save, load_state, read_observables  # noqa: E402
from neoqcd.fermions.lattice import Geometry  # noqa: E402

SECTIONS = ("appendix", "m4", "m8", "blocks")
OPENQCD_8 = (0.5661, 0.0005)  # openQCD plaquette at the w8f point (fermions_plan.md, 14 Nov)
STAT_KEYS = ("sigma2_phi", "V_U", "r", "V_tot", "mean_dS", "ess_joint", "ess_2", "ess_4", "ess_8", "ess_16",
             "ess_inf", "C", "sigma2_exact", "ess_marg", "ess_ratio", "one_plus_C_pred", "ess_joint_pred",
             "mean_exp_minus_nu", "mean_nu", "mean_nu_exact", "half_sigma2_exact", "V_U_exact", "V_marg",
             "min_a", "log_second_mean")


def floats(text):
    return [float(x) for x in str(text).split(",") if x.strip()]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hmc4", default=None, help="4^4 checkpoint prefix (main_hmc.py output).")
    p.add_argument("--hmc4-observables", default=None, help="observables.csv of that run (default: next to it).")
    p.add_argument("--config8", default=None, help="8^4 checkpoint prefix.")
    p.add_argument("--beta", type=float, default=5.6)
    p.add_argument("--kappa", type=float, default=0.153)
    p.add_argument("--time-sign", type=float, default=-1.0, choices=(-1.0, 1.0))
    p.add_argument("--K", type=int, default=16, help="Refreshes per configuration.")
    p.add_argument("--dks", default="1.5e-3,0.75e-3,0.375e-3,0.1875e-3")
    p.add_argument("--rhos", default="0.5e-2,1e-2,2e-2,4e-2")
    p.add_argument("--thetas", default="0.05,0.1,0.2", help="Single-link rotations (4^4, dense only).")
    p.add_argument("--kappa-heavy", default="0.14,0.13,0.11")
    p.add_argument("--focus-dk", type=float, default=1.5e-3)
    p.add_argument("--focus-rho", type=float, default=2e-2)
    p.add_argument("--scan4-a1", default="0,0.25,0.5,0.75,1,1.25,1.5")
    p.add_argument("--scan4-a2", default="0,0.25,0.5,0.75,1")
    p.add_argument("--scan8", default="0.5:0.5,0.75:0.5,1:0.25,1:0.75,1.25:0.5")
    p.add_argument("--block-size", type=int, default=4)
    p.add_argument("--block-rho", type=float, default=4e-2, help="rho of the masked layers of the block section.")
    p.add_argument("--sections", default=",".join(SECTIONS))
    p.add_argument("--n-boot", type=int, default=400)
    p.add_argument("--seed", type=int, default=2711)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--kernel", default="auto", help="Hop of the half-lattice operator (pf_noise.even_odd_operator).")
    p.add_argument("--tol", type=float, default=1e-12, help="CG relative residual of every action solve.")
    p.add_argument("--max-iter", type=int, default=5000)
    p.add_argument("--chunk", type=int, default=8, help="Configurations per dense batch (4^4).")
    p.add_argument("--max-configs4", type=int, default=0, help="Use at most this many 4^4 configurations (0: all).")
    p.add_argument("--max-configs8", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    args.sections = [s for s in args.sections.split(",") if s]
    unknown = set(args.sections) - set(SECTIONS)
    if unknown:
        raise SystemExit(f"unknown sections {sorted(unknown)} (known: {SECTIONS})")
    if args.K < 2:
        raise SystemExit("--K must be >= 2 (variances over refreshes)")
    return args


class Run:
    """Logging, result containers and incremental writes."""

    def __init__(self, args):
        self.args = args
        self.out = Path(args.out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.log_handle = open(self.out / "log.txt", "a", encoding="utf-8")
        self.results = {"parameters": {k: v for k, v in vars(args).items()}, "sections": {}}
        self.rows, self.scan4, self.scan8, self.appendix, self.blocks = [], [], [], [], []
        self.raw = {}
        self.t0 = time.time()

    def log(self, *msg):
        line = f"[{time.time() - self.t0:8.1f} s] " + " ".join(str(m) for m in msg)
        print(line, flush=True)
        self.log_handle.write(line + "\n")
        self.log_handle.flush()

    def save(self):
        atomic_json_save(_jsonable(self.results), self.out / "results.json")
        for name, rows in (("table", self.rows), ("scan4", self.scan4), ("scan8", self.scan8),
                           ("appendix", self.appendix), ("blocks", self.blocks)):
            if rows:
                write_csv(self.out / f"{name}.csv", rows)
        for vol, arrays in self.raw.items():
            np.savez(self.out / f"raw_{vol}.npz", **arrays)


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, (np.floating, float)):
        x = float(x)
        return x if math.isfinite(x) else str(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


def write_csv(path, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        w = csv.DictWriter(handle, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})


def mean_sem(x):
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    return float(x.mean()), float(x.std(ddof=1) / math.sqrt(x.size)) if x.size > 1 else float("nan")


def paired_gain(dS_ref, dS_var, n_boot, seed):
    """g = sigma^2(ref) / sigma^2(var) (means over configurations of the per-configuration variances over
    refreshes) with a joint bootstrap over configurations (the two use the same eta)."""
    a = np.asarray(dS_ref).var(axis=1, ddof=1)
    b = np.asarray(dS_var).var(axis=1, ddof=1)
    g = a.mean() / b.mean()
    rng = np.random.default_rng(seed)
    reps = []
    for _ in range(int(n_boot)):
        idx = rng.integers(0, a.size, a.size)
        reps.append(a[idx].mean() / b[idx].mean())
    return float(g), float(np.std(reps, ddof=1))


def choose_device(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def plaquettes(U, geometry):
    return mean_plaquette(plaquette_fields(U, geometry.D), geometry.N).cpu().numpy()


def load_ensemble(path, device, max_configs, run, label):
    U, meta, _ = load_state(path, device=device)
    if max_configs and U.shape[0] > max_configs:
        U = U[:max_configs].contiguous()
    g = meta["geometry"]
    geometry = Geometry(g["D"], g["T"], g["L"], g["N"])
    P = plaquettes(U, geometry)
    info = {"path": str(path), "batch": int(U.shape[0]), "trajectory": meta.get("trajectory"),
            "beta": meta.get("beta"), "kappa": meta.get("kappa"), "time_sign": meta.get("time_sign"),
            "plaquette_per_config": P, "plaquette_mean_sem": mean_sem(P)}
    run.log(f"{label}: {path}: {U.shape[0]} configurations of {geometry.lattice}, trajectory {meta.get('trajectory')}, "
            f"beta {meta.get('beta')}, kappa {meta.get('kappa')}, plaquette {info['plaquette_mean_sem'][0]:.5f}"
            f" +- {info['plaquette_mean_sem'][1]:.5f} (spread over configurations / sqrt(N_c))")
    return U, geometry, info


def stationarity(obs_path, n_windows=6):
    """Plaquette of the 4^4 HMC run in windows of trajectories: mean over the window and the replicas,
    error = spread of the replica means / sqrt(B)."""
    obs = read_observables(obs_path)
    traj, rep, P = obs["traj"].astype(int), obs["replica"].astype(int), obs["plaquette"]
    n_traj, B = traj.max() + 1, rep.max() + 1
    grid = np.full((n_traj, B), np.nan)
    grid[traj, rep] = P
    edges = np.linspace(0, n_traj, n_windows + 1).astype(int)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        per_rep = np.nanmean(grid[lo:hi], axis=0)
        out.append({"from": int(lo), "to": int(hi), "plaquette": float(per_rep.mean()),
                    "error": float(per_rep.std(ddof=1) / math.sqrt(B))})
    return out


# ---- maps -------------------------------------------------------------------------------------------
class Map:
    def __init__(self, kind, step, label):
        self.kind, self.step, self.label = kind, float(step), label


def build_maps(args):
    maps = [Map("kappa", dk, f"k{dk:g}") for dk in floats(args.dks)]
    maps += [Map("layer", rho, f"l{rho:g}") for rho in floats(args.rhos)]
    return maps


def apply_map(m, U, geometry, args):
    """(U1, kappa1, gauge) with gauge = dS_g - log J (zero for a kappa jump; U1 is U itself then)."""
    if m.kind == "kappa":
        return U, args.kappa + m.step, np.zeros(U.shape[0]), {}
    U1, logJ = pfn.stout_layer(U, m.step, geometry)
    dSg = WilsonGaugeAction(args.beta, geometry).action_difference(U, U1)
    logJ, dSg = logJ.cpu().numpy(), dSg.cpu().numpy()
    return U1, args.kappa, dSg - logJ, {"dS_g": dSg, "logJ": logJ}


def is_focus(m, args):
    return ((m.kind == "kappa" and math.isclose(m.step, args.focus_dk, rel_tol=1e-9))
            or (m.kind == "layer" and math.isclose(m.step, args.focus_rho, rel_tol=1e-9)))


def variants_for(m, args, volume):
    vs = [pfn.Variant("plain"), pfn.Variant("filter", 1.0, 0.0, name="filter_L1"),
          pfn.Variant("filter", 1.0, 0.5, name="filter_L2")]
    if is_focus(m, args):
        vs += [pfn.Variant("heavy", kappa_heavy=kh) for kh in floats(args.kappa_heavy)]
        if volume == "8x8":
            for pair in args.scan8.split(","):
                if pair.strip():
                    a1, a2 = (float(x) for x in pair.split(":"))
                    vs.append(pfn.Variant("filter", a1, a2))
    return vs


def exact_factor(U, U1, kappa0, kappa1, a2, geometry, args):
    """dS_ex = S_ex(U', kappa') - S_ex(U, kappa) from the loop formula (numpy (B,))."""
    if a2 == 0.0:
        return np.zeros(U.shape[0])
    s0 = pfn.filter_exact_action(U, kappa0, a2, geometry, args.time_sign)
    s1 = pfn.filter_exact_action(U1, kappa1, a2, geometry, args.time_sign)
    return (s1 - s0).cpu().numpy()


def combine_exact(parts):
    """Exact statistics of a product of independent factors (heavy x ratio): sums, min of min_a."""
    out = {}
    for key in ("sigma2", "mean_work", "log_a", "mean_nu", "log_second"):
        out[key] = sum(p[key] for p in parts)
    out["min_a"] = np.minimum.reduce([p["min_a"] for p in parts])
    return out


def cat_exact(chunks):
    return {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}


# ---- dense part (4^4) --------------------------------------------------------------------------------
@torch.no_grad()
def dense_for_map(U, U1, k0, k1, geometry, variants, first, cols, args, want_cir=False):
    """Exact spectra per variant (per configuration), the dense S_ex, the per-sample check of the CG works
    of the first refresh, and (kappa maps) the leading-order coefficient c = tr_e[(2 - D^-1 - D^-dag)^2]."""
    ts = args.time_sign
    n_c = U.shape[0]
    same = U1 is U
    spectra = {v.name: [] for v in variants}
    s_ex_dense = {v.name: [] for v in variants if v.kind == "filter"}
    check = {}
    cir = []
    for s in range(0, n_c, args.chunk):
        sl = slice(s, min(n_c, s + args.chunk))
        D0 = pfn.dense_dhat(U[sl], k0, geometry, ts)
        D1 = pfn.dense_dhat(U1[sl], k1, geometry, ts)
        eta = first["eta"][sl]
        if want_cir:
            Di = torch.linalg.inv(D0)
            eye = torch.eye(D0.shape[-1], dtype=D0.dtype, device=D0.device)
            R = 2.0 * eye - Di - Di.mH
            cir.append((R.abs() ** 2).reshape(R.shape[0], -1).sum(1).cpu().numpy())
            del Di, R
        for v in variants:
            if v.kind == "plain":
                Z = pfn.transfer_matrix(D0, D1)
                parts = {"": Z}
            elif v.kind == "filter":
                G = torch.matmul(pfn.dense_filter_matrix(D1, v.a1, v.a2, -1.0),
                                 pfn.dense_filter_matrix(D0, v.a1, v.a2, +1.0))
                parts = {"": pfn.transfer_matrix(D0, D1, G)}
                del G
                eye = torch.eye(D0.shape[-1], dtype=D0.dtype, device=D0.device)
                trk2 = [((eye - D) * (eye - D).transpose(-1, -2)).reshape(D.shape[0], -1).sum(1).real for D in (D0, D1)]
                s_ex_dense[v.name].append((2.0 * v.a2 * (trk2[1] - trk2[0])).cpu().numpy())
            else:
                H0 = pfn.dense_dhat(U[sl], v.kappa_heavy, geometry, ts)
                H1 = H0 if same else pfn.dense_dhat(U1[sl], v.kappa_heavy, geometry, ts)
                Zr = torch.linalg.solve(D1.mH, torch.matmul(H1.mH, torch.linalg.solve(H0.mH, D0.mH)))
                parts = {":heavy": pfn.transfer_matrix(H0, H1), ":ratio": Zr}
                del H0, H1
            stats = []
            for suffix, Z in parts.items():
                stats.append(pfn.spectrum_statistics(pfn.noise_spectrum(Z)))
                e = first["eta_heavy"][v.kappa_heavy][sl] if suffix == ":heavy" else eta
                ref = pfn.dense_work(Z, e).cpu().numpy()
                key = v.name + suffix
                diff = float(np.abs(cols[key][sl, 0] - ref).max())
                check[key] = max(check.get(key, 0.0), diff)
            spectra[v.name].append(combine_exact(stats) if len(stats) > 1 else stats[0])
            del parts
        del D0, D1
    out = {"spectra": {k: cat_exact(v) for k, v in spectra.items()},
           "s_ex_dense": {k: np.concatenate(v) for k, v in s_ex_dense.items()}, "check": check}
    if want_cir:
        out["c_ir"] = np.concatenate(cir)
    return out


@torch.no_grad()
def dense_scan(U, U1, k0, k1, geometry, args, a1s, a2s):
    """sum (a^R - 1)^2 per configuration on the (a1, a2) grid (Frobenius, no eigenvalues)."""
    n_c = U.shape[0]
    out = {(a1, a2): [] for a1 in a1s for a2 in a2s}
    for s in range(0, n_c, args.chunk):
        sl = slice(s, min(n_c, s + args.chunk))
        D0 = pfn.dense_dhat(U[sl], k0, geometry, args.time_sign)
        D1 = pfn.dense_dhat(U1[sl], k1, geometry, args.time_sign)
        for a1 in a1s:
            for a2 in a2s:
                G = None
                if a1 != 0.0 or a2 != 0.0:
                    G = torch.matmul(pfn.dense_filter_matrix(D1, a1, a2, -1.0), pfn.dense_filter_matrix(D0, a1, a2, +1.0))
                out[(a1, a2)].append(pfn.sigma2_frobenius(pfn.transfer_matrix(D0, D1, G)).cpu().numpy())
                del G
        del D0, D1
    return {k: np.concatenate(v) for k, v in out.items()}


# ---- one volume -----------------------------------------------------------------------------------------
def stat_row(volume, m, variant, st, extra=None):
    row = {"volume": volume, "map": m.label, "kind": m.kind, "step": m.step, "variant": variant,
           "n_configs": st["n_configs"], "K": st["n_refreshes"]}
    for k in STAT_KEYS:
        if k in st["value"]:
            row[k] = st["value"][k]
            row[k + "_err"] = st["error"].get(k, float("nan"))
    if extra:
        row.update(extra)
    return row


def measure_volume(run, volume, U, geometry, dense, generator):
    args = run.args
    V = geometry.volume
    res = run.results["sections"].setdefault(volume, {})
    res["maps"] = {}
    raw = run.raw.setdefault(volume, {})
    k0 = args.kappa
    for m in build_maps(args):
        t0 = time.time()
        try:
            U1, k1, gauge, gauge_parts = apply_map(m, U, geometry, args)
            variants = variants_for(m, args, volume)
            counters = {}
            cols, first = pfn.fixed_field_works(U, U1, k0, k1, geometry, variants, args.K, generator,
                                                args.time_sign, args.kernel, args.tol, args.max_iter, counters,
                                                keep_first=dense)
            dense_out = None
            if dense:
                dense_out = dense_for_map(U, U1, k0, k1, geometry, variants, first, cols, args,
                                          want_cir=(m.kind == "kappa"))
            entry = {"gauge": {"mean_sem": mean_sem(gauge), "var": float(np.var(gauge, ddof=1)),
                               **{k: mean_sem(v) for k, v in gauge_parts.items()}},
                     "variants": {}, "cost": {k: c.as_dict() for k, c in counters.items()}}
            raw[f"{m.label}:gauge"] = gauge
            plain = cols["plain"]
            for v in variants:
                if v.kind == "heavy":
                    dS = cols[v.name + ":heavy"] + cols[v.name + ":ratio"]
                    raw[f"{m.label}:{v.name}:heavy"] = cols[v.name + ":heavy"]
                    raw[f"{m.label}:{v.name}:ratio"] = cols[v.name + ":ratio"]
                else:
                    dS = cols[v.name]
                    raw[f"{m.label}:{v.name}"] = dS
                g = gauge.copy()
                extra = {}
                if v.kind == "filter":
                    s_ex = exact_factor(U, U1, k0, k1, v.a2, geometry, args)
                    g = g + s_ex
                    extra.update(a1=v.a1, a2=v.a2, dS_ex_mean=float(np.mean(s_ex)), dS_ex_var=float(np.var(s_ex, ddof=1)))
                    if dense_out is not None:
                        sd = dense_out["s_ex_dense"][v.name]
                        extra["S_ex_loop_vs_dense_maxabs"] = float(np.abs(sd - s_ex).max())
                        extra["S_ex_dense_maxabs"] = float(np.abs(sd).max())
                        # mean_k exp(-dS^R - dS_ex) / (det M' / det M), dS_ex from the loop formula: 1
                        log_a_plain = dense_out["spectra"]["plain"]["log_a"]
                        per = np.exp(-dS - s_ex[:, None] + log_a_plain[:, None]).mean(axis=1)
                        extra["det_ratio_check"], extra["det_ratio_check_err"] = mean_sem(per)
                if v.kind == "heavy":
                    extra.update(kappa_heavy=v.kappa_heavy,
                                 sigma2_heavy=float(cols[v.name + ":heavy"].var(axis=1, ddof=1).mean()),
                                 sigma2_ratio=float(cols[v.name + ":ratio"].var(axis=1, ddof=1).mean()))
                exact = None if dense_out is None else dense_out["spectra"][v.name]
                st = pfn.noise_statistics(dS, g, n_boot=args.n_boot, seed=args.seed, exact=exact)
                if v.name != "plain":
                    extra["gain"], extra["gain_err"] = paired_gain(plain, dS, args.n_boot, args.seed + 1)
                    if dense_out is not None:
                        ex_p = dense_out["spectra"]["plain"]["sigma2"]
                        extra["gain_exact"] = float(np.mean(ex_p) / np.mean(exact["sigma2"]))
                if dense_out is not None:
                    for suffix in ("", ":heavy", ":ratio"):
                        if v.name + suffix in dense_out["check"]:
                            extra["dense_check" + suffix.replace(":", "_")] = dense_out["check"][v.name + suffix]
                c = counters[v.name]
                if c.solves:
                    extra["cg_iter_per_solve"] = c.cg_loop_iterations / c.solves
                if v.kind == "filter" and c.exponentials:
                    n_eval = args.K  # one (P^-1, P) pair per refresh, batched over the configurations
                    extra["k_applications_per_eval"] = c.k_applications / n_eval
                    extra["series_terms_per_exp"] = c.k_applications / c.exponentials / (2 if v.a2 else 1)
                    extra["cost_e"] = (c.k_applications / n_eval) / (2.0 * c.cg_loop_iterations / c.solves)
                if m.kind == "kappa" and v.name == "plain":
                    lo = 12288.0 * k0 ** 2 * m.step ** 2 * V
                    extra["sigma2_LO_hopping"] = lo
                    extra["ratio_to_LO"] = st["value"]["sigma2_phi"] / lo
                    if dense_out is not None:
                        cir = dense_out["c_ir"]
                        extra["c_ir_per_even_site_k4"] = float(np.mean(cir) / (k0 ** 4 * V / 2))
                        extra["sigma2_LO_exact"] = float((2.0 * m.step / k0) ** 2 * np.mean(cir))
                entry["variants"][v.name] = {"stats": st, "extra": extra}
                run.rows.append(stat_row(volume, m, v.name, st, extra))
            res["maps"][m.label] = entry
            pv = entry["variants"]["plain"]["stats"]["value"]
            msg = (f"{volume} {m.label}: sigma2_phi {pv['sigma2_phi']:.4g}, V_U {pv['V_U']:.4g}, r {pv['r']:.3g}, "
                   f"ESS(1) {pv['ess_joint']:.3g}, ESS(16) {pv.get('ess_16', float('nan')):.3g}")
            if dense_out is not None:
                msg += (f", exact sigma2 {pv['sigma2_exact']:.4g}, ESS_marg {pv['ess_marg']:.3g}, min a {pv['min_a']:.3g}, "
                        f"check {dense_out['check'].get('plain', float('nan')):.1e}")
            for name in ("filter_L1", "filter_L2"):
                e = entry["variants"][name]["extra"]
                msg += f"; g({name}) {e['gain']:.3g}"
                if "det_ratio_check" in e:
                    msg += f" (det-ratio check {e['det_ratio_check']:.4f} +- {e['det_ratio_check_err']:.4f})"
            run.log(msg + f" [{time.time() - t0:.1f} s]")
        except Exception:
            tb = traceback.format_exc()
            res["maps"][m.label] = {"error": tb}
            run.log(f"{volume} {m.label}: FAILED\n{tb}")
        run.save()


def link_maps(run, U, geometry, generator):
    """(s) single-link rotations on 4^4: exact sigma^2 / theta^2 (tr X^2 = theta^2) against the note's
    256 kappa^4 (even-odd, leading order)."""
    args = run.args
    out = []
    for theta in floats(args.thetas):
        U1 = pfn.link_rotation(U, theta, generator)
        s2 = []
        for s in range(0, U.shape[0], args.chunk):
            sl = slice(s, min(U.shape[0], s + args.chunk))
            D0 = pfn.dense_dhat(U[sl], args.kappa, geometry, args.time_sign)
            D1 = pfn.dense_dhat(U1[sl], args.kappa, geometry, args.time_sign)
            s2.append(pfn.sigma2_frobenius(pfn.transfer_matrix(D0, D1)).cpu().numpy())
        s2 = np.concatenate(s2)
        c, e = mean_sem(s2 / theta ** 2)
        row = {"theta": theta, "sigma2_mean": float(s2.mean()), "coef": c, "coef_err": e,
               "note_256k4": 256.0 * args.kappa ** 4}
        out.append(row)
        run.log(f"4x4 link rotation theta {theta}: sigma2/theta^2 = {c:.4g} +- {e:.2g} (tr X^2 = theta^2; note: "
                f"256 kappa^4 = {row['note_256k4']:.4g})")
    return out


# ---- sections -------------------------------------------------------------------------------------------
def section_appendix(run, U4, device):
    args = run.args
    rows = []
    gen = torch.Generator(device=device).manual_seed(args.seed + 100)
    cases = []
    g4 = Geometry(4, 4, 4, 3)
    if U4 is not None:
        for c in range(min(4, U4.shape[0])):
            cases.append(("4x4", f"thermalised {c}", g4, U4[c:c + 1]))
    for scale in (0.35, 0.7):
        cases.append(("4x4", f"random {scale}", g4, expi(scale * random_algebra(g4.link_shape(1), gen, device=device))))
    g6 = Geometry(4, 6, 6, 3)
    for scale in (0.35, 0.7):
        cases.append(("6x6", f"random {scale}", g6, expi(scale * random_algebra(g6.link_shape(1), gen, device=device))))
    for vol, label, g, U in cases:
        t0 = time.time()
        c = pfn.appendix_counts(U, args.kappa, g, args.time_sign, full_hopping=(vol == "4x4"))
        P, w, half = float(c["plaquette"][0]), float(c["winding"][0]), g.volume / 2
        row = {"volume": vol, "config": label, "plaquette": P, "winding": w,
               "HH_per_site": float(c.get("HH_per_site", [float("nan")])[0]), "HH_hand": 384.0,
               "trK_abs": float(c["trK_abs"][0]),
               "KKd_per_site": float(c["KKd_per_site"][0]), "KKd_hand": 3072.0 + 1152.0 * P,
               "K2_dense": float(c["K2_dense"][0]), "K2_loops": float(c["K2_analytic"][0]),
               "K2_plaquette_only": float(c["K2_plaquette"][0]),
               "K2_per_site_k4": float(c["K2_dense"][0]) / (args.kappa ** 4 * half), "K2_hand_noL4": -1152.0 * P,
               "KpKd2_per_site": float(c["KpKd2_per_site"][0]), "KpKd2_hand": 6144.0 + 256.0 * w / half}
        row["KKd_minus_hand"] = row["KKd_per_site"] - row["KKd_hand"]
        row["K2_loops_minus_dense"] = row["K2_loops"] - row["K2_dense"]
        row["KpKd2_minus_hand"] = row["KpKd2_per_site"] - row["KpKd2_hand"]
        rows.append(row)
        run.log(f"appendix {vol} {label}: P {P:.4f}, (H+H^dag)^2/V {row['HH_per_site']:.6f} (384), |tr K| "
                f"{row['trK_abs']:.1e}, KK^dag {row['KKd_per_site']:.4f} vs 3072+1152P {row['KKd_hand']:.4f}, "
                f"K^2 dense {row['K2_dense']:.6e} loops {row['K2_loops']:.6e}, (K+K^dag)^2 {row['KpKd2_per_site']:.4f} "
                f"vs {row['KpKd2_hand']:.4f} [{time.time() - t0:.1f} s]")
        del U
    run.appendix.extend(rows)
    run.results["sections"]["appendix"] = rows


def section_m4(run, U4, g4, device):
    gen = torch.Generator(device=device).manual_seed(run.args.seed + 4)
    measure_volume(run, "4x4", U4, g4, True, gen)
    try:
        run.results["sections"]["4x4"]["link_rotation"] = link_maps(run, U4, g4, gen)
    except Exception:
        tb = traceback.format_exc()
        run.results["sections"]["4x4"]["link_rotation"] = {"error": tb}
        run.log(f"4x4 link rotation FAILED\n{tb}")
    run.save()
    args = run.args
    a1s, a2s = floats(args.scan4_a1), floats(args.scan4_a2)
    for m in build_maps(args):
        if not is_focus(m, args):
            continue
        t0 = time.time()
        U1, k1, _, _ = apply_map(m, U4, g4, args)
        s2 = dense_scan(U4, U1, args.kappa, k1, g4, args, a1s, a2s)
        ref = s2[(0.0, 0.0)] if (0.0, 0.0) in s2 else None
        best = None
        for (a1, a2), v in s2.items():
            mean, err = mean_sem(v)
            row = {"volume": "4x4", "map": m.label, "a1": a1, "a2": a2, "sigma2_R": mean, "sigma2_R_err": err}
            if ref is not None:
                row["gain"] = float(ref.mean() / v.mean())
            run.scan4.append(row)
            if best is None or mean < best[2]:
                best = (a1, a2, mean)
        run.log(f"4x4 dense scan {m.label}: best (a1, a2) = ({best[0]}, {best[1]}), sigma2_R {best[2]:.4g}"
                f"{'' if ref is None else f', gain {ref.mean() / best[2]:.3g}'} [{time.time() - t0:.1f} s]")
        run.save()


def section_m8(run, U8, g8, device):
    gen = torch.Generator(device=device).manual_seed(run.args.seed + 8)
    measure_volume(run, "8x8", U8, g8, False, gen)
    for row in run.rows:
        if row["volume"] == "8x8" and row["variant"].startswith("filter"):
            run.scan8.append({k: row.get(k) for k in ("map", "variant", "a1", "a2", "sigma2_phi", "sigma2_phi_err",
                                                       "gain", "gain_err", "cost_e")})


def section_blocks(run, U8, g8, device):
    args = run.args
    gen = torch.Generator(device=device).manual_seed(args.seed + 16)
    blocks = BlockDecomposition(g8, args.block_size, device=device)
    dist = pfn.block_link_distance(blocks)
    U_layer, _ = pfn.stout_layer(U8, args.focus_rho, g8)
    U_layer_b, _ = pfn.stout_layer(U8, args.block_rho, g8)
    maps = [("kappa", U8, args.kappa + args.focus_dk, f"k{args.focus_dk:g}"),
            ("layer", U_layer, args.kappa, f"l{args.focus_rho:g}"),
            ("masked_d1", pfn.masked_links(U8, U_layer_b, dist == 1), args.kappa, f"l{args.block_rho:g}_d1"),
            ("masked_d2", pfn.masked_links(U8, U_layer_b, dist == 2), args.kappa, f"l{args.block_rho:g}_d2")]
    res = run.results["sections"].setdefault("blocks", {})
    for kind, U1, k1, label in maps:
        t0 = time.time()
        try:
            cols, _ = pfn.fixed_field_works(U8, U1, args.kappa, k1, g8, [pfn.Variant("plain")], args.K, gen,
                                            args.time_sign, args.kernel, args.tol, args.max_iter)
            split = pfn.block_split_works(U8, U1, args.kappa, k1, blocks, args.K, gen, args.time_sign, args.kernel,
                                          args.tol, args.max_iter)
            row = {"map": label, "kind": kind, "block_size": args.block_size,
                   "links_changed": int((U1 != U8).reshape(U8.shape[0], g8.D, -1, 9).any(-1)[0].sum()) if kind != "kappa" else 0}
            s2 = {}
            for name, dS in (("plain", cols["plain"]), ("block", split["block"]), ("schur", split["schur"]),
                             ("block_plus_schur", split["block"] + split["schur"])):
                per = dS.var(axis=1, ddof=1)
                s2[name] = per
                row[f"sigma2_{name}"], row[f"sigma2_{name}_err"] = mean_sem(per)
            row["schur_over_block"] = float(s2["schur"].mean() / s2["block"].mean())
            row["gain_exact_blocks"] = float(s2["plain"].mean() / s2["schur"].mean())
            run.blocks.append(row)
            res[label] = row
            run.log(f"blocks {label}: sigma2 plain {row['sigma2_plain']:.4g}, block {row['sigma2_block']:.4g}, "
                    f"schur {row['sigma2_schur']:.4g} (schur/block {row['schur_over_block']:.3g}, plain/schur "
                    f"{row['gain_exact_blocks']:.3g}) [{time.time() - t0:.1f} s]")
        except Exception:
            tb = traceback.format_exc()
            res[label] = {"error": tb}
            run.log(f"blocks {label}: FAILED\n{tb}")
        run.save()


def section_scaling(run):
    """M4: sigma^2_phi against the step (log-log slope, weighted least squares) and the volume ratio."""
    out = {}
    rows = [r for r in run.rows if r["variant"] == "plain"]
    for vol in ("4x4", "8x8"):
        for kind in ("kappa", "layer"):
            sel = [r for r in rows if r["volume"] == vol and r["kind"] == kind and r["sigma2_phi"] > 0]
            if len(sel) < 2:
                continue
            x = np.log([r["step"] for r in sel])
            y = np.log([r["sigma2_phi"] for r in sel])
            w = 1.0 / np.maximum(np.array([r["sigma2_phi_err"] / r["sigma2_phi"] for r in sel]), 1e-12) ** 2
            A = np.stack([x, np.ones_like(x)], 1)
            cov = np.linalg.inv(A.T @ (w[:, None] * A))
            slope = (cov @ (A.T @ (w * y)))[0]
            out[f"{vol}_{kind}_slope"] = (float(slope), float(math.sqrt(cov[0, 0])))
    for kind in ("kappa", "layer"):
        r4 = {r["step"]: r for r in rows if r["volume"] == "4x4" and r["kind"] == kind}
        r8 = {r["step"]: r for r in rows if r["volume"] == "8x8" and r["kind"] == kind}
        for step in sorted(set(r4) & set(r8)):
            a, b = r4[step], r8[step]
            ratio = b["sigma2_phi"] / a["sigma2_phi"]
            err = ratio * math.hypot(a["sigma2_phi_err"] / a["sigma2_phi"], b["sigma2_phi_err"] / b["sigma2_phi"])
            out[f"volume_ratio_{kind}_{step:g}"] = (ratio, err)
    run.results["sections"]["scaling"] = out
    for k, v in out.items():
        run.log(f"scaling {k}: {v[0]:.4g} +- {v[1]:.2g}")


def main(argv=None):
    args = parse_args(argv)
    run = Run(args)
    device = choose_device(args.device)
    torch.manual_seed(args.seed)
    run.log(f"measure_pf_noise_fermions: device {device}, torch {torch.__version__}, sections {args.sections}, "
            f"K {args.K}, tol {args.tol}, kernel {args.kernel}")
    U4 = g4 = U8 = g8 = None
    ens = run.results["sections"].setdefault("ensembles", {})
    if args.hmc4 and ({"m4", "appendix"} & set(args.sections)):
        U4, g4, ens["4x4"] = load_ensemble(args.hmc4, device, args.max_configs4, run, "4x4")
        obs = args.hmc4_observables or str(Path(args.hmc4).parent / "observables.csv")
        if Path(obs).exists():
            ens["4x4"]["stationarity"] = stationarity(obs)
            for w in ens["4x4"]["stationarity"]:
                run.log(f"4x4 HMC plaquette, trajectories [{w['from']}, {w['to']}): {w['plaquette']:.5f} +- {w['error']:.5f}")
    if args.config8 and ({"m8", "blocks"} & set(args.sections)):
        U8, g8, ens["8x8"] = load_ensemble(args.config8, device, args.max_configs8, run, "8x8")
        ens["8x8"]["openqcd"] = OPENQCD_8
    run.save()
    #   (o<    each section guarded: one failure does not stop the others
    #   //\
    #   V_/_
    jobs = {"appendix": lambda: section_appendix(run, U4, device),
            "m4": lambda: section_m4(run, U4, g4, device),
            "m8": lambda: section_m8(run, U8, g8, device),
            "blocks": lambda: section_blocks(run, U8, g8, device)}
    for name in SECTIONS:
        if name not in args.sections:
            continue
        if name in ("m4",) and U4 is None or name in ("m8", "blocks") and U8 is None:
            run.log(f"section {name}: skipped (no ensemble)")
            continue
        t0 = time.time()
        run.log(f"=== section {name}")
        try:
            jobs[name]()
        except Exception:
            tb = traceback.format_exc()
            run.results["sections"][f"{name}_error"] = tb
            run.log(f"section {name} FAILED\n{tb}")
        run.log(f"=== section {name} done [{time.time() - t0:.1f} s]")
        run.save()
    try:
        section_scaling(run)
    except Exception:
        run.log(f"scaling FAILED\n{traceback.format_exc()}")
    run.save()
    run.log("done")


if __name__ == "__main__":
    main()
