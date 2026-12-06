"""Noise of the Schur term along a block-only protocol (orex_neorex_fermions_plan.md, step 1: a
measurement, no new sampler), N_f = 2 Wilson fermions, defect in the gauge action only, one Dirichlet
block Lambda around the defect (`neoqcd.fermions.defect_block`, doc/fermions.md section 5h).

For every block size b (a b^D box centred on the defect links, `defect_block_origin`; active links at
distance >= --margin from its faces) and protocol length n_step, starting from a thermalised ensemble
at c = --c-start (default the periodic 8^4 ensemble, c = 1) and driving the defect coupling to --c-end:

    for n = 0 .. n_step - 1:
        W_gauge += S_g(U; c_{n+1}) - S_g(U; c_n),     c_n = c_start + (c_end - c_start) n / n_step
        if n < n_step - 1: --updates-per-step block-only updates at c_{n+1}
(updates at the interior points only, as `distributedPT._run_orex_protocol`).

Block-only update: one HMC trajectory on the active links (`ddhmc.DDHMC(translation=None)`: momenta and
forces masked, inactive links bitwise unchanged) with the block pseudofermion on D_bl = D_Lambda (+)
D_rest (`fast_ddhmc.FastBlockTwoFlavour`, or `FusedBlockTwoFlavour` with --kernel) and the gauge action
with the defect weights at c. Its target on the active links is exp(-S_g^c) |det D_Lambda|^2 (D_rest
does not move): the intermediate distribution of option 1 of the plan.

Schur term (option 1): --noise K fields per gauge field, phi = R(U_0) eta drawn at the start and held
fixed (`FrozenSchurEstimator` on `FastSchurTwoFlavour`), S_Schur(U_t, phi) after every update (one full
solve, batch B x K): W_Schur = S_Schur(U_last) - eta^dag eta. Option 2 (Schur accept/reject after every
update) is judged from the increments dS_t = S_Schur(U_t) - S_Schur(U_{t-1}) along the same path:
<min(1, exp(-dS_t))> estimates its per-update acceptance (a Metropolis step on U at fixed phi leaves
the joint (U, phi) distribution invariant, so phi need not be redrawn per update). The first update
starts from the equilibrium U_0 and gives the exact value (option2_acceptance_first); the later
ones are measured along the always-accepted option-1 path, an approximation. Floor check:
S_Schur(U_0) - eta^dag eta (one extra solve, first protocol of every block).

Block determinant: Delta log det(D_Lambda^dag D_Lambda) between U_0 and U_last, dense, even-odd
(`restricted_log_det`): the part an exact block factor carries (it cancels from the option-1 work).
--dense-max-dim skips it for blocks whose even-odd dimension is larger (an 8^4 block: 24576, ~10 GB
per matrix); the statistics then have no dlogdet entries.

Options of the solves (defaults: as before): --precision mixed runs the Schur solves and the block
HMC with complex64 inner CG and complex128 residuals at the same tolerances; --block-pf lambda puts
the block pseudofermion on Lambda only (`defect_block.FastLambdaTwoFlavour`: same target on the
active links, no D_rest solves, which are most of the block-update cost when the rest is most of
the lattice). --chunk n runs each protocol on n gauge fields at a time, one slice after the other
with the same generator, and merges the results: every operator of the Schur term holds the links
of its batch repeated K times, about 4 GB per gauge field at 16^4 with K = 8 (all 16 at once do not
fit on a 64 GB A100).

Noise-vector scan (`noise_vector_scan`): every disjoint group of m of the K noise fields of a gauge
field (m a power of two dividing K) gives W^(m) = -log((1/m) sum_k exp(-W_Schur,k)), whose
exponential is an unbiased estimate of |det R(U_last)|^2 / |det R(U_0)|^2 for every m; per m: mean,
variance, variance of W_gauge + W^(m) and its Gaussian swap estimate. Unbiased is enough for a random
weight (reweighting, Jarzynski estimates, NE-MCMC importance weights), NOT for a Metropolis swap: for
m > 1, min(1, .) of a mean of estimators breaks detailed balance (doc/pseudofermion_flow.md 1.4 (ii);
the single field is exact because the frozen phi is part of the state and the reverse move reuses
it, a change of variables that has no analogue for the mean). So the scan measures how far the
noise falls with m, the limit being the exact Schur factor, not the acceptance of an exact option 1.
For contrast, the variance of the plain mean of W_Schur over the group (biased weight) is recorded.

Samples: --n-configs configurations of the ensemble (independent chains), each translated by --copies
vectors (extent/2) x (an even-weight 0/1 vector: the first is zero), a symmetry of the periodic
ensemble that puts a different patch under the block. Statistics per (b, n_step): variances over all
(configuration, copy, noise) of W_Schur, W_gauge and W_gauge + W_Schur, the noise variance (within a
gauge field, over eta), the variance of the conditional mean, the block-determinant change, the
option-2 acceptance, one-sided <min(1, exp(-W))> and the Gaussian swap estimate erfc(sqrt(V)/2) (two
partners with independent works of variance V each). Errors: bootstrap over configurations, the copies
of a configuration resampled together (the samples are independent chains, not a Markov time series,
so no autocorrelation enters); plus `pf_noise.noise_statistics` (rows = gauge fields) as in the
earlier pseudofermion-noise measurement.

Outputs in --out: results.json (arguments, ensemble, per block: geometry of the decomposition and per
n_step the statistics, errors, costs and times), raw_b<b>_n<n_step>.npz (the arrays), log.txt.
"""

import argparse
import itertools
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

from neoqcd.fermions._gauge import Defect, plaquette_fields  # noqa: E402
from neoqcd.fermions.ddhmc import DDHMC, MaskedActionTerm, translate  # noqa: E402
from neoqcd.fermions.defect_block import (DefectBlockDecomposition, FastLambdaTwoFlavour,  # noqa: E402
                                          FrozenSchurEstimator, FusedLambdaTwoFlavour, defect_block_origin,
                                          defect_link_mask, restricted_log_det)
from neoqcd.fermions.fast_ddhmc import FastBlockTwoFlavour, FastSchurTwoFlavour, FusedBlockTwoFlavour  # noqa: E402
from neoqcd.fermions.hmc import Hamiltonian, WilsonGaugeAction, defect_plaquette_weights  # noqa: E402
from neoqcd.fermions.io import load_state  # noqa: E402
from neoqcd.fermions.lattice import Geometry  # noqa: E402
from neoqcd.fermions.pf_noise import log_mean_exp, noise_statistics  # noqa: E402

DEFAULT_CONFIG = ("/leonardo_work/INF26_sft/ecellini/ferm_runs/dd3/output/start_sources/"
                  "wilson_8x8_b5.6_k0.153_fused/checkpoint")
KERNEL_CHOICES = ("off", "auto", "cuda", "cpu", "loop")


def int_list(text):
    return [int(x) for x in str(text).split(",") if x.strip()]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--config", default=DEFAULT_CONFIG, help="checkpoint prefix of the start ensemble")
    p.add_argument("--n-configs", type=int, default=16, help="first configurations of the batch (0: all)")
    p.add_argument("--copies", type=int, default=4, help="translated copies per configuration")
    p.add_argument("--block-sizes", type=int_list, default=[4, 6])
    p.add_argument("--n-steps", type=int_list, default=[2, 4, 8, 16])
    p.add_argument("--noise", type=int, default=8, help="eta fields per gauge field (K)")
    p.add_argument("--c-start", type=float, default=1.0)
    p.add_argument("--c-end", type=float, default=0.5)
    p.add_argument("--defect-size", type=int, default=2)
    p.add_argument("--defect-time-slice", type=int, default=0)
    p.add_argument("--defect-space-slice", type=int, default=0)
    p.add_argument("--margin", type=int, default=2)
    p.add_argument("--beta", type=float, default=None, help="default: the ensemble's")
    p.add_argument("--kappa", type=float, default=None, help="default: the ensemble's")
    p.add_argument("--tau", type=float, default=1.0)
    p.add_argument("--md-steps", type=int, default=3, help="Omelyan steps of the block level")
    p.add_argument("--gauge-substeps", type=int, default=4)
    p.add_argument("--updates-per-step", type=int, default=1)
    p.add_argument("--kernel", choices=KERNEL_CHOICES, default="off",
                   help="off: the fast torch operator; else the fused hop kernel")
    p.add_argument("--tol", type=float, default=1e-10, help="D-system tolerance of the Schur solves")
    p.add_argument("--hmc-tol", type=float, default=1e-10, help="tolerance of the block pseudofermion")
    p.add_argument("--max-iter", type=int, default=5000)
    p.add_argument("--precision", choices=("double", "mixed"), default="double",
                   help="CG of the Schur solves and of the block HMC: double (default) or mixed (complex64 inner CG "
                        "with complex128 residuals, same tolerances)")
    p.add_argument("--block-pf", choices=("full", "lambda"), default="full",
                   help="pseudofermion of the block update: full (default; D_Lambda (+) D_rest) or lambda (on "
                        "Lambda only, defect_block.FastLambdaTwoFlavour: same target on the active links, no D_rest "
                        "solves)")
    p.add_argument("--dense-max-dim", type=int, default=0,
                   help="skip the dense block determinant when the even-odd block dimension is larger (0: never)")
    p.add_argument("--dense-chunk", type=int, default=1, help="configurations per dense block determinant")
    p.add_argument("--chunk", type=int, default=0,
                   help="gauge fields (configuration copies) per protocol pass, the passes one after the other "
                        "(memory; 0: all at once, the default)")
    p.add_argument("--n-boot", type=int, default=400)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--max-minutes", type=float, default=25.0, help="skip protocols that would end later")
    p.add_argument("--out", default="output/orex_schur")
    args = p.parse_args(argv)
    if any(n < 2 for n in args.n_steps):
        p.error("--n-steps must be >= 2 (one step has no update)")
    if args.noise < 2:
        p.error("--noise must be >= 2 (the noise variance needs two fields)")
    if args.copies < 1 or args.updates_per_step < 1:
        p.error("--copies and --updates-per-step must be >= 1")
    if args.chunk < 0:
        p.error("--chunk must be >= 0")
    return args


class Run:
    def __init__(self, args):
        self.args = args
        self.out = Path(args.out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.t0 = time.time()
        self.results = {"args": vars(args), "blocks": {}}
        self._log = open(self.out / "log.txt", "a", encoding="utf-8")

    def elapsed(self):
        return time.time() - self.t0

    def log(self, *msg):
        line = f"[{self.elapsed():7.1f} s] " + " ".join(str(m) for m in msg)
        print(line, flush=True)
        self._log.write(line + "\n")
        self._log.flush()

    def close(self):
        self._log.close()

    def save(self):
        tmp = self.out / "results.json.tmp"
        tmp.write_text(json.dumps(_jsonable(self.results), indent=1))
        tmp.replace(self.out / "results.json")


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if torch.is_tensor(x):
        return x.tolist()
    if isinstance(x, float) and not math.isfinite(x):
        return str(x)
    return x


def sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


# ---- ensemble, defect, couplings ------------------------------------------------------------------
def copy_shifts(geometry, n_copies):
    """(extent/2) x the first n_copies even-weight 0/1 vectors (zero first): two copies differ by half
    the lattice in at least two directions."""
    vecs = [v for v in itertools.product((0, 1), repeat=geometry.D) if sum(v) % 2 == 0]
    if n_copies > len(vecs):
        raise SystemExit(f"--copies {n_copies}: at most {len(vecs)} in D = {geometry.D}")
    return [tuple(v_mu * (n // 2) for v_mu, n in zip(v, geometry.lattice)) for v in vecs[:n_copies]]


def replicate(U, shifts):
    """Configuration c, copy j at batch index c * J + j: U_c translated by shifts[j] (U'(n) = U(n - s))."""
    J = len(shifts)
    s = torch.tensor(shifts, dtype=torch.long, device=U.device).repeat(U.shape[0], 1)
    return translate(U.repeat_interleave(J, 0), s)


def gauge_term(beta, geometry, defect_mask, c):
    return WilsonGaugeAction(beta, geometry, defect_plaquette_weights(defect_mask, c, geometry.D))


def gauge_work(U, beta, geometry, defect_mask, c0, c1):
    """S_g(U; c1) - S_g(U; c0), (B,): the work of a coupling jump at fixed links (gauge only)."""
    return gauge_term(beta, geometry, defect_mask, c1).action(U) - gauge_term(beta, geometry, defect_mask, c0).action(U)


def c_dependent_links(defect_mask, D):
    """(D,) + lattice bool: the links of the plaquettes whose weight depends on c (plaquette at n in
    the plane (mu, nu): links (mu, n), (nu, n - e_mu), (mu, n - e_nu), (nu, n), as `plaquette_weight`)."""
    w0 = defect_plaquette_weights(defect_mask, 0.0, D)
    w1 = defect_plaquette_weights(defect_mask, 1.0, D)
    links = torch.zeros(tuple(defect_mask.shape[1:]), dtype=torch.bool, device=defect_mask.device)
    for (mu, nu), a in w0.items():
        p = a != w1[(mu, nu)]
        links[mu] |= p | torch.roll(p, -1, nu)
        links[nu] |= p | torch.roll(p, -1, mu)
    return links


# ---- block-only update ----------------------------------------------------------------------------
class BlockOnlyHamiltonian(Hamiltonian):
    """[block pseudofermion] x 1, [gauge action with the defect weights] x n_gauge_substeps; both forces
    on the active links of `blocks` only (`DDHMC` draws the momenta there and restores the rest)."""

    def __init__(self, blocks, block_term, gauge, n_gauge_substeps):
        self.blocks = blocks
        self.block = block_term
        self.gauge = MaskedActionTerm(gauge, blocks)
        super().__init__([([block_term], 1), ([self.gauge], n_gauge_substeps)])


def make_block_term(kappa, blocks, args, time_sign):
    common = dict(time_sign=time_sign, solver_tol=args.hmc_tol, action_tol=args.hmc_tol, max_iter=args.max_iter,
                  reuse_guess=False, force_guess="zero")
    if args.precision != "double":  # the default builds the terms exactly as before
        common["precision"] = args.precision
    lam = args.block_pf == "lambda"
    if args.kernel == "off":
        return (FastLambdaTwoFlavour if lam else FastBlockTwoFlavour)(kappa, blocks, **common)
    return (FusedLambdaTwoFlavour if lam else FusedBlockTwoFlavour)(kappa, blocks, kernel=args.kernel, **common)


def make_schur_term(kappa, blocks, args, time_sign):
    return FastSchurTwoFlavour(kappa, blocks, time_sign=time_sign, solver_tol=args.tol, action_tol=args.tol,
                               max_iter=args.max_iter, kernel=args.kernel, precision=args.precision)


def block_only_update(U, geometry, blocks, block_term, beta, defect_mask, c, args, generator):
    ham = BlockOnlyHamiltonian(blocks, block_term, gauge_term(beta, geometry, defect_mask, c), args.gauge_substeps)
    hmc = DDHMC(geometry, ham, args.tau, args.md_steps, translation=None, integrator="omelyan")
    accepted, dH = [], []
    for _ in range(args.updates_per_step):
        U, acc, dh, _ = hmc.trajectory(U, generator)
        accepted.append(acc)
        dH.append(dh)
    return U, torch.stack(accepted, 1), torch.stack(dH, 1)


# ---- one protocol ---------------------------------------------------------------------------------
def run_protocol(U0, geometry, blocks, n_step, ctx, generator, check_floor):
    """Returns the raw arrays of one forward protocol for every gauge field of U0 (B) and K noise
    fields each, and the costs."""
    args = ctx["args"]
    K = args.noise
    B = U0.shape[0]
    kappa, beta, ts, dmask = ctx["kappa"], ctx["beta"], ctx["time_sign"], ctx["defect_mask"]
    schur = make_schur_term(kappa, blocks, args, ts)
    est = FrozenSchurEstimator(schur)
    block_term = make_block_term(kappa, blocks, args, ts)
    times = {"schur": 0.0, "update": 0.0}
    dev = U0.device

    def schur_work(U):
        sync(dev)
        t = time.time()
        w = est.work(U.repeat_interleave(K, 0)).reshape(B, K)
        sync(dev)
        times["schur"] += time.time() - t
        return w

    sync(dev)
    t = time.time()
    est.start(U0.repeat_interleave(K, 0), generator)
    sync(dev)
    times["schur_refresh"] = time.time() - t
    floor = schur_work(U0) if check_floor else None
    c = [args.c_start + (args.c_end - args.c_start) * n / n_step for n in range(n_step + 1)]
    U = U0
    W_gauge = torch.zeros(B, dtype=torch.float64, device=dev)
    path, accepted, dH = [], [], []
    #  [s0]->[s1]->[s1]->[s2]   one update per interior point, the work at fixed links
    for n in range(n_step):
        W_gauge = W_gauge + gauge_work(U, beta, geometry, dmask, c[n], c[n + 1])
        if n < n_step - 1:
            sync(dev)
            t = time.time()
            U, acc, dh = block_only_update(U, geometry, blocks, block_term, beta, dmask, c[n + 1], args, generator)
            sync(dev)
            times["update"] += time.time() - t
            accepted.append(acc)
            dH.append(dh)
            path.append(schur_work(U))
    moved = (U != U0).reshape(B, geometry.D, -1, geometry.N * geometry.N).any(-1)
    inactive = ~blocks.active_links.reshape(1, geometry.D, -1).to(dev)
    out = {
        "U_last": U,
        "W_gauge": W_gauge,
        "schur_path": torch.stack(path, -1),  # (B, K, n_step - 1): S_Schur(U_t) - eta^dag eta
        "accepted": torch.cat(accepted, 1),  # (B, (n_step - 1) x updates)
        "dH": torch.cat(dH, 1),
        "floor": floor,
        "moved_inactive": int((moved & inactive).sum().item()),
        "moved_active_fraction": float((moved & ~inactive).double().sum().item() / max(1, B * blocks.n_active)),
        "times": times,
        "schur_stats": {k: v for k, v in schur.stats.items() if isinstance(v, (int, float))},
        "block_stats": {k: v for k, v in block_term.stats.items() if isinstance(v, (int, float))},
    }
    return out


def merge_protocols(parts):
    """One `run_protocol` result from those of consecutive slices of the gauge fields (--chunk): arrays
    concatenated, counts and times summed, the moved fraction weighted by slice size, last_* from the
    last slice."""
    if len(parts) == 1:
        return parts[0]
    sizes = [p["W_gauge"].shape[0] for p in parts]
    out = {key: torch.cat([p[key] for p in parts], 0) for key in ("U_last", "W_gauge", "schur_path", "accepted", "dH")}
    out["floor"] = None if parts[0]["floor"] is None else torch.cat([p["floor"] for p in parts], 0)
    out["moved_inactive"] = sum(p["moved_inactive"] for p in parts)
    out["moved_active_fraction"] = sum(s * p["moved_active_fraction"] for s, p in zip(sizes, parts)) / sum(sizes)
    for name in ("times", "schur_stats", "block_stats"):
        merged = {}
        for p in parts:
            for k, v in p[name].items():
                merged[k] = v if k.startswith("last") else merged.get(k, 0) + v
        out[name] = merged
    return out


# ---- statistics -----------------------------------------------------------------------------------
def scan_groups(K):
    """Noise vectors per estimate in the scan: the powers of two that divide K."""
    return [m for m in (1, 2, 4, 8, 16, 32, 64, 128) if m <= K and K % m == 0]


def noise_vector_scan(Ws, Wg):
    """Ws (n_c, J, K), Wg (n_c, J): for m noise vectors per estimate (`scan_groups`), every disjoint
    group of m of a gauge field one sample of W^(m) = -log mean_m exp(-W_Schur) (the m-average of the
    weight; module doc, noise-vector scan): its mean and variance, the variance of W_gauge + W^(m) and
    its Gaussian swap estimate erfc(sqrt(V)/2); and, for contrast, the variance of the plain mean of
    W_Schur over the group (whose exponential is a biased weight)."""
    n_c, J, K = Ws.shape
    out = {}
    #  ['·.]   m noise fields per estimate, disjoint groups
    for m in scan_groups(K):
        groups = Ws[:, :, :(K // m) * m].reshape(n_c, J, K // m, m)
        Wm = -log_mean_exp(-groups, axis=3)
        total = Wg[..., None] + Wm
        out[f"scan{m}_mean"] = float(Wm.mean())
        out[f"scan{m}_var"] = float(Wm.var(ddof=1))
        out[f"scan{m}_var_total"] = float(total.var(ddof=1))
        out[f"scan{m}_swap_gauss_total"] = float(math.erfc(math.sqrt(max(out[f"scan{m}_var_total"], 0.0)) / 2.0))
        out[f"scan{m}_var_mean_w"] = float(groups.mean(axis=3).var(ddof=1))
    return out


def protocol_statistics(Ws, Wg, dL, steps):
    """Ws (n_c, J, K) Schur work, Wg (n_c, J) gauge work, dL (n_c, J) block log-det change (or None),
    steps (n_c, J, K, T) the Schur action after each update (relative to eta^dag eta)."""
    K = Ws.shape[2]
    out = {}
    out["mean_schur"] = float(Ws.mean())
    out["var_schur"] = float(Ws.var(ddof=1))
    noise = float(Ws.var(axis=2, ddof=1).mean())
    out["var_schur_noise"] = noise
    out["var_schur_cond_mean"] = float(Ws.mean(axis=2).var(ddof=1) - noise / K)
    out["mean_gauge"] = float(Wg.mean())
    out["var_gauge"] = float(Wg.var(ddof=1))
    W = Wg[..., None] + Ws
    out["mean_total"] = float(W.mean())
    out["var_total"] = float(W.var(ddof=1))
    out["ratio_schur_gauge"] = out["var_schur"] / out["var_gauge"] if out["var_gauge"] > 0 else float("inf")
    out["accept_one_sided_gauge"] = float(np.minimum(1.0, np.exp(-Wg)).mean())
    out["accept_one_sided_total"] = float(np.minimum(1.0, np.exp(-W)).mean())
    out["swap_gauss_gauge"] = float(math.erfc(math.sqrt(max(out["var_gauge"], 0.0)) / 2.0))
    out["swap_gauss_total"] = float(math.erfc(math.sqrt(max(out["var_total"], 0.0)) / 2.0))
    out["mean_exp_minus_schur"] = float(np.exp(-Ws).mean())
    prev = np.concatenate([np.zeros(steps.shape[:-1] + (1,)), steps[..., :-1]], axis=-1)
    inc = steps - prev
    per_step = np.minimum(1.0, np.exp(-inc)).mean(axis=(0, 1, 2))
    out["option2_acceptance"] = float(per_step.mean())
    out["option2_acceptance_min_step"] = float(per_step.min())
    out["option2_acceptance_first"] = float(per_step[0])
    out["var_schur_increment"] = float(inc.var(ddof=1))
    out.update(noise_vector_scan(Ws, Wg))
    if dL is not None:
        out["mean_dlogdet_block"] = float(dL.mean())
        out["var_dlogdet_block"] = float(dL.var(ddof=1))
        out["mean_abs_dlogdet_block"] = float(np.abs(dL).mean())
    return out


def bootstrap(fn, arrays, n_boot, seed):
    """fn(*arrays) and its bootstrap errors, resampling axis 0 (the configurations) of every array
    together; non-finite replicas are dropped (counted)."""
    value = fn(*arrays)
    n = arrays[0].shape[0]
    rng = np.random.default_rng(seed)
    reps = {k: [] for k in value}
    for _ in range(int(n_boot)):
        idx = rng.integers(0, n, n)
        with np.errstate(all="ignore"):
            r = fn(*[None if a is None else a[idx] for a in arrays])
        for k in reps:
            reps[k].append(r[k])
    error, dropped = {}, {}
    for k, v in reps.items():
        v = np.asarray(v, dtype=np.float64)
        fin = np.isfinite(v)
        dropped[k] = int((~fin).sum())
        error[k] = float(v[fin].std(ddof=1)) if fin.sum() > 1 else float("nan")
    return value, error, dropped


# ---- driver ---------------------------------------------------------------------------------------
def measure_block(run, ctx, b, U0):
    args, geometry, dev = ctx["args"], ctx["geometry"], ctx["device"]
    dmask = ctx["defect_mask"]
    origin = defect_block_origin(dmask.cpu(), b)
    blocks = DefectBlockDecomposition(geometry, b, origin=origin, margin=args.margin, device=dev)
    active = blocks.active_links
    dlinks = defect_link_mask(dmask).to(dev)
    clinks = c_dependent_links(dmask, geometry.D).to(dev)
    info = {"block_size": blocks.block_size, "origin": origin, "margin": args.margin, "n_active": blocks.n_active,
            "schur_dimension": blocks.schur_dimension(), "block_dimension_even_odd": blocks.block_dimension(),
            "defect_links": int(dlinks.sum()), "defect_links_active": int((dlinks & active).sum()),
            "c_dependent_links": int(clinks.sum()), "c_dependent_links_active": int((clinks & active).sum()),
            "runs": {}}
    run.results["blocks"][str(b)] = info
    run.log(f"block {blocks.block_size} at {origin}: {blocks.n_active} active links, R of dimension "
            f"{info['schur_dimension']}, dense block {info['block_dimension_even_odd']}; defect links active "
            f"{info['defect_links_active']}/{info['defect_links']}, c-dependent links active "
            f"{info['c_dependent_links_active']}/{info['c_dependent_links']}")
    sites = blocks.block_sites()
    dense = not args.dense_max_dim or info["block_dimension_even_odd"] <= args.dense_max_dim
    info["dense_block_determinant"] = dense
    L0 = None
    if dense:
        sync(dev)
        t = time.time()
        L0 = restricted_log_det(U0, ctx["kappa"], geometry, sites, ctx["time_sign"], chunk=args.dense_chunk)
        sync(dev)
        info["dense_seconds_per_config"] = (time.time() - t) / U0.shape[0]
        run.log(f"  dense log det D_Lambda at U_0: mean {L0.mean().item():.4f} "
                f"({info['dense_seconds_per_config']:.3f} s per configuration)")
    else:
        run.log(f"  dense block determinant skipped (dimension {info['block_dimension_even_odd']} > --dense-max-dim "
                f"{args.dense_max_dim})")
    run.save()
    n_c, J, K = ctx["n_configs"], ctx["copies"], args.noise
    last_time, last_n = None, None
    for i, n_step in enumerate(args.n_steps):
        key = str(n_step)
        if last_time is not None:
            estimate = last_time * n_step / last_n
            if run.elapsed() + estimate > 60.0 * args.max_minutes:
                info["runs"][key] = {"skipped": f"time budget: estimate {estimate:.0f} s"}
                run.log(f"  n_step {n_step}: skipped (estimate {estimate:.0f} s beyond --max-minutes)")
                run.save()
                continue
        t_run = time.time()
        try:
            gen = torch.Generator(device=dev).manual_seed(args.seed + 1000 * b + n_step)
            size = args.chunk or U0.shape[0]
            res = merge_protocols([run_protocol(U0[s:s + size], geometry, blocks, n_step, ctx, gen, check_floor=(i == 0))
                                   for s in range(0, U0.shape[0], size)])
            sync(dev)
            t = time.time()
            L1 = None if L0 is None else restricted_log_det(res["U_last"], ctx["kappa"], geometry, sites,
                                                            ctx["time_sign"], chunk=args.dense_chunk)
            sync(dev)
            t_dense = time.time() - t
            steps = res["schur_path"].cpu().numpy().reshape(n_c, J, K, n_step - 1)
            Ws = steps[..., -1]
            Wg = res["W_gauge"].cpu().numpy().reshape(n_c, J)
            dL = None if L0 is None else (L1 - L0).cpu().numpy().reshape(n_c, J)
            acc = res["accepted"].double().cpu().numpy()
            value, error, dropped = bootstrap(protocol_statistics, [Ws, Wg, dL, steps], args.n_boot,
                                              args.seed + n_step)
            groups = tuple(N for N in (1, 2, 4, 8, 16) if N <= K and K % N == 0)
            pfn = noise_statistics(Ws.reshape(n_c * J, K), gauge=Wg.reshape(-1), groups=groups,
                                   n_boot=args.n_boot, seed=args.seed + 7 * n_step)
            entry = {"n_step": n_step, "updates": (n_step - 1) * args.updates_per_step,
                     "samples": {"configs": n_c, "copies": J, "noise": K},
                     "value": value, "error": error, "bootstrap_dropped": dropped, "pf_noise_statistics": pfn,
                     "hmc_acceptance": float(acc.mean()), "hmc_dH_rms": float(res["dH"].pow(2).mean().sqrt()),
                     "moved_inactive_links": res["moved_inactive"],
                     "moved_active_fraction": res["moved_active_fraction"],
                     "schur_stats": res["schur_stats"], "block_stats": res["block_stats"],
                     "seconds": {"total": time.time() - t_run, "dense": t_dense, **res["times"]}}
            if res["floor"] is not None:
                fl = res["floor"].cpu().numpy()
                entry["floor_max_abs"] = float(np.abs(fl).max())
            info["runs"][key] = entry
            dense_raw = {} if L0 is None else {"dlogdet_block": dL, "L0": L0.cpu().numpy(), "L1": L1.cpu().numpy()}
            np.savez(run.out / f"raw_b{b}_n{n_step}.npz", W_schur=Ws, W_gauge=Wg, schur_path=steps, accepted=acc,
                     **dense_raw)
            v, e = value, error
            block_det = ("" if dL is None else f"dlogdet_block {v['mean_dlogdet_block']:.3g} +- "
                         f"{math.sqrt(max(v['var_dlogdet_block'], 0)):.3g}; ")
            scan = ", ".join(f"m={m}: {v[f'scan{m}_var']:.3g}" for m in scan_groups(K))
            run.log(f"  n_step {n_step:3d}: Var W_Schur {v['var_schur']:.4g}({e['var_schur']:.2g}) "
                    f"[noise {v['var_schur_noise']:.3g}], Var W_gauge {v['var_gauge']:.4g}({e['var_gauge']:.2g}), "
                    f"ratio {v['ratio_schur_gauge']:.3g}({e['ratio_schur_gauge']:.2g}); "
                    f"<W_S> {v['mean_schur']:.3g}, <W_g> {v['mean_gauge']:.3g}; " + block_det +
                    f"Var W^(m) {scan}; "
                    f"option 2 acc {v['option2_acceptance']:.4f} (first update {v['option2_acceptance_first']:.4f}); HMC acc {entry['hmc_acceptance']:.3f}; "
                    f"inactive moved {entry['moved_inactive_links']}; floor "
                    f"{entry.get('floor_max_abs', float('nan')):.1e}; {entry['seconds']['total']:.1f} s")
            last_time, last_n = time.time() - t_run, n_step
        except Exception:
            tb = traceback.format_exc()
            info["runs"][key] = {"failed": tb}
            run.log(f"  n_step {n_step}: FAILED\n{tb}")
        run.save()


def main(argv=None):
    args = parse_args(argv)
    run = Run(args)
    dev = torch.device(args.device)
    U, meta, _ = load_state(args.config, device=dev)
    g = meta["geometry"]
    geometry = Geometry(g["D"], g["T"], g["L"], g["N"])
    if args.n_configs:
        U = U[:args.n_configs]
    n_c = U.shape[0]
    beta = float(meta["beta"]) if args.beta is None else args.beta
    kappa = float(meta["kappa"]) if args.kappa is None else args.kappa
    time_sign = float(meta.get("time_sign", -1.0))
    shifts = copy_shifts(geometry, args.copies)
    U0 = replicate(U, shifts)
    defect = Defect(geometry.D, geometry.T, geometry.L, args.defect_size, time_slice=args.defect_time_slice,
                    space_slice=args.defect_space_slice)
    defect_mask = defect.create_defect_mask().to(device=dev, dtype=torch.float64)
    ctx = {"args": args, "geometry": geometry, "device": dev, "beta": beta, "kappa": kappa, "time_sign": time_sign,
           "defect_mask": defect_mask, "n_configs": n_c, "copies": len(shifts)}
    P = float(np.mean([r.mean().item() for r in plaquette_fields(U0, geometry.D)]) / geometry.N)
    run.results["ensemble"] = {"config": str(args.config), "trajectory": meta.get("trajectory"), "lattice":
                               list(geometry.lattice), "N": geometry.N, "beta": beta, "kappa": kappa,
                               "time_sign": time_sign, "n_configs": n_c, "copy_shifts": shifts, "plaquette": P,
                               "device": str(dev), "torch": torch.__version__}
    run.log(f"ensemble {args.config} (trajectory {meta.get('trajectory')}): {n_c} configurations x {len(shifts)} "
            f"copies on {geometry.lattice} SU({geometry.N}), beta {beta}, kappa {kappa}, plaquette {P:.5f}; "
            f"protocol c {args.c_start} -> {args.c_end}, L_d {args.defect_size} at t {args.defect_time_slice}, "
            f"x {args.defect_space_slice}; K = {args.noise}; kernel {args.kernel}")
    if args.c_start != 1.0:
        run.log("WARNING: the start ensemble is taken as thermalised at c_start; the stored ensembles are periodic (c = 1)")
    # for comparison (read only): how many c-dependent links the pure-gauge protocol box of half size 0 holds
    try:
        clinks = c_dependent_links(defect_mask, geometry.D)
        box0 = defect.protocol_patch_mask(0, device=dev)[0, ..., 0, 0].to(torch.bool)
        run.results["ensemble"]["c_dependent_links"] = int(clinks.sum())
        run.results["ensemble"]["c_dependent_links_in_gauge_box_h0"] = int((clinks & box0).sum())
        run.log(f"c-dependent links {int(clinks.sum())}, of which {int((clinks & box0).sum())} in the pure-gauge "
                f"protocol box of half size 0 ({int(box0.sum())} links)")
    except Exception:
        run.log(f"pure-gauge box comparison failed (ignored):\n{traceback.format_exc()}")
    run.save()
    for b in args.block_sizes:
        try:
            measure_block(run, ctx, b, U0)
        except Exception:
            tb = traceback.format_exc()
            run.results["blocks"].setdefault(str(b), {})["failed"] = tb
            run.log(f"block {b}: FAILED\n{tb}")
            run.save()
    run.results["elapsed_seconds"] = run.elapsed()
    run.save()
    run.log(f"done: {run.out}")
    run.close()
    return run.results


if __name__ == "__main__":
    main()
