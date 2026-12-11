"""Out-of-equilibrium replica exchange (O-REX) on the gauge-only defect with N_f = 2 Wilson fermions:
block-only protocols in one Dirichlet block Lambda around the defect (orex_neorex_fermions_plan.md,
step 4; doc/fermions.md section 5j). No flow layers here: NEO-REX (`neorex.FermionNEOREX`) adds them
through the hooks `FermionOREX.layer_step` and `FermionOREX.schur_needed`.

Target at rung c: pi_c(U) ~ exp(-S_g^c(U)) |det D(U)|^2 (N_f = 2), the defect in S_g only. With the
block of `defect_block.DefectBlockDecomposition`, |det D|^2 = |det D_Lambda|^2 |det D_rest|^2 |det R|^2.
A protocol moves only the active links A (link distance >= margin >= 1: both endpoints in Lambda), so
D_rest and the cut hops stay constant, D_Lambda and R change, and the other links U_Abar never move.

Swap (as `distributedPT.OutOfEquilibriumParallelTempering`, main_pt_obc.py --algorithm orex): x at
rung i and y at rung j = i + 1. x is driven through c_0 = c_i, ..., c_K = c_j (`protocol_points`; the
partner visits the same points in reverse order, bitwise), y the reverse way. Step n = 0 .. K - 1: the
work increment S_{n+1}(x) - S_n(x) at fixed x, then (n < K - 1) an update T_{n+1} reversible w.r.t.
rho_{n+1} ~ exp(-S_{n+1}). The pair is accepted with min(1, exp(-(W_x + W_y))).

Why this is exact (Crooks). With W = sum_n [S_{n+1}(x_n) - S_n(x_n)] and detailed balance of every T_n,
    rho_0(x_0) P_fwd(x_0 -> ... -> x_{K-1}) / [rho_K(x_{K-1}) P_rev(x_{K-1} -> ... -> x_0)] = (Z_K/Z_0) e^W,
where P_rev applies T_{K-1}, ..., T_1. Only rho_0 and rho_K must be the normalised targets; the S_n of
the interior points may be any functions as long as both directions use the same ones. On the space
of the two paths the pair move then obeys detailed balance with acceptance min(1, e^{-(W_x + W_y)}),
the Z ratios cancelling. K = 1 is the plain REX swap (one jump at fixed links); K = 0 is taken as 1.

Option 1 (default): the Schur term once in the work.
  State (U, phi), phi on P (the rest sites next to Lambda); joint target at rung c
      pi_c(U, phi) ~ exp(-S_g^c) |det D_Lambda|^2 |det D_rest|^2 exp(-phi^dag (R R^dag)^-1 phi),
  whose U-marginal is pi_c (the phi integral gives pi^n |det R|^2). phi = R(U_0) eta, eta Gaussian, is a
  heat bath of phi at the start (heat, not work). Interior distributions, 0 < n < K:
      rho_n(U, phi) ~ exp(-S_g^{c_n}(U)) |det D_Lambda(U)|^2 F(U_Abar, phi),  any F;
  rho_0, rho_K are the true joints at c_i, c_j. T_n moves U_A at fixed (U_Abar, phi) with a kernel
  reversible w.r.t. exp(-S_g^{c_n}) |det D_Lambda|^2: no global solve. The determinant factors and F
  cancel between consecutive S_n at fixed (U, phi), so
      W = W_gauge + S_Schur(U_{K-1}, phi) - S_Schur(U_0, phi),   S_Schur = phi^dag (R R^dag)^-1 phi,
  with W_gauge = sum_n [S_g^{c_{n+1}} - S_g^{c_n}](U_n) and S_Schur(U_0, phi) = eta^dag eta (no solve):
  one refresh (two D_bl solves) and one full solve per protocol and replica. phi is dropped after the
  swap (the next trajectory draws its own pseudofermion). The interior distributions lack the U_A
  dependence of |det R|^2 (less adiabatic), and the noise of phi enters W (doc 5h: set by the margin).

Option 2: a Schur accept/reject after every update.
  rho_n = pi_{c_n}, so W = W_gauge (the determinant does not depend on c). T_n: draw phi = R(U) eta
  afresh, propose U' with the block-only kernel Q (reversible w.r.t. q = exp(-S_g^{c_n}) |det D_Lambda|^2
  at fixed U_Abar), accept with min(1, exp(-[S_Schur(U', phi) - eta^dag eta])). At fixed phi this is
  Metropolis-Hastings for pi_{c_n}(U, phi) with proposal kernel Q, whose Hastings ratio is
  exp(-dS_Schur) because q(U') Q(U' -> U) = q(U) Q(U -> U') (surrogate transition; a rejected block
  proposal U' = U is trivially accepted); a heat bath of phi followed by a kernel reversible at fixed
  phi is reversible w.r.t. the U-marginal (the argument below). Cost: the refresh and one full solve
  per update. (phi frozen over the whole protocol would be exact too, phi then being part of the
  state, at one full solve per update; not implemented.)

The block-only kernel Q (both options): one HMC trajectory on the active links (`ddhmc.DDHMC`,
translation=None: momenta and forces masked, inactive links bitwise unchanged) with the gauge action at
c_n (per-configuration defect weights) and a pseudofermion chi for |det D_Lambda|^2 on Lambda only
(`defect_block.FastLambdaTwoFlavour`), drawn afresh at every update (the HMC refresh), exact Metropolis
on the block Hamiltonian. With p(U, chi) = q(U) p(chi|U) and T_chi the HMC at fixed chi (reversible
w.r.t. p(., chi)), Q(U, U') = int dchi p(chi|U) T_chi(U, U') gives q(U) Q(U, U') = int dchi p(U, chi)
T_chi(U, U') = int dchi p(U', chi) T_chi(U', U) = q(U') Q(U', U). chi is not part of the protocol state
and its energy changes are heat: the work formulas hold as written (an exact dense block determinant
would do as well; chi keeps the block part solver-only). Force solves start from zero at the block
tolerance, so the block MD is reversible to that tolerance.

Random streams: the trajectories (run generator) and the swap uniforms (CPU swap generator, the same
per-pair draws) are those of `rex.FermionREX`; the block updates draw from `protocol_generator`, phi and
the option-2 uniforms from `schur_generator`. A protocol of K <= 1 draws nothing else (the labels and
links of `FermionREX` for the same seeds), and option 2 with every Schur step accepted follows the
option-1 path bitwise (the same W_gauge).

Where the block updates run (`block_lattice`): "full" (default) applies whole-lattice operators with
masks (the operator of D_Lambda over the full volume with the links outside Lambda zeroed, the gauge
force and the link updates on every link); "sub" gathers the region around Lambda into a lattice of
the block's size and runs the same trajectory there (`block_lattice.SubLatticeBlockHMC`: the same
draws from `protocol_generator`, so the same eta, momenta and uniforms; the result equals the full
path's to rounding and solver tolerance, see that module). Only the block updates change; the Schur
term and the swaps are the same in both. With "sub", `compact_md` runs the block MD on the active
links only and `gauge_box` its gauge force on a small box around them (equal to the sub path to
rounding), and `block_draws="block"` draws eta and the momenta on the block only (another random
stream); all three in `block_lattice`'s module doc. `wgauge_defect` takes the jumps of W_gauge from
the plaquettes whose weight depends on c only (`rex.DefectPlaquettes`, equal to rounding).

Schur solves (`schur_difference`, opt-in). Both options evaluate S_Schur(U', phi) with phi = R(U) eta
drawn at links U that differ from U' on active links only. Then (`fast_ddhmc` module doc)
    R(U')^-1 R(U) eta = eta + P D(U')^-1 (D(U') - D(U)) y,    y = D_Lambda(U)^-1 D_d eta,
the same number as the default path's, so the works, the Schur decisions and the random streams are
those of the default path to the Schur tolerance. It needs no D_rest solve and no phi: per protocol
(option 1) or per update (option 2) one D_Lambda solve (on the sub-lattice with schur_lambda_sub) and
one full solve with a source on the sites of the moved links, instead of D_Lambda, D_rest and full.
"""

import time

import torch

from neoqcd.fermions.action import bc_plaquette_weights
from neoqcd.fermions.block_lattice import (DRAWS, BlockSubLattice, GaugeBox, SubLatticeBlockHMC, SubLatticeFastLambda,
                                           SubLatticeFusedLambda)
from neoqcd.fermions.ddhmc import DDHMC, MaskedActionTerm
from neoqcd.fermions.defect_block import FastLambdaTwoFlavour, FrozenSchurEstimator, FusedLambdaTwoFlavour
from neoqcd.fermions.fast_ddhmc import FastSchurTwoFlavour
from neoqcd.fermions.fused_hmc import FusedWilsonGaugeAction, parse_md_kernels
from neoqcd.fermions.hmc import Hamiltonian, WilsonGaugeAction
from neoqcd.fermions.rex import DefectPlaquettes, FermionREX, bc_action_difference, derived_seed

__all__ = ["FermionOREX", "BlockOnlyHamiltonian", "protocol_points", "STREAM_PROTOCOL", "STREAM_SCHUR", "OPTIONS",
           "BLOCK_LATTICES"]

STREAM_PROTOCOL, STREAM_SCHUR = 3, 4  # stream tags of `rex.derived_seed` (rex.py uses 0, 1, 2)
OPTIONS = (1, 2)
BLOCK_LATTICES = ("full", "sub")
_COST_KEYS = ("protocols", "updates", "schur_replica_solves", "block_replica_solves", "block_seconds", "schur_seconds",
              "protocol_seconds")


def protocol_points(start, target, n_step):
    """The K + 1 points (K = max(n_step, 1)) from start to target, per configuration ((B,) float64,
    CPU). They are computed from the ordered endpoints, so a configuration going down visits bitwise
    the points of its partner going up, in reverse order (`distributedPT._protocol_points`)."""
    start = torch.as_tensor(start, dtype=torch.float64).reshape(-1).cpu()
    target = torch.as_tensor(target, dtype=torch.float64).reshape(-1).cpu()
    K = max(int(n_step), 1)
    low, high = torch.minimum(start, target), torch.maximum(start, target)
    down = target < start
    points = []
    for n in range(K + 1):
        up_point = low + (n / K) * (high - low)
        down_point = low + ((K - n) / K) * (high - low)
        points.append(torch.where(down, down_point, up_point))
    points[0], points[-1] = start.clone(), target.clone()
    return points


class BlockOnlyHamiltonian(Hamiltonian):
    """[block pseudofermion] x 1, [gauge action with the defect weights] x n_gauge_substeps; both forces
    on the active links of `blocks` only (`DDHMC` draws the momenta there and restores the rest)."""

    def __init__(self, blocks, block_term, gauge, n_gauge_substeps):
        self.blocks = blocks
        self.block = block_term
        self.gauge = MaskedActionTerm(gauge, blocks)
        super().__init__([([block_term], 1), ([self.gauge], n_gauge_substeps)])


def _sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


class FermionOREX(FermionREX):
    """O-REX of n_chains ladders in one process (module doc): `rex.FermionREX` (labels, trajectories,
    history, translation) with every swap preceded by block-only protocols.

    Args (beyond those of `FermionREX`, which get the remaining keywords, the fermion ones included):
        blocks: `DefectBlockDecomposition` on the device of the links (its active links move).
        protocol_steps: K, or a list of K values used in turn (one per step; with alternating parity
            the value changes every second step, so every K meets both parities). K = 0 is K = 1.
        option: 1 (Schur term once in the work) or 2 (Schur accept/reject after every update).
        block_tau, block_md_steps, block_gauge_substeps, block_integrator, updates_per_step: the
            block-only HMC (Omelyan, [Lambda pseudofermion] x 1, [gauge] x substeps).
        block_tol, schur_tol, block_max_iter: CG tolerances (D-system residual for the Schur solves)
            and iteration cap of the block and Schur terms.
        orex_precision: "double" or "mixed" (complex64 inner CG) for the block and Schur solves.
        orex_kernel: "off" (the fast torch operator) or a fused hop kernel (`fused.KERNELS`) for them.
        block_lattice: "full" (default) or "sub": where the block updates run (module doc,
            `block_lattice.py`); the attribute `sub` is the `BlockSubLattice` (None for "full").
        block_force_tol: CG tolerance of the block force solves (None: block_tol; the action solves of
            the block Metropolis keep block_tol). The force solves start from zero, so the block MD
            stays reversible at any value (doc/fermions_solver_profile.md 5.3).
        orex_md_kernels: components of `fused_hmc.MD_COMPONENTS` ("all", a comma list or a tuple; default
            none) for the block updates, block_lattice "sub" only, on the compiled target of the links'
            device: "gauge_force" (`FusedWilsonGaugeAction`), "update" (`FusedHMC`), "fermion_force" and
            "cg" (`FusedForceTwoFlavourWilson` with the CG step kernel; these two need orex_kernel !=
            "off"). No fused kicks: the forces are masked to the active links first (`block_lattice`
            module doc).
        schur_guess: start the full solve of every Schur action from the solutions of the refresh that
            drew phi (`FastSchurTwoFlavour` refresh_guess; exact to the Schur tolerance).
        schur_lambda_sub: the D_Lambda solve of every Schur refresh (its source lies on Lambda) on the
            sub-lattice (block_lattice "sub" only; `FastSchurTwoFlavour.lambda_solve`).
        schur_difference: the Schur actions in the difference form (`FastSchurTwoFlavour(difference=True)`,
            doc/fermions.md 5j "Schur solves"): S(U', phi) = |eta + P D(U')^-1 (D(U') - D(U)) y|^2 with
            the y of the refresh, the same eta and the same number to the Schur tolerance, without the
            D_rest solve of every refresh; configurations whose block links did not move get
            eta^dag eta without a solve. schur_guess has no effect with it. Default False.
        block_action_guess: the action solve of every block Metropolis step starts from the last force
            solution of its trajectory (`reuse_guess` of the block term; the force solves keep the zero
            guess, so the MD is unchanged); exact to block_tol. Default False: it starts from zero.
        compact_md: block_lattice "sub" only: the block MD (link updates, kicks, momenta, kinetic
            energy, unitarisation) on the active links only (`block_lattice.CompactBlockMD`); equal
            to the sub path to rounding. Default False.
        gauge_box: with compact_md: the gauge force of the block MD on the box around the active
            links (`block_lattice.GaugeBox`; the same values). Default False.
        block_draws: "full" (default: eta and the momenta of the block updates drawn with the
            full-lattice shapes, the stream of the full path) or "block" (block_lattice "sub" only:
            drawn on Lambda and the active links only; another random stream).
        wgauge_defect: the W_gauge jumps of the protocols from the plaquettes whose weight depends on c
            only (`rex.DefectPlaquettes`; equal to the whole-lattice sum to rounding). Default False.
        protocol_generator / protocol_seed, schur_generator / schur_seed: the two extra streams
            (module doc), generators on the device of the links (built from the seeds at first use).

    Per step: `step(generator, n_step=None)` (n_step overrides the cycle, e.g. 1 for plain REX steps)
    returns the stats of `FermionREX.step` plus "n_step" and "orex" (one record per round:
    numpy arrays per protocol replica, see `orex_round`). `cost` accumulates protocol counts,
    seconds and the solves per replica (schur_replica_solves, block_replica_solves: batched solves
    times the batch); the batched counters are `block_term.stats` and `schur.stats`. `force_schur_accept`
    (tests) makes option 2 accept every block proposal.
    """

    def __init__(self, geometry, beta, kappa, defect_mask, ladder, blocks, protocol_steps=4, option=1,
                 block_tau=1.0, block_md_steps=3, block_gauge_substeps=4, block_integrator="omelyan",
                 updates_per_step=1, block_tol=1e-10, schur_tol=1e-10, block_max_iter=5000,
                 orex_precision="double", orex_kernel="off", block_lattice="full", block_force_tol=None,
                 orex_md_kernels=(), schur_guess=False, schur_lambda_sub=False, block_action_guess=False,
                 compact_md=False, gauge_box=False, block_draws="full", wgauge_defect=False, schur_difference=False,
                 protocol_generator=None, protocol_seed=None, schur_generator=None, schur_seed=None, **rex_kwargs):
        if rex_kwargs.get("fermions", "wilson") != "wilson" or kappa is None:
            raise ValueError("FermionOREX: N_f = 2 Wilson fermions only")
        if int(option) not in OPTIONS:
            raise ValueError(f"option must be one of {OPTIONS}, got {option!r}")
        if block_lattice not in BLOCK_LATTICES:
            raise ValueError(f"block_lattice must be one of {BLOCK_LATTICES}, got {block_lattice!r}")
        md_kernels = parse_md_kernels(orex_md_kernels)
        if md_kernels and block_lattice != "sub":
            raise ValueError(f"orex_md_kernels {md_kernels} need block_lattice 'sub'")
        if {"fermion_force", "cg"} & set(md_kernels) and orex_kernel == "off":
            raise ValueError("orex_md_kernels fermion_force and cg need a fused hop (orex_kernel != 'off')")
        if schur_lambda_sub and block_lattice != "sub":
            raise ValueError("schur_lambda_sub needs block_lattice 'sub'")
        if block_draws not in DRAWS:
            raise ValueError(f"block_draws must be one of {DRAWS}, got {block_draws!r}")
        if (compact_md or block_draws != "full") and block_lattice != "sub":
            raise ValueError("compact_md and block_draws 'block' need block_lattice 'sub'")
        if gauge_box and not compact_md:
            raise ValueError("gauge_box needs compact_md")
        steps = [protocol_steps] if isinstance(protocol_steps, int) else list(protocol_steps)
        if not steps or any(int(k) < 0 for k in steps):
            raise ValueError(f"protocol_steps must be integers >= 0, got {protocol_steps!r}")
        if int(updates_per_step) < 1:
            raise ValueError("updates_per_step must be >= 1")
        if blocks.n_active == 0:
            raise ValueError(f"block {blocks.block_size} at margin {blocks.margin} has no active link")
        if tuple(blocks.geometry.lattice) != tuple(geometry.lattice):
            raise ValueError("the block decomposition belongs to another lattice")
        super().__init__(geometry, beta, kappa, defect_mask, ladder, **rex_kwargs)
        self.protocol_steps = [max(int(k), 1) for k in steps]
        self.option = int(option)
        self.blocks = blocks
        self.block_tau = float(block_tau)
        self.block_md_steps = int(block_md_steps)
        self.block_gauge_substeps = int(block_gauge_substeps)
        self.block_integrator = block_integrator
        self.updates_per_step = int(updates_per_step)
        time_sign = float(rex_kwargs.get("time_sign", -1.0))
        common = dict(time_sign=time_sign, solver_tol=block_tol, action_tol=block_tol, max_iter=block_max_iter,
                      reuse_guess=bool(block_action_guess), force_guess="zero", precision=orex_precision)
        if block_force_tol is not None:
            common["force_tol"] = float(block_force_tol)
        self.block_lattice = block_lattice
        self.md_kernels = md_kernels
        self.md_target = None
        if md_kernels:
            self.md_target = "cuda" if blocks.black.device.type == "cuda" else "cpu"
        self.sub = None
        self.gauge_box = None
        self.compact_md = bool(compact_md)
        self.block_draws = block_draws
        self.block_profile = None  # a dict: synchronised seconds per section of the sub-lattice trajectory
        if block_lattice == "sub":
            self.sub = BlockSubLattice(blocks)
            self._sub_defect = self.sub.sub_defect_mask(torch.as_tensor(defect_mask))
            if gauge_box:
                self.gauge_box = GaugeBox(self.sub)
            if orex_kernel == "off":
                self.block_term = SubLatticeFastLambda(kappa, self.sub, draws=block_draws, **common)
            else:
                fused = {}
                if "fermion_force" in md_kernels:
                    fused["md_target"] = self.md_target
                if "cg" in md_kernels:
                    fused["cg_target"] = self.md_target
                self.block_term = SubLatticeFusedLambda(kappa, self.sub, kernel=orex_kernel, draws=block_draws,
                                                        **common, **fused)
        elif orex_kernel == "off":
            self.block_term = FastLambdaTwoFlavour(kappa, blocks, **common)
        else:
            self.block_term = FusedLambdaTwoFlavour(kappa, blocks, kernel=orex_kernel, **common)
        self.schur = FastSchurTwoFlavour(kappa, blocks, time_sign=time_sign, solver_tol=schur_tol,
                                         action_tol=schur_tol, max_iter=block_max_iter, kernel=orex_kernel,
                                         precision=orex_precision, refresh_guess=schur_guess,
                                         difference=schur_difference)
        if schur_lambda_sub:
            self.schur.lambda_solve = self._schur_lambda_solve
        self.estimator = FrozenSchurEstimator(self.schur)
        self.protocol_generator = protocol_generator
        self.schur_generator = schur_generator
        self._seeds = (derived_seed(2026, STREAM_PROTOCOL) if protocol_seed is None else int(protocol_seed),
                       derived_seed(2026, STREAM_SCHUR) if schur_seed is None else int(schur_seed))
        self.defect_plaquettes = DefectPlaquettes(self.qcd.defect_mask, geometry.D) if wgauge_defect else None
        self.force_schur_accept = False
        self.cost = {k: 0.0 if k.endswith("seconds") else 0 for k in _COST_KEYS}
        self._step_n = None
        self._records = []

    # ---- generators and the K cycle ------------------------------------------------------------
    def _generators(self, device):
        if self.protocol_generator is None:
            self.protocol_generator = torch.Generator(device=device).manual_seed(self._seeds[0])
        if self.schur_generator is None:
            self.schur_generator = torch.Generator(device=device).manual_seed(self._seeds[1])

    def n_step_of(self, step_index):
        """K of the step `step_index` (class doc: the cycle advances every second step with
        alternating parity, every step with even_odd)."""
        cycle = self.protocol_steps
        if len(cycle) == 1:
            return cycle[0]
        period = 2 if self.swap_parity == "alternating" else 1
        return cycle[(int(step_index) // period) % len(cycle)]

    # ---- one step --------------------------------------------------------------------------------
    @torch.no_grad()
    def step(self, generator=None, n_step=None):
        """`FermionREX.step` with O-REX swaps of K = `n_step` (default: the cycle) protocol steps."""
        self._step_n = self.n_step_of(self.n_steps_done) if n_step is None else max(int(n_step), 1)
        self._records = []
        stats = super().step(generator)
        stats["n_step"] = self._step_n
        stats["orex"] = self._records
        return stats

    def _swap_step(self, U):
        acc = torch.zeros(self.n_rungs - 1, dtype=torch.long)
        prop = torch.zeros(self.n_rungs - 1, dtype=torch.long)
        delta = {}
        for parity in self._parities():
            U, a, p, d = self.orex_round(U, parity, self._step_n)
            acc += a
            prop += p
            delta.update(d)
        return U, acc, prop, delta, None

    def orex_round(self, U, parity, n_step):
        """One round of O-REX swaps between rungs (k, k + 1), k even or odd, in every chain: the
        configurations of all its pairs run their protocols as one batch (rung k up, rung k + 1 down),
        then each pair is accepted on the sum of its two works with the uniforms of
        `FermionREX.swap_round` (one draw of n_chains per pair, k ascending). Accepted pairs take the
        protocol end points and swap labels; rejected ones keep their configurations. Returns (U,
        accepted, proposed, dS = W_up + W_down per pair) and appends a record to `self._records`."""
        C = self.n_chains
        chains = torch.arange(C)
        pairs = list(range(0 if parity == "even" else 1, self.n_rungs - 1, 2))
        accepted = torch.zeros(self.n_rungs - 1, dtype=torch.long)
        proposed = torch.zeros(self.n_rungs - 1, dtype=torch.long)
        if not pairs:
            return U, accepted, proposed, {}
        pos = self._slot_of_rung()
        ks = torch.tensor(pairs, dtype=torch.long)
        lo = torch.stack([pos[k] * C + chains for k in pairs])  # (P, C): configuration at rung k
        hi = torch.stack([pos[k + 1] * C + chains for k in pairs])  # at rung k + 1
        c_lo = self.ladder[ks].view(-1, 1).expand(-1, C).reshape(-1)
        c_hi = self.ladder[ks + 1].view(-1, 1).expand(-1, C).reshape(-1)
        index = torch.cat([lo.reshape(-1), hi.reshape(-1)])
        dev_index = index.to(U.device)
        U_end, rec = self.protocol(U.index_select(0, dev_index), torch.cat([c_lo, c_hi]), torch.cat([c_hi, c_lo]),
                                   n_step)
        W = rec["work"].to("cpu", torch.float64)
        n = lo.numel()
        W_lo, W_hi = W[:n].view(len(pairs), C), W[n:].view(len(pairs), C)
        delta, decisions = {}, []
        #  [s0]->[s1]->[s1]->[s2]   accept on the sum of the two works
        for p, k in enumerate(pairs):
            dS = W_lo[p] + W_hi[p]
            u = torch.rand(C, generator=self.swap_generator, dtype=torch.float64)
            accept = torch.log(u) < -dS
            self.labels[pos[k], chains] = torch.where(accept, torch.full_like(chains, k + 1), torch.full_like(chains, k))
            self.labels[pos[k + 1], chains] = torch.where(accept, torch.full_like(chains, k),
                                                          torch.full_like(chains, k + 1))
            accepted[k] += int(accept.sum())
            proposed[k] += C
            delta[k] = dS
            decisions.append(accept)
        take = torch.stack(decisions).reshape(-1).repeat(2)
        if bool(take.any()):
            sel = take.to(U.device)
            U = U.index_copy(0, dev_index[sel], U_end[sel])
        rec = {key: (v.detach().cpu().numpy() if torch.is_tensor(v) else v) for key, v in rec.items()}
        rec.update(step=self.n_steps_done, parity=parity, n_step=max(int(n_step), 1),
                   pair=ks.repeat_interleave(C).repeat(2).numpy(), chain=chains.repeat(len(pairs) * 2).numpy(),
                   up=torch.cat([torch.ones(n, dtype=torch.bool), torch.zeros(n, dtype=torch.bool)]).numpy(),
                   accepted=take.numpy())
        self._records.append(rec)
        return U, accepted, proposed, delta

    # ---- the protocol ------------------------------------------------------------------------------
    def _timed(self, key, fn, *args):
        dev = self.U.device
        _sync(dev)
        t = time.perf_counter()
        out = fn(*args)
        _sync(dev)
        self.cost[key] += time.perf_counter() - t
        return out

    @torch.no_grad()
    def protocol(self, U0, c_start, c_target, n_step, force_accept=None):
        """Drive the configurations U0 (B, any rungs) from c_start to c_target ((B,) couplings) in
        K = max(n_step, 1) steps (module doc). Returns (U_end, record) with record: work, gauge, schur
        ((B,) float64: W = W_gauge + W_Schur; W_Schur is zero for K = 1 and for option 2), schur_S0
        (option 1, K > 1: eta^dag eta of the phi draw; NaN otherwise), block_accepted ((B,) number of accepted block HMC trajectories), schur_accepted (option 2: the
        number of updates whose block proposal was accepted AND kept by the Schur step, so that
        schur_accepted / block_accepted is the Schur acceptance of real moves; -1 in option 1),
        block_dH_rms, block_dH ((B, updates): the dH of every block trajectory), n_updates (per replica),
        c_start, c_target."""
        force = self.force_schur_accept if force_accept is None else bool(force_accept)
        B, dev = U0.shape[0], U0.device
        solves0 = (self.schur.stats["solves"], self.block_term.stats["solves"], self.schur.stats.get("sample_solves", 0))
        self._generators(dev)
        _sync(dev)
        t0 = time.perf_counter()
        points = protocol_points(c_start, c_target, n_step)
        K = len(points) - 1
        state = {"U": U0, "gauge": torch.zeros(B, dtype=torch.float64, device=dev), "block_accepted": [],
                 "schur_accepted": [], "dH": [], "force": force}
        schur_part = torch.zeros(B, dtype=torch.float64, device=dev)
        S0 = None
        if self.schur_needed(K):
            S0 = self._timed("schur_seconds", self.estimator.start, U0, self.schur_generator)
        for n in range(K):
            self.protocol_step(state, n, points)
        if S0 is not None:
            schur_part = self._timed("schur_seconds", self.estimator.action, state["U"]) - S0
        _sync(dev)
        self.cost["protocol_seconds"] += time.perf_counter() - t0
        self.cost["protocols"] += B
        # the term counters count batched solves; per replica, each is B solves (the difference form solves
        # the moved configurations only: its own count of solved configurations)
        if getattr(self.schur, "difference", False):
            self.cost["schur_replica_solves"] += self.schur.stats["sample_solves"] - solves0[2]
        else:
            self.cost["schur_replica_solves"] += B * (self.schur.stats["solves"] - solves0[0])
        self.cost["block_replica_solves"] += B * (self.block_term.stats["solves"] - solves0[1])
        nan = torch.full((B,), float("nan"), dtype=torch.float64)

        def count(xs):
            return torch.stack(xs, 1).to(torch.long).sum(1).cpu() if xs else torch.zeros(B, dtype=torch.long)

        block_acc = state["block_accepted"]
        moved = [a & s for a, s in zip(block_acc, state["schur_accepted"])]  # option 2: real moves kept
        rec = {"work": state["gauge"] + schur_part, "gauge": state["gauge"], "schur": schur_part,
               "schur_S0": S0.to(torch.float64).cpu() if S0 is not None else nan.clone(),
               "block_accepted": count(block_acc),
               "schur_accepted": count(moved) if self.option == 2 else torch.full((B,), -1, dtype=torch.long),
               "block_dH_rms": (torch.stack(state["dH"], 1).pow(2).mean(1).sqrt().cpu() if state["dH"]
                                else nan.clone()),
               "block_dH": (torch.stack(state["dH"], 1).to(torch.float64).cpu() if state["dH"]
                            else torch.zeros(B, 0, dtype=torch.float64)),
               "n_updates": len(block_acc),
               "c_start": points[0], "c_target": points[-1]}
        return state["U"], rec

    def schur_needed(self, K):
        """Whether a protocol of K steps carries the option-1 Schur term: when it moves links (K > 1).
        A hook: `neorex.FermionNEOREX` also needs it at K = 1 when its layer runs there."""
        return K > 1 and self.option == 1

    def protocol_step(self, state, n, points):
        """Step n = 0 .. K - 1: the coupling jump c_n -> c_{n+1} at fixed links (its gauge work), then
        `layer_step` (nothing here; the NEO-REX layer of `neorex.FermionNEOREX`), then, at the interior
        points (n < K - 1), the update at c_{n+1}."""
        U = state["U"]
        if self.defect_plaquettes is not None:
            dW = self.defect_plaquettes.action_difference(self.qcd, U, points[n], points[n + 1])
        else:
            dW = bc_action_difference(self.qcd, U, points[n], points[n + 1])
        state["gauge"] = state["gauge"] + dW.to(device=U.device, dtype=torch.float64)
        self.layer_step(state, n, points)
        if n < len(points) - 2:
            state["U"] = self.update(state["U"], points[n + 1], state)

    def layer_step(self, state, n, points):
        """A hook between the jump and the update of step n: a map of the links at c_{n+1} with its work
        (`neorex.FermionNEOREX`, doc/fermions.md 5j "NEO-REX with fermions"). Nothing in O-REX."""

    def block_hmc(self, c):
        """The block-only HMC at the couplings c ((B,)): `ddhmc.DDHMC` (translation None) on the full
        lattice, or `block_lattice.SubLatticeBlockHMC` on the sub-lattice (the gauge action there with
        the defect weights of the gathered defect mask)."""
        D = self.geometry.D
        if self.sub is None:
            gauge = WilsonGaugeAction(self.qcd.beta, self.geometry, bc_plaquette_weights(self.qcd.defect_mask, c, D))
            ham = BlockOnlyHamiltonian(self.blocks, self.block_term, gauge, self.block_gauge_substeps)
            return DDHMC(self.geometry, ham, self.block_tau, self.block_md_steps, translation=None,
                         integrator=self.block_integrator)
        weights = bc_plaquette_weights(self._sub_defect, c, D)
        if "gauge_force" in self.md_kernels:
            gauge = FusedWilsonGaugeAction(self.qcd.beta, self.sub.geometry, weights, target=self.md_target)
        else:
            gauge = WilsonGaugeAction(self.qcd.beta, self.sub.geometry, weights)
        ham = BlockOnlyHamiltonian(self.sub.masks, self.block_term, gauge, self.block_gauge_substeps)
        return SubLatticeBlockHMC(self.sub, ham, self.block_tau, self.block_md_steps, integrator=self.block_integrator,
                                  md_target=self.md_target if "update" in self.md_kernels else None,
                                  profile=self.block_profile, compact=self.compact_md, box=self.gauge_box,
                                  draws=self.block_draws)

    def _schur_lambda_solve(self, U, b, tol):
        """D_Lambda^-1 b for the Schur refresh (b a half-lattice pair on Lambda) on the sub-lattice, with the
        Schur term's solver and bookkeeping and the block term's operator class (`schur_lambda_sub`)."""
        sub = self.sub
        U_s = sub.gather_links(U)
        op = self.block_term._half_lattice(U_s * sub.masks.link_mask(sub.masks.inblock_links, U_s))
        op._low = None
        y = self.schur._solve(op, (sub.half_to_sub(b[0], 0), sub.half_to_sub(b[1], 1)), tol)
        return sub.sub_to_half(y[0], 0), sub.sub_to_half(y[1], 1)

    def update(self, U, c, state):
        """`updates_per_step` block-only updates at the couplings c ((B,)); option 2 adds the Schur
        accept/reject to each (`schur_step`, module doc)."""
        hmc = self.block_hmc(c)
        view = (U.shape[0],) + (1,) * (U.dim() - 1)
        for _ in range(self.updates_per_step):
            U_prop, acc, dH, _ = self._timed("block_seconds", hmc.trajectory, U, self.protocol_generator)
            self.cost["updates"] += U.shape[0]
            state["block_accepted"].append(acc)
            state["dH"].append(dH)
            if self.option == 1:
                U = U_prop
                continue
            ok = self.schur_step(U, U_prop)
            if state["force"]:
                ok = torch.ones_like(ok)
            state["schur_accepted"].append(ok)
            U = torch.where(ok.view(view), U_prop, U)  # a rejected proposal leaves U bitwise unchanged
        return U

    def schur_step(self, U, U_prop):
        """Option 2's accept/reject of the block proposals U_prop made from U ((B,) bool, True = keep
        U_prop): phi = R(U) eta afresh, then one uniform u per configuration (both from
        `schur_generator`, in that order), and accept iff log u < -[S_Schur(U_prop, phi) - eta^dag eta],
        i.e. with probability min(1, exp(-[S_Schur(U_prop, phi) - S_Schur(U, phi)])) (module doc)."""
        #  ['·.]   a fresh phi for every update
        self._timed("schur_seconds", self.schur.refresh, U, self.schur_generator)
        S_old = self.schur._refresh_action
        S_new = self._timed("schur_seconds", self.schur.action, U_prop)
        u = torch.rand(U.shape[0], generator=self.schur_generator, dtype=torch.float64, device=U.device)
        return torch.log(u) < -(S_new - S_old)
