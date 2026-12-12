"""NEO-REX with N_f = 2 Wilson fermions: the O-REX protocols of `orex.FermionOREX` (option 1) with a
deterministic flow layer after every coupling jump (doc/fermions.md 5j, "NEO-REX with fermions").

The layer is a pure-gauge defect flow, used unchanged: the patch layer of main/main_pt_obc.py
(`DefectSNFProtocolLayer`, or the residual one), loaded with importlib and its checkpoint
(`DefectPatchFlow`). It maps the links of the defect patch with the gauge action only in mind; the
fermion determinant enters only through the work.

Protocol of a swap with K steps (points c_0 .. c_K, `orex.protocol_points`), step n = 0 .. K - 1:
    jump c_n -> c_{n+1} at fixed U, then the layer U -> U' = f_n(U), then (n < K - 1) the block-only
    HMC update at c_{n+1}.
A configuration going up applies f(U; c_n, c_{n+1} - c_n); one going down (c_{n+1} < c_n) applies the
inverse of the map its partner applies at the same two points, f^-1(U; c_{n+1}, c_n - c_{n+1}): the
(low, step) convention of `distributedPT.NEOREXProtocolWrapper._run_nf_block`. The two protocols are
each other's time reversal (the points are palindromic bitwise).

Work of a protocol (per configuration):
    W = sum_n [S_g^{c_{n+1}}(U'_n) - S_g^{c_n}(U_n) - log J_n + S_Lambda(U'_n, chi_n) - |xi_n|^2]
        + S_Schur(U_end, phi) - eta^dag eta,
with U_n the links before the layer of step n, U'_n after it, log J_n the log-Jacobian of the map
actually applied (of the inverse for a configuration going down), and
    chi_n = D_Lambda_hat(U_n)^dag xi_n,  S_Lambda(U, chi) = |D_Lambda_hat(U)^-dag chi|^2,
a block pseudofermion drawn afresh at the input of every layer (in both directions) from its own
stream (`flow_generator`), on Lambda only (the block term of `orex`, `defect_block.LambdaOnlyHeatBath`),
solved at `flow_tol`. The Schur part is option 1 of orex.py: phi = R(U_0) eta drawn once per protocol.
The records split W into gauge (the jumps), flow_gauge (the layers' gauge action changes, at
c_{n+1}), lnJ (sum of log J_n), flow_pf (sum of the block pseudofermion terms) and schur.

Why this is exact. Extend the state by chi with p_U(chi) ~ exp(-chi^dag M(U)^-1 chi) / det M(U),
M = D_Lambda_hat D_Lambda_hat^dag, det M = |det D_Lambda|^2. The interior distributions of orex.py,
rho_n(U, phi) ~ exp(-S_g^{c_n}) |det D_Lambda|^2 F(U_Abar, phi), become rho_n(U, phi) p_U(chi), whose
U-marginal is rho_n; the |det D_Lambda|^2 of rho_n cancels the normalisation of p_U(chi), so
    -log [rho_n(U, phi) p_U(chi)] = S_g^{c_n}(U) + chi^dag M(U)^-1 chi + (terms of U_Abar and phi).
A layer at fixed (phi, chi) followed by the switch rho_n -> rho_{n+1} has the Crooks work
-log rho_{n+1}(U') p_{U'}(chi) + log rho_n(U) p_U(chi) - log J: the per-step term above, with
chi^dag M(U)^-1 chi = |xi|^2. The block HMC T_{n+1} followed by a fresh chi drawn at its output is
reversible w.r.t. rho_{n+1}(U, phi) p_U(chi) (it is with respect to rho_{n+1} at fixed phi, and the
draw is a heat bath of chi), so the forward process is [draw chi at U_0] f_0 [T_1, draw chi] f_1 ...
f_{K-1}, and its time reversal is [draw chi at U_K] f_{K-1}^-1 [T_{K-1}, draw chi] f_{K-2}^-1 ...: the
protocol of the partner going down, with chi drawn at the input of each inverse layer. The terms of
U_Abar and phi are constant (the layer moves active links only, `check`), the Schur term enters at
the two ends as in orex.py, and the pair is accepted with min(1, exp(-(W_x + W_y))). E_xi exp(-(S_Lambda
- |xi|^2)) = |det D_Lambda(U')|^2 / |det D_Lambda(U)|^2: the chi term is an unbiased estimator of the
determinant ratio in the exponent; its noise, sum_i (a_i - 1)^2 with a_i the eigenvalues of A^dag A,
A = D_Lambda_hat(U')^-dag D_Lambda_hat(U)^dag, enters Var W. Never reuse the pseudofermion of the block
HMC here: it is drawn at the update's input, not at the layer's.

What the layer may move: links that are active links of the block (both endpoints at depth >= margin
in Lambda), so that D_rest, the cut hops and U_Abar stay fixed; `FermionNEOREX` checks this against
`flow.moved_links` (a superset of what the map changes). The patch of `DefectPatchFlow` is cut
without wrap around the defect: b <= t <= T - b and b <= s <= L - L_d - b (b = 2, or 2 + n_pt for the
residual layer); a run whose defect does not satisfy it must move the defect.

Residual class (`--nf-layer-type residual`, `ResidualDefectSNFProtocolLayer`): the same interface. Its
buffer b = 2 + n_pt (3 for the residual_n_pt = 1 layers) widens only what the map reads (the cut patch,
2b x (L_d + 2b)^3 sites); the links it may change are those of the smearing class (the patch's
smeared_defect_mask: 226 at L_d = 2, the class mode changing only the links with a classified staple),
so the block and margin that hold one class hold the other: for a cubic block of side b_blk centred
on the defect (`defect_block_origin`), every moved link is active iff floor((b_blk - L_d) / 2) >=
margin, i.e. b_blk >= 2 margin + 2 at L_d = 2. Links the map only reads may lie anywhere (they are
held fixed during the layer). Its inverse is a fixed-point iteration per masked update, stopped at
|X(U) U - U'| <= inverse_tol (largest entry) or after inverse_max_iter iterations; one that does not
converge raises, in the layer and again in `DefectPatchFlow.inverse` (which also refuses a reported
residual above the tolerance), never a silent approximate inverse.

K = 1: plain REX (no layer, no Schur term, `orex`), unless `flow_at_k1` (one layer, the Schur term
then needed because links move). Option 1 only.

The flow interface (`DefectPatchFlow`, or any object with the same members):
    moved_links           (D,) + lattice bool: every link the map can change;
    forward(U, c, dc)     -> (U', log J), c and dc (B,) float64 on the device of U;
    inverse(U', c, dc)    -> (U, log J of the inverse map), the same (c, dc) as the forward it undoes;
    check(geometry, defect_mask)  optional: raises when the flow does not belong to the run;
    inverse_stats()       optional: the fixed point of the inverse so far (the driver's run_meta.json).
"""

import importlib.util
import sys
from pathlib import Path
from unittest import mock

import torch

from neoqcd.fermions._gauge import Defect, create_mask, plaquette_fields
from neoqcd.fermions._gauge_cnf import NEOREXProtocolWrapper, neorex_checkpoint_state
from neoqcd.fermions.action import bc_plaquette_weights
from neoqcd.fermions.block_lattice import SubLatticeFastLambda, SubLatticeFusedLambda
from neoqcd.fermions.defect_block import FastLambdaTwoFlavour, FusedLambdaTwoFlavour
from neoqcd.fermions.orex import FermionOREX
from neoqcd.fermions.rex import DefectPlaquettes, derived_seed

__all__ = ["DefectPatchFlow", "FermionNEOREX", "layer_action_change", "STREAM_FLOW", "FLOW_PARTS"]

STREAM_FLOW = 5  # stream tag of `rex.derived_seed` (rex.py 0-2, orex.py 3-4)
FLOW_PARTS = ("flow_gauge", "lnJ", "flow_pf")
_FLOW_COST_KEYS = ("flow_maps", "flow_replica_solves", "flow_map_seconds", "flow_pf_seconds", "flow_gauge_seconds")
ROOT = Path(__file__).resolve().parents[3]
_MODULES = {}


def main_module(name):
    """main/<name>.py of this checkout, loaded once with importlib (as convert_cnf_to_smearing_flow.py
    loads main_pt_obc.py); never imported as a package module."""
    if name not in _MODULES:
        spec = importlib.util.spec_from_file_location(f"_neorex_{name}", ROOT / "main" / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _MODULES[name] = module
    return _MODULES[name]


#   o-->--o
#   ^     |    the plaquettes of the moved links, at the coupling after the jump
#   |  P  v
#   o--<--o
def layer_action_change(qcd, U, U_new, c):
    """S_g(U_new; c) - S_g(U; c) of the defect gauge action of `qcd` (bc weights at the couplings c,
    (B,) or scalar), (B,) float64: the difference of the two plaquette fields per plaquette, then the sum
    (no cancellation between two whole-lattice actions). S_g = -beta/N sum_p w_p Re tr U_p + const, the
    convention of `rex.bc_action_difference`."""
    D, N = qcd.geometry.D, qcd.geometry.N
    weights = bc_plaquette_weights(qcd.defect_mask, c, D)
    planes = [(mu, nu) for nu in range(1, D) for mu in range(nu)]
    total = None
    for (mu, nu), new, old in zip(planes, plaquette_fields(U_new, D), plaquette_fields(U, D)):
        term = weights[(mu, nu)].to(device=new.device, dtype=new.dtype) * (new - old)
        total = term if total is None else total + term
    total = total.sum(tuple(range(1, total.dim())))
    beta = qcd.beta
    if torch.is_tensor(beta):
        beta = beta.to(device=U.device)
    return (-beta * total / float(N)).to(torch.float64)


class DefectPatchFlow:
    """The pure-gauge defect-patch layer of main/main_pt_obc.py, unchanged, behind the flow interface
    of the module doc.

    flags: main_pt_obc.py arguments of the NEO-REX evaluation that define the layer (lattice, defect,
        --nf-layer-type smearing/residual and the network options, --beta and --parameter-min/max for a
        CNF field); parsed by that script's `parse_args`, the layer built by its
        `_build_neorex_flow_pars` and `DefectSNFProtocolLayer` / `ResidualDefectSNFProtocolLayer`.
    device: where the layer and its masks live (that of the links).
    checkpoint: None (the layer at its initialisation), a NEO-REX flow checkpoint
        (checkpoint_format neoqcd_neorex_flow: main_pt_obc.py --neorex-save-flow or
        main/convert_cnf_to_smearing_flow.py neorex), or a CNF field of main_cnf_rex.py /
        main_pg_fermions.py (format neoqcd_cnf), converted in memory by the converter with the same
        flags and its checks (architecture, geometry, beta, network, trained interval). Loaded as
        `distributedPT.NEOREX.load_flow` does: `_neorex_checkpoint_state` (Jacobian version and map
        semantics) and a strict `load_state_dict` of `NEOREXProtocolWrapper(layer)`.

    inverse_tol, inverse_max_iter: the fixed point of the inverse (chains going down): the largest
        |X(U) U - U'| of a masked update must reach inverse_tol within inverse_max_iter iterations.
        Default None: the layers' own values (1e-12, 100). The residual class always passes them to its
        layer, and its inverse fails loudly (RuntimeError) when the layer raises, when the layer reports
        no statistics, or when the reported residual is above inverse_tol. The smearing class passes them
        only when given and keeps its earlier behaviour otherwise (the layer's call without arguments,
        the residual recorded when the layer reports it).

    Run-time options of the flags, as main_pt_obc.py main() applies them but on this layer's instances
    only (there they are class attributes: every Smearing / HBOR of the process): --fused-kernels (the
    stout steps of the smearing layer, forward and fixed-iteration inverse, through neoqcd.fused_smearing;
    the residual layer's map and inverse through neoqcd.fused_residual; equal to the torch steps to
    rounding; the library is built or loaded here on CUDA), --cuda-graphs (the patch map and its inverse
    replayed from CUDA graphs captured per batch shape: up and down sub-batches of `FermionNEOREX.flow_map`
    get one pair each; the residual layer only with --fused-kernels), --graph-logdet. Default off. An
    inverse called with inverse_tol / inverse_max_iter (always for the residual class, for the smearing
    class when given) is not replayed: the layer runs it eagerly (`DefectSNFProtocolLayer.inverse`).

    Attributes: layer, args (the parsed flags), kind ("smearing"/"residual"), defect (`utils.Defect`),
    buffer (the patch buffer b: 2, or 2 + n_pt for the residual class), moved_links ((D,) + lattice
    bool, CPU: the links of the layer's smeared_defect_mask, embedded; the map changes no other link;
    the same set for both classes), source (where the network came from), inverse_tol,
    inverse_max_iter, last_inverse_residual / max_inverse_residual (fixed-point residual of the last /
    every inverse), last_inverse_iterations / max_inverse_iterations (largest count of a masked update,
    residual class; None when the layer does not report it), inverse_calls, fused_kernels / cuda_graphs
    (the options in use), fused_status ((available, library or reason) of the kernels on CUDA, else
    None), fused_used (the path of the last map: 'cuda', 'cpu', 'torch' or None).
    """

    def __init__(self, flags, device="cpu", checkpoint=None, inverse_tol=None, inverse_max_iter=None):
        if inverse_tol is not None and not float(inverse_tol) > 0:
            raise ValueError(f"inverse_tol must be > 0, got {inverse_tol!r}")
        if inverse_max_iter is not None and (int(inverse_max_iter) != inverse_max_iter or int(inverse_max_iter) < 1):
            raise ValueError(f"inverse_max_iter must be an integer >= 1, got {inverse_max_iter!r}")
        runner = main_module("main_pt_obc")
        # --neorex-protocol-steps only sizes FlowPars.protocol; 1 unless the flags say otherwise
        self.flags = ["--neorex-protocol-steps", "1"] + [str(f) for f in flags]
        with mock.patch.object(sys, "argv", ["main_pt_obc", *self.flags]):
            args = runner.parse_args()
        kind = str(args.nf_layer_type or "smearing").lower()
        if kind not in ("smearing", "residual"):
            raise ValueError(f"the defect patch flow needs --nf-layer-type smearing or residual, got {kind!r}")
        if int(args.D) != 4 or int(args.N) != 3:
            raise ValueError("the defect patch layers are 4D SU(3)")
        if int(args.neorex_protocol_steps) < 1:
            raise ValueError("--neorex-protocol-steps must be >= 1")
        self.args, self.kind, self.device = args, kind, torch.device(device)
        self.defect = Defect(args.D, args.T, args.L, args.defect_size, args.time_slice, args.space_slice)
        mask = create_mask(args.D, args.T, args.L).to(self.device)
        try:
            pars = runner._build_neorex_flow_pars(args, self.device, mask, self.defect)
        except ValueError as exc:
            raise ValueError(f"defect at t = {args.time_slice}, corner {args.space_slice} on {args.T} x {args.L}^3: "
                             f"{exc} (the patch is cut without wrap: move the defect)") from exc
        self.buffer = int(pars.patch_buffer)
        build = runner.ResidualDefectSNFProtocolLayer if kind == "residual" else runner.DefectSNFProtocolLayer
        self.layer = build(pars).to(self.device)
        self.layer.eval()
        self._runtime_options(args)
        self.source = {"kind": "initialisation"}
        if checkpoint is not None:
            self.load(checkpoint)
        self.moved_links = self._moved_links()
        self.last_inverse_residual = 0.0
        self.max_inverse_residual = 0.0
        # the fixed point of the inverse: given values for both classes, the layers' defaults for the residual
        # one (passed explicitly: the same call as without them), nothing for the smearing one (its call unchanged)
        given = inverse_tol is not None or inverse_max_iter is not None
        self.inverse_tol = 1e-12 if inverse_tol is None else float(inverse_tol)
        self.inverse_max_iter = 100 if inverse_max_iter is None else int(inverse_max_iter)
        self._inverse_kwargs = ({"tol": self.inverse_tol, "max_iter": self.inverse_max_iter}
                                if given or kind == "residual" else {})
        self.last_inverse_iterations = None
        self.max_inverse_iterations = None
        self.inverse_calls = 0

    def _kernel_owner(self):
        # the module whose use_fused_kernels the map reads: the Smearing of the coupling layer, or the
        # residual flow itself
        return self.layer.layer if self.kind == "residual" else self.layer.layer.smearing

    def _runtime_options(self, args):
        """--fused-kernels, --cuda-graphs, --graph-logdet of the flags on this layer (class doc)."""
        self.fused_kernels = bool(getattr(args, "fused_kernels", False))
        self.fused_status = None
        if self.fused_kernels:
            self._kernel_owner().use_fused_kernels = True  # an instance attribute: no other layer changes
            if self.device.type == "cuda":  # build or load before any graph capture, as main_pt_obc.py does
                lib = importlib.import_module("neoqcd.fused_residual" if self.kind == "residual"
                                              else "neoqcd.fused_smearing")
                ok, where = lib.backend_status("cuda", self.device)
                self.fused_status = (bool(ok), str(where))
        #   ><(((('>   the same map, a faster stream
        graphs = bool(getattr(args, "cuda_graphs", False))
        if self.kind == "residual":
            graphs = graphs and self.fused_kernels  # captured only on the kernels' path (main_pt_obc.py)
        self.cuda_graphs = graphs
        self.layer.use_cuda_graphs = graphs
        self.layer.graph_logdet = str(getattr(args, "graph_logdet", "slogdet"))

    @property
    def fused_used(self):
        return getattr(self._kernel_owner(), "fused_used", None) if self.fused_kernels else None

    def load(self, path):
        """Load the network of a NEO-REX flow checkpoint or a CNF field (class doc)."""
        payload = torch.load(path, map_location="cpu", weights_only=True)
        fmt = payload.get("checkpoint_format", payload.get("format")) if isinstance(payload, dict) else None
        if fmt == "neoqcd_cnf":
            converter = main_module("convert_cnf_to_smearing_flow")
            payload, source = converter._neorex_payload(str(path), list(self.flags))
            config = source.get("config", {})
            ferm = config.get("fermions") if isinstance(config.get("fermions"), dict) else {}
            self.source = {"kind": "cnf", "path": str(path), "epoch": int(source.get("epoch", -1)),
                           "architecture": config.get("architecture"), "beta": config.get("beta"),
                           "hyper_smearing_mode": config.get("hyper_smearing_mode"),
                           "pg_loss": ferm.get("pg_loss"), "loss_beta": ferm.get("loss_beta")}
            if self.kind == "residual":
                self.source.update({k: config.get(k) for k in ("residual_mode", "residual_n_pt", "residual_eta_mode")})
        elif fmt == "neoqcd_neorex_flow":
            self.source = {"kind": "neorex_flow", "path": str(path), "epoch": payload.get("source_cnf_epoch"),
                           "source_cnf_checkpoint": payload.get("source_cnf_checkpoint")}
        else:
            raise ValueError(f"{path}: neither a NEO-REX flow checkpoint nor a CNF field (format {fmt!r})")
        state = neorex_checkpoint_state(payload, self.layer.smearing_jacobian_version, self.layer.checkpoint_semantics)
        NEOREXProtocolWrapper(self.layer, None, int(self.args.neorex_protocol_steps)).load_state_dict(state)

    def _moved_links(self):
        pars = self.layer.flow_pars
        small = (torch.as_tensor(pars.smeared_defect_mask[-1]) != 0).to(torch.float64)
        D, T, L = int(self.args.D), int(self.args.T), int(self.args.L)
        full = torch.zeros((1, D, T) + (L,) * (D - 1) + (1, 1), dtype=torch.float64, device=small.device)
        moved = self.layer._embed_small_cfgs(small, full, buffer=self.buffer)[0, ..., 0, 0] != 0
        if int(moved.sum()) != int(small.sum()):
            raise RuntimeError(f"the patch layer transforms {int(small.sum())} links and embeds {int(moved.sum())}")
        return moved.cpu()

    def check(self, geometry, defect_mask):
        """Raise unless the layer belongs to the run: lattice (D, T, L, N), the defect links of the run's
        mask ((2, D) + lattice, utils.Defect layout), and the patch cut (b <= t <= T - b,
        b <= s <= L - L_d - b; already enforced by `utils.defect_patch` when the layer was built)."""
        a = self.args
        lattice = (int(a.T),) + (int(a.L),) * (int(a.D) - 1)
        if (geometry.D, tuple(geometry.lattice), geometry.N) != (int(a.D), lattice, int(a.N)):
            raise ValueError(f"flow lattice D={a.D} {lattice} SU({a.N}), run D={geometry.D} {tuple(geometry.lattice)} "
                             f"SU({geometry.N})")
        mine = self.defect.create_defect_mask()[1] != 0
        theirs = torch.as_tensor(defect_mask).cpu()[1] != 0
        if mine.shape != theirs.shape or not torch.equal(mine, theirs):
            raise ValueError(f"the flow's defect (size {a.defect_size}, t = {a.time_slice}, corner {a.space_slice}) "
                             "is not the run's")
        b, t, s, L_d = self.buffer, int(a.time_slice), int(a.space_slice), int(a.defect_size)
        if not (b <= t <= int(a.T) - b and b <= s <= int(a.L) - L_d - b):
            raise ValueError(f"the defect patch needs {b} <= t <= T - {b} and {b} <= s <= L - L_d - {b}: move the defect")

    def forward(self, U, c, dc):
        return self.layer(U, c, dc)

    def _inverse_stats_owner(self):
        """The module whose `last_inverse_stats` the layer's inverse writes: the ResidualNormalizingFlows of
        the residual layer, the Smearing of the smearing one (None if absent)."""
        inner = getattr(self.layer, "layer", None)
        return inner if self.kind == "residual" else getattr(inner, "smearing", None)

    def inverse(self, U, c, dc):
        owner = self._inverse_stats_owner()
        self.inverse_calls += 1
        if self.kind != "residual":  # the smearing class as before (no arguments unless given)
            out = self.layer.inverse(U, c, dc, **self._inverse_kwargs)
            stats = getattr(owner, "last_inverse_stats", None)
            if isinstance(stats, dict) and "residual" in stats:
                self.last_inverse_residual = float(stats["residual"])
                self.max_inverse_residual = max(self.max_inverse_residual, self.last_inverse_residual)
            return out
        owner.last_inverse_stats = None  # statistics of this call only, never those of an earlier one
        #   @_'-'   one fixed-point loop per masked update, the slow half of the layer
        try:
            out = self.layer.inverse(U, c, dc, **self._inverse_kwargs)
        except RuntimeError as exc:
            raise RuntimeError(f"NEO-REX residual layer: the fixed-point inverse did not reach {self.inverse_tol:.1e} "
                               f"within {self.inverse_max_iter} iterations ({self._where(c, dc)}): {exc}") from exc
        stats = getattr(owner, "last_inverse_stats", None)
        if not isinstance(stats, dict) or stats.get("residual") is None:
            raise RuntimeError(f"NEO-REX residual layer: the inverse reported no fixed-point residual "
                               f"({self._where(c, dc)}); refusing an unchecked inverse")
        residual = float(stats["residual"])
        if not residual <= self.inverse_tol:  # NaN included
            raise RuntimeError(f"NEO-REX residual layer: fixed-point residual {residual:.3e} above inverse_tol "
                               f"{self.inverse_tol:.1e} ({self._where(c, dc)})")
        self.last_inverse_residual = residual
        self.max_inverse_residual = max(self.max_inverse_residual, residual)
        its = stats.get("iterations")
        if isinstance(its, (list, tuple)):
            self.last_inverse_iterations = max((int(i) for i in its), default=0)
            self.max_inverse_iterations = max(self.max_inverse_iterations or 0, self.last_inverse_iterations)
        return out

    @staticmethod
    def _where(c, dc):
        c = torch.as_tensor(c, dtype=torch.float64).reshape(-1)
        dc = torch.as_tensor(dc, dtype=torch.float64).reshape(-1)
        return (f"{c.numel()} configurations, c in [{c.min().item():.6g}, {c.max().item():.6g}], "
                f"dc in [{dc.min().item():.6g}, {dc.max().item():.6g}]")

    def inverse_stats(self):
        """The fixed point of the inverse over the calls so far (run_meta.json "flow_inverse")."""
        return {"calls": self.inverse_calls, "tol": self.inverse_tol, "max_iter": self.inverse_max_iter,
                "passed_to_layer": bool(self._inverse_kwargs), "max_residual": self.max_inverse_residual,
                "max_iterations": self.max_inverse_iterations}

    def describe(self):
        a = self.args
        out = {"kind": self.kind, "flags": self.flags, "source": self.source, "moved_links": int(self.moved_links.sum()),
               "patch_buffer": self.buffer, "defect": {"size": int(a.defect_size), "time_slice": int(a.time_slice),
                                                       "space_slice": int(a.space_slice)},
               "hyper_smearing_mode": getattr(a, "hyper_smearing_mode", None),
               "inverse_tol": self.inverse_tol, "inverse_max_iter": self.inverse_max_iter,
               "fused_kernels": self.fused_kernels, "fused_status": self.fused_status, "cuda_graphs": self.cuda_graphs}
        if self.kind == "residual":
            out["residual"] = {"n_pt": int(a.residual_n_pt), "mode": a.residual_mode, "eta_mode": a.residual_eta_mode,
                               "mask_mod": int(a.residual_mask_mod)}
        return out


class _AdjointNormal:
    """D_hat D_hat^dag of a half-lattice operator (`fast.HalfLatticeWilson` or its fused subclass), behind
    the members the term's `_solve` and the solvers read: `normal`, `device`, `to` and the `_low` cache of
    `FastTwoFlavourWilson._low_precision` (its complex64 copy wraps the operator's own complex64 copy).
    No other attribute is forwarded, so nothing can silently fall back to D_hat^dag D_hat."""

    def __init__(self, op):
        self.op = op
        self._low = None

    @property
    def device(self):
        return self.op.device

    def normal(self, x):
        return self.op.apply(self.op.apply_dagger(x))

    def to(self, dtype):
        low = getattr(self.op, "_low", None)
        if low is None or getattr(low, "dtype", None) != dtype:
            low = self.op.to(dtype)
        return _AdjointNormal(low)


class FermionNEOREX(FermionOREX):
    """NEO-REX (module doc): `orex.FermionOREX` option 1 with the layer `flow` after every jump.

    Args (beyond those of `FermionOREX`, which get the remaining keywords):
        flow: the layer (module doc, "The flow interface"); its moved_links must be active links of
            `blocks`, and `flow.check(geometry, defect_mask)` is called when present.
        flow_tol: CG tolerance of the block pseudofermion solves of the layers' work (tight: the solve
            enters W directly; default 1e-12). The term is a second instance of the block term class of
            the run (full or sub-lattice, the same hop kernel and precision), zero initial guesses.
        flow_at_k1: also run one layer at K = 1 (then with the Schur term); default False: K = 1 is the
            plain REX swap.
        flow_generator / flow_seed: the stream of the block pseudofermions of the layers (default seed
            `derived_seed(2026, STREAM_FLOW)`), a generator on the device of the links.
        flow_gauge_plaquettes: the layers' gauge action change from the plaquettes that hold a link of
            `flow.moved_links` (`rex.DefectPlaquettes` with links: an index set, as wgauge_defect for the
            jumps) instead of the two whole-lattice plaquette fields; the other plaquettes have equal links
            before and after the map, so their difference is exactly zero: equal to rounding. Default False.
        flow_cg_kernel: the solves of the layers' pseudofermion term with the CG step kernel of the block
            term (orex_md_kernels with "cg", block_lattice "sub"); equal to rounding. Default False: the
            CG of the fused hop without it, as before.
        flow_warm_start: the output solve of each layer's pseudofermion term started from the input
            solution, which is known without a solve (`flow_pf`, "Warm start"); equal to the solver
            tolerance, fewer CG iterations. Default False: the solve from zero, as before.

    `flow_enabled` (default True) switches the layer off without rebuilding (the thermalisation steps of
    the driver). Every record of `protocol` gains flow_gauge, lnJ and flow_pf ((B,), zero without a layer)
    and its work includes them. `cost` gains flow_maps (layer applications per replica),
    flow_replica_solves, flow_map_seconds, flow_pf_seconds and flow_gauge_seconds (the layers' gauge action
    changes); `flow_term.stats` counts the batched solves.
    """

    def __init__(self, geometry, beta, kappa, defect_mask, ladder, blocks, flow, flow_tol=1e-12, flow_at_k1=False,
                 flow_generator=None, flow_seed=None, flow_gauge_plaquettes=False, flow_cg_kernel=False,
                 flow_warm_start=False, **orex_kwargs):
        if int(orex_kwargs.get("option", 1)) != 1:
            raise ValueError("FermionNEOREX: option 1 only (the Schur term once in the work)")
        if not float(flow_tol) > 0:
            raise ValueError("flow_tol must be > 0")
        super().__init__(geometry, beta, kappa, defect_mask, ladder, blocks, **orex_kwargs)
        check = getattr(flow, "check", None)
        if check is not None:
            check(geometry, defect_mask)
        moved = torch.as_tensor(flow.moved_links).to(torch.bool).cpu()
        active = blocks.active_links.to(torch.bool).cpu()
        if tuple(moved.shape) != tuple(active.shape):
            raise ValueError(f"flow.moved_links has shape {tuple(moved.shape)}, the run's links {tuple(active.shape)}")
        outside = moved & ~active
        if bool(outside.any()):
            raise ValueError(f"{int(outside.sum())} of the {int(moved.sum())} links the flow can move are not active "
                             f"links of the block {blocks.block_size} at margin {blocks.margin}: the layer must act "
                             "inside Lambda at link distance >= margin (a larger block or margin, or another defect "
                             "position)")
        self.flow = flow
        self.flow_tol = float(flow_tol)
        self.flow_at_k1 = bool(flow_at_k1)
        self.flow_enabled = True
        self.flow_generator = flow_generator
        self._flow_seed = derived_seed(2026, STREAM_FLOW) if flow_seed is None else int(flow_seed)
        self.flow_cg_kernel = bool(flow_cg_kernel)
        self.flow_warm_start = bool(flow_warm_start)
        if self.flow_cg_kernel and "cg" not in self.md_kernels:
            raise ValueError("flow_cg_kernel needs the CG step kernel of the block term (orex_md_kernels with 'cg')")
        self.flow_term = self._lambda_term(kappa, float(orex_kwargs.get("time_sign", -1.0)),
                                           orex_kwargs.get("orex_kernel", "off"),
                                           orex_kwargs.get("orex_precision", "double"),
                                           int(orex_kwargs.get("block_max_iter", 5000)))
        self.cost.update({k: 0.0 if k.endswith("seconds") else 0 for k in _FLOW_COST_KEYS})
        self.flow_plaquettes = (DefectPlaquettes(self.qcd.defect_mask, geometry.D, links=moved)
                                if flow_gauge_plaquettes else None)
        self.moved_links = moved
        self._flow_on = False
        self._flow_acc = None

    def _lambda_term(self, kappa, time_sign, kernel, precision, max_iter):
        """The block pseudofermion of the layers: the class of `block_term`, at flow_tol (class doc)."""
        common = dict(time_sign=time_sign, solver_tol=self.flow_tol, action_tol=self.flow_tol, max_iter=max_iter,
                      reuse_guess=False, force_guess="zero", precision=precision)
        if self.sub is not None:
            if kernel == "off":
                return SubLatticeFastLambda(kappa, self.sub, draws=self.block_draws, **common)
            cg = {"cg_target": self.md_target} if self.flow_cg_kernel else {}
            return SubLatticeFusedLambda(kappa, self.sub, kernel=kernel, draws=self.block_draws, **common, **cg)
        if kernel == "off":
            return FastLambdaTwoFlavour(kappa, self.blocks, **common)
        return FusedLambdaTwoFlavour(kappa, self.blocks, kernel=kernel, **common)

    def _generators(self, device):
        super()._generators(device)
        if self.flow_generator is None:
            self.flow_generator = torch.Generator(device=device).manual_seed(self._flow_seed)

    def flow_used(self, K):
        """Whether a protocol of K steps runs the layer (K > 1, or K = 1 with flow_at_k1)."""
        return self.flow_enabled and (K > 1 or self.flow_at_k1)

    def schur_needed(self, K):
        return self.option == 1 and (K > 1 or self.flow_used(K))

    @torch.no_grad()
    def protocol(self, U0, c_start, c_target, n_step, force_accept=None):
        """`FermionOREX.protocol` with the layers (module doc); the record gains flow_gauge, lnJ, flow_pf
        ((B,) float64, sums over the K layers) and work = gauge + flow_gauge - lnJ + flow_pf + schur."""
        K = max(int(n_step), 1)
        B, dev = U0.shape[0], U0.device
        self._flow_on = self.flow_used(K)
        self._flow_acc = {k: torch.zeros(B, dtype=torch.float64, device=dev) for k in FLOW_PARTS}
        solves0 = self.flow_term.stats["solves"]
        try:
            U_end, rec = super().protocol(U0, c_start, c_target, n_step, force_accept)
            acc = self._flow_acc
        finally:
            self._flow_acc, self._flow_on = None, False
        rec.update(acc)
        rec["work"] = rec["work"] + acc["flow_gauge"] - acc["lnJ"] + acc["flow_pf"]
        self.cost["flow_replica_solves"] += B * (self.flow_term.stats["solves"] - solves0)
        return U_end, rec

    def layer_step(self, state, n, points):
        """The layer of step n at c_{n+1} (module doc): the map (up: forward; down: inverse), its gauge
        action change at c_{n+1}, its log J, and the block pseudofermion term drawn at its input."""
        if not self._flow_on:
            return
        U = state["U"]
        U_new, lnJ = self._timed("flow_map_seconds", self.flow_map, U, points[n], points[n + 1])
        acc = self._flow_acc
        change = layer_action_change if self.flow_plaquettes is None else self.flow_plaquettes.change
        dS = self._timed("flow_gauge_seconds", change, self.qcd, U, U_new, points[n + 1])
        acc["flow_gauge"] = acc["flow_gauge"] + dS.to(U.device)
        acc["lnJ"] = acc["lnJ"] + lnJ.to(device=U.device, dtype=torch.float64)
        acc["flow_pf"] = acc["flow_pf"] + self._timed("flow_pf_seconds", self.flow_pf, U, U_new)
        self.cost["flow_maps"] += U.shape[0]
        state["U"] = U_new

    def flow_map(self, U, c0, c1):
        """The layer from c0 to c1 ((B,) couplings, CPU): forward(U; c0, c1 - c0) where c1 >= c0, inverse(U;
        c1, c0 - c1) where c1 < c0 (the step its partner takes going up). Returns (U', log J) with log J
        of the map applied, (B,) float64."""
        c0 = torch.as_tensor(c0, dtype=torch.float64).reshape(-1).cpu()
        c1 = torch.as_tensor(c1, dtype=torch.float64).reshape(-1).cpu()
        B, dev = U.shape[0], U.device
        down = c1 < c0
        out = U
        lnJ = torch.zeros(B, dtype=torch.float64, device=dev)
        for sel, inverse in ((~down, False), (down, True)):
            idx = sel.nonzero().reshape(-1)
            if idx.numel() == 0:
                continue
            low, step = (c1[idx], c0[idx] - c1[idx]) if inverse else (c0[idx], c1[idx] - c0[idx])
            fn = self.flow.inverse if inverse else self.flow.forward
            if idx.numel() == B:
                V, logJ = fn(U, low.to(dev), step.to(dev))
                return V, logJ.to(device=dev, dtype=torch.float64).reshape(B)
            i = idx.to(dev)
            V, logJ = fn(U.index_select(0, i), low.to(dev), step.to(dev))
            out = out.index_copy(0, i, V)  # a new tensor: U itself is kept for the work
            lnJ = lnJ.index_copy(0, i, logJ.to(device=dev, dtype=torch.float64).reshape(-1))
        return out, lnJ

    def flow_pf(self, U, U_new):
        """S_Lambda(U_new, chi) - |xi|^2 with chi = D_Lambda_hat(U)^dag xi drawn now from `flow_generator`
        (one solve at flow_tol), (B,) float64.

        Default: S_Lambda(U_new, chi) = chi^dag X with X = (D'^dag D')^-1 chi solved from zero (D' =
        D_Lambda_hat(U_new), D = D_Lambda_hat(U)). Its input-links counterpart (D^dag D)^-1 chi = D^-1 xi
        would cost a solve of D, so it is no free guess.

        Warm start (flow_warm_start). The same action written as |Y|^2 with Y = D'^-dag chi, from the
        normal equations of the adjoint system, D' D'^dag Y = D' chi (hermitian positive definite, the
        spectrum of D'^dag D'). Its input-links solution is D^-dag chi = xi, the draw itself, so the CG
        starts from x0 = xi at no cost. The initial residual D' chi - D' D'^dag xi = D' (D - D')^dag xi lives
        on the sites that the moved links' hops reach, and it is small when the layer moves the links little
        (it is zero for an identity layer, which then needs no iteration). The solve is the term's own
        (`_solve` with its precision, freeze, CG step kernel, convergence check at flow_tol and stats),
        with right-hand side D' chi in place of chi and the operator D' D'^dag (`_AdjointNormal`).

        Exactness. The guess changes only where the CG starts. The value returned is |D'^-dag chi|^2 - |xi|^2
        of a converged solve (true residual within the tolerance limit, else the term raises), the same
        function of (U, U_new, chi) as the default to the solver tolerance; xi is a function of (U, chi)
        (xi = D^-dag chi), never of another replica, an earlier layer or the batch (with the freeze of the
        term each sample's solve is its own). So the work, the swap decisions and detailed balance are
        those of the default up to the tolerance, as for the guesses of `--block-action-guess`
        (doc/fermions.md 5j); the bench and the tests measure |dW| and the decisions. Both directions are
        the same code (chi is drawn at the input of the map that is applied, forward or inverse), and so
        are the smearing and residual classes.
        """
        X = self.sub.gather_links if self.sub is not None else (lambda V: V)
        term = self.flow_term
        if not self.flow_warm_start:
            term.refresh(X(U), self.flow_generator)
            S0 = term._refresh_action
            S1 = term.action(X(U_new))
            return (S1 - S0).to(torch.float64)
        xi = self._refresh_with_draw(term, X(U))
        S0 = term._refresh_action
        S1 = self._warm_action(term, X(U_new), xi)
        return (S1 - S0).to(torch.float64)

    def _refresh_with_draw(self, term, V):
        """`term.refresh(V, flow_generator)` unchanged (the same draws and stream), returning its Gaussian
        xi: the vector the refresh hands to `operator(V).apply_dagger` (chi = D_hat(V)^dag xi). The
        operator is the one the refresh builds (cached per links tensor); its apply_dagger is wrapped for
        this call only. Raises unless exactly one such call was seen and |xi|^2 is the refresh action."""
        op = term.operator(V)
        seen = []
        apply_dagger = op.apply_dagger

        def record(x):
            seen.append(x)
            return apply_dagger(x)

        op.apply_dagger = record
        try:
            term.refresh(V, self.flow_generator)
        finally:
            del op.apply_dagger
        if len(seen) != 1 or term.operator(V) is not op:
            raise RuntimeError(f"flow_warm_start: the refresh of {type(term).__name__} did not draw through "
                               f"operator(V).apply_dagger once ({len(seen)} calls)")
        xi = seen[0]
        norm = (xi.conj() * xi).real.reshape(xi.shape[0], -1).sum(1)
        if not torch.equal(norm, term._refresh_action):
            raise RuntimeError("flow_warm_start: the recorded draw is not the one of the refresh action")
        return xi

    def _warm_action(self, term, V, xi):
        """S_Lambda(V, chi) = |Y|^2, Y = D_hat(V)^-dag chi by CG on D D^dag Y = D chi from x0 = xi (`flow_pf`):
        the term's solve with its right-hand side, guess and operator swapped for this call and restored."""
        term.stats["action_calls"] += 1
        op = term.operator(V)
        saved = (term._phi_h, term._X_h, term.reuse_guess)
        term._phi_h, term._X_h, term.reuse_guess = op.apply(term._phi_h), xi, True
        try:
            Y = term._solve_as("action", _AdjointNormal(op), term.action_tol)
        finally:
            term._phi_h, term._X_h, term.reuse_guess = saved
        return (Y.conj() * Y).real.reshape(Y.shape[0], -1).sum(1)

    def describe_flow(self):
        out = {"moved_links": int(self.moved_links.sum()), "flow_tol": self.flow_tol, "flow_at_k1": self.flow_at_k1,
               "flow_seed": self._flow_seed, "stream": STREAM_FLOW, "flow_cg_kernel": self.flow_cg_kernel,
               "flow_warm_start": self.flow_warm_start,
               "flow_gauge_plaquettes": None if self.flow_plaquettes is None else self.flow_plaquettes.n_plaquettes}
        if hasattr(self.flow, "describe"):
            out["flow"] = self.flow.describe()
        return out
