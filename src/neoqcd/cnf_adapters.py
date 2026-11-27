"""Continuous drift fields induced by the existing SU(3) SNF layers."""

import functools

import torch
from torch import nn

import neoqcd.sun_utils as sun
from neoqcd.smearing import (
    ResidualNormalizingFlows,
    Smearing,
    _su3_generators,
    generate_Q,
    generate_omega,
)
from neoqcd.nn import HyperTimeScalar, time_embedding
from neoqcd.cnf import diagonal_derivative, direction_groups


def _matrix_to_coordinates(matrix, generators):
    return 2.0 * torch.einsum("...ij,aji->...a", matrix, generators).real


class ExistingDrift(nn.Module):
    """The infinitesimal SU(3) generator of an existing smearing layer.

    The layer is interpreted per unit change of its protocol parameter. Its
    finite SNF update is recovered by integrating this field, not by applying
    the original discrete update.
    """

    def __init__(self, architecture, flow_pars, rho_init=1e-3):
        super().__init__()
        self.architecture = str(architecture).lower()
        self.D = int(flow_pars.D)
        if int(flow_pars.N) != 3:
            raise ValueError("ExistingDrift supports SU(3) only")
        if int(getattr(flow_pars, "rho_shape_type", 0)) == 3:
            raise ValueError("ExistingDrift requires full-lattice fields, not cropped defect layers")
        self.use_rho_functional = bool(getattr(flow_pars, "use_rho_functional", False))
        if bool(getattr(flow_pars, "use_nn", False)):
            raise ValueError(
                "use_nn is the legacy 4D-only smearing path; its fixed-time CNN cannot accept "
                "the per-rung protocol parameter used by the continuous field"
            )
        if self.use_rho_functional and self.architecture != "smearing":
            raise ValueError("rho_functional is available only with the smearing architecture")

        # Keep constant generators out of registered buffers for NCCL DDP.
        self.generators = _su3_generators(dtype=torch.cdouble, device=torch.device("cpu"))
        self.steps = int(getattr(flow_pars, "smearing_steps_per_layer", 1))
        self.mask_mod = 2

        if self.architecture in {"smearing", "hyper-smearing"}:
            is_hyper = self.architecture == "hyper-smearing"
            if bool(getattr(flow_pars, "use_hyper_smearing", False)) != is_hyper:
                raise ValueError(f"FlowPars use_hyper_smearing must match {self.architecture!r}")
            self.smearing = Smearing(flow_pars, time=1.0)
            if is_hyper:
                self.rho = None
            elif self.use_rho_functional:
                if int(flow_pars.nstep) < 1:
                    raise ValueError("rho_functional requires at least one protocol step")
                self.rho = None
                self.rho_functional = HyperTimeScalar(
                    time_embedding(flow_pars.F, T=2.0, device=flow_pars.device),
                    flow_pars.rho_shape,
                    flow_pars.nstep,
                    flow_pars.scale_fac,
                    hidden_dim=flow_pars.hidden_time_mlp,
                    device=flow_pars.device,
                )
                # The same Linear modules are registered both directly and inside time_mlp;
                # functional_call's frozen parameter swap mis-restores these aliases per rung.
                del self.rho_functional.fc1
                del self.rho_functional.fc2
            else:
                self.rho = nn.Parameter(
                    torch.full(flow_pars.rho_shape, float(rho_init), dtype=torch.float64,
                               device=flow_pars.device)
                )
        elif self.architecture in {"residual", "hyper-residual"}:
            parameterization = "static" if self.architecture == "residual" else "hyper"
            if str(getattr(flow_pars, "residual_parameterization", "hyper")).lower() != parameterization:
                raise ValueError(
                    f"FlowPars residual_parameterization must be {parameterization!r} "
                    f"for {self.architecture!r}"
                )
            self.residual = ResidualNormalizingFlows(flow_pars, time=1.0)
            self.mask_mod = self.residual.mask_mod
        else:
            raise ValueError(
                "architecture must be one of smearing, hyper-smearing, residual, hyper-residual"
            )

    def _masks(self, cfgs):
        lattice = tuple(int(n) for n in cfgs.shape[2:-2])
        if len(lattice) != self.D:
            raise ValueError(f"configuration has {len(lattice)} lattice axes, expected {self.D}")
        if any(n % self.mask_mod for n in lattice):
            raise ValueError(
                f"all periodic lattice extents must be divisible by mask_mod={self.mask_mod}"
            )
        coords = torch.meshgrid(
            *(torch.arange(n, device=cfgs.device) for n in lattice), indexing="ij"
        )
        colors = sum(coords)
        return [(color, colors.remainder(self.mask_mod) == color)
                for color in range(self.mask_mod)]

    def _smearing_rho(self, t, cfgs):
        if self.use_rho_functional:
            t = torch.as_tensor(t, dtype=cfgs.real.dtype, device=cfgs.device).reshape(-1)
            if t.numel() == 1:
                return self.rho_functional(t[0]).abs() * self.rho_functional.nstep
            if t.numel() != cfgs.shape[0]:
                raise ValueError(f"t has {t.numel()} values, expected 1 or {cfgs.shape[0]}")
            return torch.vmap(self.rho_functional)(t).abs() * self.rho_functional.nstep
        if self.rho is not None:
            return self.rho.abs()
        t = torch.as_tensor(t, dtype=torch.float64, device=cfgs.device).reshape(-1)
        if t.numel() == 1:
            t = t[0]
        return self.smearing.hyper_smearing(beta=t, delta_beta=torch.ones_like(t))

    def _rho_step(self, rho, step, mu, color, batch_size):
        channel = 2 * mu + (color % 2)
        if rho.dim() == len(self.smearing.rho_shape) + 1:
            return rho[:, step, channel]
        return rho[step, channel]

    def _smearing_generator(self, cfgs, t, mu, color, rho):
        q = cfgs.new_zeros(cfgs.shape[0], *cfgs.shape[2:-2], 3, 3)
        # Every configured substep contributes its instantaneous generator at
        # the same configuration, as required for a vector field.
        for step in range(self.steps):
            rho_step = self._rho_step(rho, step, mu, color, cfgs.shape[0])
            staples = self.smearing.stout_staples(cfgs, mu, rho_step)
            q = q + generate_Q(generate_omega(staples, cfgs[:, mu]), 3)
        return q

    def _residual_generator(self, cfgs, t, mu, color, sites, lin_all, quad_all, eta_all=None):
        residual = self.residual
        bs = int(cfgs.shape[0])
        q = cfgs.new_zeros(bs, *cfgs.shape[2:-2], 3, 3)
        mask = torch.zeros((1, self.D, *sites.shape, 1, 1), dtype=cfgs.real.dtype,
                           device=cfgs.device)
        mask[:, mu] = sites.to(dtype=cfgs.real.dtype).view(1, *sites.shape, 1, 1)
        unit = torch.ones(bs, dtype=cfgs.real.dtype, device=cfgs.device)
        for step in range(self.steps):
            _, C = residual.staple_sum(cfgs, mu, lin_all[:, step], quad_all[:, step], unit, step, mask, eta_all)
            q = q + generate_Q(generate_omega(C, cfgs[:, mu]), 3)
        return q

    def _residual_coefficients(self, cfgs, t):
        t = torch.as_tensor(t, dtype=torch.float64, device=cfgs.device).reshape(-1)
        if t.numel() == 1:
            t = t.expand(cfgs.shape[0])
        elif t.numel() != cfgs.shape[0]:
            raise ValueError(f"t has {t.numel()} values, expected 1 or {cfgs.shape[0]}")
        delta = torch.ones_like(t)
        lin, quad, _, eta = self.residual._coefficients(
            t, delta, cfgs.shape[0], cfgs.real.dtype, cfgs.device, with_eta=True
        )
        return lin, quad, eta

    def _generator(self, cfgs, t, mu, color, sites, rho, residual_coeffs):
        if self.architecture in {"smearing", "hyper-smearing"}:
            return self._smearing_generator(cfgs, t, mu, color, rho)
        return self._residual_generator(cfgs, t, mu, color, sites, *residual_coeffs)

    def _validate(self, cfgs):
        if not torch.is_tensor(cfgs) or not torch.is_complex(cfgs) or cfgs.shape[-2:] != (3, 3):
            raise ValueError("cfgs must be a complex SU(3) link tensor ending in (3, 3)")
        if cfgs.dim() != self.D + 4 or cfgs.shape[1] != self.D:
            raise ValueError(f"cfgs must have shape (B, {self.D}, *lattice, 3, 3)")

    def _class_generator(self, cfgs, t, mu, color):
        """Coordinates of the generator of the links of one class, and the class sites."""
        sites = self._masks(cfgs)[color][1]
        rho = self._smearing_rho(t, cfgs) if self.architecture in {"smearing", "hyper-smearing"} else None
        residual_coeffs = self._residual_coefficients(cfgs, t) if self.architecture in {
            "residual", "hyper-residual"
        } else None
        generators = self.generators.to(device=cfgs.device, dtype=cfgs.dtype)
        active = sites.to(dtype=cfgs.real.dtype).unsqueeze(0)
        q_fn = lambda u: _matrix_to_coordinates(
            self._generator(u, t, mu, color, sites, rho, residual_coeffs), generators
        ) * active.unsqueeze(-1)
        return q_fn, active

    def _divergence_term(self, cfgs, t, mu, color, directions):
        # A class never enters its own generator, so perturbing it at once leaves the diagonal.
        q_fn, active = self._class_generator(cfgs, t, mu, color)
        generators = self.generators.to(device=cfgs.device, dtype=cfgs.dtype)
        tangents = []
        for a in directions:
            tangent = torch.zeros_like(cfgs)
            tangent[:, mu] = 1j * torch.einsum("ij,b...jk->b...ik", generators[a], cfgs[:, mu]) * active.unsqueeze(-1).unsqueeze(-1)
            tangents.append(tangent)
        return diagonal_derivative(q_fn, cfgs, tangents, directions).flatten(1).sum(1)

    def divergence_terms(self, t, directions_per_term=1):
        """Callables cfgs -> (B,) summing to the divergence: one per link class and direction group."""
        return [
            functools.partial(self._divergence_term, t=t, mu=mu, color=color, directions=group)
            for mu in range(self.D) for color in range(self.mask_mod) for group in direction_groups(directions_per_term)
        ]

    def _field(self, cfgs, t, *, divergence):
        self._validate(cfgs)
        coeffs = cfgs.real.new_zeros((*cfgs.shape[:-2], 8))
        for mu in range(self.D):
            for color in range(self.mask_mod):
                q_fn, _ = self._class_generator(cfgs, t, mu, color)
                coeffs[:, mu] = coeffs[:, mu] + q_fn(cfgs)
        if not divergence:
            return coeffs, None
        return coeffs, sum(term(cfgs) for term in self.divergence_terms(t))

    def drift(self, cfgs, t):
        """Return Lie-algebra coordinates with shape ``cfgs.shape[:-2] + (8,)``."""
        return self._field(cfgs, t, divergence=False)[0]

    def forward(self, cfgs, t):
        """Return ``(F, div F)`` for the Haar-measure Lie-algebra field."""
        return self._field(cfgs, t, divergence=True)


class DefectHyperSmearingDrift(nn.Module):
    """The infinitesimal generator of the NEO-REX defect coupling layer.

    The hyper-smearing generator acts on the links the discrete DefectCouplingLayer
    smears in its cropped patch; every other link has zero velocity. rho is evaluated
    with unit delta, so the field is a velocity per unit boundary coupling.
    """

    def __init__(self, flow_pars):
        super().__init__()
        if int(flow_pars.N) != 3 or int(flow_pars.D) != 4:
            raise ValueError("DefectHyperSmearingDrift supports SU(3) in D=4")
        if int(flow_pars.rho_shape_type) != 3 or not flow_pars.use_hyper_smearing:
            raise ValueError("DefectHyperSmearingDrift requires rho_shape_type=3 hyper-smearing")
        if not flow_pars.hyper_scale_by_delta or flow_pars.hyper_normalize_by_nstep:
            raise ValueError(
                "a velocity per unit parameter requires hyper_scale_by_delta=True "
                "and hyper_normalize_by_nstep=False"
            )
        if flow_pars.defect is None or not flow_pars.small_mask or not flow_pars.smeared_defect_mask:
            raise ValueError("DefectHyperSmearingDrift requires the defect patch masks")
        self.D = 4
        self.defect = flow_pars.defect
        self.buffer = int(getattr(flow_pars, "patch_buffer", 2))
        self.steps = int(flow_pars.smearing_steps_per_layer)
        self.smearing = Smearing(flow_pars, time=1.0)
        # Plain attributes: the link-selection cache is keyed on these exact tensors.
        self.small_mask = flow_pars.small_mask[-1]
        self.smeared_defect_mask = flow_pars.smeared_defect_mask[-1]
        self.generators = _su3_generators(dtype=torch.cdouble, device=torch.device("cpu"))

    def _rho(self, t, cfgs):
        t = torch.as_tensor(t, dtype=torch.float64, device=cfgs.device).reshape(-1)
        hyper = self.smearing.hyper_smearing
        if t.numel() == 1:
            return hyper(beta=t[0], delta_beta=1.0), False
        if t.numel() != cfgs.shape[0]:
            raise ValueError(f"t has {t.numel()} values, expected 1 or {cfgs.shape[0]}")
        return hyper(beta=t, delta_beta=torch.ones_like(t)), True

    def _validate(self, cfgs):
        if not torch.is_tensor(cfgs) or not torch.is_complex(cfgs) or cfgs.shape[-2:] != (3, 3):
            raise ValueError("cfgs must be a complex SU(3) link tensor ending in (3, 3)")
        if cfgs.dim() != self.D + 4 or cfgs.shape[1] != self.D:
            raise ValueError(f"cfgs must have shape (B, {self.D}, *lattice, 3, 3)")

    def _class_generator(self, cfgs, t, m):
        """Patch links, their flat indices in class m, and its generator coordinates as a function."""
        rho, batched = self._rho(t, cfgs)
        rho = rho.to(device=cfgs.device, dtype=cfgs.real.dtype)
        links = self.smearing._links_for_smearing_mask(self.small_mask, self.smeared_defect_mask)
        small = self.defect.cut_defect(cfgs, buffer=self.buffer)
        cfg_shape = tuple(small.shape)
        generators = self.generators.to(device=cfgs.device, dtype=cfgs.dtype)
        index = links.links[m]

        def q_fn(value):
            U = value.index_select(1, index)
            q = 0
            # Every substep contributes its instantaneous generator at the same configuration.
            for step in range(self.steps):
                rho_step = rho[:, step, m] if batched else rho[step, m]
                C = self.smearing._selected_stout_staples(value, cfg_shape, links, m, rho_step)
                q = q + generate_Q(generate_omega(C, U), 3)
            return _matrix_to_coordinates(q, generators)

        return sun.flat_links(small, self.D), index, q_fn, cfg_shape

    def _divergence_term(self, cfgs, t, m, directions):
        # Staples of a parity class never contain its own links, so perturbing the
        # whole class at once leaves only the diagonal derivatives.
        flat, index, q_fn, _ = self._class_generator(cfgs, t, m)
        if index.numel() == 0:
            return cfgs.real.new_zeros(cfgs.shape[0])
        generators = self.generators.to(device=cfgs.device, dtype=cfgs.dtype)
        links = flat.index_select(1, index)
        tangents = [torch.zeros_like(flat).index_copy(1, index, sun.SUN_mul(1j * generators[a], links)) for a in directions]
        return diagonal_derivative(q_fn, flat, tangents, directions).sum(1)

    def divergence_terms(self, t, directions_per_term=1):
        """Callables cfgs -> (B,) summing to the divergence: one per parity class and direction group."""
        return [functools.partial(self._divergence_term, t=t, m=m, directions=group)
                for m in range(2 * self.D) for group in direction_groups(directions_per_term)]

    def _field(self, cfgs, t, *, divergence):
        self._validate(cfgs)
        coeffs = None
        for m in range(2 * self.D):
            flat, index, q_fn, cfg_shape = self._class_generator(cfgs, t, m)
            if coeffs is None:
                coeffs = cfgs.real.new_zeros((*flat.shape[:2], 8))
            if index.numel():
                coeffs = coeffs.index_copy(1, index, q_fn(flat))
        coeffs = coeffs.reshape(*cfg_shape[:-2], 8)
        full = cfgs.real.new_zeros((*cfgs.shape[:-2], 8))
        F = self.defect.embedding(coeffs, full, buffer=self.buffer)
        if not divergence:
            return F, None
        return F, sum(term(cfgs) for term in self.divergence_terms(t))

    def drift(self, cfgs, t):
        """Return Lie-algebra coordinates with shape ``cfgs.shape[:-2] + (8,)``."""
        return self._field(cfgs, t, divergence=False)[0]

    def forward(self, cfgs, t):
        """Return ``(F, div F)`` for the Haar-measure Lie-algebra field."""
        return self._field(cfgs, t, divergence=True)


class DefectResidualDrift(nn.Module):
    """The infinitesimal generator of the residual layer on the defect patch.

    The residual generator (staples, optional frozen-link convolutions, quadratic loop
    features) acts on the links the finite layer transforms in its cropped patch; every
    other link has zero velocity. Coefficients are evaluated with unit delta, so the field
    is a velocity per unit boundary coupling.

    Compact evaluation: for each link class (direction mu, colour) the staples are gathered at
    the class's links only, with the frozen-link convolution (residual_n_pt = 1) evaluated on the
    links they read, from tables of link ids fixed per patch (ResidualNormalizingFlows._selected_staples,
    the finite layer's path; the coefficients of the staples' classes gathered per link). The staples
    of a class never contain its links (the convolution sees them as zero), so the generator of a link
    depends on the link itself only through U in the loops and in Om = C U^dagger: the divergence term
    of a class is a forward derivative with respect to the class's links alone, with tangents of their
    size. Same field and divergence as the evaluation on the whole patch (test/test_cnf_adapters.py),
    with work and memory proportional to the transformed links.
    """

    def __init__(self, flow_pars):
        super().__init__()
        if int(flow_pars.N) != 3 or int(flow_pars.D) != 4:
            raise ValueError("DefectResidualDrift supports SU(3) in D=4")
        if str(flow_pars.residual_parameterization) != "hyper":
            raise ValueError("DefectResidualDrift requires the hyper residual parameterization")
        if flow_pars.defect is None or not flow_pars.small_mask or not flow_pars.smeared_defect_mask:
            raise ValueError("DefectResidualDrift requires the defect patch masks")
        if int(getattr(flow_pars, "residual_n_pt", 0)) > 1:
            raise ValueError("DefectResidualDrift supports residual_n_pt = 0 or 1")
        self.D = 4
        self.defect = flow_pars.defect
        self.residual = ResidualNormalizingFlows(flow_pars, time=1.0)
        self.buffer = self.residual.patch_buffer
        # Plain attributes: fixed masks of the patch, not state.
        self.small_mask = flow_pars.small_mask[-1]
        self.smeared_defect_mask = flow_pars.smeared_defect_mask[-1]
        self.generators = _su3_generators(dtype=torch.cdouble, device=torch.device("cpu"))

    def _validate(self, cfgs):
        if not torch.is_tensor(cfgs) or not torch.is_complex(cfgs) or cfgs.shape[-2:] != (3, 3):
            raise ValueError("cfgs must be a complex SU(3) link tensor ending in (3, 3)")
        if cfgs.dim() != self.D + 4 or cfgs.shape[1] != self.D:
            raise ValueError(f"cfgs must have shape (B, {self.D}, *lattice, 3, 3)")

    def _plan(self, small, mu, color):
        """Index tables of class (mu, colour) on the patch of `small`, fixed per patch shape and device."""
        lattice = tuple(small.shape[2:2 + self.D])
        key = (lattice, int(mu), int(color), str(small.device))
        cache = self.__dict__.setdefault("_plans", {})
        if key in cache:
            return cache[key]
        from neoqcd.fused_residual import link_tables
        residual = self.residual
        V = 1
        for size in lattice:
            V *= int(size)
        mask = residual._runtime_mask(self.small_mask, small, periodic=False)
        dmask = self.smeared_defect_mask.to(device=small.device, dtype=small.real.dtype)
        # As in the finite layer: in class mode the unclassified links are not updated.
        current_mask = residual._active_mask(mask[color + mu * residual.mask_mod, :] * dmask)
        sites = torch.nonzero(current_mask[0, mu, ..., 0, 0].flatten()).squeeze(1)
        index = int(mu) * V + sites
        plan = {"index": index, "n": int(sites.numel())}
        if plan["n"]:
            tables = link_tables(lattice, small.device).long()
            final = tables.index_select(0, index)  # (n, 3, 6) ids read by the staples
            if residual.n_pt:
                moving = (current_mask[0, :, ..., 0, 0].flatten() != 0)
                needed = final.flatten().unique()
                conv = tables.index_select(0, needed)  # (n_needed, 3, 6)
                raw = torch.cat((needed, conv.flatten())).unique()
                plan.update(
                    raw_ids=raw,
                    keep=(~moving.index_select(0, raw)).to(small.real.dtype)[:, None, None],
                    self_pos=torch.searchsorted(raw, needed),
                    conv_pos=torch.searchsorted(raw, conv),
                    needed_dir=torch.div(needed, V, rounding_mode="floor"),
                    final_pos=torch.searchsorted(needed, final),
                )
            else:
                raw = final.flatten().unique()
                plan.update(raw_ids=raw, final_pos=torch.searchsorted(raw, final))
            if residual.mode == "class":
                masks = residual.class_staple_masks[:, mu].flatten(2).index_select(
                    2, sites.to(residual.class_staple_masks.device)).to(device=small.device, dtype=torch.float64)
                counts = masks.sum(0)
                if bool(((masks != 0) & (masks != 1)).any()) or bool((counts > 1).any()):
                    raise ValueError("DefectResidualDrift: a staple belongs to more than one class")
                n_classes = int(masks.shape[0])
                cls = torch.where(counts > 0, masks.argmax(0), torch.full_like(counts, n_classes, dtype=torch.long))
                n_feat = residual.n_features
                # class of the staple of each feature (real then imaginary parts), n_classes for none
                plan["feature_class"] = cls.t().repeat(1, n_feat // residual.n_oriented_plaquettes)  # (n, F)
        cache[key] = plan
        return plan

    @staticmethod
    def _staple_pair(L):
        """sun.staples_at on gathered links L (B, n, 6, 3, 3)."""
        upper = sun.SUN_mul(sun.SUN_mul(L[:, :, 0], sun.SUN_dagger(L[:, :, 1])), sun.SUN_dagger(L[:, :, 2]))
        lower = sun.SUN_mul(sun.SUN_mul(sun.SUN_dagger(L[:, :, 3]), sun.SUN_dagger(L[:, :, 4])), L[:, :, 5])
        return upper, lower

    def _staples(self, flat, plan, step, eta_all=None):
        """The oriented staples (B, 6, n, 3, 3) of the class's links, as ResidualNormalizingFlows._selected_staples."""
        raw = flat.index_select(1, plan["raw_ids"])
        if self.residual.n_pt:
            raw = raw * plan["keep"]
            # (needed, 3) static, or (B, needed, 3) per chain (eta_mode hyper)
            eta = self.residual._conv_weights(step, 0, eta_all, flat.dtype, flat.device).index_select(
                -2, plan["needed_dir"])
            update = None
            n_needed = plan["self_pos"].shape[0]
            for nu in range(3):
                L = raw.index_select(1, plan["conv_pos"][:, nu].flatten()).unflatten(1, (n_needed, 6))
                upper, lower = self._staple_pair(L)
                term = eta[..., nu, None, None] * (upper + lower)
                update = term if update is None else update + term
            source = raw.index_select(1, plan["self_pos"]) + sun.SUN_dagger(update)
        else:
            source = raw
        staples = []
        for nu in range(3):
            L = source.index_select(1, plan["final_pos"][:, nu].flatten()).unflatten(1, (plan["n"], 6))
            staples.extend(self._staple_pair(L))
        return torch.stack(staples, dim=1)

    def _site_coefficients(self, lin, quad, plan):
        """Per-link coefficients (B, F, n), (B, F, F, n) of the class's links (class mode), or the shared ones."""
        if "feature_class" not in plan:
            return lin, quad
        fc = plan["feature_class"]  # (n, F)
        f = torch.arange(fc.shape[1], device=fc.device).expand_as(fc)
        lin = torch.cat((lin, lin.new_zeros(lin.shape[0], 1, lin.shape[2])), dim=1)
        quad = torch.cat((quad, quad.new_zeros(quad.shape[0], 1, *quad.shape[2:])), dim=1)
        return lin[:, fc, f].permute(0, 2, 1), quad[:, fc, f].permute(0, 2, 3, 1)

    def _class_terms(self, cfgs, t, mu, color):
        """The patch links (flat), the class plan, and per substep (staples, coefficients) of class (mu, colour)."""
        residual = self.residual
        bs = int(cfgs.shape[0])
        t = torch.as_tensor(t, dtype=torch.float64, device=cfgs.device).reshape(-1)
        if t.numel() == 1:
            t = t.expand(bs)
        elif t.numel() != bs:
            raise ValueError(f"t has {t.numel()} values, expected 1 or {bs}")
        small = self.defect.cut_defect(cfgs, buffer=self.buffer)
        plan = self._plan(small, mu, color)
        flat = sun.flat_links(small, self.D)
        if not plan["n"]:
            return flat, plan, None, None
        unit = torch.ones(bs, dtype=cfgs.real.dtype, device=cfgs.device)
        lin_all, quad_all, _, eta_all = residual._coefficients(t, unit, bs, cfgs.real.dtype, cfgs.device, with_eta=True)
        steps = [(self._staples(flat, plan, step, eta_all),)
                 + self._site_coefficients(lin_all[:, step], quad_all[:, step], plan)
                 for step in range(residual.steps)]
        return flat, plan, steps, unit

    def _generator(self, U, steps, unit):
        """Generator coordinates (B, n, 8) of links U (B, n, 3, 3): every substep contributes its instantaneous
        generator at the same configuration."""
        residual = self.residual
        q = 0
        for staples, lin, quad in steps:
            features = residual._features(staples, U)
            C = residual._staple_sum(staples, residual._feature_weights(features, lin, quad), unit)
            q = q + generate_Q(generate_omega(C, U), 3)
        return _matrix_to_coordinates(q, self.generators.to(device=U.device, dtype=U.dtype))

    def _divergence_term(self, cfgs, t, mu, color, directions):
        flat, plan, steps, unit = self._class_terms(cfgs, t, mu, color)
        if not plan["n"]:
            return cfgs.real.new_zeros(cfgs.shape[0])
        U = flat.index_select(1, plan["index"])
        generators = self.generators.to(device=cfgs.device, dtype=cfgs.dtype)
        tangents = [sun.SUN_mul(1j * generators[a], U) for a in directions]
        return diagonal_derivative(lambda value: self._generator(value, steps, unit), U, tangents, directions).sum(1)

    def divergence_terms(self, t, directions_per_term=1):
        """Callables cfgs -> (B,) summing to the divergence: one per link class and direction group."""
        return [
            functools.partial(self._divergence_term, t=t, mu=mu, color=color, directions=group)
            for mu in range(self.D) for color in range(self.residual.mask_mod)
            for group in direction_groups(directions_per_term)
        ]

    def _field(self, cfgs, t, *, divergence):
        self._validate(cfgs)
        coeffs = None
        for mu in range(self.D):
            for color in range(self.residual.mask_mod):
                flat, plan, steps, unit = self._class_terms(cfgs, t, mu, color)
                if coeffs is None:
                    coeffs = cfgs.real.new_zeros((*flat.shape[:2], 8))
                if plan["n"]:
                    U = flat.index_select(1, plan["index"])
                    coeffs = coeffs.index_copy(1, plan["index"], self._generator(U, steps, unit))
        small_shape = self.defect.cut_defect(cfgs, buffer=self.buffer).shape
        coeffs = coeffs.reshape(*small_shape[:-2], 8)
        full = cfgs.real.new_zeros((*cfgs.shape[:-2], 8))
        F = self.defect.embedding(coeffs, full, buffer=self.buffer)
        if not divergence:
            return F, None
        return F, sum(term(cfgs) for term in self.divergence_terms(t))

    def drift(self, cfgs, t):
        """Return Lie-algebra coordinates with shape ``cfgs.shape[:-2] + (8,)``."""
        return self._field(cfgs, t, divergence=False)[0]

    def forward(self, cfgs, t):
        """Return ``(F, div F)`` for the Haar-measure Lie-algebra field."""
        return self._field(cfgs, t, divergence=True)


def make_existing_drift(architecture, flow_pars, rho_init=1e-3):
    """Build the infinitesimal field associated with an existing SNF architecture."""
    architecture = str(architecture).lower()
    if architecture == "defect-hyper-smearing":
        return DefectHyperSmearingDrift(flow_pars)
    if architecture == "defect-hyper-residual":
        return DefectResidualDrift(flow_pars)
    return ExistingDrift(architecture, flow_pars, rho_init=rho_init)
