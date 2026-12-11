"""The pure-gauge flow-field (CNF / Path Gradient) machinery used by the fermion package.

Same role as `_gauge.py` (the single point of contact with the pure-gauge modules), for the PG
training of `pg.py`: the fields, the pure-gauge loss, the ladder action, the portable checkpoint
and the distributed replica exchange are imported from here, never modified. Kept apart from
`_gauge.py` only to avoid an edit collision; the two may be merged.
"""

from neoqcd.cnf import (  # noqa: F401
    CloverChairLinkDrift,
    apply_velocity,
    coeff_to_matrix,
    integrate_flow,
    lie_tangent,
    path_gradient_loss,
    path_gradient_residual,
    path_gradient_xi,
)
from neoqcd.cnf_io import (  # noqa: F401
    DEFECT_PATCH_ARCHITECTURES,
    build_cnf,
    defect_patch_buffer,
    load_cnf_checkpoint,
    save_cnf_checkpoint,
)
from neoqcd.cnf_training import DefectLocalAction, RungWeights, ladder_action  # noqa: F401
from neoqcd.distributedPT import ParallelTempering, PTConfig  # noqa: F401
# The NEO-REX flow checkpoint: the wrapper whose state_dict it holds and the unwrapping with its checks
# (`neorex.DefectPatchFlow` loads it as distributedPT.NEOREX.load_flow does).
from neoqcd.distributedPT import NEOREXProtocolWrapper  # noqa: F401
from neoqcd.distributedPT import _neorex_checkpoint_state as neorex_checkpoint_state  # noqa: F401
# T_a = lambda_a / 2 (Tr T_a T_b = delta_ab / 2): the basis of the field coefficients, used by the
# contracted loss as in `cnf.path_gradient_loss` (a private name of smearing.py, re-exported here only).
from neoqcd.smearing import _su3_generators as su3_generators  # noqa: F401
