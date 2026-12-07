import warnings

import numpy as np

from hps_hubbard_model.physical_params import Parameters
from hps_hubbard_model.state import MeanFieldState, SchrodingerState


def validate_state_schrodinger(state: SchrodingerState, params: Parameters) -> None:
    """Validate the state of the system.

    Args:
        state (SchrodingerState): The state to validate.
        params (Parameters): The parameters of the system.

    Raises:
        ValueError: If the state is invalid. Probably should just put a warning, and raise an error when the initial state is invalid.
    """

    # shape check
    if state.psi.shape != (params.M,):
        warnings.warn(f"psi must be a vector of size {params.M}.")

    # normalization check
    if not np.isclose(np.linalg.norm(state.psi), 1):
        warnings.warn("psi must be normalized.")


def validate_state_mean_field(state: MeanFieldState, params: Parameters) -> None:
    """Validate the state of the system.

    Args:
        state (State): The state to validate.
        params (Parameters): The parameters of the system.

    Raises:
        ValueError: If the state is invalid. Probably should just put a warning, and raise an error when the initial state is invalid.
    """

    # shape check
    if state.rho_up.shape != (params.M, params.M):
        warnings.warn(f"rho_up must be a square matrix of size {params.M}.")
    if state.rho_down.shape != (params.M, params.M):
        warnings.warn(f"rho_down must be a square matrix of size {params.M}.")

    # hermitian check
    if not np.allclose(state.rho_up, state.rho_up.conj().T):
        warnings.warn("rho_up must be Hermitian.")
    if not np.allclose(state.rho_down, state.rho_down.conj().T):
        warnings.warn("rho_down must be Hermitian.")

    # particle number check
    if not np.isclose(np.trace(state.rho_up).real, params.Nup):
        warnings.warn(f"Trace of rho_up must equal Nup ({params.Nup}).")
    if not np.isclose(np.trace(state.rho_down).real, params.Ndown):
        warnings.warn(f"Trace of rho_down must equal Ndown ({params.Ndown}).")
