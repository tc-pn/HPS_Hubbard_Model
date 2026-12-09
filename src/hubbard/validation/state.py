import warnings
from typing import TYPE_CHECKING

import numpy as np
from scipy.special import binom

if TYPE_CHECKING:
    from hubbard.physical_params import Parameters
    from hubbard.state.state import MeanFieldState, SchrodingerState


def validate_parameters(params: Parameters) -> None:
    """Validate the parameters of the system.

    Args:
        params (Parameters): The parameters to validate.

    Raises:
        ValueError: If the parameters are invalid.
    """
    if params.M <= 0:
        raise ValueError("Number of lattice sites must be positive.")
    if params.Nup < 0 or params.Ndown < 0:
        raise ValueError("Number of particles must be non-negative.")
    if params.Nup > params.M or params.Ndown > params.M:
        raise ValueError(
            "Number of particles of a given spin cannot exceed number of lattice sites."
        )
    if params.Nup + params.Ndown > 2 * params.M:
        raise ValueError(
            "Total particle number exceeds twice the number of lattice sites."
        )


def validate_state_schrodinger(state: SchrodingerState, params: Parameters) -> None:
    """Validate the state of the system.

    Args:
        state (SchrodingerState): The state to validate.
        params (Parameters): The parameters of the system.

    Raises:
        ValueError: If the state is invalid. Probably should just put a warning, and raise an error when the initial state is invalid.
    """

    # shape check
    hilbert_dim = binom(params.M, params.Nup) * binom(params.M, params.Ndown)
    if state.state.shape != hilbert_dim:
        warnings.warn(f"psi is not of size {hilbert_dim}")

    # normalization check
    if not np.isclose(np.linalg.norm(state.state), 1):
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
