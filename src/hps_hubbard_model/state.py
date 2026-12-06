import warnings
from dataclasses import dataclass

import numpy as np

from hps_hubbard_model.physical_model import Parameters


@dataclass
class State:
    """State of the system represented by density matrices for spin up and spin down particles."""

    rho_up: np.ndarray
    rho_down: np.ndarray

    # def __post_init__(self, params: Parameters):
    #    with warnings.catch_warnings():
    #        warnings.simplefilter("error", RuntimeWarning)
    #        validate_state(self, params)


@dataclass
class Trajectory:
    """Trajectory is followed by pre-allocated numpy arrays."""

    times: np.ndarray
    rho_up: np.ndarray
    rho_down: np.ndarray


def validate_state(state: State, params: Parameters) -> None:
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
