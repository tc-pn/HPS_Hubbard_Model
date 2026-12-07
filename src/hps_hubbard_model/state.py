import warnings
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from hps_hubbard_model.physical_params import Parameters


@dataclass
class State(Protocol):
    """State of the system represented by density matrices for spin up and spin down particles."""

    rho_up: np.ndarray
    rho_down: np.ndarray

    @classmethod
    def initialize_state(cls, params: Parameters):
        pass

    def update_state(self, new_state: State) -> None:
        """Update the state of the system with a new state.

        Args:
            new_state (State): The new state to update to.
        """
        self.rho_up = new_state.rho_up
        self.rho_down = new_state.rho_down


@dataclass
class SchrodingerState:
    """State of the system represented by a wavefunction in the Schrodinger picture."""

    psi: np.ndarray

    @classmethod
    def initialize_state(cls, params: Parameters, psi: np.ndarray) -> SchrodingerState:
        """Initialize the state of the system with a wavefunction.

        Args:
            params (Parameters): The parameters of the system.
            psi (np.ndarray): The wavefunction.
        """
        # Initialize the wavefunction as a normalized random complex vector
        psi = psi.astype(np.complex128)

        if not np.isclose(np.linalg.norm(psi), 1):
            psi /= np.linalg.norm(psi)

        init_state = SchrodingerState(psi=psi)

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            validate_state(init_state, params)
        return init_state

    def update_state(self, new_psi: np.ndarray) -> None:
        """Update the state of the system with a new state.

        Args:
            new_psi (np.ndarray): The new wavefunction to update to.
        """
        self.psi = new_psi


@dataclass
class MeanFieldState:
    """State of the system represented by density matrices for spin up and spin down particles in the Mean-Field approximtion.
    In that case the system is represented by Slater determinants."""

    rho_up: np.ndarray
    rho_down: np.ndarray

    @classmethod
    def initialize_state(
        cls,
        params: Parameters,
        occupation_numbers_up: np.ndarray,
        occupation_numbers_down: np.ndarray,
    ) -> MeanFieldState:
        """Initialize the state of the system with density matrices for spin up and spin down particles.

        Args:
            params (Parameters): The parameters of the system.
            occupation_numbers_up (np.ndarray): The occupation numbers for spin up particles.
            occupation_numbers_down (np.ndarray): The occupation numbers for spin down particles."""

        if occupation_numbers_up.shape != (
            params.M,
        ) or occupation_numbers_down.shape != (params.M,):
            raise ValueError(
                "Occupation numbers must be 1D arrays of length equal to the number of lattice sites."
            )

        # Create density matrices from occupation numbers at initial time
        rho_up = np.diag(v=occupation_numbers_up, dtype=np.complex128, k=0)
        rho_down = np.diag(v=occupation_numbers_down, dtype=np.complex128, k=0)

        init_state = MeanFieldState(rho_up=rho_up, rho_down=rho_down)

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            validate_state(init_state, params)
        return init_state


@dataclass
class Trajectory:
    """Trajectory is followed by pre-allocated numpy arrays."""

    times: np.ndarray
    states: np.ndarray

    def update_trajectory(self, time_index: int, state: State, t: float) -> None:
        """Update the trajectory with the current state at a given time index.

        Args:
            time_index (int): The index of the current time step.
            state (State): The current state of the system.
            t (float): The current time.
        """
        self.states[time_index] = state
        self.times[time_index] = t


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
