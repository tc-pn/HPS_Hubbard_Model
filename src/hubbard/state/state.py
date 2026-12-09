import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from typing import Any

    from hubbard.physical_params import Parameters

from hubbard.validation.state import (
    validate_state_mean_field,
    validate_state_schrodinger,
)


@dataclass
class State(Protocol):
    """State of the system represented by density matrices for spin up and spin down particles."""

    state: Any

    def __repr__(self) -> str:
        return super().__repr__()

    @classmethod
    def initialize_state(cls, params: Parameters, init_state: Any):
        pass

    def update_state(self, new_state: State) -> None:
        pass


@dataclass
class SchrodingerState:
    """State of the system represented by a wavefunction in the Schrodinger picture."""

    state: NDArray[np.complex128]

    def __repr__(self) -> str:
        return f"SchrodingerState(psi={self.state})"

    @classmethod
    def initialize_state(
        cls, params: Parameters, state: NDArray[np.complex128]
    ) -> SchrodingerState:
        """Initialize the state of the system with a wavefunction.

        Args:
            params (Parameters): The parameters of the system.
            state (np.ndarray): The wavefunction.
        """
        # Initialize the wavefunction as a normalized random complex vector

        if not np.isclose(np.linalg.norm(state), 1):
            state /= np.linalg.norm(state)

        init_state = SchrodingerState(state=state)

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            validate_state_schrodinger(init_state, params)
        return init_state

    def update_state(self, new_state: NDArray[np.complex128]) -> None:
        """Update the state of the system with a new state.

        Args:
            new_state (np.ndarray): The new wavefunction to update to.
        """
        self.state = new_state


@dataclass
class MeanFieldState:
    """State of the system represented by density matrices for spin up and spin down particles in the Mean-Field approximtion.
    In that case the system is represented by Slater determinants."""

    rho_up: NDArray[np.complex128]
    rho_down: NDArray[np.complex128]

    def __repr__(self) -> str:
        return f"MeanFieldState(rho_up={self.rho_up}, rho_down={self.rho_down})"

    @classmethod
    def initialize_state(
        cls, params: Parameters, state: tuple[np.ndarray, np.ndarray]
    ) -> MeanFieldState:

        occupation_numbers_up = next(iter(state))
        occupation_numbers_down = state[-1]

        cond_up = occupation_numbers_up.shape != (params.M,)
        cond_down = occupation_numbers_down.shape != (params.M,)

        if cond_up or cond_down:
            raise ValueError(
                "Occupation numbers must be 1D arrays of length equal to the number of lattice sites."
            )

        # Create density matrices from occupation numbers at initial time
        rho_up = np.diag(v=occupation_numbers_up, k=0).astype(np.complex128)
        rho_down = np.diag(v=occupation_numbers_down, k=0).astype(np.complex128)

        init_state = MeanFieldState(rho_up=rho_up, rho_down=rho_down)

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            validate_state_mean_field(init_state, params)
        return init_state


@dataclass
class Trajectory:
    times: list[float] = field(default_factory=list)
    states: list[np.ndarray] = field(default_factory=list)

    def update_trajectory(self, time_index: int, state: State, t: float) -> None:
        self.states[time_index] = state.state.copy()
        self.times[time_index] = t

    @classmethod
    def initialize_trajectory(cls, state: State) -> Trajectory:
        times = [0.0]
        states = [state.state.copy()]
        return cls(times=times, states=states)
