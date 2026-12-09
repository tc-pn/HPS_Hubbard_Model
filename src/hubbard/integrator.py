from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from scipy.sparse import csr_array

    from hubbard.physical_params import Parameters

import numpy as np

from hubbard.state.state import State
from hubbard.trajectory.trajectory import Trajectory
from hubbard.validation.state import validate_state_schrodinger


class Stepper(Protocol):
    """Protocol for a stepper that performs a single time step in the simulation."""

    def __call__(
        self, state: State, hamiltonian: csr_array[np.complex128], dt: float
    ) -> State:
        """Perform a single time step in the simulation."""
        ...


def make_one_step(
    state: State,
    hamiltonian: csr_array[np.complex128],
    dt: float,
    params: Parameters,
    method: Stepper,
) -> State:
    """Perform a single time step in the simulation."""

    # Perform a single step using the provided method
    state = method(state, hamiltonian, dt)
    validate_state_schrodinger(state=state, params=params)
    return state


def integrate(
    initial_state: State,
    hamiltonian: csr_array[np.complex128],
    dt: float,
    num_steps: int,
    params: Parameters,
    method: Stepper,
) -> Trajectory:
    """Integrate the system over time using the specified method.

    Args:
        initial_state (State): The initial state of the system.
        hamiltonian (np.ndarray): Hamiltonian matrix of the system.
        dt (float):  time step .
        num_steps (int):  number of steps to perform.
        method (Stepper):  method to used for time stepping.

    Returns:
        Trajectory: The trajectory of the system over time.
    """
    state = initial_state
    # Initialize the trajectory
    trajectory = Trajectory.initialize_trajectory(state=state)

    # Time integration
    for step in range(1, num_steps + 1):
        state = make_one_step(
            state=state, hamiltonian=hamiltonian, dt=dt, method=method, params=params
        )
        trajectory.update_trajectory(time_index=step, state=state, t=step * dt)

    return trajectory
