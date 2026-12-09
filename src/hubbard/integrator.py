from typing import Protocol

import numpy as np
from numpy.typing import NDArray
from hubbard.physical_params import Parameters
from hubbard.state import State, Trajectory


class Stepper(Protocol):
    """Protocol for a stepper that performs a single time step in the simulation."""

    def __call__(self, state: State, hamiltonian: np.ndarray, dt: float) -> State:
        """Perform a single time step in the simulation."""
        ...


def make_one_step(
    state: State,
    hamiltonian: np.ndarray,
    dt: float,
    method: Stepper,
) -> State:
    """Perform a single time step in the simulation."""

    # Perform a single step using the provided method
    state = method(state, hamiltonian, dt)
    return state


def integrate(
    initial_state: State,
    params: Parameters,
    hamiltonian: NDArray[np.complex128],
    dt: float,
    num_steps: int,
    method: Stepper,
) -> Trajectory:
    """Integrate the system over time using the specified method.

    Args:
        initial_state (State): The initial state of the system.
        params (Parameters): Parameters of the system.
        hamiltonian (np.ndarray): Hamiltonian matrix of the system.
        dt (float):  time step .
        num_steps (int):  number of steps to perform.
        method (Stepper):  method to used for time stepping.

    Returns:
        Trajectory: The trajectory of the system over time.
    """
    # Initialize the trajectory
    trajectory = Trajectory(
        times=np.zeros(num_steps + 1),
        states=np.zeros(
            (num_steps + 1, *initial_state.psi.shape), dtype=np.complex128
        ),  # que faire de ce truc ?
    )
    trajectory.update_trajectory(time_index=0, state=initial_state, t=0.0)

    # Time integration
    state = initial_state
    for step in range(1, num_steps + 1):
        state = make_one_step(state, hamiltonian, dt, method)
        trajectory.update_trajectory(time_index=step, state=state, t=step * dt)

    return trajectory
