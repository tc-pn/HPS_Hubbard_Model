from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from hubbard.basis.fock_basis import FockBasis
from hubbard.physical_params import Parameters

if TYPE_CHECKING:
    from hubbard.state.state import State


@dataclass
class Trajectory:
    times: list[float] = field(default_factory=list)
    states: list[np.ndarray] = field(default_factory=list)

    def __repr__(self) -> str:
        return f"Trajectory(t=[{self.times[0]},{self.times[-1]}], n_steps={len(self.times)}, last_state={self.states[-1]})"

    def update_trajectory(self, state: State, t: float) -> None:
        self.states.append(state.state.copy())
        self.times.append(t)

    @classmethod
    def initialize_trajectory(cls, state: State) -> Trajectory:
        times = [0.0]
        states = [state.state.copy()]
        return cls(times=times, states=states)


def calculate_occupation_number(
    state: np.ndarray, params: Parameters, basis: FockBasis
) -> tuple[np.ndarray]:
    proba = np.abs(state.state) ** 2
    occupations_up = np.zeros(params.M)
    occupations_down = np.zeros(params.M)

    for k, (up, down) in enumerate(basis.configurations):
        occupations_up += proba[k] * np.array([(up >> i) & 1 for i in range(M)])

    occupations_down += proba[k] * np.array([(down >> i) & 1 for i in range(M)])
    return (occupations_up, occupations_down)
