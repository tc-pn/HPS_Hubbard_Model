from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

import numpy as np

if TYPE_CHECKING:
    from hubbard.state.state import State


@dataclass
class Trajectory(Protocol):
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
