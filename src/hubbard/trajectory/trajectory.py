from dataclasses import dataclass, field
from typing import TYPE_CHECKING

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
