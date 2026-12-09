from dataclasses import dataclass, field
from itertools import combinations
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from hubbard.validation.fock_basis import val_init_params

if TYPE_CHECKING:
    from hubbard.physical_params import Parameters


@dataclass(frozen=True)
class FockBasis:
    M: int
    Nup: int
    Ndown: int
    configurations: list[tuple] = field(init=False)
    index: dict[tuple, int] = field(init=False, repr=False)

    def __post_init__(self):
        val_init_params(M=self.M, Nup=self.Nup, Ndown=self.Ndown)

        configurations = self._generate_basis()

        # __setattr__ obligatoire car la dataclass est frozen
        object.__setattr__(self, "configurations", configurations)
        object.__setattr__(
            self, "index", {config: i for i, config in enumerate(configurations)}
        )

    @classmethod
    def from_parameters(cls, params: Parameters) -> FockBasis:
        return cls(M=params.M, Nup=params.Nup, Ndown=params.Ndown)

    @staticmethod
    def _generate_configurations(M: int, N: int) -> tuple[int, ...]:
        return tuple(
            sum(1 << i for i in occupied_state)
            for occupied_state in combinations(range(M), N)
        )

    @property
    def dimension(self) -> int:
        return len(self.configurations)

    def _generate_basis(self):
        up_basis = self._generate_configurations(self.M, self.Nup)
        down_basis = self._generate_configurations(self.M, self.Ndown)

        return [(up, down) for up in up_basis for down in down_basis]

    def get_configuration(self, index: int) -> tuple[int, int]:
        return self.configurations[index]

    def double_occupancy(self, up: int, down: int) -> int:
        return (up & down).bit_count()

    def occupation_number(self, configuration: int, site: int) -> int:
        return (configuration >> site) & 1

    def get_index(self, up: int, down: int) -> int:
        return self.index[(up, down)]


def convert_configuration_to_array(
    configuration: int, dimension: int
) -> NDArray[np.integer]:
    out = np.array([(configuration >> i) & 1 for i in range(dimension)])
    return out
