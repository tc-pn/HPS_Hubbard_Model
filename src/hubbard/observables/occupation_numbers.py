import numpy as np

from hubbard.basis.fock_basis import FockBasis
from hubbard.physical_params import Parameters


def calculate_occupation_number(
    state: np.ndarray, params: Parameters, basis: FockBasis
) -> tuple[np.ndarray, np.ndarray]:
    proba = np.abs(state) ** 2
    occupations_up = np.zeros(params.M)
    occupations_down = np.zeros(params.M)

    for k, (up, down) in enumerate(basis.configurations):
        occupations_up += proba[k] * np.array([(up >> i) & 1 for i in range(params.M)])
        occupations_down += proba[k] * np.array(
            [(down >> i) & 1 for i in range(params.M)]
        )
    return (occupations_up, occupations_down)
