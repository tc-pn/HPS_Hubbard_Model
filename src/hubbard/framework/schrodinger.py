from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from hubbard.basis.fock_basis import FockBasis
    from hubbard.physical_params import Parameters


def calculate_hamiltonian_matrix(
    basis: FockBasis, params: Parameters
) -> NDArray[np.complex128]:
    """Calculate the Hamiltonian matrix for the 1D Fermi-Hubbard model.

    Args:
        params (Parameters): The parameters of the system.
    """
    hamiltonian = calculate_kinetic_energy_matrix(basis=basis, params=params)
    hamiltonian += calculate_two_body_interaction_matrix(basis=basis, params=params)
    return hamiltonian


def calculate_kinetic_energy_matrix(
    basis: FockBasis, params: Parameters
) -> NDArray[np.complex128]:

    kin_terms = np.zeros((basis.dimension, basis.dimension), dtype=np.complex128)

    for a, (up, down) in enumerate(basis.configurations):
        # Hopping terms
        for i in range(params.M - 1):
            # Spin-up hopping
            if ((up >> i) & 1) != ((up >> (i + 1)) & 1):
                new_up = up ^ (1 << i) ^ (1 << (i + 1))
                b = basis.get_index(new_up, down)
                kin_terms[b, a] += -params.J

            # Spin-down hopping
            if ((down >> i) & 1) != ((down >> (i + 1)) & 1):
                new_down = down ^ (1 << i) ^ (1 << (i + 1))
                b = basis.get_index(up, new_down)
                kin_terms[b, a] += -params.J
    return kin_terms


def calculate_two_body_interaction_matrix(
    basis: FockBasis, params: Parameters
) -> NDArray[np.complex128]:
    pot_term = np.zeros((basis.dimension, basis.dimension), dtype=np.complex128)

    for a, (up, down) in enumerate(basis.configurations):
        # Interaction energy
        double_occ = basis.double_occupancy(up, down)
        pot_term[a, a] = params.U * double_occ
    return pot_term
