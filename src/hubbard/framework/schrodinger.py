from typing import TYPE_CHECKING

import numpy as np
from scipy.sparse import coo_array, csr_array

if TYPE_CHECKING:
    from hubbard.basis.fock_basis import FockBasis
    from hubbard.physical_params import Parameters


def calculate_hamiltonian_matrix(
    basis: FockBasis, params: Parameters
) -> csr_array[np.complex128]:
    """Calculate the Hamiltonian matrix for the 1D Fermi-Hubbard model.

    Args:
        params (Parameters): The parameters of the system.
    """
    hamiltonian = calculate_kinetic_energy_matrix(basis=basis, params=params)
    hamiltonian += calculate_two_body_interaction_matrix(basis=basis, params=params)
    hamiltonian.eliminate_zeros()
    return hamiltonian


def calculate_kinetic_energy_matrix(
    basis: FockBasis, params: Parameters
) -> csr_array[np.complex128]:

    rows, cols, data = [], [], []

    for a, (up, down) in enumerate(basis.configurations):
        # Hopping terms
        for i in range(params.M - 1):
            # Spin-up hopping
            if ((up >> i) & 1) != ((up >> (i + 1)) & 1):
                new_up = up ^ (1 << i) ^ (1 << (i + 1))
                b = basis.get_index(new_up, down)
                rows.append(b)
                cols.append(a)
                data.append(-params.J)

            # Spin-down hopping
            if ((down >> i) & 1) != ((down >> (i + 1)) & 1):
                new_down = down ^ (1 << i) ^ (1 << (i + 1))
                b = basis.get_index(up, new_down)
                rows.append(b)
                cols.append(a)
                data.append(-params.J)
    return coo_array(
        (data, (rows, cols)),
        shape=(basis.dimension, basis.dimension),
        dtype=np.complex128,
    ).tocsr()


def calculate_two_body_interaction_matrix(
    basis: FockBasis, params: Parameters
) -> csr_array[np.complex128]:

    rows, cols, data = [], [], []

    for a, (up, down) in enumerate(basis.configurations):
        # Interaction energy
        double_occ = basis.double_occupancy(up, down)
        rows.append(a)
        cols.append(a)
        data.append(params.U * double_occ)

    return coo_array(
        (data, (rows, cols)),
        shape=(basis.dimension, basis.dimension),
        dtype=np.complex128,
    ).tocsr()
