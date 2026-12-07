import numpy as np

from hps_hubbard_model.physical_params import Parameters
from hps_hubbard_model.state import State


def calculate_hamiltonian_matrix(params: Parameters) -> np.ndarray:
    """Calculate the Hamiltonian matrix for the 1D Fermi-Hubbard model.

    Args:
        params (Parameters): The parameters of the system.
    """
    hamiltonian = calculate_kinetic_energy_matrix(
        params
    ) + calculate_two_body_interaction_matrix(params)
    return hamiltonian


def calculate_kinetic_energy_matrix(params: Parameters) -> np.ndarray:
    """Calculate the kinetic energy matrix for the 1D Fermi-Hubbard model.

    Args:
        params (Parameters): The parameters of the system.
    """
    kin_matrix = np.diag(np.ones(params.M - 2) * params.J, k=1) + np.diag(
        np.ones(params.M - 2) * params.J, k=-1
    )
    return kin_matrix


def calculate_two_body_interaction_matrix(params: Parameters) -> np.ndarray:
    """Calculate the two-body interaction matrix for the 1D Fermi-Hubbard model.

    Args:
        params (Parameters): The parameters of the system.
    """
    return np.diag(np.ones(params.M) * params.U)
