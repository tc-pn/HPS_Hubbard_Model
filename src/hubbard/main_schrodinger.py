from typing import TYPE_CHECKING

import numpy as np

from hubbard.basis.fock_basis import FockBasis
from hubbard.framework.schrodinger import calculate_hamiltonian_matrix
from hubbard.integrator import integrate
from hubbard.method.crank_nicholson import CrankNicholson
from hubbard.observables.occupation_numbers import calculate_occupation_number
from hubbard.physical_params import Parameters
from hubbard.state.state import SchrodingerState

if TYPE_CHECKING:
    from hubbard.trajectory.trajectory import Trajectory


def main() -> Trajectory:
    # Example usage of the integrate function
    params = Parameters(M=8, Nup=4, Ndown=4, J=1, U=0.1)
    fock_basis = FockBasis.from_parameters(params=params)

    init_state = np.array(
        [1.0 if i == 0 else 0.0 for i in range(fock_basis.dimension)],
        dtype=np.complex128,
    )
    state = SchrodingerState.initialize_state(params=params, state=init_state)
    hamiltonian = calculate_hamiltonian_matrix(basis=fock_basis, params=params)

    dt = 0.01
    num_steps = 1000

    trajectory = integrate(
        initial_state=state,
        params=params,
        hamiltonian=hamiltonian,
        dt=dt,
        num_steps=num_steps,
        method=CrankNicholson(hamiltonian=hamiltonian, dt=dt),
    )

    for i, state in enumerate(trajectory.states):
        if i%100 == 0:
            occupation_numbers_up, occupation_numbers_down = calculate_occupation_number(state, params, fock_basis)
            print(f"up: {occupation_numbers_up}, \n down: {occupation_numbers_down}")
    return trajectory
