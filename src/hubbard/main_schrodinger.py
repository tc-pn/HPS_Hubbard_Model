import numpy as np

from hubbard.framework.schrodinger import calculate_hamiltonian_matrix
from hubbard.integrator import integrate
from hubbard.method.crank_nicholson import CrankNicholson
from hubbard.physical_params import Parameters
from hubbard.state import SchrodingerState, Trajectory


def main() -> Trajectory:
    # Example usage of the integrate function
    params = Parameters(M=10, Nup=5, Ndown=5, J=1, U=1e-2)

    psi = np.array(
        [1 if i < params.Nup else 0 for i in range(params.M)], dtype=np.complex128
    )
    state = SchrodingerState.initialize_state(params=params, psi=psi)
    hamiltonian = calculate_hamiltonian_matrix(params)

    dt = 0.01
    num_steps = 100

    hamiltonian = calculate_hamiltonian_matrix(params)
    trajectory = integrate(state, params, hamiltonian, dt, num_steps, CrankNicholson())
    print(trajectory)
    return trajectory
