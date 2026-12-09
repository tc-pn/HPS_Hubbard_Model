from hubbard.basis.fock_basis import FockBasis
from hubbard.framework.schrodinger import calculate_hamiltonian_matrix
from hubbard.integrator import integrate
from hubbard.method.crank_nicholson import CrankNicholson
from hubbard.physical_params import Parameters
from hubbard.state import SchrodingerState, Trajectory


def main() -> Trajectory:
    # Example usage of the integrate function
    params = Parameters(M=5, Nup=2, Ndown=2, J=1, U=1e-2)
    fock_basis = FockBasis.from_parameters(params=params)

    # initial state
    #psi = list(fock_basis.get_configuration(index=0))

    #state = SchrodingerState.initialize_state(params=params, psi=psi)
    #hamiltonian = calculate_hamiltonian_matrix(basis=basis, params=params)

    #dt = 0.01
    #num_steps = 100

    #hamiltonian = calculate_hamiltonian_matrix(params)
    #trajectory = integrate(state, params, hamiltonian, dt, num_steps, CrankNicholson())
    #print(trajectory)
    return fock_basis
