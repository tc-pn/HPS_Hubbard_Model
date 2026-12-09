import numpy as np
from numpy.typing import NDArray

from hubbard.state import SchrodingerState


class CrankNicholson:
    def __call__(
        self, state: SchrodingerState, hamiltonian: NDArray[np.complex128], dt: float
    ) -> SchrodingerState:
        """Perform a single Crank-Nicholson time step.

        Args:
            state (SchrodingerState): The current state of the system.
            hamiltonian (np.ndarray): The Hamiltonian matrix of the system.
            dt (float): The time step size.

        Returns:
            SchrodingerState: The updated state of the system after the time step.
        """
        identity = np.eye(hamiltonian.shape[0], dtype=np.complex128)
        A = identity + 0.5j * dt * hamiltonian
        B = identity - 0.5j * dt * hamiltonian

        # Solve the linear system A * psi_next = B * psi
        psi_next = np.linalg.solve(A, B @ state.psi)

        state.psi = psi_next  # Update the state with the new wavefunction
        return state
