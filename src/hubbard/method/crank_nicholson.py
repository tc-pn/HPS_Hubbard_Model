from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray
    from scipy.sparse import csr_array

from scipy.sparse import eye_array
from scipy.sparse.linalg import factorized, spsolve

from hubbard.state.state import SchrodingerState


class CrankNicholson:
    def __init__(self, hamiltonian: csr_array[np.complex128], dt: float) -> None:

        dimension = hamiltonian.shape

        identity = eye_array(dimension, format="csr", dtype=np.complex128)
        self.A = identity + 0.5j * dt * hamiltonian
        self.B = identity - 0.5j * dt * hamiltonian

        self.factorized_A = factorized(self.A.tocsc())

    def __call__(self, state: SchrodingerState) -> SchrodingerState:
        """Perform a single Crank-Nicholson time step.

        Args:
            state (SchrodingerState): The current state of the system.
            hamiltonian (np.ndarray): The Hamiltonian matrix of the system.
            dt (float): The time step size.

        Returns:
            SchrodingerState: The updated state of the system after the time step.
        """

        # Solve the linear system A * psi_next = B * psi
        new_state = self.factorized_A(self.B @ state.state)

        state.update_state(
            new_state=new_state
        )  # Update the state with the new wavefunction
        return state
