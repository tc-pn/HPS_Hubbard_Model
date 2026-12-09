from dataclasses import dataclass

from hubbard.validation.state import validate_parameters


@dataclass(frozen=True)
class Parameters:
    """Class for storing the parameters of the 1D Fermi-Hubbard model."""

    J: float  # hopping amplitude
    U: float  # on-site interaction strength
    M: int  # number of lattice sites
    Nup: int  # number of spin up particles
    Ndown: int  # number of spin down particles

    def __post_init__(self):
        validate_parameters(self)
