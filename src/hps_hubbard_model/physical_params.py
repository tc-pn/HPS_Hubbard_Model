from dataclasses import dataclass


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

def validate_parameters(params: Parameters) -> None:
    """Validate the parameters of the system.

    Args:
        params (Parameters): The parameters to validate.

    Raises:
        ValueError: If the parameters are invalid.
    """
    if params.M <= 0:
        raise ValueError("Number of lattice sites must be positive.")
    if params.Nup < 0 or params.Ndown < 0:
        raise ValueError("Number of particles must be non-negative.")
    if params.Nup > params.M or params.Ndown > params.M:
        raise ValueError("Number of particles of a given spin cannot exceed number of lattice sites.")
    if params.Nup + params.Ndown > 2 * params.M:
        raise ValueError(
            "Total particle number exceeds twice the number of lattice sites."
        )