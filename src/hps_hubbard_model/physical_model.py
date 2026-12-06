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
        if self.M <= 0:
            raise ValueError("Number of lattice sites must be positive.")
        if self.Nup < 0 or self.Ndown < 0:
            raise ValueError("Number of particles must be non-negative.")
        if self.Nup + self.Ndown > 2 * self.M:
            raise ValueError(
                "Total particle number exceeds twice the number of lattice sites."
            )
