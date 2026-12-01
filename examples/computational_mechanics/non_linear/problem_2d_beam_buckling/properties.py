"""Material properties for the beam-buckling example.

TL;DR
-----
Convert the sampled Poisson ratio to plane-strain Lame parameters.
"""


YOUNGS_MODULUS = 1.0
LATERAL_IMPERFECTION_LOAD = 5.0e-6


def lame_parameters(
    poissons_ratio: float = 0.3,
    youngs_modulus: float = YOUNGS_MODULUS,
):
    """Return the shear modulus and first Lame parameter."""
    mu = youngs_modulus / (2.0 * (1.0 + poissons_ratio))
    lmbda = (
        youngs_modulus
        * poissons_ratio
        / ((1.0 + poissons_ratio) * (1.0 - 2.0 * poissons_ratio))
    )
    return mu, lmbda
