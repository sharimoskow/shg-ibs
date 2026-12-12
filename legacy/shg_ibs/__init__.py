"""Public interface for the reduced SHG inverse Born series code.

The implementation remains split into one- and two-dimensional modules under
``src`` for compatibility with the original research scripts.  New user code
should import the documented objects from this package.
"""

from math import gcd

from src.shg_ibs import (
    MultiFrequencySHG,
    SlabSHG,
    filtered_pseudoinverse,
    inverse_born,
)
from src.shg_ibs_2d import (
    SquareExperiment,
    SquareSHG,
    boundary_indices,
    fourier_flux,
    inverse_born_2d,
)


def validate_nonaligned_grids(inverse_grid: int, forward_grid: int) -> None:
    """Validate the genuinely nonaligned two-grid experimental design.

    The forward grid must be finer, and the two interval counts must be
    coprime.  For uniform grids on the unit square this guarantees that no
    interior grid nodes coincide.
    """
    if inverse_grid < 5 or forward_grid < 5:
        raise ValueError("both grid sizes must be at least 5")
    if inverse_grid >= forward_grid:
        raise ValueError("forward grid must be finer than inverse grid")
    if gcd(inverse_grid - 1, forward_grid - 1) != 1:
        raise ValueError(
            "grid interval counts must be coprime so interior nodes do not align"
        )


__all__ = [
    "MultiFrequencySHG",
    "SlabSHG",
    "SquareExperiment",
    "SquareSHG",
    "boundary_indices",
    "filtered_pseudoinverse",
    "fourier_flux",
    "inverse_born",
    "inverse_born_2d",
    "validate_nonaligned_grids",
]
