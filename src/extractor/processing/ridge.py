from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def multiscale_hessian_ridge(
    gray: np.ndarray,
    sigmas: Sequence[float],
    bright_ridges: bool = True,
) -> np.ndarray:
    """Multiscale Hessian ridge detector.

    Parameters
    ----------
    gray:
        H×W float32 image in [0, 1].
    sigmas:
        Gaussian scales to evaluate, e.g. [1.0, 2.0, 4.0, 8.0].
    bright_ridges:
        If True detect bright ridges on dark background (both Hessian
        eigenvalues negative at a ridge centre).  Set False for dark ridges.

    Returns
    -------
    strength : H×W float32
        Max-normalised ridge response in [0, 1].
    """
    from scipy.ndimage import gaussian_filter  # lazy: avoid slow import at app startup

    gray = np.asarray(gray, dtype=np.float32)
    best_response = np.zeros_like(gray)

    for sigma in sigmas:
        # Second-order Gaussian derivatives; order=(row_deriv, col_deriv)
        # Scale-normalise by σ² (LoG normalisation keeps responses
        # comparable across scales).
        s2 = sigma * sigma
        Drr = gaussian_filter(gray, sigma=sigma, order=(2, 0)) * s2  # ∂²/∂r²
        Drc = gaussian_filter(gray, sigma=sigma, order=(1, 1)) * s2  # ∂²/∂r∂c
        Dcc = gaussian_filter(gray, sigma=sigma, order=(0, 2)) * s2  # ∂²/∂c²

        # Closed-form eigenvalues of the symmetric 2×2 Hessian:
        #   λ = (Drr + Dcc)/2  ±  sqrt(((Drr - Dcc)/2)² + Drc²)
        # λ1 is the eigenvalue with the larger absolute value (most curved).
        half_trace = (Drr + Dcc) * 0.5
        discriminant = np.sqrt(np.maximum(((Drr - Dcc) * 0.5) ** 2 + Drc**2, 0.0))
        lam1 = half_trace + discriminant   # larger eigenvalue

        # Ridge response: at a bright ridge both eigenvalues are negative,
        # so -lam1 (the most-negative) gives the strongest positive response.
        if bright_ridges:
            response = np.maximum(0.0, -lam1)
        else:
            response = np.maximum(0.0, lam1)

        best_response = np.maximum(best_response, response)

    # Normalise strength to [0, 1]
    peak = best_response.max()
    if peak > 0:
        best_response = best_response / peak

    return best_response.astype(np.float32)
