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
    if bright_ridges:
        gray = 1.0 - gray  # a bright ridge is a dark ridge of the inverted image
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
        half_trace = (Drr + Dcc) * 0.5
        discriminant = np.sqrt(np.maximum(((Drr - Dcc) * 0.5) ** 2 + Drc**2, 0.0))
        across = half_trace + discriminant  # curvature across a dark line: large, positive
        along = half_trace - discriminant   # curvature along it: near zero

        # A line curves strongly across and barely along; a dot (text, marker)
        # curves equally both ways, so subtracting |along| suppresses it.
        response = np.maximum(0.0, across - np.abs(along))

        best_response = np.maximum(best_response, response)

    # Normalise strength to [0, 1]
    peak = best_response.max()
    if peak > 0:
        best_response = best_response / peak

    return best_response.astype(np.float32)
