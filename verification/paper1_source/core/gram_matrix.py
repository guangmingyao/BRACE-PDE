"""Gram coordinates, normalized cube map, and reference orthogonalization."""
import numpy as np
from scipy.linalg import solve_triangular


def to_domain(unit_points):
    """Map U([0,1]^3) to the normalized physical measure."""
    t, x, y = unit_points.T
    return t, 2*x - 1, 2*y - 1


def whiten(values, triangular):
    """Compute values @ inv(triangular) without forming an inverse."""
    return solve_triangular(triangular, values.T, trans='T').T


def gram_eigenvalues(values):
    """Return the spectrum of a Gram matrix for square-root-weighted rows."""
    return np.linalg.eigvalsh(values.T @ values)


def prefix_gram_endpoints(triangular, count):
    """Use the singular values of a reduced QR factor for extreme eigenvalues."""
    singular_values = np.linalg.svd(triangular, compute_uv=False)
    return singular_values[[-1, 0]]**2/count
