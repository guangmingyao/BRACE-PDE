"""Least-squares fitting on weighted residual values."""
import numpy as np

from .basis_polynomial import design
from .diagnostics import quadrature, validate
from .operators import manufactured_correction


def weighted_fit(operator_values, rhs, weights):
    """Solve a weighted residual system and report rank and residual diagnostics."""
    root_weights = np.sqrt(weights)
    matrix = operator_values*root_weights[:, None]
    target = rhs*root_weights
    coefficients, _, rank, singular_values = np.linalg.lstsq(matrix, target, rcond=None)
    condition = np.inf
    if matrix.shape[0] >= matrix.shape[1] and singular_values[-1] > 0:
        condition = singular_values[0]/singular_values[-1]
    return coefficients, dict(
        rank=rank, condition_number=condition,
        sampled_residual=np.linalg.norm(target - matrix@coefficients),
    )


def fit(test, td, sd, nfit):
    t, x, y, weights = quadrature(nfit, nfit)
    _, _, _, rhs = manufactured_correction(t, x, y, test)
    *_, operator_values = design(t, x, y, td, sd)
    coefficients, metrics = weighted_fit(operator_values, rhs, weights)
    return coefficients.reshape(td + 1, -1), dict(
        test=test, time_degree=td, space_degree=sd, M=len(coefficients),
        **metrics, fit_order=nfit, collocation_points=len(t),
    )


def solve(test, td, sd, nfit, nval, ntime):
    coefficients, diagnostics = fit(test, td, sd, nfit)
    return {**diagnostics, **validate(test, coefficients, td, sd, nval, ntime)}
