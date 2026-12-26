"""Independent quadrature, errors, and numerical checks."""
import csv

import numpy as np
from numpy.polynomial.legendre import leggauss

from .basis_polynomial import spatial_basis, temporal_basis
from .operators import ENERGY_CONSTANT, manufactured_correction


ROUNDOFF_THRESHOLD = 1e-13


def quadrature(n_t, n_x):
    tt, wt = leggauss(n_t)
    xx, wx = leggauss(n_x)
    t = (tt + 1) / 2
    wt = wt / 2
    # normalized measure dmu=dt*dx*dy/4
    wx = wx / 2
    T, X, Y = np.meshgrid(t, xx, xx, indexing='ij')
    W = wt[:, None, None] * wx[None, :, None] * wx[None, None, :]
    return T.ravel(), X.ravel(), Y.ravel(), W.ravel()


def finite_difference_derivatives(evaluate, t, x, y, h=0.002):
    """Independent fourth-order stencil for checking derivative assembly."""
    points = np.column_stack((t, x, y))
    value = evaluate(points)
    first = []
    laplacian = np.zeros_like(value)
    for axis in range(3):
        offset = np.zeros(3)
        offset[axis] = h
        mm, m, p, pp = [evaluate(points + k*offset) for k in (-2, -1, 1, 2)]
        first.append((mm - 8*m + 8*p - pp)/(12*h))
        if axis > 0:
            laplacian += (-mm + 16*m - 30*value + 16*p - pp)/(12*h*h)
    return first, laplacian


def validate(test, coefficients, td, sd, nval, ntime):
    """Estimate continuous norms on tensor quadrature and a separate time grid."""
    nodes, weights = leggauss(nval)
    t_gauss = (nodes + 1)/2
    x, y = (grid.ravel()[None, :] for grid in np.meshgrid(nodes, nodes, indexing='ij'))
    t = t_gauss[:, None]
    w_space = np.outer(weights, weights).ravel()/4
    w_time = weights/2
    s, sx, sy, lap = spatial_basis(x.ravel(), y.ravel(), sd)
    a, at = temporal_basis(t_gauss, td)
    amplitude = a@coefficients
    dw_h = (at@coefficients + amplitude)@s.T - amplitude@lap.T
    w, wx, wy, dw = manufactured_correction(t, x, y, test)

    # The same lift is present in both solutions. Cancel it before subtraction.
    error = w - amplitude@s.T
    residual = dw - dw_h
    gradient_squared = (wx - amplitude@sx.T)**2 + (wy - amplitude@sy.T)**2
    residual_norm = np.sqrt(w_time@(residual**2@w_space))
    l2_error = np.sqrt(w_time@(error**2@w_space))
    gradient_norm_squared = w_time@(gradient_squared@w_space)

    times = np.linspace(0, 1, ntime)
    a_grid, _ = temporal_basis(times, td)
    w_grid, *_ = manufactured_correction(times[:, None], x, y, test)
    error_grid = w_grid - (a_grid@coefficients)@s.T
    spatial_error_squared = error_grid**2@w_space
    peak = int(np.argmax(spatial_error_squared))
    energy = np.sqrt(spatial_error_squared[peak] + gradient_norm_squared)
    bound = ENERGY_CONSTANT*residual_norm
    return dict(
        validation_order=nval, time_checks=ntime,
        continuous_residual=residual_norm, L2_spacetime_error=l2_error,
        X_error_estimate=energy, energy_bound=bound,
        bound_ratio=energy/bound if residual_norm > ROUNDOFF_THRESHOLD else np.nan,
        max_spatial_rms_estimate=np.sqrt(spatial_error_squared[peak]),
        max_spatial_rms_time=times[peak],
    )


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'Saved: {path}')
