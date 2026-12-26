"""Masked cubic polyharmonic spline columns and analytic derivatives."""
import numpy as np

from .basis_polynomial import design
from .lifting import chi_parts


TIME_SCALE = 2.0


HYBRID_DEGREES = (1, 2)


HYBRID_POLYNOMIAL_COUNT = 12


def center_sequence(count, seed):
    """Shift a Halton sequence and map it to (0,1) x (-1,1)^2."""
    unit_centers = np.zeros((count, 3))
    for axis, base in enumerate((2, 3, 5)):
        indices = np.arange(1, count + 1)
        factor = 1/base
        while indices.any():
            unit_centers[:, axis] += factor*(indices % base)
            indices //= base
            factor /= base
    shift = np.random.default_rng(seed).random(3)
    unit_centers = (unit_centers + shift) % 1
    unit_centers[:, 1:] = 2*unit_centers[:, 1:] - 1
    return unit_centers


def phs_columns(t, x, y, centers, values_only=False):
    """Evaluate v, v_x, v_y, and Dv for v=t*chi*||diag(2,1,1)(z-c)||^3."""
    dt = t[:, None] - centers[:, 0]
    dx = x[:, None] - centers[:, 1]
    dy = y[:, None] - centers[:, 2]
    spatial_squared = dx**2 + dy**2
    radius = np.sqrt((TIME_SCALE*dt)**2 + spatial_squared)
    phi = radius**3
    mask, mask_x, mask_y, lap_mask = (part[:, None] for part in chi_parts(x, y))
    t = t[:, None]
    value = t*mask*phi
    if values_only:
        return (value,)

    phi_t = 3*TIME_SCALE**2*dt*radius
    phi_x = 3*dx*radius
    phi_y = 3*dy*radius
    at_nonzero_radius = np.divide(spatial_squared, radius,
                                 out=np.zeros_like(radius), where=radius > 0)
    lap_phi = 6*radius + 3*at_nonzero_radius
    vx = t*(mask_x*phi + mask*phi_x)
    vy = t*(mask_y*phi + mask*phi_y)
    lap = t*(lap_mask*phi + 2*mask_x*phi_x + 2*mask_y*phi_y + mask*lap_phi)
    operator = mask*(phi + t*phi_t) - lap + value
    return value, vx, vy, operator


def dictionary(method, degrees, m, seed):
    """Provide a shared evaluation interface for all three trial spaces."""
    if method == 'polynomial':
        def polynomial(t, x, y, values_only=False):
            columns = design(t, x, y, *degrees)
            return columns[:1] if values_only else columns
        return polynomial

    count = m - HYBRID_POLYNOMIAL_COUNT if method == 'phs_polynomial' else m
    centers = center_sequence(count, seed)

    def radial(t, x, y, values_only=False):
        columns = phs_columns(t, x, y, centers, values_only)
        if method == 'phs':
            return columns
        polynomials = design(t, x, y, *HYBRID_DEGREES)
        return tuple(np.column_stack((p, r)) for p, r in zip(polynomials, columns))

    return radial
