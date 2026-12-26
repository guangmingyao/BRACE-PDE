"""Boundary masks and lifts for the space–time collocation studies."""
from itertools import combinations, product

import numpy as np


def chi_parts(x, y):
    chi = (1-x*x)*(1-y*y)
    cx = -2*x*(1-y*y)
    cy = -2*y*(1-x*x)
    lap = -2*(1-y*y)-2*(1-x*x)
    return chi, cx, cy, lap


def lift(t, x, y):
    return np.exp(-t)*(1+x*x+y*y)


def project_trace(trace, times, points, axes, half_widths):
    """Interpolate the boundary trace in the selected coordinate directions."""
    value = np.zeros(len(points))
    for signs in product((-1, 1), repeat=len(axes)):
        projected = points.copy()
        factor = np.ones(len(points))
        for axis, sign in zip(axes, signs):
            width = half_widths[axis]
            projected[:, axis] = sign*width
            factor *= (1 + sign*points[:, axis]/width)/2
        value += factor*trace(times, projected)
    return value


def _box_inputs(points, times, half_widths):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or not points.shape[1]:
        raise ValueError('Expected an array of points with at least one spatial coordinate.')
    times = np.broadcast_to(np.asarray(times, dtype=float), (len(points),))
    widths = np.broadcast_to(np.asarray(half_widths, dtype=float), (points.shape[1],))
    if np.any(widths <= 0) or np.any(np.abs(points) > widths):
        raise ValueError('Expected positive half widths and points inside the closed box.')
    return points, times, widths


def boolean_extension(trace, times, points, half_widths=1.0):
    """Exact Boolean-sum extension for compatible Dirichlet face data."""
    points, times, widths = _box_inputs(points, times, half_widths)
    dimension = points.shape[1]
    value = np.zeros(len(points))
    for size in range(1, dimension + 1):
        for axes in combinations(range(dimension), size):
            value += (-1)**(size + 1)*project_trace(trace, times, points, axes, widths)
    return value


def pair_extension(trace, times, points, pairs, half_widths=1.0):
    """Average the two-direction Boolean extensions over chosen pairs."""
    points, times, widths = _box_inputs(points, times, half_widths)
    pairs = [tuple(sorted(pair)) for pair in pairs]
    dimension = points.shape[1]
    if (not pairs or len(set(pairs)) != len(pairs)
            or any(len(pair) != 2 or not 0 <= pair[0] < pair[1] < dimension for pair in pairs)):
        raise ValueError('Expected distinct pairs of valid coordinate indices.')
    single = {axis: project_trace(trace, times, points, (axis,), widths)
              for axis in sorted({axis for pair in pairs for axis in pair})}
    return sum(single[i] + single[j] - project_trace(
        trace, times, points, (i, j), widths
    ) for i, j in pairs)/len(pairs)


def initial_boundary_lift(initial, boundary, times, points, extend):
    """Add an extension of the lateral increment to the initial profile."""
    def increment(t, xb):
        return boundary(t, xb) - initial(xb)

    return initial(points) + extend(increment, times, points)
