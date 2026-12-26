"""Masked polynomial residual columns and analytic derivatives."""
import numpy as np

from .lifting import chi_parts


def powers_and_derivatives(z, degree):
    p = np.vstack([z**j for j in range(degree+1)]).T
    dp = np.vstack([np.zeros_like(z) if j==0 else j*z**(j-1) for j in range(degree+1)]).T
    ddp = np.vstack([np.zeros_like(z) if j<2 else j*(j-1)*z**(j-2) for j in range(degree+1)]).T
    return p, dp, ddp


def spatial_basis(x, y, degree):
    """Evaluate masked spatial monomials and their spatial derivatives."""
    chi, cx, cy, lapchi = (part[:, None] for part in chi_parts(x, y))
    px, dpx, ddpx = powers_and_derivatives(x, degree)
    py, dpy, ddpy = powers_and_derivatives(y, degree)
    i, j = np.array([(i, j) for i in range(degree + 1)
                     for j in range(degree + 1 - i)]).T
    q = px[:, i]*py[:, j]
    qx = dpx[:, i]*py[:, j]
    qy = px[:, i]*dpy[:, j]
    lapq = ddpx[:, i]*py[:, j] + px[:, i]*ddpy[:, j]
    return (
        chi*q,
        cx*q + chi*qx,
        cy*q + chi*qy,
        lapchi*q + 2*cx*qx + 2*cy*qy + chi*lapq,
    )


def temporal_basis(t, degree):
    powers, derivatives, _ = powers_and_derivatives(t, degree)
    return t[:, None]*powers, powers + t[:, None]*derivatives


def design(t, x, y, time_degree, space_degree):
    """Return basis V, V_x, V_y, and D V at paired sample points."""
    s, sx, sy, lap = spatial_basis(x, y, space_degree)
    a, at = temporal_basis(t, time_degree)
    a = a[:, :, None]
    dv = (at[:, :, None] + a)*s[:, None, :] - a*lap[:, None, :]
    matrices = (a*s[:, None, :], a*sx[:, None, :], a*sy[:, None, :], dv)
    return tuple(matrix.reshape(len(t), -1) for matrix in matrices)
