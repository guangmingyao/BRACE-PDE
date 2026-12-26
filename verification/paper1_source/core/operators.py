"""Manufactured 2D reaction–diffusion data and energy constant."""
import numpy as np

from .lifting import chi_parts, lift


ENERGY_CONSTANT = np.sqrt(2)*np.exp(0.5)


def manufactured_correction(t, x, y, test):
    """Return w, w_x, w_y, and D w for the reference correction."""
    chi, cx, cy, lapchi = chi_parts(x, y)
    if test == 'polynomial':
        q = 1-t
        qt = -np.ones_like(t)
        qx = qy = qxx = qyy = np.zeros_like(t)
    elif test == 'smooth':
        a = 0.3
        k = np.pi/2
        et = np.exp(a*t)
        sx, cx0 = np.sin(k*x), np.cos(k*x)
        cy0, sy = np.cos(k*y), np.sin(k*y)
        q = et*sx*cy0
        qt = a*q
        qx = k*et*cx0*cy0
        qy = -k*et*sx*sy
        qxx = -k*k*q
        qyy = -k*k*q
    else:
        raise ValueError(test)
    w = t*chi*q
    wt = chi*(q+t*qt)
    lapw = t*(lapchi*q+2*cx*qx+2*cy*qy+chi*(qxx+qyy))
    wx = t*(cx*q + chi*qx)
    wy = t*(cy*q + chi*qy)
    return w, wx, wy, wt-lapw+w


def forcing_and_exact(t, x, y, test):
    w, _, _, dw = manufactured_correction(t, x, y, test)
    # D G = -4 e^{-t} in two spatial dimensions.
    return lift(t, x, y) + w, -4*np.exp(-t) + dw
