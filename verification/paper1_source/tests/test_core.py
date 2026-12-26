"""Regression checks for the shared numerical code."""
import unittest

import numpy as np

from core.basis_phs import phs_columns
from core.basis_polynomial import design
from core.collocation import solve, weighted_fit
from core.diagnostics import finite_difference_derivatives, quadrature
from core.gram_matrix import whiten
from core.lifting import boolean_extension, initial_boundary_lift, pair_extension


class CoreTests(unittest.TestCase):
    def test_quadrature_normalization_and_moments(self):
        t, x, y, w = quadrature(5, 5)
        self.assertAlmostEqual(w.sum(), 1)
        self.assertAlmostEqual(w @ (t**2*x**4*y**2), 1/45)

    def test_weighted_least_squares(self):
        matrix = np.array([[1.0, -1.0], [1.0, 0.0], [1.0, 1.0]])
        target = matrix @ [0.5, 2.0]
        result, info = weighted_fit(matrix, target, np.array([0.2, 0.5, 0.3]))
        np.testing.assert_allclose(result, [0.5, 2.0], atol=1e-14)
        self.assertEqual(info['rank'], 2)

    def test_gram_coordinates(self):
        t, x, y, w = quadrature(8, 8)
        matrix = np.sqrt(w[:, None])*design(t, x, y, 2, 3)[-1]
        normalized = whiten(matrix, np.linalg.qr(matrix, mode='r'))
        np.testing.assert_allclose(normalized.T @ normalized, np.eye(matrix.shape[1]), atol=1e-12)

    def test_polynomial_reproduction(self):
        row = solve('polynomial', 1, 0, 12, 22, 101)
        self.assertLess(row['continuous_residual'], 1e-12)
        self.assertLess(row['X_error_estimate'], 1e-12)

    def test_masked_phs_derivatives_and_center(self):
        centers = np.array([[0.2, 0.2, 0.2]])
        points = np.array([[0.6, -0.3, -0.4], [0.7, 0.4, 0.5]])
        def values(z):
            return phs_columns(*z.T, centers, values_only=True)[0]
        (dt, dx, dy), lap = finite_difference_derivatives(values, *points.T, h=0.001)
        value, exact_dx, exact_dy, operator = phs_columns(*points.T, centers)
        np.testing.assert_allclose(operator, dt - lap + value, atol=1e-7)
        np.testing.assert_allclose((exact_dx, exact_dy), (dx, dy), atol=1e-8)
        self.assertTrue(all(np.all(v == 0) for v in phs_columns(*centers.T, centers)))

    def test_exact_lift_on_rectangular_box(self):
        widths = np.array([2.0, 1.0, 0.75])
        points = np.array([[2.0, 0.2, 0.1], [-0.7, -1.0, -0.3], [0.6, 0.4, 0.75]])
        t = np.array([0.2, 0.4, 0.6])
        def initial(x):
            return x.sum(axis=1)
        def trace(time, x):
            self.assertTrue(np.all(np.any(np.abs(x) == widths, axis=1)))
            return initial(x) + time*x[:, 0]**2*x[:, 1]**2
        def extend(trace, t, x):
            return boolean_extension(trace, t, x, widths)
        np.testing.assert_allclose(initial_boundary_lift(initial, trace, t, points, extend),
                                   trace(t, points), atol=1e-13)
        np.testing.assert_allclose(initial_boundary_lift(initial, trace, 0, points, extend),
                                   initial(points), atol=1e-13)

    def test_pair_lift_curvature_witness(self):
        def trace(t, x):
            return t*x[:, 0]**2*x[:, 2]**2
        witness = np.array([[0.0, 1.0, 0.0, 0.0]])
        extension = pair_extension(trace, 1, witness, [(0, 2), (1, 3)])
        self.assertAlmostEqual((trace(1, witness) - extension)[0], 0.5)


if __name__ == '__main__':
    unittest.main()
