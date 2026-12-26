"""Compare polynomial, cubic PHS, and enriched PHS approximation."""
import argparse
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

from core.basis_phs import HYBRID_POLYNOMIAL_COUNT, TIME_SCALE, center_sequence, dictionary, phs_columns
from core.collocation import solve, weighted_fit
from core.diagnostics import finite_difference_derivatives, quadrature, write_csv
from core.operators import ENERGY_CONSTANT, manufactured_correction


POLYNOMIAL_SPACES = ((30, 2, 3), (63, 2, 5), (108, 2, 7))


SEEDS = (20261121, 20261122, 20261123)


BATCH = 4096


def fit(columns, order, test='smooth'):
    t, x, y, weights = quadrature(order, order)
    rhs = manufactured_correction(t, x, y, test)[3]
    *_, dv = columns(t, x, y)
    coefficients, diagnostics = weighted_fit(dv, rhs, weights)
    if diagnostics['rank'] < len(coefficients):
        diagnostics['condition_number'] = np.inf
    return coefficients, diagnostics


def validate(columns, coefficients, order, time_checks, test='smooth'):
    t, x, y, weights = quadrature(order, order)
    squared_norms = np.zeros(3)
    for start in range(0, len(t), BATCH):
        batch = slice(start, start + BATCH)
        args = t[batch], x[batch], y[batch]
        v, vx, vy, dv = columns(*args)
        w, wx, wy, dw = manufactured_correction(*args, test)
        e, ex, ey, r = (reference - matrix@coefficients
                        for reference, matrix in zip((w, wx, wy, dw), (v, vx, vy, dv)))
        w_batch = weights[batch]
        squared_norms += (w_batch@(r*r), w_batch@(e*e), w_batch@(ex*ex + ey*ey))
    residual_squared, l2_squared, gradient_squared = squared_norms

    times = np.linspace(0, 1, time_checks)
    nodes, weights = leggauss(order)
    x, y = (grid.ravel() for grid in np.meshgrid(nodes, nodes, indexing='ij'))
    weights = np.outer(weights, weights).ravel()/4
    max_spatial_squared = 0.0
    times_per_batch = max(1, BATCH//len(x))
    for start in range(0, len(times), times_per_batch):
        time_batch = times[start:start + times_per_batch]
        args = np.repeat(time_batch, len(x)), np.tile(x, len(time_batch)), np.tile(y, len(time_batch))
        value, = columns(*args, values_only=True)
        exact = manufactured_correction(*args, test)[0]
        error = (exact - value@coefficients).reshape(len(time_batch), len(x))
        max_spatial_squared = max(max_spatial_squared, np.max(error**2@weights))
    residual = np.sqrt(residual_squared)
    energy = np.sqrt(max_spatial_squared + gradient_squared)
    return dict(continuous_residual=residual, L2_spacetime_error=np.sqrt(l2_squared),
                X_error_estimate=energy, energy_bound=ENERGY_CONSTANT*residual,
                bound_ratio=energy/(ENERGY_CONSTANT*residual),
                max_spatial_rms_estimate=np.sqrt(max_spatial_squared))


def verification(fit_order, validation_order, time_checks):
    checks = []

    def record(check, error, tolerance):
        checks.append(dict(check=check, error=error, tolerance=tolerance,
                           passed=bool(error <= tolerance)))

    centers = center_sequence(12, SEEDS[0])
    rng = np.random.default_rng(147)
    t = rng.uniform(0.1, 0.9, 40)
    x, y = rng.uniform(-0.9, 0.9, (2, len(t)))
    # Away from centers the stencil sees smooth columns.
    points = np.column_stack((t, x, y))
    far = np.min(np.linalg.norm(points[:, None, :] - centers[None, :, :], axis=2), axis=1) > 0.07
    t, x, y = points[far].T

    def values(at):
        return phs_columns(*at.T, centers, values_only=True)[0]

    v, vx, vy, dv = phs_columns(t, x, y, centers)
    (vt_fd, vx_fd, vy_fd), lap_fd = finite_difference_derivatives(values, t, x, y, h=0.0007)
    record('PHS masked operator versus finite differences',
           np.max(np.abs(dv - (vt_fd - lap_fd + v))), 2e-7)
    record('PHS masked gradient versus finite differences',
           max(np.max(np.abs(vx - vx_fd)), np.max(np.abs(vy - vy_fd))), 2e-7)
    center_columns = phs_columns(*centers.T, centers)
    record('PHS value, gradient and operator at centers',
           max(np.max(np.abs(np.diag(matrix))) for matrix in center_columns), 0)
    boundary_values = [
        phs_columns(np.zeros_like(t), x, y, centers, values_only=True)[0],
        *[phs_columns(t, np.full_like(x, sign), y, centers, values_only=True)[0] for sign in (-1, 1)],
        *[phs_columns(t, x, np.full_like(y, sign), centers, values_only=True)[0] for sign in (-1, 1)],
    ]
    record('PHS initial and lateral correction traces',
           max(np.max(np.abs(value)) for value in boundary_values), 0)

    hybrid = dictionary('phs_polynomial', None, 30, SEEDS[0])
    coeffs, diagnostics = fit(hybrid, fit_order, test='polynomial')
    metrics = validate(hybrid, coeffs, validation_order, time_checks, test='polynomial')
    record('Enriched space exact reproduction residual', metrics['continuous_residual'], 1e-11)
    record('Enriched space exact reproduction energy error', metrics['X_error_estimate'], 1e-11)
    record('Enriched exact reproduction rank deficiency', 30 - diagnostics['rank'], 0)

    result = solve('smooth', 2, 3, fit_order, validation_order, time_checks)
    polynomial = dictionary('polynomial', (2, 3), 30, None)
    coeffs, _ = fit(polynomial, fit_order)
    metrics = validate(polynomial, coeffs, validation_order, time_checks)
    record('Polynomial residual versus original solver',
           abs(metrics['continuous_residual'] - result['continuous_residual']), 1e-12)
    record('Polynomial energy error versus original solver',
           abs(metrics['X_error_estimate'] - result['X_error_estimate']), 1e-12)
    return checks


def run(fit_order, validation_order, time_checks, output):
    rows, sensitivity = [], []
    for m, td, sd in POLYNOMIAL_SPACES:
        for method in ('polynomial', 'phs', 'phs_polynomial'):
            for seed in (None,) if method == 'polynomial' else SEEDS:
                columns = dictionary(method, (td, sd), m, seed)
                coeffs, diagnostics = fit(columns, fit_order)
                assert len(coeffs) == m
                metrics = validate(columns, coeffs, validation_order, time_checks)
                n_polynomial = m if method == 'polynomial' else (
                    HYBRID_POLYNOMIAL_COUNT if method == 'phs_polynomial' else 0)
                setup = dict(
                    method=method, M=m, seed=seed, polynomial_columns=n_polynomial,
                    phs_centers=m - n_polynomial,
                    polynomial_time_degree=td if method == 'polynomial' else (1 if n_polynomial else None),
                    polynomial_space_degree=sd if method == 'polynomial' else (2 if n_polynomial else None),
                    phs_time_scale=TIME_SCALE if m > n_polynomial else None,
                )

                def row(nfit, nval, ntime, fit_info, norms):
                    return {**setup, 'fit_order': nfit, 'fit_points': nfit**3,
                            'validation_order': nval, 'time_checks': ntime,
                            **fit_info, **norms}

                rows.append(row(fit_order, validation_order, time_checks, diagnostics, metrics))
                print(f"{method:14s} M={m:3d} seed={seed} R={metrics['continuous_residual']:.3e} "
                      f"X={metrics['X_error_estimate']:.3e} kappa={diagnostics['condition_number']:.2e}")

                if method != 'polynomial' and m == POLYNOMIAL_SPACES[-1][0] and seed == SEEDS[0]:
                    nval = max(44, validation_order + 8)
                    ntime = 2*time_checks - 1
                    nfit = max(24, fit_order + 4)
                    finer_validation = validate(columns, coeffs, nval, ntime)
                    refined_coeffs, refined_diagnostics = fit(columns, nfit)
                    finer_fit = validate(columns, refined_coeffs, nval, ntime)
                    for stage, n, q, checkpoints, info, norms in (
                        ('baseline', fit_order, validation_order, time_checks, diagnostics, metrics),
                        ('refined_validation', fit_order, nval, ntime, diagnostics, finer_validation),
                        ('refined_fit', nfit, nval, ntime, refined_diagnostics, finer_fit),
                    ):
                        sensitivity.append({'stage': stage, **row(n, q, checkpoints, info, norms)})

    summary = []
    for m, _, _ in POLYNOMIAL_SPACES:
        for method in ('polynomial', 'phs', 'phs_polynomial'):
            group = [row for row in rows if row['method'] == method and row['M'] == m]
            stats = dict(method=method, M=m, fits=len(group))
            for key in ('continuous_residual', 'X_error_estimate', 'condition_number'):
                values = [row[key] for row in group]
                stats.update({f'{key}_median': np.median(values),
                              f'{key}_min': min(values), f'{key}_max': max(values)})
            summary.append(stats)
    write_csv(output/'experiment2_phs_fits.csv', rows)
    write_csv(output/'experiment2_phs_summary.csv', summary)
    write_csv(output/'experiment2_phs_quadrature.csv', sensitivity)
    plot(summary, output)


def plot(summary, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.1), layout='constrained')
    for method, title, color, marker in (
        ('polynomial', 'Polynomial', '#3465a4', 'o'),
        ('phs', 'Cubic PHS', '#a14720', 's'),
        ('phs_polynomial', 'PHS + polynomial', '#176b62', '^'),
    ):
        values = [row for row in summary if row['method'] == method]
        m = [row['M'] for row in values]
        for axis, metric in zip(axes, ('continuous_residual', 'X_error_estimate', 'condition_number')):
            median = np.array([row[f'{metric}_median'] for row in values])
            low = np.array([row[f'{metric}_min'] for row in values])
            high = np.array([row[f'{metric}_max'] for row in values])
            axis.errorbar(m, median, yerr=[median - low, high - median],
                          label=title, color=color, marker=marker, capsize=3, markersize=4)
    for ax, title in zip(axes, ('(a) Continuous residual estimate', '(b) Energy error estimate',
                                '(c) Weighted design conditioning')):
        ax.set_yscale('log')
        ax.set_title(title, loc='left', fontsize=9.5)
        ax.set_xlabel('Number of coefficients $M$')
        ax.set_xticks([entry[0] for entry in POLYNOMIAL_SPACES])
        ax.grid(which='major', color='0.89', linewidth=0.6)
    axes[1].legend(frameon=False, fontsize=8)
    fig.savefig(output/'experiment2_phs_comparison.pdf')
    fig.savefig(output/'experiment2_phs_comparison.png', dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit-order', type=int, default=16)
    parser.add_argument('--validation-order', type=int, default=32)
    parser.add_argument('--time-checks', type=int, default=201)
    parser.add_argument('--output', type=Path, default=Path('results/phs_comparison'))
    args = parser.parse_args()
    if args.fit_order**3 < POLYNOMIAL_SPACES[-1][0] or args.fit_order < 1:
        parser.error('fit order must give at least 108 interior points')
    if args.validation_order < 1 or args.time_checks < 2:
        parser.error('validation order must be positive and time checks must be at least two')
    checks = verification(args.fit_order, args.validation_order, args.time_checks)
    write_csv(args.output/'experiment2_phs_checks.csv', checks)
    if not all(row['passed'] for row in checks):
        parser.exit(status=1, message='Verification failed. See the checks CSV.\n')
    run(args.fit_order, args.validation_order, args.time_checks, args.output)


if __name__ == '__main__':
    main()
