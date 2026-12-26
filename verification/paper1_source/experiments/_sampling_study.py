"""Fixed-space sampling study for the smooth 2D manufactured equation.

Run with NumPy, SciPy and Matplotlib:
    python -m experiments.exp3_sampling_stability
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular
from scipy.stats import qmc

from core.basis_polynomial import design
from core.diagnostics import quadrature, validate, write_csv
from core.operators import ENERGY_CONSTANT, manufactured_correction
from core.gram_matrix import gram_eigenvalues, to_domain, whiten

TIME_DEGREE, SPACE_DEGREE = 2, 3
TEST = 'smooth'
METHODS = {
    'uniform': 'IID uniform',
    'sobol': 'Scrambled Sobol',
    'cell_leverage': 'Cell-weighted IID',
    'gauss_leverage': 'Gauss leverage IID',
}


def residual_columns(t, x, y):
    *_, dv = design(t, x, y, TIME_DEGREE, SPACE_DEGREE)
    *_, rhs = manufactured_correction(t, x, y, TEST)
    return np.column_stack((dv, rhs))


def setup_reference(order):
    t, x, y, weights = quadrature(order, order)
    weighted = residual_columns(t, x, y)*np.sqrt(weights)[:, None]
    q, triangular = np.linalg.qr(weighted, mode='reduced')
    if np.linalg.matrix_rank(weighted) != weighted.shape[1]:
        raise ArithmeticError('The reference quadrature is rank deficient.')
    # Q on Gauss nodes is already multiplied by the square root of each mass.
    row_norm_sq = np.einsum('ij,ij->i', q, q)
    masses = row_norm_sq / row_norm_sq.sum()
    return triangular, q, weights, masses


def cell_density(triangular, cells, uniform_fraction=0.05):
    """Piecewise constant density from midpoint leverage scores and a floor."""
    centers = (np.arange(cells) + 0.5)/cells
    cube = np.stack(np.meshgrid(centers, centers, centers, indexing='ij'), axis=-1)
    psi = whiten(residual_columns(*to_domain(cube.reshape(-1, 3))), triangular)
    scores = np.einsum('ij,ij->i', psi, psi)
    return (1 - uniform_fraction)*scores/scores.mean() + uniform_fraction


def sample(method, count, seed, triangular, gauss_q, gauss_masses, densities, cells):
    """Return values of the whitened residual basis and square-root weights."""
    rng = np.random.default_rng(seed)
    if method == 'gauss_leverage':
        indices = rng.choice(len(gauss_masses), size=count, p=gauss_masses)
        # gauss_q = sqrt(quadrature mass) * psi. The importance weight is
        # quadrature mass / sampling probability. Combine these factors here.
        return gauss_q[indices]/np.sqrt(gauss_masses[indices, None])
    if method == 'cell_leverage':
        indices = rng.choice(len(densities), size=count, p=densities/densities.sum())
        cell_indices = np.column_stack(np.unravel_index(indices, (cells,)*3))
        unit_points = (cell_indices + rng.random((count, 3)))/cells
        root_weights = 1/np.sqrt(densities[indices])
    elif method == 'sobol':
        unit_points = qmc.Sobol(3, scramble=True, seed=seed).random_base2(count.bit_length() - 1)
        root_weights = np.ones(count)
    elif method == 'uniform':
        unit_points = rng.random((count, 3))
        root_weights = np.ones(count)
    else:
        raise ValueError(method)
    return root_weights[:, None]*whiten(residual_columns(*to_domain(unit_points)), triangular)


def evaluate(weighted_values, triangular, reference_metrics, args):
    count, dimension = weighted_values.shape
    matrix = weighted_values/np.sqrt(count)
    eigenvalues = gram_eigenvalues(matrix)
    lower, upper = eigenvalues[[0, -1]]
    gram_distortion = max(1 - lower, upper - 1)
    quasi_factor = np.sqrt(upper/lower) if lower > 0 else np.inf

    # Regress the last orthonormal column on the preceding operator columns.
    # The target component in the operator space is added back exactly.
    b, _, rank, singular_values = np.linalg.lstsq(matrix[:, :-1], matrix[:, -1], rcond=None)
    coefficients = solve_triangular(
        triangular[:-1, :-1], triangular[:-1, -1] + triangular[-1, -1]*b,
    )
    metrics = validate(TEST, coefficients.reshape(TIME_DEGREE + 1, -1),
                       TIME_DEGREE, SPACE_DEGREE, args.validation_order, args.time_checks)
    optimum = reference_metrics['continuous_residual']
    return {
        'N': count,
        'M': dimension - 1,
        'm': dimension,
        'trial_rank': rank,
        'whitened_fit_condition': singular_values[0]/singular_values[-1] if rank == dimension - 1 else np.inf,
        'A_s_estimate': lower,
        'B_s_estimate': upper,
        'gram_distortion': gram_distortion,
        'gram_target_met': gram_distortion <= args.epsilon,
        'quasi_optimal_factor_estimate': quasi_factor,
        'sampled_residual': abs(triangular[-1, -1])*np.linalg.norm(matrix[:, -1] - matrix[:, :-1]@b),
        'continuous_residual_ratio': metrics['continuous_residual']/optimum,
        'residual_ratio_from_qr': np.sqrt(1 + b@b),
        'sampled_energy_bound_estimate': ENERGY_CONSTANT*quasi_factor*optimum,
        **metrics,
    }


def verify(triangular, gauss_q, weights, masses, reference, rows, args):
    m = len(triangular)
    checks = []

    def record(name, error, tolerance):
        checks.append(dict(check=name, error=error, tolerance=tolerance,
                           passed=bool(error <= tolerance)))

    t, x, y, fine_weights = quadrature(args.validation_order, args.validation_order)
    fine_psi = whiten(residual_columns(t, x, y), triangular)
    weighted_fine = np.sqrt(fine_weights)[:, None]*fine_psi
    record('reference_gram_vs_finer_quadrature',
           np.linalg.norm(weighted_fine.T@weighted_fine - np.eye(m), ord=2), 1e-9)
    c_star = solve_triangular(triangular[:-1, :-1], triangular[:-1, -1])
    fine_metrics = validate(TEST, c_star.reshape(TIME_DEGREE + 1, -1),
                            TIME_DEGREE, SPACE_DEGREE, args.validation_order + 8,
                            2*args.time_checks - 1)
    for metric in ('continuous_residual', 'L2_spacetime_error', 'X_error_estimate'):
        record('refined_best_' + metric, abs(reference[metric] - fine_metrics[metric])/
               fine_metrics[metric], 1e-4)
    record('fit_residual_from_independent_quadrature_vs_QR',
           max(abs(row['continuous_residual_ratio']/row['residual_ratio_from_qr'] - 1)
               for row in rows), 1e-8)
    record('finite_grid_leverage_weights_have_constant_row_norm',
           np.max(np.abs(np.sum(gauss_q**2, axis=1)/masses - m)), 1e-10)
    record('finite_grid_importance_gram_expectation',
           np.linalg.norm(gauss_q.T@gauss_q - np.eye(m), ord=2), 1e-10)
    record('finite_grid_mass_sum', abs(weights.sum() - 1), 1e-13)
    record('trial_rank_defects', max(m - 1 - row['trial_rank'] for row in rows), 0)
    record('best_to_fitted_residual_inequality',
           max(1 - row['continuous_residual_ratio'] for row in rows), 1e-8)
    record('quasi_optimal_residual_inequality',
           max(row['continuous_residual_ratio']/row['quasi_optimal_factor_estimate'] - 1
               for row in rows), 1e-8)
    record('continuous_energy_inequality',
           max(row['X_error_estimate']/row['energy_bound'] - 1 for row in rows), 1e-8)
    return checks


def summarize(rows, counts):
    summary = []
    keys = ('A_s_estimate', 'B_s_estimate', 'gram_distortion', 'quasi_optimal_factor_estimate',
            'whitened_fit_condition', 'continuous_residual_ratio', 'X_error_estimate',
            'L2_spacetime_error', 'sampled_energy_bound_estimate')
    for method in METHODS:
        for count in counts:
            group = [row for row in rows if row['method'] == method and row['N'] == count]
            successes = sum(row['gram_target_met'] for row in group)
            n = len(group)
            summary_row = dict(method=method, N=count, repeats=n, gram_target_hits=successes,
                               gram_target_fraction=successes/n)
            for key in keys:
                quantiles = np.quantile([row[key] for row in group], [0.1, 0.5, 0.9])
                summary_row.update({f'{key}_{suffix}': value
                                    for suffix, value in zip(('p10', 'median', 'p90'), quantiles)})
            summary.append(summary_row)
    return summary


def plot_results(summary, reference, args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, ScalarFormatter

    fig, axes = plt.subplots(2, 2, figsize=(9.4, 6.4), sharex=True, layout='constrained')
    panels = (
        ('gram_distortion', 'Gram distortion', r'$\|H_N-I\|_2$', args.epsilon),
        ('gram_target_fraction', 'Runs meeting the Gram tolerance', 'Fraction of repeats', None),
        ('continuous_residual_ratio', 'Residual inflation from sampling', r'$R_N/R_\star$', 1.0),
        ('X_error_estimate', 'Solution error', r'$\|u-u_N\|_X$ (estimated)',
         reference['X_error_estimate']),
    )
    styles = (('#626974', 'o', '-'), ('#126878', 's', '-'),
              ('#b34b24', 'D', '-'), ('#5b4398', '^', '--'))
    for panel, (axis, (key, title, ylabel, threshold)) in enumerate(zip(axes.flat, panels)):
        for (method, label), (color, marker, line) in zip(METHODS.items(), styles):
            group = [row for row in summary if row['method'] == method]
            n = [row['N'] for row in group]
            if key == 'gram_target_fraction':
                axis.plot(n, [row[key] for row in group], line, color=color, marker=marker,
                          markersize=4, label=label)
            else:
                axis.plot(n, [row[key + '_median'] for row in group], line, color=color,
                          marker=marker, markersize=4, label=label)
                axis.fill_between(n, [row[key + '_p10'] for row in group],
                                  [row[key + '_p90'] for row in group], color=color,
                                  alpha=0.10, linewidth=0)
        axis.set_xscale('log', base=2)
        if key in ('gram_distortion', 'continuous_residual_ratio', 'X_error_estimate'):
            axis.set_yscale('log')
        else:
            axis.set_ylim(-0.05, 1.05)
        if threshold is not None:
            axis.axhline(threshold, color='0.4', linestyle=':', linewidth=0.9)
        axis.set_title(f'({chr(97 + panel)}) {title}', loc='left', fontsize=11)
        axis.set_ylabel(ylabel)
        axis.grid(which='major', color='0.88', linewidth=0.6)
        axis.spines[['top', 'right']].set_visible(False)
    for axis in axes[1]:
        axis.set_xlabel('Collocation points $N$')
        axis.xaxis.set_major_locator(FixedLocator(args.counts))
        axis.xaxis.set_major_formatter(ScalarFormatter())
    axes[0, 0].legend(frameon=False, fontsize=8, ncol=2)
    for extension in ('pdf', 'png'):
        fig.savefig(args.output/f'sampling_study.{extension}', dpi=220, facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--counts', type=int, nargs='+', default=[32, 64, 128, 256, 512, 1024, 2048, 4096])
    parser.add_argument('--repeats', type=int, default=64)
    parser.add_argument('--seed', type=int, default=20261122)
    parser.add_argument('--gram-order', type=int, default=20)
    parser.add_argument('--validation-order', type=int, default=32)
    parser.add_argument('--time-checks', type=int, default=201)
    parser.add_argument('--cells', type=int, default=16, help='Number of cells per unit-cube axis')
    parser.add_argument('--epsilon', type=float, default=0.5, help='Gram distortion tolerance')
    parser.add_argument('--output', type=Path, default=Path('results/sampling_study'))
    args = parser.parse_args()
    args.counts = sorted(set(args.counts))
    if any(n < 32 or n & (n - 1) for n in args.counts):
        parser.error('Sample counts must be powers of two of at least 32.')
    if not (args.validation_order > args.gram_order >= 12 and args.time_checks >= 21
            and args.cells >= 2 and args.repeats >= 1 and args.seed >= 0 and 0 < args.epsilon < 1):
        parser.error('Use validation-order > gram-order >= 12, time-checks >= 21, cells >= 2, '
                     'repeats >= 1, seed >= 0, and 0 < epsilon < 1.')

    triangular, gauss_q, gauss_weights, gauss_masses = setup_reference(args.gram_order)
    densities = cell_density(triangular, args.cells)
    c_star = solve_triangular(triangular[:-1, :-1], triangular[:-1, -1])
    reference = validate(TEST, c_star.reshape(TIME_DEGREE + 1, -1), TIME_DEGREE, SPACE_DEGREE,
                         args.validation_order, args.time_checks)
    streams = np.random.SeedSequence(args.seed).spawn(len(METHODS)*args.repeats)
    rows = []
    for method_index, (method, label) in enumerate(METHODS.items()):
        for repeat in range(args.repeats):
            stream = streams[method_index*args.repeats + repeat]
            seed = int(stream.generate_state(1)[0])
            sampled = sample(method, args.counts[-1], seed, triangular, gauss_q,
                             gauss_masses, densities, args.cells)
            for count in args.counts:
                rows.append(dict(method=method, repeat=repeat + 1, seed=seed,
                                 **evaluate(sampled[:count], triangular, reference, args)))
        print(f'{label} completed', flush=True)
    summary = summarize(rows, args.counts)
    checks = verify(triangular, gauss_q, gauss_weights, gauss_masses, reference, rows, args)
    m = len(triangular)
    metadata = {
        **{key: value for key, value in vars(args).items() if key != 'output'},
        'test': TEST, 'time_degree': TIME_DEGREE, 'space_degree': SPACE_DEGREE,
        'M': m - 1, 'm': m,
        'target_failure_probability': 0.05,
        'sufficient_gauss_leverage_count': math.ceil(3*m/args.epsilon**2*math.log(2*m/0.05)),
        'cell_density_min': float(densities.min()), 'cell_density_max': float(densities.max()),
        'reference_metrics': reference,
        'numpy_version': np.__version__,
    }
    write_csv(args.output/'sampling_runs.csv', rows)
    write_csv(args.output/'sampling_summary.csv', summary)
    write_csv(args.output/'sampling_verification.csv', checks)
    (args.output/'sampling_config.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    plot_results(summary, reference, args)
    failed = [check['check'] for check in checks if not check['passed']]
    if failed:
        raise ArithmeticError(f'Verification failed: {failed}')
    print(f'All {len(checks)} verification checks passed.')


if __name__ == '__main__':
    main()
