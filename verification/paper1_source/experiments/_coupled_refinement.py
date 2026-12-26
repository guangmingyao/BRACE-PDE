"""Refine the trial space and collocation sample for the smooth 2D benchmark."""
import argparse
import json
from pathlib import Path

import numpy as np
import scipy
from scipy.linalg import solve_triangular
from scipy.stats import qmc

from core.basis_polynomial import design
from core.diagnostics import quadrature, validate, write_csv
from core.operators import ENERGY_CONSTANT, manufactured_correction
from core.gram_matrix import prefix_gram_endpoints, to_domain, whiten
from ._sampling_study import TEST, TIME_DEGREE


SPACE_DEGREES = (3, 5, 7)
METHODS = {'uniform': 'Uniform IID', 'sobol': 'Scrambled Sobol'}
GRAM_TOLERANCE = 0.5
RESIDUAL_RATIO_LIMIT = 1.05
ENERGY_RATIO_LIMIT = 1.10
PASS_FRACTION = 0.95


def column_indices(space_degree):
    """Find a smaller space's columns in the largest space, in its own order."""
    largest = SPACE_DEGREES[-1]
    indices = [index for index, (i, j) in enumerate(
        (i, j) for i in range(largest + 1) for j in range(largest + 1 - i)
    ) if i + j <= space_degree]
    largest_spatial_size = (largest + 1)*(largest + 2)//2
    indices = np.concatenate([
        np.asarray(indices) + time_index*largest_spatial_size
        for time_index in range(TIME_DEGREE + 1)
    ])
    return np.append(indices, (TIME_DEGREE + 1)*largest_spatial_size)


def residual_columns(t, x, y, degree):
    *_, operator = design(t, x, y, TIME_DEGREE, degree)
    *_, target = manufactured_correction(t, x, y, TEST)
    return np.column_stack((operator, target))


def reference_columns(order):
    t, x, y, weights = quadrature(order, order)
    return residual_columns(t, x, y, SPACE_DEGREES[-1])*np.sqrt(weights)[:, None]


def validation(coefficients, degree, order, time_checks):
    return validate(TEST, coefficients.reshape(TIME_DEGREE + 1, -1),
                    TIME_DEGREE, degree, order, time_checks)


def make_reference(degree, columns, finer_columns, args, checks):
    indices = column_indices(degree)
    weighted = columns[:, indices]
    triangular = np.linalg.qr(weighted, mode='r')
    if np.linalg.matrix_rank(triangular) != len(indices):
        raise ArithmeticError(f'Degree {degree} reference matrix is rank deficient.')
    coefficients = solve_triangular(triangular[:-1, :-1], triangular[:-1, -1])
    metrics = validation(coefficients, degree, args.validation_order, args.time_checks)
    refined = validation(coefficients, degree, args.validation_order + 8,
                         2*args.time_checks - 1)
    fine_basis = whiten(finer_columns[:, indices], triangular)
    record(checks, degree, 'reference_gram_refinement',
           np.linalg.norm(fine_basis.T@fine_basis - np.eye(len(indices)), ord=2), 1e-8)
    record(checks, degree, 'reference_residual_from_qr',
           abs(metrics['continuous_residual']/abs(triangular[-1, -1]) - 1), 1e-8)
    for key in ('continuous_residual', 'L2_spacetime_error', 'X_error_estimate'):
        record(checks, degree, f'refined_reference_{key}',
               abs(metrics[key]/refined[key] - 1), 1e-3)
    return triangular, dict(space_degree=degree, time_degree=TIME_DEGREE,
                            M=len(indices) - 1, m=len(indices), **metrics)


def sample_unit_cube(method, count, seed):
    if method == 'uniform':
        return np.random.default_rng(seed).random((count, 3))
    if method == 'sobol':
        return qmc.Sobol(d=3, scramble=True, seed=seed).random_base2(count.bit_length() - 1)
    raise ValueError(method)


def evaluate(reduced, count, reference_r, reference, args):
    """Solve from the QR factor of the augmented sampled residual matrix."""
    m = len(reduced)
    lower, upper = prefix_gram_endpoints(reduced, count)
    distortion = max(1 - lower, upper - 1)
    b, _, rank, _ = np.linalg.lstsq(reduced[:, :-1], reduced[:, -1],
                                     rcond=count*np.finfo(float).eps)
    coefficients = solve_triangular(
        reference_r[:-1, :-1], reference_r[:-1, -1] + reference_r[-1, -1]*b,
    )
    degree = reference['space_degree']
    metrics = validation(coefficients, degree, args.validation_order, args.time_checks)
    optimum = reference['continuous_residual']
    residual_ratio = metrics['continuous_residual']/optimum
    energy_ratio = metrics['X_error_estimate']/reference['X_error_estimate']
    quasi_factor = np.sqrt(upper/lower) if lower > 0 else np.inf
    return {
        'time_degree': TIME_DEGREE, 'space_degree': degree, 'N': count,
        'M': m - 1, 'm': m, 'N_over_M': count/(m - 1), 'trial_rank': rank,
        'A_s_estimate': lower, 'B_s_estimate': upper, 'gram_distortion': distortion,
        'gram_pass': distortion <= GRAM_TOLERANCE, 'quasi_optimal_factor': quasi_factor,
        'sampled_residual': abs(reference_r[-1, -1])*np.linalg.norm(
            reduced[:, -1] - reduced[:, :-1]@b,
        )/np.sqrt(count),
        'continuous_residual_ratio': residual_ratio,
        'residual_ratio_from_qr': np.sqrt(1 + b@b),
        'energy_error_ratio': energy_ratio,
        'accuracy_pass': residual_ratio <= RESIDUAL_RATIO_LIMIT and energy_ratio <= ENERGY_RATIO_LIMIT,
        **metrics,
    }, coefficients


def record(checks, degree, name, error, tolerance):
    checks.append(dict(space_degree=degree, check=name, error=error,
                       tolerance=tolerance, passed=bool(error <= tolerance)))


def run_study(args, references, checks):
    seeds = np.random.SeedSequence(args.seed).spawn(len(METHODS)*args.repeats)
    indices_by_degree = {degree: column_indices(degree) for degree in SPACE_DEGREES}
    rows = []
    for method_index, (method, label) in enumerate(METHODS.items()):
        for repeat in range(args.repeats):
            seed = int(seeds[method_index*args.repeats + repeat].generate_state(1)[0])
            t, x, y = to_domain(sample_unit_cube(method, args.counts[-1], seed))
            values = residual_columns(t, x, y, SPACE_DEGREES[-1])
            for degree, (reference_r, reference) in references.items():
                selected = values[:, indices_by_degree[degree]]
                psi = whiten(selected, reference_r)
                reduced = np.empty((0, psi.shape[1]))
                start = 0
                for count in args.counts:
                    # Orthogonal elimination of earlier rows preserves the least-squares
                    # objective and the singular values of the augmented sample matrix.
                    reduced = np.linalg.qr(np.vstack((reduced, psi[start:count])), mode='r')
                    result, coefficients = evaluate(reduced, count, reference_r, reference, args)
                    rows.append(dict(method=method, repeat=repeat + 1, seed=seed, **result))
                    if repeat == 0 and (count == args.counts[0] or count == args.counts[-1]):
                        verify_fit(checks, method, degree, count, psi, selected, coefficients, result)
                    start = count
                if repeat == 0:
                    direct = residual_columns(t[:32], x[:32], y[:32], degree)
                    record(checks, degree, f'{method}_nested_operator_columns',
                           np.max(np.abs(direct - selected[:32])), 1e-12)
            if (repeat + 1) % 8 == 0 or repeat + 1 == args.repeats:
                print(f'{label} {repeat + 1}/{args.repeats} completed', flush=True)
    return rows


def verify_fit(checks, method, degree, count, psi, selected, coefficients, result):
    """Compare the prefix calculation with a direct fit on the original columns."""
    raw = selected[:count]
    direct, *_ = np.linalg.lstsq(raw[:, :-1], raw[:, -1], rcond=None)
    raw_sample_error = np.linalg.norm(raw[:, -1] - raw[:, :-1]@direct)/np.sqrt(count)
    relative_pred_diff = np.linalg.norm(raw[:, :-1]@(coefficients - direct))/np.linalg.norm(raw[:, -1])
    record(checks, degree, f'{method}_direct_fit_prediction_N{count}', relative_pred_diff, 1e-7)
    record(checks, degree, f'{method}_direct_fit_residual_N{count}',
           abs(result['sampled_residual']/raw_sample_error - 1), 1e-6)
    direct_gram = psi[:count].T@psi[:count]/count
    extreme = np.linalg.eigvalsh(direct_gram)[[0, -1]]
    record(checks, degree, f'{method}_direct_gram_N{count}',
           np.max(np.abs(extreme - [result['A_s_estimate'], result['B_s_estimate']])), 1e-10)


def verify_all(checks, rows):
    for degree in SPACE_DEGREES:
        group = [row for row in rows if row['space_degree'] == degree]
        record(checks, degree, 'all_fits_full_column_rank',
               max(row['M'] - row['trial_rank'] for row in group), 0)
        record(checks, degree, 'independent_validation_vs_qr_residual_ratio',
               max(abs(row['continuous_residual_ratio']/row['residual_ratio_from_qr'] - 1)
                   for row in group), 1e-7)
        record(checks, degree, 'discrete_quasi_optimality',
               max(row['continuous_residual_ratio']/row['quasi_optimal_factor'] - 1
                   for row in group), 1e-7)
        record(checks, degree, 'continuous_energy_bound',
               max(row['X_error_estimate']/(ENERGY_CONSTANT*row['continuous_residual']) - 1
                   for row in group), 1e-7)


def summarize(rows, counts):
    metrics = ('A_s_estimate', 'B_s_estimate', 'gram_distortion', 'quasi_optimal_factor',
               'continuous_residual_ratio', 'energy_error_ratio', 'X_error_estimate',
               'L2_spacetime_error')
    output = []
    for method in METHODS:
        for degree in SPACE_DEGREES:
            for count in counts:
                group = [row for row in rows if row['method'] == method
                         and row['space_degree'] == degree and row['N'] == count]
                n = len(group)
                gram_hits = sum(row['gram_pass'] for row in group)
                accuracy_hits = sum(row['accuracy_pass'] for row in group)
                summary = dict(method=method, space_degree=degree, M=group[0]['M'],
                               N=count, N_over_M=group[0]['N_over_M'], repeats=n,
                               gram_hits=gram_hits, gram_fraction=gram_hits/n,
                               accuracy_hits=accuracy_hits, accuracy_fraction=accuracy_hits/n)
                for key in metrics:
                    quantiles = np.quantile([row[key] for row in group], [0.1, 0.5, 0.9])
                    summary.update({f'{key}_{suffix}': value for suffix, value in
                                    zip(('p10', 'median', 'p90'), quantiles)})
                output.append(summary)
    return output


def thresholds(summary):
    output = []
    for method in METHODS:
        for degree in SPACE_DEGREES:
            group = [row for row in summary if row['method'] == method and row['space_degree'] == degree]
            size = group[0]['M']
            thresholds_row = dict(method=method, space_degree=degree, M=size, max_N=group[-1]['N'])
            for key in ('accuracy', 'gram'):
                # Require the criterion to keep holding at every larger tested count.
                first = None
                for row in reversed(group):
                    if row[key + '_fraction'] < PASS_FRACTION:
                        break
                    first = row
                thresholds_row.update({
                    key + '_N': first['N'] if first else None,
                    key + '_N_over_M': first['N_over_M'] if first else None,
                    key + '_hits_at_threshold': first[key + '_hits'] if first else None,
                })
            output.append(thresholds_row)
    return output


def plot_results(summary, references, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import ScalarFormatter

    fig, axes = plt.subplots(2, 3, figsize=(11, 5.9), sharex=True, sharey='col',
                             layout='constrained')
    panels = (
        ('gram_fraction', 'Gram tolerance', 'Pass fraction'),
        ('continuous_residual_ratio_median', 'Median excess residual', r'$R_N/R_\star-1$'),
        ('X_error_estimate_median', 'Median solution error', r'$\|u-u_N\|_X$ (estimated)'),
    )
    styles = (('#516475', 'o'), ('#126c70', 's'), ('#a64827', '^'))
    for row_index, (method, method_label) in enumerate(METHODS.items()):
        for column, (key, title, ylabel) in enumerate(panels):
            axis = axes[row_index, column]
            for (degree, (_, reference)), (color, marker) in zip(references.items(), styles):
                group = [row for row in summary if row['method'] == method
                         and row['space_degree'] == degree]
                x = [row['N_over_M'] for row in group]
                y = np.array([row[key] for row in group])
                if column == 1:
                    y = np.maximum(1e-12, y - 1)
                axis.plot(x, y, color=color, marker=marker, markersize=3.5, label=f"M = {reference['M']}")
                if column == 2:
                    axis.axhline(reference['X_error_estimate'], color=color,
                                 linestyle=':', linewidth=0.8, alpha=0.8)
            if column == 0:
                axis.axhline(PASS_FRACTION, linestyle=':', linewidth=0.8, color='0.35')
                axis.set_ylim(-0.05, 1.05)
            if column == 1:
                axis.axhline(RESIDUAL_RATIO_LIMIT - 1, linestyle=':', linewidth=0.8, color='0.35')
            if column > 0:
                axis.set_yscale('log')
            if column == 0:
                axis.set_title(f'{method_label} / {title}', fontsize=10, loc='left')
            elif row_index == 0:
                axis.set_title(title, fontsize=10, loc='left')
            if row_index == 1:
                axis.set_xlabel('Oversampling ratio $N/M$')
            axis.set_ylabel(ylabel)
            axis.set_xscale('log', base=2)
            axis.set_xticks((2, 8, 32, 128, 512))
            axis.xaxis.set_major_formatter(ScalarFormatter())
            axis.grid(which='major', color='0.9', linewidth=0.6)
            axis.spines[['top', 'right']].set_visible(False)
    axes[0, 1].legend(ncol=3, frameon=False, fontsize=8, loc='upper right')
    for extension in ('pdf', 'png'):
        fig.savefig(output/f'coupled_refinement.{extension}', dpi=220, facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--counts', type=int, nargs='+',
                        default=[128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768])
    parser.add_argument('--repeats', type=int, default=64)
    parser.add_argument('--seed', type=int, default=20261123)
    parser.add_argument('--gram-order', type=int, default=20)
    parser.add_argument('--validation-order', type=int, default=32)
    parser.add_argument('--time-checks', type=int, default=201)
    parser.add_argument('--output', type=Path, default=Path('results/coupled_refinement'))
    args = parser.parse_args()
    args.counts = sorted(set(args.counts))
    if any(n < 128 or n & (n - 1) for n in args.counts):
        parser.error('Sample counts must be powers of two of at least 128.')
    if not (args.validation_order > args.gram_order >= 12 and args.time_checks >= 21
            and args.repeats >= 1 and args.seed >= 0):
        parser.error('Use validation-order > gram-order >= 12, time-checks >= 21, repeats >= 1, and seed >= 0.')

    checks = []
    columns = reference_columns(args.gram_order)
    finer_columns = reference_columns(args.validation_order)
    references = {degree: make_reference(degree, columns, finer_columns, args, checks)
                  for degree in SPACE_DEGREES}
    rows = run_study(args, references, checks)
    verify_all(checks, rows)
    summary = summarize(rows, args.counts)
    table = thresholds(summary)
    write_csv(args.output/'coupled_runs.csv', rows)
    write_csv(args.output/'coupled_summary.csv', summary)
    write_csv(args.output/'coupled_reference.csv', [info for _, info in references.values()])
    write_csv(args.output/'coupled_thresholds.csv', table)
    write_csv(args.output/'coupled_verification.csv', checks)
    config = {
        **{key: value for key, value in vars(args).items() if key != 'output'},
        'gram_tolerance': GRAM_TOLERANCE, 'residual_ratio_limit': RESIDUAL_RATIO_LIMIT,
        'energy_error_ratio_limit': ENERGY_RATIO_LIMIT, 'pass_fraction': PASS_FRACTION,
        'numpy_version': np.__version__, 'scipy_version': scipy.__version__,
    }
    (args.output/'coupled_config.json').write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')
    plot_results(summary, references, args.output)
    failed = [f"{check['space_degree']} {check['check']}" for check in checks if not check['passed']]
    if failed:
        raise ArithmeticError(f'Verification failed: {failed}')
    print(f'All {len(checks)} verification checks passed.')


if __name__ == '__main__':
    main()
