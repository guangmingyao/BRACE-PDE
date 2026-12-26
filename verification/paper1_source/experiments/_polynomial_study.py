"""Reference verification and polynomial degree refinement."""
import argparse
from pathlib import Path

import numpy as np

from core.basis_polynomial import design
from core.collocation import fit, solve
from core.diagnostics import (ROUNDOFF_THRESHOLD, finite_difference_derivatives, quadrature,
                              validate, write_csv)
from core.operators import ENERGY_CONSTANT, forcing_and_exact, manufactured_correction


BASELINE_DEGREES = ((0, 0), (1, 0), (1, 1), (1, 2), (2, 2), (3, 3))


def verification_checks(tests, fit_order, validation_order, time_checks):
    rng = np.random.default_rng(20261121)
    t = rng.uniform(0.1, 0.9, 64)
    x, y = rng.uniform(-0.9, 0.9, (2, len(t)))
    checks = []

    def record(test, check, error, tolerance):
        checks.append(dict(test=test, check=check, error=error,
                           tolerance=tolerance, passed=bool(error <= tolerance)))

    q_t, q_x, q_y, q_w = quadrature(5, 5)
    record('quadrature', 'normalized_polynomial_moment',
           abs(q_w@(q_t**3*q_x**4*q_y**2) - 1/60), 1e-14)
    record('quadrature', 'weight_sum', abs(q_w.sum() - 1), 1e-14)

    for test in tests:
        u, forcing = forcing_and_exact(t, x, y, test)

        def solution(points):
            return forcing_and_exact(*points.T, test)[0]

        (ut, _, _), lap = finite_difference_derivatives(solution, t, x, y)
        record(test, 'manufactured_operator_finite_difference',
               np.max(np.abs(ut - lap + u - forcing)), 2e-7)

    # Check all columns of the largest polynomial space in the sweep.
    def basis_values(points):
        return design(*points.T, 4, 7)[0]

    v, vx, vy, dv = design(t, x, y, 4, 7)
    (vt_fd, vx_fd, vy_fd), lap_fd = finite_difference_derivatives(basis_values, t, x, y)
    record('basis', 'operator_columns_finite_difference',
           np.max(np.abs(vt_fd - lap_fd + v - dv)), 2e-7)
    record('basis', 'gradient_columns_finite_difference',
           max(np.max(np.abs(vx_fd - vx)), np.max(np.abs(vy_fd - vy))), 2e-7)

    if 'polynomial' in tests:
        coefficients, info = fit('polynomial', 1, 0, fit_order)
        exact_coefficients = np.array([[1.0], [-1.0]])
        metrics = validate('polynomial', coefficients, 1, 0, validation_order, time_checks)
        record('polynomial', 'exact_coefficients',
               np.max(np.abs(coefficients - exact_coefficients)), 1e-12)
        record('polynomial', 'weighted_rank_deficiency', info['M'] - info['rank'], 0)
        record('polynomial', 'exact_reproduction_residual',
               metrics['continuous_residual'], 1e-12)
        record('polynomial', 'exact_reproduction_energy_error',
               metrics['X_error_estimate'], 1e-12)

    td, sd = 2, 3
    values = np.concatenate([
        design(np.zeros_like(t), x, y, td, sd)[0],
        *[design(t, np.full_like(x, sign), y, td, sd)[0] for sign in (-1, 1)],
        *[design(t, x, np.full_like(y, sign), td, sd)[0] for sign in (-1, 1)],
    ])
    record('basis', 'initial_and_lateral_correction_traces', np.max(np.abs(values)), 0)
    # Exercise both the paired-node assembly and the tensor validation path.
    for test in tests:
        coefficients, _ = fit(test, td, sd, fit_order)
        values, _, _, dvalues = design(q_t, q_x, q_y, td, sd)
        w, _, _, dw = manufactured_correction(q_t, q_x, q_y, test)
        c = coefficients.ravel()
        tensor = validate(test, coefficients, td, sd, 5, time_checks)
        record(test, 'tensor_vs_matrix_L2_error',
               abs(tensor['L2_spacetime_error'] - np.sqrt(q_w@((w - values@c)**2))), 1e-12)
        record(test, 'tensor_vs_matrix_residual',
               abs(tensor['continuous_residual'] - np.sqrt(q_w@((dw - dvalues@c)**2))), 1e-12)
    return checks


def quadrature_sensitivity(test, coefficients, info, nval, ntime):
    """Check the same fitted coefficients under refined validation rules."""
    td, sd, nfit = (info[key] for key in ('time_degree', 'space_degree', 'fit_order'))
    orders = sorted({16, 24, 32, nval})
    finest = orders[-1]
    fine_time = 2*ntime - 1
    quadrature_reference = validate(test, coefficients, td, sd, finest, ntime)
    reference = validate(test, coefficients, td, sd, finest, fine_time)
    checks = [
        ('validation_order', info,
         validate(test, coefficients, td, sd, order, ntime),
         quadrature_reference)
        for order in orders
    ]
    checks += [
        ('time_grid', info, validate(test, coefficients, td, sd, finest, count), reference)
        for count in sorted({ntime, fine_time})
    ]
    refined_coefficients, refined_info = fit(test, td, sd, nfit + 4)
    refined_metrics = validate(test, refined_coefficients, td, sd, finest, fine_time)
    checks.extend([
        ('fit_order', info, reference, refined_metrics),
        ('fit_order', refined_info, refined_metrics, refined_metrics),
    ])

    rows = []
    for kind, fit_info, metrics, ref in checks:
        differences = {
            f'relative_change_{key}': abs(metrics[key] - ref[key])/max(abs(ref[key]), ROUNDOFF_THRESHOLD)
            for key in ('continuous_residual', 'L2_spacetime_error', 'X_error_estimate')
        }
        rows.append({
            'check': kind, **fit_info, **metrics, **differences,
            'reference_fit_order': nfit + 4 if kind == 'fit_order' else nfit,
            'reference_validation_order': ref['validation_order'],
            'reference_time_checks': ref['time_checks'],
        })
    return rows


def plot_refinement(rows, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.25), layout='constrained')
    degrees = sorted({row['time_degree'] for row in rows})
    for degree, color, marker in zip(degrees, ('#176b7a', '#ab4d29', '#553c83'),
                                     ('o', 's', '^')):
        group = [row for row in rows if row['time_degree'] == degree]
        spatial_degree = [row['space_degree'] for row in group]
        error = [row['X_error_estimate'] for row in group]
        residual = [row['continuous_residual'] for row in group]
        size = [row['M'] for row in group]
        condition = [row['condition_number'] for row in group]
        options = dict(color=color, marker=marker, markersize=4, label=fr'$p_t={degree}$')
        axes[0].semilogy(spatial_degree, error, **options)
        axes[1].loglog(residual, error, linestyle='none', **options)
        axes[2].loglog(size, condition, **options)

    limit = np.array([min(row['continuous_residual'] for row in rows),
                      max(row['continuous_residual'] for row in rows)])
    axes[1].loglog(limit, ENERGY_CONSTANT*limit, '--', color='0.35', label=r'$C_E R_h$')
    axes[0].set(xticks=range(1, 8), xlabel=r'Spatial degree $p_s$',
                ylabel=r'Numerical estimate of $\|u-u_h\|_X$')
    axes[1].set(xlabel=r'Continuous residual estimate $R_h$', ylabel='Energy error estimate')
    axes[2].set(xlabel=r'Number of coefficients $M$', ylabel=r'Weighted design condition number')
    for axis, title in zip(axes, ('(a) Degree refinement', '(b) Residual and energy error',
                                 '(c) Conditioning')):
        axis.set_title(title, loc='left', fontsize=10)
        axis.grid(which='major', color='0.89', linewidth=0.6)
    axes[0].legend(frameon=False)
    axes[1].legend(frameon=False, fontsize=8)
    for extension in ('pdf', 'png'):
        path = output.with_suffix('.' + extension)
        fig.savefig(path, dpi=220, facecolor='white')
        print(f'Saved: {path}')
    plt.close(fig)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--test',choices=['polynomial','smooth','both'],default='both')
    p.add_argument('--fit-order',type=int,default=12)
    p.add_argument('--validation-order',type=int,help='Default: 22 for baseline, 32 for study')
    p.add_argument('--time-checks',type=int,help='Default: 101 for baseline, 201 for study')
    p.add_argument('--output',type=Path,help='Main CSV path')
    p.add_argument('--study',action='store_true',
                   help='Sweep the smooth test over time degrees 2–4 and spatial degrees 1–7')
    args=p.parse_args()
    nval = args.validation_order if args.validation_order is not None else (32 if args.study else 22)
    ntime = args.time_checks if args.time_checks is not None else (201 if args.study else 101)
    if min(args.fit_order, nval) < 1 or ntime < 2:
        p.error('quadrature orders must be positive and --time-checks must be at least 2')
    default_name = 'experiment2_refinement.csv' if args.study else 'experiment2_polynomial.csv'
    out = args.output or Path('results')/default_name
    tests=['polynomial','smooth'] if args.test=='both' else [args.test]
    rows, sensitivity = [], []
    for test in tests:
        degrees = BASELINE_DEGREES
        if args.study and test == 'smooth':
            degrees = [(td, sd) for td in range(2, 5) for sd in range(1, 8)]
        for td, sd in degrees:
            coefficients, info = fit(test, td, sd, args.fit_order)
            result = {**info, **validate(test, coefficients, td, sd, nval, ntime)}
            rows.append(result)
            print(f"{test:10s} (td,sd)=({td},{sd}) M={result['M']:2d} "
                  f"rank={result['rank']:2d} R={result['continuous_residual']:.3e} "
                  f"X={result['X_error_estimate']:.3e} "
                  f"bound={result['energy_bound']:.3e} cond={result['condition_number']:.2e}")
            if args.study and test == 'smooth' and sd == 7:
                sensitivity.extend(quadrature_sensitivity(test, coefficients, info, nval, ntime))
    write_csv(out, rows)
    if args.study:
        checks = verification_checks(tests, args.fit_order, nval, ntime)
        write_csv(out.with_name(f'{out.stem}_checks.csv'), checks)
        if sensitivity:
            write_csv(out.with_name(f'{out.stem}_quadrature.csv'), sensitivity)
            plot_refinement([row for row in rows if row['test'] == 'smooth'],
                            out.with_name(f'{out.stem}_figure'))
        failed = [row['check'] for row in checks if not row['passed']]
        if failed:
            p.exit(status=1, message=f"Verification checks failed: {', '.join(failed)}\n")


if __name__ == '__main__':
    main()
