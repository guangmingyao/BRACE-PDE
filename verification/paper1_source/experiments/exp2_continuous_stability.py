"""Verify the residual-to-energy comparison and polynomial reproduction."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from core.collocation import solve
from core.diagnostics import write_csv
from core.operators import ENERGY_CONSTANT
from experiments._outputs import main
from experiments._polynomial_study import BASELINE_DEGREES, verification_checks

NAME = 'exp2_continuous_stability'


def generate(out, profile):
    order, slices = (18, 61) if profile == 'quick' else (32, 201)
    tests = ('polynomial', 'smooth')
    rows = [solve(test, td, sd, 12, order, slices)
            for test in tests for td, sd in BASELINE_DEGREES]
    for row in rows:
        row['energy_bound_check'] = bool(row['X_error_estimate'] <= row['energy_bound'] + 1e-12)
    checks = verification_checks(tests, 12, order, slices)
    write_csv(out/'continuous_stability.csv', rows)
    write_csv(out/'verification.csv', checks)
    if not all(row['energy_bound_check'] for row in rows) or not all(row['passed'] for row in checks):
        raise ArithmeticError('A verification check failed.')

    fig, ax = plt.subplots(figsize=(5.5, 3.4), layout='constrained')
    significant = [row for row in rows if row['continuous_residual'] > 1e-13]
    for test, color, marker in [('smooth', '#126c70', 'o'), ('polynomial', '#a64827', 's')]:
        group = [row for row in significant if row['test'] == test]
        ax.loglog([row['continuous_residual'] for row in group],
                  [row['X_error_estimate'] for row in group], linestyle='none',
                  marker=marker, color=color, label=test.capitalize())
    residuals = [row['continuous_residual'] for row in significant]
    limits = np.array([min(residuals), max(residuals)])
    ax.loglog(limits, ENERGY_CONSTANT*limits, ':', color='0.4', label=r'Energy bound $C_E R$')
    ax.set(xlabel='Estimated continuous residual', ylabel='Estimated energy error')
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    for extension in ('pdf', 'png'):
        fig.savefig(out/f'continuous_stability.{extension}', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    main(NAME, generate, __doc__)
