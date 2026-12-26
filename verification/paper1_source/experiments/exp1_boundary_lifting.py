"""Check exact and pair-averaged Dirichlet lifts against manufactured traces."""
from functools import partial

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from core.diagnostics import write_csv
from core.lifting import boolean_extension, initial_boundary_lift, pair_extension
from experiments._outputs import main

NAME = 'exp1_boundary_lifting'
CASES = ('additive', 'single_pair', 'all_pairs')


def spatial_profile(case, x, pairs):
    if case == 'additive':
        return np.sum(x**2, axis=1)
    active = pairs[:1] if case == 'single_pair' else pairs
    return sum((x[:, i]*x[:, j])**2 for i, j in active)


def study(dimension, per_face, seed, exact):
    pairs = [(i, i + dimension//2) for i in range(dimension//2)]
    generator = np.random.default_rng(seed + dimension)
    box_points = generator.uniform(-1, 1, (per_face, dimension))
    face_clouds = []
    for axis in range(dimension):
        for side in (-1, 1):
            face = box_points.copy()
            face[:, axis] = side
            face_clouds.append(face)
    boundary_points = np.vstack(face_clouds)
    times = generator.uniform(0, 1, len(boundary_points))

    def initial(x):
        return 1 + np.sum(x, axis=1)/dimension

    def evaluate(method, extend, points, t, case):
        def boundary(tb, xb):
            if np.any(np.max(np.abs(xb), axis=1) != 1):
                raise ValueError('The prescribed trace expects points on the boundary.')
            return initial(xb) + tb*spatial_profile(case, xb, pairs)

        prediction = initial_boundary_lift(initial, boundary, t, points, extend)
        return np.max(np.abs(prediction - boundary(t, points)))

    def inspect(method, extend, queries):
        for case in CASES:
            pair_count = len(pairs)
            if method == 'exact' or case == 'additive' or pair_count == 1:
                bound = 0.0
            elif case == 'single_pair':
                bound = 1/pair_count
            else:
                bound = (pair_count - 1)/pair_count
            error = evaluate(method, extend, boundary_points, times, case)
            t0 = np.zeros(len(box_points))
            def compatible_trace(t, x):
                return initial(x) + t*spatial_profile(case, x, pairs)
            initial_error = np.max(np.abs(
                initial_boundary_lift(initial, compatible_trace, t0, box_points, extend)
                - initial(box_points)
            ))
            witness = np.zeros((1, dimension))
            witness[0, 1] = 1
            witness_error = evaluate(method, extend, witness, np.ones(1), case)
            yield dict(
                dimension=dimension, case=case, method=method, seed=seed + dimension,
                boundary_points=len(times), initial_points=len(t0), trace_queries_per_point=queries,
                sampled_boundary_error=error, witness_boundary_error=witness_error,
                theoretical_bound=bound, initial_error=initial_error,
                passed=bool(max(error, witness_error) <= bound + 2e-12 and initial_error <= 2e-12),
            )

    yield from inspect('pair_average', partial(pair_extension, pairs=pairs), 4*dimension)
    if exact:
        yield from inspect('exact', boolean_extension, 3**dimension - 1)


def generate(out, profile):
    dimensions = (2, 4) if profile == 'quick' else (2, 4, 6, 8)
    rows = [row for d in dimensions for row in study(
        d, 64 if profile == 'quick' else 512, 20261120, exact=d <= 6
    )]
    write_csv(out/'boundary_lifting.csv', rows)
    if not all(row['passed'] for row in rows):
        raise ArithmeticError('An initial trace or boundary bound check failed.')

    fig, ax = plt.subplots(figsize=(6, 3.2), layout='constrained')
    for case, color, label in [('single_pair', '#126c70', 'One interacting pair'),
                               ('all_pairs', '#a64827', 'All disjoint pairs')]:
        group = [r for r in rows if r['method'] == 'pair_average' and r['case'] == case]
        ax.plot(dimensions, [r['sampled_boundary_error'] for r in group], 'o-',
                color=color, label=label)
        ax.plot(dimensions, [r['theoretical_bound'] for r in group], ':', color=color)
    ax.set(xlabel='Spatial dimension', ylabel='Maximum boundary discrepancy', xticks=dimensions)
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    for extension in ('pdf', 'png'):
        fig.savefig(out/f'boundary_lifting.{extension}', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    main(NAME, generate, __doc__)
