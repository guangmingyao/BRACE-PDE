"""Regenerate polynomial degree convergence and the matched-size PHS comparison."""
from experiments._outputs import child, main

NAME = 'exp4_degree_convergence'


def generate(out, profile):
    quick = profile == 'quick'
    child('experiments._polynomial_study', '--study', '--test', 'smooth',
          '--output', out/'polynomial'/'experiment2_refinement.csv',
          *(['--validation-order', 18, '--time-checks', 61] if quick else []))
    child('experiments._phs_study', '--output', out/'phs',
          *(['--time-checks', 61] if quick else []))


if __name__ == '__main__':
    main(NAME, generate, __doc__)
