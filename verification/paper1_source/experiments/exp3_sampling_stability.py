"""Regenerate the fixed-space Gram study and joint sampling/degree refinement."""
from experiments._outputs import child, main

NAME = 'exp3_sampling_stability'


def generate(out, profile):
    quick = profile == 'quick'
    child('experiments._sampling_study', '--output', out/'fixed',
          *(['--counts', 64, 256, 1024, '--repeats', 4] if quick else []))
    child('experiments._coupled_refinement', '--output', out/'coupled',
          *(['--counts', 128, 512, 2048, '--repeats', 4] if quick else []))


if __name__ == '__main__':
    main(NAME, generate, __doc__)
