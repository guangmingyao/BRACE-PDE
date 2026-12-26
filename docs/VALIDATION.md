# Validation of this repository snapshot

- 54 unit tests pass, including the generalized SI--OA regression and
  finite-difference checks of B9 degree-four and degree-five product actions.
- `python reproduce.py smoke` completed the small B1 solve.
- `python reproduce.py plan` successfully expanded every archived primary
  group, including the previously separate SI--OA extension.
- `python reproduce.py report` regenerated the original six main tables and
  manuscript figures with the completed B6--B8 SI--OA entries included.
- `python reproduce.py verify` completed the independent two-dimensional
  verification and B6 lift audit.
- All 12 exploratory B9 configurations and 12 fresh paired confirmation
  configurations completed; see experiments/b9_refinement.
- The SHA-256 of solver/b9_data.py is
  a1abd7f4a163a7e7d4fcc17626b6a423634b16449a58ee7e9a40c109444e8c9e,
  identical to the original B9 definition.

The full expensive replay of all historical primary and scaling experiments
was not rerun from scratch for this repository assembly; archived raw data
and exact run plans are included. The original low-dimensional verification source has now been recovered.
Full numerical replays of experiments 1–4 were performed separately with
Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, Matplotlib 3.10.8 and
threadpoolctl 3.6.0. Seven recovered-source tests passed, as did all
12 fixed-space, 69 coupled-refinement and 9 PHS verification checks.
All 18 archived CSV files matched the regenerated files within
relative tolerance 1e-7 and absolute tolerance 1e-10, with two explained
exceptions: maximizing time for roundoff-level polynomial errors, and
verification-only finite-difference estimates within their prescribed
tolerances. All table results and sampling thresholds were reproduced.
See [the recovery notes](PAPER1_RECOVERY.md) and the
[comparison log](paper1_replay_comparison.log).
