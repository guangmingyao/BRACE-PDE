# Recovered low-dimensional verification scripts

## Provenance
Both supplied archives, boundary_space_time(1).zip and Paper1_Benchmark.zip,
contain the same 47 Python modules (byte-for-byte identical across the two
archives). Recovered core modules, tests and experiments 1–4 were copied
unchanged to verification/paper1_source/. Unrelated historical applications
were intentionally omitted. The archived CSV files under
verification/paper1_verification/ were not modified.

## Independent rerun
Full-resolution experiments were executed on December 26, 2026 with Python
3.12.16, NumPy 2.3.5, SciPy 1.17.0, Matplotlib 3.10.8 and threadpoolctl 3.6.0.

| Study | Original settings | Result |
| --- | --- | --- |
| Lifting and stability | full profile | 21 lift records, 12 energy records, all checks passed |
| Fixed-space sampling | 4 methods, 64 replicates, 8 counts | 2,048 runs; all 12 verification checks passed |
| Coupled refinement | 2 methods, 64 replicates, 3 spaces, 9 counts | 3,456 runs; all 69 verification checks passed |
| Polynomial refinement | full profile | 21 fits; all 8 verification checks passed |
| PHS comparison | 3 spaces and three center designs for each PHS family | 21 fits; all 9 verification checks passed |

All 18 archived CSVs were compared against fresh outputs (see log).
All numerical fields agreed within relative tolerance 1e-7 and absolute
tolerance 1e-10, except for the maximizing time of three roundoff-only
polynomial approximations and a finite-difference verification estimate
that remained within its prescribed tolerance. These exceptions have no
effect on the reported error values, pass/fail decisions or sampling
thresholds. The 100D studies and other expensive high-dimensional replay
groups were not rerun in this recovery exercise.

The PHS median energy errors at M=30, 63, 108 reproduce the manuscript:
polynomial 3.690e-2, 2.418e-3, 9.732e-5; cubic PHS 6.559e-2,
2.913e-2, 1.606e-2; enriched PHS 7.117e-2, 2.708e-2, 1.622e-2.
The polynomial/PHS run records and all sampling thresholds agree with
the original archived data. Retain the original manuscript tables.

## Commands
From the repository root:
    python -m pip install -r requirements.txt
    python -m pip install -r verification/paper1_source/requirements.txt
    python replay_paper1.py
    python verify_paper1_replay.py

The replay saves new results to reproduction/paper1/, outside the archived
record. The comparison script checks matching columns, classifications,
numeric tolerance and the documented roundoff/verification exceptions.
