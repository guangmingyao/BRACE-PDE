# BRACE-PDE

**Boundary-aware Residual Approximation with Compressed Enrichment**

Research software and numerical evidence for the companion work on
operator-adapted approximation of high-dimensional linear parabolic equations
with Dirichlet conditions. BRACE-PDE separates prescribed traces from the
unknown correction, generates data-informed shifted inverse directions,
compresses using function values and operator actions, and recovers the
time-dependent coefficients by sequential strong residual minimization.

The examples are intended to test a range of operators and solution
structures, not to imply a general solution of the curse of dimensionality.

## Citation

If you use BRACE-PDE in your research, please cite:

Guangming Yao (2026). *BRACE-PDE: Boundary-aware residual approximation with compressed operator-adapted enrichment 
for high-dimensional parabolic equations*. arXiv:2612.43131.

**Preprint:** https://arxiv.org/abs/2612.43131

### BibTeX

```bibtex
@misc{yao2026bracepde,
  author        = {Yao, Guangming},
  title         = {{BRACE-PDE}: Boundary-aware residual
                   approximation with compressed operator-adapted
                   enrichment for high-dimensional parabolic equations},
  year          = {2026},
  eprint        = {2612.43131},
  archivePrefix = {arXiv},
  primaryClass  = {math.NA},
  url           = {https://arxiv.org/abs/2612.43131}
}
```

## Quick start

Use Python 3.12 (the archived environment is recorded in
`solver/ENVIRONMENT.txt` and `solver/requirements-lock.txt`).

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python reproduce.py smoke
```

On macOS/Linux, activate with `source .venv/bin/activate` instead.
For version-pinned dependencies, use `python -m pip install -r solver/requirements-lock.txt`.

The smoke test runs all unit tests and a small B1 numerical pilot. The pilot
is a functional test, not a claim of research accuracy.

## Benchmark problems

| ID | PDE / feature |
|---|---|
| B1 | Heat equation |
| B2 | Reaction--diffusion |
| B3 | Correlated diffusion |
| B4 | Nonseparable manufactured solution |
| B5 | Heat equation with nonsmooth initial data |
| B6 | Absorbing advection--diffusion |
| B7 | Heterogeneous ridge diffusion |
| B8 | Block Fokker--Planck equation |
| B9 | Variable-coefficient problem with overlapping coordinate interactions |

Definitions for B1--B5 are in `solver/benchmarks.py`. B6, B7, B8 and B9
are defined in `solver/b6_reference.py`, `solver/b7_solver.py`,
`solver/b8_data.py`, and `solver/b9_data.py`, respectively.
The reference solution is for validation, not a training snapshot.

## Reproduce the results

Regenerate the manuscript tables and figures using the archived raw records:

```powershell
python reproduce.py report
```

This updates derived summaries and the generated figure/table files; it does
not rerun the PDEs or change the archived raw records. The completed
SI--OA comparisons for B6--B8 are included in the 8D table.

To see the original experiment groups and exact command lines:

```powershell
python reproduce.py list
python reproduce.py plan
```

To independently rerun selected groups:

```powershell
python reproduce.py replay --groups original8_replication
python reproduce.py replay --groups legacy_extension8
python reproduce.py replay --groups b9_confirm b9_independent
```

New solves write to `reproduction/`, not the archived raw-result directories.
A full replay is available via:

```powershell
python reproduce.py full --memory-gb 16 --timeout 3600
python reproduce.py report --source replay
```

Full replay is expensive and may take many hours or longer; resource controls
apply to the isolated unified and B9 drivers, not every auxiliary script.
The archived protocols record failures and resource limits. Do not equate a
completed job with accuracy. Near-roundoff errors and timing can differ by
machine and dependency version. Report generation from a partial replay
requires all the groups used by the corresponding report.

The independently implemented low-dimensional energy and boundary-lift
checks can be run with `python reproduce.py verify`. These rechecks update
derived files in `verification/recheck/`.

The original low-dimensional verification scripts have also been recovered
and are included in `verification/paper1_source/`. To rerun the full
boundary-lift, energy, randomized sampling, joint refinement and polynomial/PHS
studies, install the additional dependencies and execute:

```powershell
python -m pip install -r verification/paper1_source/requirements.txt
python replay_paper1.py
python verify_paper1_replay.py
```

Use `python replay_paper1.py --only sampling dictionaries` to rerun just the
sampling and dictionary experiments, or add `--profile quick` for an
installation check with reduced settings. New results go to
`reproduction/paper1/` (or `reproduction/paper1_quick/`); archived data
remain unchanged. See [the verification-source notes](verification/paper1_source/README.md).

## Repository layout

```text
solver/                       PDE definitions, numerical methods, tests
solver/results/               Frozen plans, raw records, derived summaries
verification/                 Independent checks, historical data and recovered source
report/                       Matched controls and B9 confirmation summaries
manuscript/tables/            Generated LaTeX table-row files
manuscript/figures/           Generated and archived scientific figures
manuscript/profile_code/      Reference profile visualization code
manuscript/manuscript_results/ Historical benchmark evidence
experiments/b9_refinement/    Separate exploratory parameter-refinement study
reproduce.py                  Cross-platform reproduction entry point
requirements.txt             Dependencies
replay_b9_refinement.py       Reproduce separate numerical parameter study
replay_paper1.py              Replay original low-dimensional verification
verify_paper1_replay.py       Compare full replay CSVs with original records
CITATION.cff                  Provisional research-software citation
```

The current edited manuscript itself is **not** included, to avoid circulating
an obsolete draft. The numerical inputs required by the paper and the plotting
scripts are retained.

## Interpretation and limitations

The fixed sine baseline and the historical SI--OA comparator are not full
tensor-product solvers. The 8D SI--OA extension retains the original OA rank
cap of 12 and sampled trace treatment; its B7 and B8 actions use their full
variable-coefficient operators. The BRACE B7 results use a deterministic
conditional-moment assembly, with multiple independent validation quadratures.
The structured and SI--OA B7 comparisons use randomized spatial samples.
Rank caps are not necessarily attained ranks, and method-level comparisons
do not hold work or attained rank fixed.

B6--B8 demonstrate accurate approximations for particular structures at 100D.
Direct model-aware controls can be more accurate. The original B9 confirmation
remains a challenging overlap-interaction example (approximately 2.5% in 8D,
4.4% in 16D). A separate fresh-seed comparison at 8192 training/validation
points confirms that increasing the product profiles from 8 to 12 and
reducing the product-construction shift from d to d/4 improves median errors
from 1.94% to 1.60% in 8D and from 2.97% to 2.59% in 16D at rank 64.
These refinements cost additional setup time and do not replace the
original numerical study. See [the refinement records and commands](experiments/b9_refinement/README.md). Recovery-only timings
exclude construction costs and are not end-to-end speedup evidence.


