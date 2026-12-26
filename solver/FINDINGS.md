# Numerical findings: unified B1–B8 study

All listed errors are relative space–time RMS in the unchanged problems. Three fresh seeds (314, 414, 514) form the main 8D controlled study. Scaling results are one-seed pilots. No best-seed or best-rank selection is used. Previous B6 standalone kernel runs are separate from the main data.

## Main 8D results (medians)
| Case | Seeds | Structured strong | Structured Galerkin | Legacy strong | Legacy Galerkin | Single cap32 | Many single cap32 | Repeated cap32 | Repeated cap64 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B1 | 3 | 3.161e-13 | 2.161e-06 | 3.481e-05 | 3.479e-05 | 7.588e-04 | 2.086e-07 | 1.881e-08 | 1.881e-08 |
| B2 | 3 | 1.873e-09 | 3.315e-06 | 1.134e-02 | 1.105e-02 | 8.859e-04 | 8.907e-04 | 1.321e-03 | 1.873e-09 |
| B3 | 3 | 5.150e-16 | 1.393e-08 | 7.931e-07 | 2.499e-06 | 1.707e-13 | 1.388e-13 | 3.220e-08 | 7.905e-14 |
| B4 | 3 | 3.092e-01 | 3.092e-01 | 2.893e-06 | 1.759e-04 | 1.529e-02 | 1.572e-02 | 9.627e-03 | 3.413e-08 |
| B5 | 3 | 6.547e-03 | 6.547e-03 | 6.547e-03 | 6.547e-03 | 1.308e-03 | 2.041e-05 | 2.041e-05 | 2.041e-05 |
| B6 | 3 | 1.838e+00 | — | — | — | 1.529e-01 | 1.864e-03 | 1.332e-06 | 6.342e-07 |
| B7 | 3 | 5.975e-01 | — | — | — | 1.192e-09 | 1.192e-09 | 1.372e-09 | 1.192e-09 |
| B8 | 3 | 6.325e-01 | — | — | — | 6.507e-03 | 3.556e-04 | 3.159e-04 | 1.162e-05 |

The structured and legacy strong/Galerkin contrasts reproduce the spirit of the original four comparisons, using the new declared common time settings. The mathematical number of raw candidates is matched between many-single and repeated, not necessarily execution time or attained rank.

## Repeated cap64: rank, seed variability and diagnostics
| Case | Median rank | Min error | Median error | Max error | Projection median | Correction-relative median | Initial-relative median |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B1 | 1.400e+01 | 1.870e-08 | 1.881e-08 | 1.892e-08 | 1.724e-08 | 5.563e-09 | 0.000e+00 |
| B2 | 3.700e+01 | 1.859e-09 | 1.873e-09 | 1.879e-09 | 9.612e-14 | 5.030e-10 | 0.000e+00 |
| B3 | 5.200e+01 | 6.102e-14 | 7.905e-14 | 8.425e-14 | 7.409e-14 | 1.423e-13 | 0.000e+00 |
| B4 | 4.400e+01 | 3.412e-08 | 3.413e-08 | 3.426e-08 | 1.438e-11 | 3.413e-08 | 0.000e+00 |
| B5 | 2.200e+01 | 1.662e-05 | 2.041e-05 | 2.087e-05 | 1.969e-05 | 2.041e-05 | 1.077e-04 |
| B6 | 3.900e+01 | 4.750e-07 | 6.342e-07 | 2.681e-05 | 1.775e-09 | 3.436e-07 | 0.000e+00 |
| B7 | 4.100e+01 | 1.181e-09 | 1.192e-09 | 1.196e-09 | 1.170e-09 | 1.192e-09 | 0.000e+00 |
| B8 | 6.400e+01 | 9.281e-06 | 1.162e-05 | 1.242e-05 | 4.874e-06 | 2.006e-05 | 0.000e+00 |

B5 initial projection error is about 1e-4 even though its integrated error is about 2e-5. B6 has a significantly worse seed (314); the prior standalone kernel reproduces it. The small projection error compared with final PDE error indicates a recovery/operator/sampling issue rather than insufficient representation alone. Do not omit the adverse seed. B7 single-action and repeated-action methods are comparable; deterministic B7 norms confirm the sampled accuracy. B8 rank refinement is essential.

## Dimension pilots (seed 314; repeated cap64)
| Case | Dimension | Rank | Error | Correction-relative error | Lift-only error | Deterministic error (B7) |
| --- | --- | --- | --- | --- | --- | --- |
| B1 | 16 | 12 | 1.307e-08 | 4.722e-09 | 2.767e+00 | — |
| B2 | 16 | 64 | 1.355e-05 | 4.328e-06 | 3.130e+00 | — |
| B3 | 16 | 52 | 1.047e-13 | 1.826e-13 | 5.734e-01 | — |
| B4 | 16 | 64 | 2.200e-05 | 2.200e-05 | 1.000e+00 | — |
| B5 | 16 | 21 | 2.580e-05 | 2.580e-05 | 1.000e+00 | — |
| B6 | 32 | 34 | 1.855e-05 | 4.680e-06 | 3.964e+00 | — |
| B6 | 100 | 37 | 1.760e-06 | 2.407e-07 | 7.310e+00 | — |
| B7 | 32 | 43 | 1.245e-09 | 1.245e-09 | 1.000e+00 | 1.240e-09 |
| B7 | 100 | 41 | 1.283e-09 | 1.283e-09 | 1.000e+00 | 1.276e-09 |
| B8 | 32 | 64 | 2.085e-06 | 5.912e-06 | 3.527e-01 | — |
| B8 | 100 | 64 | 5.329e-06 | 8.171e-05 | 6.522e-02 | — |

The 16D structured strong baselines were resource-skipped at the predeclared 1500 local coefficient cap; their Galerkin rows are present. No structured/legacy baselines at 32D/100D were run in this scaling pilot. These are capability checks, not three-seed dimension scaling evidence. The B2/B4 16D projection errors indicate rank refinement is appropriate, not a change in the problem.

## Independent B8 block-product norm audit
| Dimension | Reference norm | Correction norm | Lift-only relative error |
| --- | --- | --- | --- |
| 8 | 1.455e+00 | 8.456e-01 | 5.811e-01 |
| 32 | 5.087e+00 | 1.792e+00 | 3.522e-01 |
| 100 | 2.891e+02 | 1.871e+01 | 6.472e-02 |

Two independent tensor quadrature orders (32 and 48 on a *single* 2D block) agree at reported precision and are raised to the block count only for the reference/correction norm, never for the numerical error. B8 sampled numerical error remains an importance-weighted estimate; the audit validates the denominator and lift difficulty, not the full numerical error integral. B6 at 100D also has a nontrivial lift-only error (about 7.32); B7 has zero lift and lift-only relative error one.

## Interpretation
- B1–B3 already have effective structured trial spaces. We should preserve the option to use them rather than claim enrichment always wins.
- B4–B8 exhibit distinct failure modes of the unadapted space. The adapted approximation addresses these without changing the PDE.
- Matched spatial ranks matter. In particular the full repeated space can win by retaining more directions; at equal attained rank it can lose to the one-action space (e.g. B6). Many-single can equal or exceed repeated at fixed rank. B7 requires neither deep recurrence nor a large rank for its data-aligned approximation.
- Different action providers exploit declared mathematical structure. The paper should emphasize a common residual framework with operator-adapted spaces, not a universal black-box high-dimensional algorithm or universal superiority over Galerkin.
- Delay universal performance/cost claims until a three-seed scaling study and independently timed target-accuracy comparisons are complete. All data required for the current comparison—including failures and skip statuses—are retained.

## Coverage
{'ok': 288, 'resource_skip': 5}

See results/final_report/paired_effects.csv for all matched-cap, equal-attained-rank (when actually equal), many-shift, rank-refinement and recovery contrasts. See README.md for production commands.

For B8 at 100D, the sampled reference norm is 288.569 versus a deterministic
reference norm of 289.123 (0.192% discrepancy); the sampled lift-only error is
0.065217 vs deterministic 0.064725. The relative solution error is 5.329e-6,
with correction-relative error 8.171e-5 (rather than 5.329e-6 relative to the
correction). Thus a nonzero correction is genuinely recovered, but this is
still a single-seed numerical pilot, not a deterministic error certificate.
