> **Repository update:** the archived B1–B8 protocol below is preserved. The December 25 SI–OA extension and separate B9 refinement are documented in the repository root README. Use the root reproduction entry point for current tables and figures.

# Unified operator-adapted boundary-aware residual study (B1--B8)

This is a new experimental package, separate from the V2 four-comparison archive.
It keeps all eight benchmark definitions, their prescribed initial/boundary data,
forcing functions and reference providers unchanged. It keeps the original V2
local Legendre-in-time residual minimization and sampled Galerkin/CN routines
in `run_combined.py`. All results are numerical experiments on those fixed
problems, **not** a claim of a general-purpose solver for arbitrary 100-D
operators or a proof of dimension-independent complexity.

## 1. Unified formulation

Write the PDE as (u_t+Lu=f) on the box, with the given initial and Dirichlet
data. For example, for B8, (Lu=-\tfrac12 Q:D^2u-(Kx)\cdot\nabla u-\operatorname{tr}(K)u)
with repeated independent 2-D blocks. Use the original boundary lift G; then
`u = G + w`, `w_t + Lw = F = f - G_t - LG`.
The trial directions for w have zero Dirichlet trace. For the smooth problems G
matches initial and boundary conditions. For B5 (nonsmooth tent IC), G=0
and the correction's nonzero initial data are **projected**, not imposed exactly;
the resulting IC error is reported separately.

Construct data-only directions h from the initial profile and/or lifted forcing
snapshots, with boundary-admissible approximation whenever needed. With sigma>0,
the inverse-action and Cayley recurrences are

    q_1 = sigma * (L + sigma I)^(-1) h
    q_k = sigma * (L + sigma I)^(-1) q_(k-1)     [power]
    q_k = (L + sigma I)^(-1) (L - sigma I) q_(k-1) [Cayley]

Each is applied with homogeneous Dirichlet conditions. The numerical actions
can be approximated using sampled shifted least squares, or, when the PDE
structure allows it, the integral of exp(-sL) against
sigma^k s^(k-1) exp(-sigma*s)/(k-1)! (power) or
sigma exp(-sigma*s) Laguerre_(k-1)(2*sigma*s) (Cayley).
They are not obtained from exact solution snapshots. B1--B5 and B6 also
include a projected or trace-admissible data anchor. Orthogonalize/compress the
columns in the graph norm combining w and Lw, using the **training quadrature**
only. Derivative/operator evaluation is independent of the formal resolvent
identity, so that a good auxiliary residual does not follow tautologically.

On each time slab, minimize the original weighted PDE residual over time
polynomials of degree 8, matching the preceding slab's endpoint. This is the
same V2 residual recovery; a separate control uses the same compressed basis
and sampled Galerkin Crank--Nicolson (2048 steps).
See `method_note.tex` for an insertable LaTeX formulation.

## 2. Fixed problems and action providers

| ID | Problem | Data-only action construction |
|---|---|---|
| B1 | Heat | Lifted source snapshots and sine shifted LS |
| B2 | Reaction-diffusion | Lifted source snapshots and sine shifted LS |
| B3 | Correlated diffusion + drift | Full mixed spatial operator in shifted LS |
| B4 | Nonseparable forcing | Same LS with an extended bank of local adjacent triple interactions, not hidden manufactured modes |
| B5 | Nonsmooth initial tent | Initial-data probes identify an active coordinate, all axial sine modes through 256; projected IC and quadratically graded strong time slabs |
| B6 | Absorbing advection-diffusion | Numerical one-dimensional factor semigroups, Laplace/Cayley actions of given initial profile |
| B7 | Heterogeneous anisotropic diffusion | Coefficient-aligned ridge dictionary and deterministic conditional-moment quadrature; sampled shifted Cayley actions |
| B8 | Correlated block Fokker--Planck | Given 2D block operator, numerical block semigroups and direct inverse-power Laplace actions on trace-lift/IC source factors |

B4 adjacency, B5 active-coordinate sparsity, B6 separability, B7 direction
from prescribed coefficients, and B8 repeated-block Gaussian trace structure
are assumptions exploited by the respective implementation. In particular B8's
Gaussian factor reconstruction uses the *prescribed* Dirichlet traces/IC (no
interior reference queries in constructing the solver). This is a trace-rich
benchmark; success is not evidence for arbitrary non-Gaussian data. B7 moment
assembly is materially different from random point assembly; the solver is
unified at the approximation/recovery level, not a single black-box spatial
algorithm. B5 uses quadratic slab grading only for enriched strong recovery:
structured/legacy comparison includes that change, not a pure space-only ablation.
Comparisons of single/many/repeated strong on B5 all use the same grading.

## 3. Controlled comparisons

- **Lift**: no learned correction; diagnose degeneracy across dimension.
- **Structured** (full *structured* sine space, not a full d-dimensional tensor):
  strong recovery and, for B1--B5 when requested, Galerkin control.
- **Legacy union**: original V2 SI+OA, rank parameter 12 and FD step 0.001,
  both strong and Galerkin when requested (B1--B5 only).
- **Single**: one resolvent action per shift, rank cap 32.
- **Repeated**: powers 4 (B1--B5, B7--B8) or Cayley depth 18 (B6), same shift
  range, rank caps 32 and 64. Cap 64 is the preselected high-rank study, not
  the best result across ranks. The attained rank may be smaller.
- **Many-single**: equal number of raw action requests as the repeated
  construction, but more distinct shifts; both compressed to cap 32. Equal
  number of mathematical candidate columns is not equal work, particularly
  in the Laplace implementations, where semigroup evaluations are shared.
- **Attained rank control**: additionally request repeated cap equal to single's
  attained rank if it is below 32. Use only rows with actually equal ranks
  when attributing effects to basis richness rather than space size.
- **Recovery control**: repeated cap 32, identical basis, strong versus
  sampled Galerkin/CN. CN time error and time partition can differ.

B7's full sine baseline uses ordinary tilted sampled equations, while its
adapted basis uses deterministic moments (plus independent tilted validation).
B6--B8 structured baseline is intentionally limited to d<=16, and the
extension scaling command disables it. B1--B5 larger dictionary/space-time
runs can be resource skips; all explicit skip/failure rows are retained.
B1--B5 original implementation and B6--B8 dedicated experiments from prior
stages are included as inherited source. This driver does not reproduce every
historical A--D hyperparameter: its common degree 7, time degree 8, 32 slabs
and 2048 CN steps are the new declared controls.

## 4. Validation and reporting

All main comparisons use independently scrambled importance-weighted
Sobol points, weight targeting normalized uniform volume, and 96-point
Gauss--Legendre time integration (plus endpoints for trace diagnostics).
B7 deterministic 512/1024-point profile norm is an additional more accurate
validation metric, reported for the ridge methods. Both measured and
deterministic B7 errors are kept. B6 factorized reference norm and lift norm
are also independently computed; `sample_ref_norm / true_ref_norm` checks
whether the sample resolves the reference. B8 uses ordinary, not stationary
weighted, relative error; its special sampling proposal still targets
uniform volume.
 
    relative_rms = ||u_h-u|| / ||u||
    correction_relative = ||u_h-u|| / ||u-G||
    lift_relative = ||u-G|| / ||u||
    projection = best held-out sampled spatial approximation of u-G, normalized by ||u||

Reference data are used for validation only, including projection and reference
norm checks; the projection is diagnostic, never used as solver coefficients.
No benchmark or seed selection is made on the basis of error. The B6 refined
reference uses a 2401-point spline and 64-point image-kernel quadrature; the
factorized norm audit uses the original 1201/48 reference. B5's exact reference
is the original truncated Fourier series (at t=0 the exact tent is used),
so the IC metric and integrated metric should not be conflated. A finite
successful computation is labelled ok unless error is nonfinite or exceeds
1e6; **ok does not mean accurate**. Large errors are included. Strong PDE
residual is independently evaluated. For Galerkin, the reported time
derivative is the projected ODE RHS, not the derivative of piecewise-linear
interpolation of the CN solution. Operator-action defects for B7 can remain
large in a direction with little influence on the PDE solution.
 
SVD graph scaling was standardized across backends, including a small
relative raw-column filter. This differs slightly from the standalone B6/B7
compressors. B6 separately reruns the original kernel on two fresh seeds
to detect whether that change introduced error. B8 uses dimension-scaled
graph coefficient inherited from the direct-action stage.
 
`auxiliary_seconds`, `basis_seconds`, `recovery_seconds`, and group peak
RSS/wall time are recorded. Several shared candidate/refinement constructions
are amortized and auxiliary setup timings may include backend-specific
validation computations. Group time includes **all** comparisons and reference
evaluation; they are not clean per-method time-to-accuracy results. Do not infer
speedup by dividing the group times. Accurate wall-clock performance claims
need separate one-method process benchmarks.

## 5. Reproduce the experiments (PowerShell)

Unzip into a new folder. From inside BA_unified:

```powershell
python -m pip install -r requirements.txt
python -m unittest -v test_benchmarks test_combined test_v2 test_resolvent test_b7 test_b8 test_weighted test_framework
```

The shipped results preserve original plans, hashes, per-job logs and CSVs.
Existing completed jobs are skipped, and changed plans are refused. Use a NEW
output folder for reruns or changed settings. Each line is a separate command.

**8D replication (three fresh seeds, all controls):**

```powershell
python compare_unified.py --benchmarks 1 2 3 4 5 --dims 8 --seeds 314 414 514 --points 2048 --validation 4096 --galerkin --legacy --many --output results/reproduce_orig8
python compare_unified.py --benchmarks 6 --dims 8 --seeds 314 414 514 --points 8192 --validation 8192 --galerkin --many --output results/reproduce_b6
python compare_unified.py --benchmarks 7 --dims 8 --seeds 314 414 514 --points 4096 --validation 4096 --galerkin --many --output results/reproduce_b7
python compare_unified.py --benchmarks 8 --dims 8 --seeds 314 414 514 --points 4096 --validation 8192 --galerkin --many --output results/reproduce_b8
python report_unified.py results/reproduce_orig8 results/reproduce_b6 results/reproduce_b7 results/reproduce_b8 --output results/reproduce_8D_report
```

**Dimension replication** (do this before claiming reliable scaling; a single-seed
pilot is bundled, not the full three-seed sweep). The extended bank is not
intended for arbitrary tensor-product high-dimensional problems. On a machine
with 64 GiB RAM, a 16 GiB child-process limit is reasonable if free memory allows;
a larger coefficient cap can sharply increase dense time solve cost.

```powershell
python compare_unified.py --benchmarks 1 2 3 4 5 --dims 16 32 --seeds 314 414 514 --points 4096 --validation 4096 --galerkin --max-local 4800 --memory-gb 16 --timeout 3600 --output results/reproduce_orig_scaling
python compare_unified.py --benchmarks 6 7 8 --dims 16 32 50 100 --seeds 314 414 514 --points 4096 --validation 8192 --no-baseline --memory-gb 16 --timeout 3600 --output results/reproduce_extension_scaling
```

For 32D B6, the earlier 8192-point operator-aware sampler may be more robust;
test 4096 vs 8192 as an explicitly separate sampling sensitivity study, not a
post-hoc choice of best error. The report script's fixed pair labels assume
the default caps 32/64. Custom-rank experiments should be reported separately
with their actual cap and rank.

## 6. Files

- `framework.py`: common graph compression, recurrence implementation,
  recovery, independent validation and diagnostics.
- `backends.py`: eight frozen problem adapters; no reference data in fitting.
- `compare_unified.py`: isolated jobs, resource monitors, frozen plans and
  atomic results. `--dry-run` writes plan without fitting.
- `report_unified.py`: preserves all rows, fixed comparison medians/ranges,
  matched paired effects, full coverage; PNG plots if matplotlib is installed.
- `results/`: actual run records, CSV reports and standalone B6 cross-check.
- `test_framework.py`: new integration tests plus all inherited suites.
- `method_note.tex`: manuscript-ready mathematical formulation, qualified
  claims; `FINDINGS.md`: numerical interpretation of the bundled data.

The recovery algorithms and PDE providers are not modified from earlier
archives. No claim of literature novelty is made without a separate
literature review of rational Krylov/resolvent approximation and reduced
basis methods.

The supplied data include all 24 planned 8D benchmark/seed groups, five 16D
B1--B5 pilot groups, and six B6--B8 32D/100D pilot groups. There are 288
completed finite-result rows and five explicit resource skips (16D structured
strong recovery); 43 inherited and 4 new tests passed. Multiple rows within
each group correspond to different controls, not independent seeds.
An additional `audit_b8_norm.py` computes deterministic B8 solution and
correction norms directly from one-block product moments, at two independent
2D quadrature orders. It only audits the denominator and lift; it does not
replace the sampled numerical error estimate. See
`results/b8_norm_audit.csv` for the complete results.
