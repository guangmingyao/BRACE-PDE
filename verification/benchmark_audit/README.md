# Benchmark audit: homogeneous absorbing advection--diffusion (proposed B6)

This is an isolated pilot, not a new version of the frozen solver. It imports the unchanged V2 `strong`, `pool`, `orth`, and `combined_space` routines. B6 has kappa=.02, alternating drift .6/.4, initial Gaussian width .2, alternating centers -.45/-.30, and homogeneous Dirichlet data. The initial condition is normalized in the uniform probability measure. The time-independent lift is the prescribed initial function. No exact interior data is used to fit coefficients. Reference data are used for validation and the optional best sampled projection diagnostic only.

Extract the previous BA_four_comparison_v2.zip and this archive separately. From the audit folder (PowerShell; change relative path to your installation):

```
python test_b6.py --v2 ../BA_four_comparison_v2 --dims 2 8 --degrees 7 --output b6_pilot_reproduced.csv
python test_b6.py --v2 ../BA_four_comparison_v2 --dims 2 --degrees 11 15 19 --output b6_refinement_reproduced.csv
python test_b6.py --v2 ../BA_four_comparison_v2 --dims 8 --degrees 7 --points 4096 --validation 8192 --sampler transport --output b6_transport_reproduced.csv
python audit_original.py --v2 ../BA_four_comparison_v2 --output original_audit_reproduced.csv
```

Dependencies: V2 requirements, NumPy, SciPy, pandas. Each solve is recorded after completion. Use a distinct output filename to preserve supplied measurements; the small standalone script does not resume a partial sweep. It is not intended for large-dimensional dense solves. The optional transport sampler uses a scrambled Sobol mixture of uniform and five truncated Gaussian product proposals based only on the prescribed initial width, centers, drift and diffusion; weights target uniform volume. The best sampled projection is an oracle diagnostic with unrestricted temporal coefficients, not a solver result.

Reference: method-of-images Dirichlet heat kernel conjugated by the exponential drift transform, evaluated by local Gaussian quadrature and cubic interpolation on a uniform 1D grid, then multiplied over dimensions. The reference-grid refinement comparison is a numerical consistency check, not a certified error bound. The initial exponential-weighted sine series evaluation suffered catastrophic cancellation and was rejected; no results using it are included. The original-sampler CSV files were recorded before adding projection fields, and contain valid corrected reference results. The final script additionally reports the best sampled projection for both samplers. The measured `seconds` for the transport run includes this extra diagnostic; do not use it as solver-only timing.

CSV files: b6_pilot.csv (four original-sampler tests); b6_refinement.csv (six 2D refinements); b6_transport_sampling.csv (two importance-sampled 8D tests); original_audit.csv (B1--B5 exact modal/quadrature lift diagnostics); b6_lift_audit.csv (product quadrature over d=2,8,16,32,50,100). The last table is a reference/lift diagnostic, NOT a PDE solve in higher dimensions. B7/B8 remain proposed and have not been solved here. No historical benchmark or manuscript has been overwritten.
