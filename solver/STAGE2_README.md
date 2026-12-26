# BRACE-PDE: Stage 2 controlled study, 2026-12-24

Working name: Boundary-aware Residual Approximation with Compressed Enrichment.
The PDE providers and original unified driver remain unchanged. Stage 2 adds
replication, rank/sample/moment refinement and a recovery-only time/accuracy
pilot. The original 8D 3-seed comparisons and all 16D original-case replications
are preserved. B6--B8 at dimensions 8,32,50,100 have three seeds each. The 32D
B1--B5 extension is now complete for three seeds; see results/stage2_report/run_coverage.csv
for completed groups and plan.json in results/scale2_orig32 for planned groups.
A .done marker denotes a completed group, not necessarily successful methods.

- results/stage2_report/summary.csv : all primary configurations, medians, seed
  ranges, rank and failure counts.
- primary_scaling.csv : predeclared repeated cap-64 selection, not best ranks.
- paired_effects.csv : same requested / actual rank, many-shift and recovery controls.
- completed_refinements.csv : completed rank, sample, moment and timing groups.
- time_to_accuracy_recovery_only.csv : best observed median CPU time over fixed
  recovery settings reaching the target, with explicit unreached target.
- Figures: errors_8D.png, extension_scaling_ranges.pdf and rank_refinement.pdf.

Timing excludes shared spatial construction, compression and validation;
concurrent jobs may affect wall time. This is not end-to-end speedup evidence.
B7 timing is excluded in this pilot; B5 uses uniform slabs for the timing
control (graded in the main enriched strong comparison). B7 moments are not
ordinary random points. B6 at 50D includes a poor seed. No reference solution
is used for selecting candidates or ranks.

To regenerate summaries after completing outstanding runs:
    python summarize_stage2.py

To resume the original 32D campaign from the checkpoint folder:
    python compare_unified.py --benchmarks 1 2 3 4 5 --dims 32 --seeds 314 414 514 --points 4096 --validation 4096 --galerkin --output results/scale2_orig32

The planned configurations in the run directory are the exact protocol record.
See README.md for the original commands, method definitions and limitations.
The stage2_controls.py CLI supports rank, sample, moment and time studies.
