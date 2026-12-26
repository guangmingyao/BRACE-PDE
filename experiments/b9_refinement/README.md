# Exploratory B9 refinement (separate from the primary study)

The manufactured PDE, forcing, domain, initial and boundary conditions in
`solver/b9_data.py` are unchanged. The archived `b9_confirm` and
`b9_independent` groups remain intact. This study varies numerical parameters
only. No exact solution values are used in constructing trial spaces or
recovering coefficients. The exploratory error/projection estimates on seed
1014 are used to decide what to test next; they are not independent
confirmation of a selected setting.

All pilot runs use the same 8D training seed, 8192 training and validation
points, derivative-mixture training, and fixed validation offset 19001.
The temporal degree and slab count remain 6 and 16 unless explicitly noted.
The raw plan JSON and per-run output are included in each experiment directory.

## Independent paired confirmation

The parameter setting was frozen using the exploratory seed, then evaluated on fresh seeds 1114, 1214, and 1314, with independent validation offset 39001. Both settings use 8192 training/validation points, rank cap 64, Fourier level 1, cubic product degree, time degree 6 and 16 slabs. The baseline uses 8 requested product profiles and shift d; the refined configuration uses 12 requested profiles and shift d/4 for the initial product-profile construction only. The subsequent repeated-resolvent procedure is unchanged.

| Dimension | Baseline median | Refined median | Reduction | Baseline median projection | Refined median projection | Baseline solve seconds | Refined solve seconds |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 0.019369 | 0.016024 | 17.3% | 0.018842 | 0.015472 | 4.47 | 10.89 |
| 16 | 0.029685 | 0.025866 | 12.9% | 0.027582 | 0.022897 | 17.26 | 30.05 |

All 12 fresh comparison runs completed. As the projection errors remain near the solution errors, richer spatial spaces deserve further study. The improved numerical setting remains far from the 1e-6 accuracy obtained on certain earlier problems. The extra product directions increase construction cost; these are not end-to-end speedup results. The original primary B9 table remains unchanged.

## Reproduction

From the repository root:

```powershell
python replay_b9_refinement.py --list
python replay_b9_refinement.py --plan
python replay_b9_refinement.py --groups confirmation8_baseline confirmation8_refined confirmation16_baseline confirmation16_refined
```

New output goes to reproduction/b9_refinement. Run python experiments/b9_refinement/summarize.py to regenerate the archived summary.
