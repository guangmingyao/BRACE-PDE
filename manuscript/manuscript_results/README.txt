Generated from saved records only. No PDE was solved.
F05–F08 use seed 42 with B for heat/reaction/correlated and D for nonseparable. Different settings and validation budgets are documented in scaling_selected_records.csv. These are not a matched-method comparison or convergence rates in dimension.
8D A–D plot reports successful-run medians and marks incomplete success counts; failed values remain in all_source_records.csv. FD oracle action is diagnostic only.
Unfinished dimensions and failed runs are not plotted as successful solutions. Cost excludes shared setup/validation; memory is sampled peak process RSS.
All tables have CSV and LaTeX versions. LaTeX fragments require booktabs; wide tables may require splitting or resizebox.

                schedule               status  count
  reproduce_remaining_8D                   ok     12
    reproduce_success_8D                   ok      8
 v2_nonseparable16_pilot                   ok      1
v2_nonseparable16_verify                   ok      2
 v2_nonseparable32_pilot                   ok      1
 v2_nonseparable50_pilot                   ok      1
        v2_nonseparable8                   ok      3
        v2_other_smooth8                   ok     18
  v2_reaction32_temporal                   ok      1
      v2_stability_corr8 numerical_divergence      1
      v2_stability_corr8                   ok      1
    v2_stability_nonsep8 numerical_divergence      1
    v2_stability_nonsep8                   ok      1
   v2_structured16_pilot                   ok      3
  v2_structured16_verify                   ok      6
   v2_structured32_pilot                   ok      3
   v2_structured50_pilot                   ok      3
       verify_refined_8D numerical_divergence      2
       verify_refined_8D                   ok     38
