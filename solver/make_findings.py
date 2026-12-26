"""Write a fixed-protocol numerical findings note from the report CSV."""
import pandas as pd
from pathlib import Path
import argparse
def f(x):return '—' if pd.isna(x) else f'{x:.3e}'
def table(cols,rows):
    return '| '+' | '.join(cols)+' |\n| '+' | '.join(['---']*len(cols))+' |\n'+'\n'.join('| '+' | '.join(map(str,r))+' |' for r in rows)+'\n'
def main():
    p=argparse.ArgumentParser();p.add_argument('--report',default='results/final_report');a=p.parse_args();d=pd.read_csv(Path(a.report)/'all_records.csv');b8=pd.read_csv('results/b8_norm_audit.csv');b8=b8[b8.order==48]
    lines=['# Numerical findings: unified B1–B8 study','',
    'All listed errors are relative space–time RMS in the unchanged problems. Three fresh seeds (314, 414, 514) form the main 8D controlled study. Scaling results are one-seed pilots. No best-seed or best-rank selection is used. Previous B6 standalone kernel runs are separate from the main data.','']
    q=d[(d.d==8)&(d.status=='ok')]
    rows=[];rr=[]
    for i in range(1,9):
        b='B'+str(i);g=q[q.benchmark==b];med=g.groupby('comparison').relative_rms.median()
        get=lambda k:f(med.get(k,float('nan')))
        r=g[(g.method=='repeated')&(g.recovery=='strong')&(g.rank_cap==64)]
        rows.append([b,len(r),get('structured/strong'),get('structured/galerkin'),get('legacy-union/strong'),get('legacy-union/galerkin'),get('single/strong/cap32'),get('many-single/strong/cap32'),get('repeated/strong/cap32'),get('repeated/strong/cap64')])
        rr.append([b,f(r['rank'].median()),f(r.relative_rms.min()),f(r.relative_rms.median()),f(r.relative_rms.max()),f(r.projection.median()),f(r.correction_relative.median()),f(r.initial_error_relative.median())])
    lines.extend(['## Main 8D results (medians)',table(['Case','Seeds','Structured strong','Structured Galerkin','Legacy strong','Legacy Galerkin','Single cap32','Many single cap32','Repeated cap32','Repeated cap64'],rows),
    'The structured and legacy strong/Galerkin contrasts reproduce the spirit of the original four comparisons, using the new declared common time settings. The mathematical number of raw candidates is matched between many-single and repeated, not necessarily execution time or attained rank.','',
    '## Repeated cap64: rank, seed variability and diagnostics',table(['Case','Median rank','Min error','Median error','Max error','Projection median','Correction-relative median','Initial-relative median'],rr),
    'B5 initial projection error is about 1e-4 even though its integrated error is about 2e-5. B6 has a significantly worse seed (314); the prior standalone kernel reproduces it. The small projection error compared with final PDE error indicates a recovery/operator/sampling issue rather than insufficient representation alone. Do not omit the adverse seed. B7 single-action and repeated-action methods are comparable; deterministic B7 norms confirm the sampled accuracy. B8 rank refinement is essential.','',
    '## Dimension pilots (seed 314; repeated cap64)'])
    g=d[(d.d>8)&(d.method=='repeated')&(d.recovery=='strong')&(d.rank_cap==64)&(d.status=='ok')].sort_values(['benchmark','d'])
    rows=[[r.benchmark,r.d,int(r['rank']),f(r.relative_rms),f(r.correction_relative),f(r.lift_relative),f(r.deterministic_rms)] for _,r in g.iterrows()]
    lines.extend([table(['Case','Dimension','Rank','Error','Correction-relative error','Lift-only error','Deterministic error (B7)'],rows),
    'The 16D structured strong baselines were resource-skipped at the predeclared 1500 local coefficient cap; their Galerkin rows are present. No structured/legacy baselines at 32D/100D were run in this scaling pilot. These are capability checks, not three-seed dimension scaling evidence. The B2/B4 16D projection errors indicate rank refinement is appropriate, not a change in the problem.','',
    '## Independent B8 block-product norm audit',table(['Dimension','Reference norm','Correction norm','Lift-only relative error'],[[int(r.d),f(r.reference_norm),f(r.correction_norm),f(r.lift_relative)] for _,r in b8.iterrows()]),
    'Two independent tensor quadrature orders (32 and 48 on a *single* 2D block) agree at reported precision and are raised to the block count only for the reference/correction norm, never for the numerical error. B8 sampled numerical error remains an importance-weighted estimate; the audit validates the denominator and lift difficulty, not the full numerical error integral. B6 at 100D also has a nontrivial lift-only error (about 7.32); B7 has zero lift and lift-only relative error one.','',
    '## Interpretation',
    '- B1–B3 already have effective structured trial spaces. We should preserve the option to use them rather than claim enrichment always wins.',
    '- B4–B8 exhibit distinct failure modes of the unadapted space. The adapted approximation addresses these without changing the PDE.',
    '- Matched spatial ranks matter. In particular the full repeated space can win by retaining more directions; at equal attained rank it can lose to the one-action space (e.g. B6). Many-single can equal or exceed repeated at fixed rank. B7 requires neither deep recurrence nor a large rank for its data-aligned approximation.',
    '- Different action providers exploit declared mathematical structure. The paper should emphasize a common residual framework with operator-adapted spaces, not a universal black-box high-dimensional algorithm or universal superiority over Galerkin.',
    '- Delay universal performance/cost claims until a three-seed scaling study and independently timed target-accuracy comparisons are complete. All data required for the current comparison—including failures and skip statuses—are retained.','',
    '## Coverage',str(d.status.value_counts().to_dict()),'',
    'See results/final_report/paired_effects.csv for all matched-cap, equal-attained-rank (when actually equal), many-shift, rank-refinement and recovery contrasts. See README.md for production commands.'])
    Path('FINDINGS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
if __name__=='__main__':main()
