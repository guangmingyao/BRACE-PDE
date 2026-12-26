"""Summarize the archived exploratory and fresh-confirmation B9 runs."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
def main():
    rows=[]
    for p in sorted(ROOT.glob('*/all_records.csv')):
        q=pd.read_csv(p);q['study']=p.parent.name
        q['product_shift_factor']=q.get('product_shift_factor',1.0)
        rows.append(q)
    d=pd.concat(rows,ignore_index=True)
    d.to_csv(ROOT/'all_records.csv',index=False)
    cols=['study','d','seed','rank_cap','rank','level','points','product_modes','product_degree','product_shift_factor','relative_rms','projection','residual_relative','solve_wall','peak_rss_mib','status']
    pilots=d[~d.study.str.startswith('confirmation')].reindex(columns=cols)
    pilots.to_csv(ROOT/'pilot_summary.csv',index=False)
    # Require every predeclared confirmation seed to finish before reporting medians.
    results=[]
    for name,q in d[d.study.str.startswith('confirmation')].groupby('study'):
        ok=q[(q.status=='ok')&np.isfinite(q.relative_rms)]
        complete=(set(q.seed)=={1114,1214,1314} and len(q)==3 and len(ok)==3)
        results.append(dict(study=name,d=q.d.iloc[0],n_ok=len(ok),complete=complete,
                            median=ok.relative_rms.median() if complete else np.nan,
                            minimum=ok.relative_rms.min() if complete else np.nan,
                            maximum=ok.relative_rms.max() if complete else np.nan,
                            projection_median=ok.projection.median() if complete else np.nan,
                            rank_median=ok['rank'].median() if complete else np.nan,
                            median_solve_seconds=ok.solve_wall.median() if complete else np.nan,
                            median_peak_rss_mib=ok.peak_rss_mib.median() if complete else np.nan))
    z=pd.DataFrame(results);z.to_csv(ROOT/'confirmation_summary.csv',index=False)
    print(pilots.to_string(index=False));print(z.to_string(index=False))
if __name__=='__main__':main()
