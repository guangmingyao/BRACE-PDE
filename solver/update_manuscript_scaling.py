import pandas as pd, numpy as np
from pathlib import Path
import argparse
p=argparse.ArgumentParser();p.add_argument('manuscript_path');a=p.parse_args()
s=pd.read_csv(Path(__file__).resolve().parent/'results/stage2_report/summary.csv')
def sci(x):
 if not np.isfinite(x):return '--'
 m,e=f'{x:.2e}'.split('e');return '$'+m+r'\times10^{'+str(int(e))+'}$'
rows=[]
for b in ['B1','B2','B3','B4','B5']:
 for d in [16,32]:
  g=s[(s.benchmark==b)&(s.d==d)]
  z=g[g.comparison=='repeated/strong/cap64'];gg=g[g.comparison=='structured/galerkin']
  if z.empty:continue
  z=z.iloc[0];v='--' if gg.empty else sci(gg.iloc[0].error_median)
  rows.append(' & '.join([b,str(d),str(z.n_seeds),v,str(int(z.rank_median)),sci(z.error_median),sci(z.error_max)])+r' \\')
p=Path(a.manuscript_path)/'sections'/'brace_results.tex';t=p.read_text()
head='Problem & $d$ & Seeds & Structured Galerkin & Rank & Median & Maximum'+r'\\\hline'+'\n'
start=t.index(head)+len(head);end=t.index(r'\hline\end{tabular}',start)
t=t[:start]+'\n'.join(rows)+'\n'+t[end:]
p.write_text(t)
