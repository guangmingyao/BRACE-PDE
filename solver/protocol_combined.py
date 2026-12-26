"""Predeclared benchmark schedule. No selection by exact solution error."""
import argparse, subprocess,sys,math
from pathlib import Path
from run_combined import METHODS
from benchmarks import CASES
p=argparse.ArgumentParser();p.add_argument('--level',choices=['coarse','fine'],default='coarse');p.add_argument('--dims',type=int,nargs='+',default=[1,2,3,4,8,16,32]);p.add_argument('--cases',choices=CASES,nargs='+',default=list(CASES));p.add_argument('--methods',choices=METHODS,nargs='+',default=METHODS);p.add_argument('--seeds',type=int,nargs='+',default=[42,142,242]);p.add_argument('--sampler',choices=['mixture','sobol','iid','cartesian'],default='mixture');p.add_argument('--output',default='combined_results/protocol');a=p.parse_args();folder=Path(a.output);folder.mkdir(parents=True,exist_ok=True)
for d in a.dims:
    if a.sampler=='cartesian' and d>3:raise SystemExit('Cartesian sampling protocol is restricted to d<=3; tensor counts reported analytically otherwise.')
    fine=a.level=='fine';degree=7 if fine else 3;pt=6 if fine else 4;slabs=16 if fine else 8;steps=512 if fine else 128;rank=12 if fine else 8;grid=18 if fine else 10
    # Same budget for every method at each case/dimension/level. Resolve at least 2x nominal two-mask spatial size.
    pool=2*(1+d*degree+(d//2)*degree*(degree-1)//2)
    N=2**math.ceil(math.log2(max(256 if fine else 128,2*pool)))
    out=folder/f'{a.level}_d{d}_{a.sampler}.csv'
    cmd=[sys.executable,str(Path(__file__).with_name('run_combined.py')),'--dims',str(d),'--cases',*a.cases,'--methods',*a.methods,'--seeds',*map(str,a.seeds),'--N',str(N),'--validation',str(2048 if fine else 1024),'--validation-time',str(128 if fine else 80),'--degree',str(degree),'--time-degree',str(pt),'--slabs',str(slabs),'--steps',str(steps),'--rank',str(rank),'--grid',str(grid),'--sampler',a.sampler,'--output',str(out)]
    print(' '.join(cmd),flush=True);subprocess.run(cmd,check=True)
