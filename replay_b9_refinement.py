"""Replay the separate B9 numerical-parameter sensitivity campaign."""
import argparse, itertools, json
from pathlib import Path
import subprocess, sys, os

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / 'experiments' / 'b9_refinement'
OUT = ROOT / 'reproduction' / 'b9_refinement'

def groups():
    return {p.parent.name: p.parent for p in sorted(ARCHIVE.glob('*/plan.json'))}

def command(folder, memory_gb, timeout):
    p = groups()[folder]
    rows = json.loads((p/'plan.json').read_text())
    variable = ['d','seed','method','rank']
    ds, seeds, methods, ranks = [list(dict.fromkeys(row[k] for row in rows)) for k in variable]
    fixed = {k:v for k,v in rows[0].items() if k not in variable}
    expected = [dict(fixed,d=d,seed=s,method=m,rank=r)
                for d,s,m,r in itertools.product(ds,seeds,methods,ranks)]
    if rows != expected:
        raise ValueError('Nonrectangular experiment plan: '+folder)
    fixed['points'] = fixed.pop('n')
    fixed['validation'] = fixed.pop('nv')
    fixed.setdefault('product_shift_factor', 1.0)
    options = dict(fixed,dims=ds,seeds=seeds,methods=methods,ranks=ranks,
                   memory_gb=memory_gb,timeout=timeout,output=str(OUT/folder))
    args = []
    for k,v in options.items():
        flag = '--'+k.replace('_','-')
        if isinstance(v,bool):
            if v: args.append(flag)
        elif isinstance(v,list):
            args.extend([flag,*map(str,v)])
        else:
            args.extend([flag,str(v)])
    return [sys.executable,str(ROOT/'solver'/'b9_study.py'),*args]

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--list',action='store_true')
    p.add_argument('--plan',action='store_true')
    p.add_argument('--groups',nargs='+')
    p.add_argument('--memory-gb',type=float,default=6)
    p.add_argument('--timeout',type=float,default=1800)
    a=p.parse_args()
    if a.list:
        print('\n'.join(groups())); return
    if a.groups and not set(a.groups)<=groups().keys():
        p.error('Unknown group; use --list')
    if not a.plan and not a.groups:
        p.error('Specify --groups or --plan')
    for g in a.groups or groups():
        cmd=command(g,a.memory_gb,a.timeout)
        print(subprocess.list2cmdline(cmd),flush=True)
        if not a.plan:subprocess.run(cmd,check=True,cwd=ROOT/'solver')
if __name__=='__main__':main()
