"""Reference-only visualization, never used for training or selecting a basis."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from benchmarks import PDE
from b6_reference import B6
from b7_solver import B7
from b8_data import Data
from b9_data import B9
out=Path(__file__).resolve().parent.parent/'manuscript/figures/BenchmarkProfiles'
xx,yy=np.meshgrid(np.linspace(-1,1,101),np.linspace(-1,1,101))
xy=np.c_[xx.ravel(),yy.ravel()]
t=.25
x8=np.c_[xy,np.tile([.12,-.18,.25,-.30,.15,-.22],(len(xy),1))]
cases=['heat','reaction','correlated','nonseparable','nonsmooth']
u=[PDE(8,c).exact_matrix(x8,np.array([t if c!='nonseparable' else .05]))[:,0] if c=='nonseparable' else PDE(2,c).exact_matrix(xy,np.array([t]))[:,0] for c in cases]
u += [B6(2).exact_matrix(xy,np.array([t]),nx=2401,nq=64)[:,0],B7(2).reference(xy,np.array([t]))[:,0],Data(2).reference_factor(t,xy),B9(8).reference(x8,np.array([t]))[:,0]]
names=['B1 Heat','B2 Reaction–diffusion','B3 Correlated diffusion','B4 Triple modes (8D slice)','B5 Nonsmooth IC','B6 Advection–diffusion','B7 Heterogeneous diffusion','B8 Fokker–Planck','B9 Overlap (8D slice)']
fig,axs=plt.subplots(3,3,figsize=(8,7.5),layout='constrained')
for j,(ax,v,lab) in enumerate(zip(axs.ravel(),u,names)):
 v=np.asarray(v).reshape(xx.shape)
 if v.min()<0:
    vmax=np.max(np.abs(v));im=ax.imshow(v,origin='lower',extent=(-1,1,-1,1),cmap='RdBu_r',vmin=-vmax,vmax=vmax)
 else: im=ax.imshow(v,origin='lower',extent=(-1,1,-1,1),cmap='viridis',vmin=0)
 ax.set_title(lab,fontsize=10);ax.set(xlabel='$x_1$',ylabel='$x_2$',xticks=[-1,0,1],yticks=[-1,0,1])
 fig.colorbar(im,ax=ax,shrink=.74)
fig.savefig(out/'benchmark_atlas.pdf');plt.close(fig)
print('Generated benchmark_atlas.pdf')
