"""Create two-dimensional reference profiles using the unchanged BRACE-PDE providers.
Run from the BRACE-PDE study directory, with --output pointing at the manuscript figure.
"""
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from b6_reference import B6
from b7_solver import B7
from b8_data import Data
a=argparse.ArgumentParser();a.add_argument('--output',default='BRACE_extensions_2D.pdf');a=a.parse_args()
z=np.linspace(-1,1,141);x,y=np.meshgrid(z,z);X=np.c_[x.ravel(),y.ravel()];t=np.array([0.,.5,1.])
P=Data(2)
Y=[B6(2).exact_matrix(X,t,nx=2401,nq=64),B7(2).reference(X,t),np.column_stack([P.reference_factor(tt,X) for tt in t])]
fig,axs=plt.subplots(3,3,figsize=(8,7.6),layout='constrained')
for i,(A,name) in enumerate(zip(Y,['B6: advection--diffusion','B7: heterogeneous diffusion','B8: Fokker--Planck'])):
    for j,tt in enumerate(t):
        ax=axs[i,j]
        im=ax.imshow(A[:,j].reshape(x.shape),extent=(-1,1,-1,1),origin='lower',vmin=0,vmax=A.max(),cmap='viridis')
        ax.set_title(f't = {tt:g}');ax.set_xlabel('$x_1$')
        if j==0:ax.set_ylabel(name+'\n$x_2$')
    fig.colorbar(im,ax=axs[i,:],shrink=.85)
fig.savefig(a.output)
