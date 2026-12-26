"""Render the unchanged frozen benchmark provider on deterministic grids.
Run: python profile_code/generate_profiles.py (requires numpy scipy matplotlib).
No numerical PDE solver is invoked. Outputs are reference-solution visualizations.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"solver"))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors, ticker
from benchmarks import PDE, spatial_modes

OUT=Path(__file__).resolve().parents[1]/'figures'/'BenchmarkProfiles'
OUT.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':10,'axes.labelsize':10,'axes.titlesize':11,'pdf.fonttype':42,'savefig.dpi':300})
grid=np.linspace(-1,1,121)
X,Y=np.meshgrid(grid,grid,indexing='xy')
xy=np.column_stack((X.ravel(),Y.ravel()))
times=np.array([0.,.05,.25])

def draw(name, fields, titles, zlabel='$u$', separate=False):
    fields=np.asarray(fields)
    maxabs=max(np.max(np.abs(fields)),1e-12)
    signed=fields.min() < -1e-10*maxabs
    lo,hi=(-maxabs,maxabs) if signed else (0.,maxabs)
    cmap='RdBu_r' if signed else 'viridis'
    norm=colors.Normalize(lo,hi)
    fig=plt.figure(figsize=(10.5,3.4),layout=None)
    fig.subplots_adjust(left=.015,right=.985,bottom=.12,top=.87,wspace=.06)
    for j,(field,title) in enumerate(zip(fields,titles)):
        ax=fig.add_subplot(1,3,j+1,projection='3d')
        plo,phi,pnorm=lo,hi,norm
        if separate and j==2:
            peak=np.max(np.abs(field)); plo,phi=-peak,peak
            pnorm=colors.Normalize(plo,phi)
        ax.plot_surface(X,Y,field.reshape(X.shape),cmap=cmap,norm=pnorm,rcount=81,ccount=81,linewidth=0,antialiased=True,rasterized=True,shade=False)
        ax.set(xlim=(-1,1),ylim=(-1,1),zlim=(plo,phi),xlabel='$x_1$',ylabel='$x_2$')
        ax.set_title(title,pad=4)
        ax.set_xticks([-1,0,1]);ax.set_yticks([-1,0,1]);ax.zaxis.set_major_locator(ticker.MaxNLocator(4))
        ax.tick_params(axis='both',labelsize=9,pad=0)
        ax.set_zlabel('$u_{\\mathrm{triple}}$' if separate and j==2 else zlabel,labelpad=2)
        ax.view_init(elev=27,azim=-57)
        ax.set_box_aspect((1,1,.73))
        for axis in (ax.xaxis,ax.yaxis,ax.zaxis):
            axis.pane.set_facecolor((.96,.96,.96,1))
    fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight',pad_inches=.07)
    fig.savefig(OUT/(name+'.png'),bbox_inches='tight',pad_inches=.07)
    plt.close(fig)

for case in ('heat','reaction','correlated','nonseparable','nonsmooth'):
    p=PDE(2,case)
    fields=p.exact_matrix(xy,times).T
    assert np.allclose(fields[0],p.initial_x(xy),atol=1e-13)
    # Compare lateral data at all displayed times.
    face=np.any(np.abs(xy)==1.,axis=1)
    for j,t in enumerate(times):
        assert np.allclose(fields[j,face],p.boundary(np.column_stack((np.full(face.sum(),t),xy[face]))),atol=1e-12)
    draw('B_'+case+'_2D',fields,[f'({c})  $t={t:g}$' for c,t in zip('abc',times)])

# A slice of the actual 8D nonseparable reference, not a different benchmark.
p=PDE(8,'nonseparable'); fixed=np.array([.12,-.18,.25,-.30,.15,-.22]); t=.05
x=np.column_stack((xy,np.tile(fixed,(len(xy),1))))
V,_=spatial_modes(x,p._modes,p.A,p.b,p.c)
coeff=p._coef*np.sin(p._omega*t)
triple=np.array([len(m)==3 for m in p._modes]); assert triple.sum()==6
u=p.exact_matrix(x,np.array([t]))[:,0]
base=V[:,~triple]@coeff[~triple]; extra=V[:,triple]@coeff[triple]
assert np.allclose(u,base+extra,atol=1e-13)
draw('B_nonseparable_8D_slice',np.stack([u,base,extra]),['(a) Full reference','(b) Ground, single, pair','(c) Triple contribution (rescaled)'],separate=True)
print('Generated six PDF/PNG figure pairs; initial, boundary and slice checks passed.')
