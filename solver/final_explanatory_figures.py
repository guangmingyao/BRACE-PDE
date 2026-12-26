"""Rebuild two redrawn legacy diagrams and B7 coefficient/forcing panels.
No solver training and no new numerical experiment: analytic data only.
The four unmodified diagrams from the author's old PDF retain their
editable TikZ in manuscript/figures/OriginalFramework.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from b7_solver import B7
base = Path(__file__).resolve().parent.parent / 'manuscript/figures'
target=base/'OriginalFramework'
p=base/'BenchmarkProfiles'
target.mkdir(parents=True,exist_ok=True);p.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'font.family':'DejaVu Sans'})
navy='#173c59';teal='#166f71';pale='#eff5f8'
def box(ax,x,y,w,h,title,body,fill=pale):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.012,rounding_size=.012',fc=fill,ec=navy,lw=.9))
    ax.text(x+w/2,y+h*.74,title,ha='center',va='center',weight='bold',fontsize=10,color=navy)
    ax.text(x+w/2,y+h*.37,body,ha='center',va='center',fontsize=9,linespacing=1.4)
def arrow(ax,a,b,**kwargs):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=10,color=navy,lw=.9,**kwargs))
fig,ax=plt.subplots(figsize=(7.1,4.8))
ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
box(ax,.12,.82,.76,.12,'Parabolic initial–boundary value problem',r'$\mathcal{D}u=f,\quad u(0)=u_0,\quad u|_{\Sigma}=g$')
box(ax,.05,.56,.42,.18,'Boundary lifting',r'$u=G+w$'+'\nPrescribed traces separated from the fit.')
box(ax,.53,.56,.42,.18,'Constrained dictionary',r'$v_j=t\chi\phi_j$ or admissible spatial modes'+'\nHomogeneous correction constraints.')
box(ax,.05,.31,.42,.18,'Scattered sampling',r'$z_i=(t_i,x_i)$ with positive weights'+'\nNo full tensor grid required.')
box(ax,.53,.31,.42,.18,'Compact approximation space','Data and shifted inverse actions;\nvalue–operator graph compression.')
box(ax,.12,.055,.76,.16,'Space–time residual minimization',r'$\min_a\,\sum_i\omega_i|f(z_i)-\mathcal{D}u_h(z_i)|^2$'+'\nSequential slabs in the high-dimensional solver.')
arrow(ax,(.5,.82),(.26,.75));arrow(ax,(.5,.82),(.74,.75))
arrow(ax,(.26,.55),(.26,.50));arrow(ax,(.74,.55),(.74,.50))
arrow(ax,(.26,.30),(.36,.225));arrow(ax,(.74,.30),(.64,.225))
fig.subplots_adjust(left=.01,right=.99,top=.99,bottom=.01)
fig.savefig(target/'four_components.pdf');plt.close(fig)

fig,ax=plt.subplots(figsize=(6.7,2.7));ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
x0,y0=.10,.16;w,h=.33,.69
ax.add_patch(Rectangle((x0,y0),w,h,facecolor='#e9f3f6',edgecolor=navy,lw=1.3))
xc,yc=x0+.54*w,y0+.47*h
ax.plot([x0,x0+w],[yc,yc],ls='--',color=teal,lw=1)
ax.plot([xc,xc],[y0,y0+h],ls='--',color=teal,lw=1)
ax.scatter([x0,x0+w,xc,xc],[yc,yc,y0,y0+h],c=teal,s=22,zorder=4)
ax.scatter([x0,x0,x0+w,x0+w],[y0,y0+h,y0,y0+h],c='#a44729',s=24,zorder=4)
ax.scatter([xc],[yc],c=navy,s=20,zorder=5);ax.text(xc+.018,yc+.03,'$x$',color=navy)
ax.text(x0+w/2,.93,'Boundary samples',ha='center',weight='bold',color=navy)
ax.text(x0+w/2,.09,'Face projections',ha='center',color=teal)
ax.text(x0+w/2,.015,'Face intersections',ha='center',color='#a44729')
ax.text(.55,.85,'Extension at $x$',weight='bold',color=navy)
ax.text(.55,.66,r'$E_i h+E_j h$',color=teal,fontsize=12)
ax.text(.55,.49,r'$-E_iE_j h$',color='#a44729',fontsize=12)
ax.plot([.55,.93],[.42,.42],color=navy,lw=.8)
ax.text(.55,.31,r'$B_{ij}h$',fontsize=12,color=navy)
ax.text(.55,.13,'Overlap subtraction cancels the\ntrace counted twice on each face.',fontsize=9,linespacing=1.4,va='center')
fig.subplots_adjust(left=.01,right=.99,top=.99,bottom=.02);fig.savefig(target/'face_overlap.pdf');plt.close(fig)

# Coefficient and forcing visualization at precisely the frozen B7 definition.
x1,x2=np.meshgrid(np.linspace(-1,1,151),np.linspace(-1,1,151))
xy=np.column_stack((x1.ravel(),x2.ravel()))
b=B7(2)
a,_=b.coefficients(xy);f=b.forcing_provider(xy)(np.array([.5]))[:,0]
fig,axs=plt.subplots(1,2,figsize=(7,3),layout='constrained')
for ax,z,title,cmap in zip(axs,[a,f],[r'(a) Scalar diffusivity $a(x)$',r'(b) Forcing $f(0.5,x)$'],['viridis','RdBu_r']):
    z=z.reshape(x1.shape)
    kw={} if cmap=='viridis' else dict(vmin=-np.max(np.abs(z)),vmax=np.max(np.abs(z)))
    im=ax.imshow(z,origin='lower',extent=(-1,1,-1,1),cmap=cmap,**kw)
    ax.set(title=title,xlabel='$x_1$',ylabel='$x_2$',xticks=[-1,0,1],yticks=[-1,0,1]);fig.colorbar(im,ax=ax,shrink=.84)
fig.savefig(p/'B7_coefficients_forcing.pdf');plt.close(fig)
