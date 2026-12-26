"""Compact article figures: archived measurements and reference-only profiles."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from benchmarks import PDE
from b6_reference import B6
from b7_solver import B7
from b8_data import Data
from b9_data import B9

root=Path(__file__).resolve().parents[1]
out=root/'manuscript/figures/BenchmarkProfiles'
low=root/'manuscript/figures/BoundaryAware'
archive=root/'verification/paper1_verification/csv'
plt.rcParams.update({'font.size':9,'axes.titlesize':10,'axes.labelsize':9,'legend.fontsize':8,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
colors=['#167a9c','#c66b25','#4d9061','#8a56a2','#536479','#ad4451']
def read(rel):return pd.read_csv(archive/rel)
def end(fig,path):fig.savefig(path,bbox_inches='tight');plt.close(fig); print('Generated',path.name,flush=True)
def grid(ax):ax.grid(alpha=.2)
fig,ax=plt.subplots(1,2,figsize=(7.2,2.9),layout='constrained')
q=read('exp1_boundary_lifting/boundary_lifting.csv')
for i,(lab,name) in enumerate([('single_pair','Single pair'),('all_pairs','All pairs')]):
    r=q[(q.case==lab)&(q.method=='pair_average')].sort_values('dimension')
    ax[0].plot(r.dimension,r.theoretical_bound,'--',color=colors[i],label=name+' bound')
    ax[0].plot(r.dimension,r.sampled_boundary_error,'o-',color=colors[i],ms=3,label=name+' observed')
r=q[(q.case=='additive')&(q.method=='pair_average')].sort_values('dimension')
ax[0].plot(r.dimension,r.sampled_boundary_error,':',color=colors[2],label='Additive (roundoff)')
ax[0].set(xlabel='Dimension',ylabel='Maximum face defect',title='(a) Boundary-only controls');ax[0].legend(frameon=False,loc='best');grid(ax[0])
q=read('exp2_continuous_stability/continuous_stability.csv')
for i,(name,r) in enumerate(q.groupby('test')):
    ax[1].loglog(r.energy_bound,r.X_error_estimate,'o',color=colors[i],label=name.title(),ms=4)
lo=min(q.energy_bound.min(),q.X_error_estimate.min());hi=max(q.energy_bound.max(),q.X_error_estimate.max())
ax[1].loglog([lo,hi],[lo,hi],'k--',lw=.9,label='Equality')
ax[1].set(xlabel='Residual energy bound',ylabel='Estimated energy error',title='(b) Residual stability');ax[1].legend(frameon=False);grid(ax[1]);end(fig,low/'verification_pair.pdf')

fig,ax=plt.subplots(1,2,figsize=(7.2,2.9),layout='constrained')
q=read('exp3_sampling_stability/fixed/sampling_summary.csv')
for i,(lab,name) in enumerate([('uniform','Uniform IID'),('sobol','Sobol'),('cell_leverage','Cell leverage'),('gauss_leverage','Gauss leverage')]):
    r=q[q.method==lab].sort_values('N'); x=r.N.to_numpy(float)
    ax[0].loglog(x,r.gram_distortion_median,'o-',color=colors[i],label=name,ms=3)
    ax[0].fill_between(x,r.gram_distortion_p10.to_numpy(float),r.gram_distortion_p90.to_numpy(float),color=colors[i],alpha=.12)
ax[0].axhline(.5,c='k',ls=':',lw=1);ax[0].set(xlabel='Samples $N$',ylabel='Gram distortion',title='(a) Fixed-space sampling');ax[0].legend(frameon=False);grid(ax[0])
q=read('exp3_sampling_stability/coupled/coupled_thresholds.csv')
for i,(name,r) in enumerate(q.groupby('method')):
    r=r.sort_values('M')
    ax[1].semilogy(r.M,r.accuracy_N,'o-',color=colors[i],label=name.title()+' accuracy',ms=4)
    ax[1].semilogy(r.M,r.gram_N,'s--',color=colors[i],label=name.title()+' Gram',ms=4)
ax[1].set(xlabel='Trial dimension $M$',ylabel='Threshold sample count',title='(b) Joint refinement',xticks=[30,63,108]);ax[1].legend(frameon=False);grid(ax[1]);end(fig,low/'sampling_pair.pdf')
fig,ax=plt.subplots(1,2,figsize=(7.2,2.9),layout='constrained')
q=read('exp4_degree_convergence/polynomial/experiment2_refinement.csv')
for i,(p,r) in enumerate(q[q.test=='smooth'].groupby('time_degree')):
    ax[0].semilogy(r.space_degree,r.X_error_estimate,'o-',ms=4,color=colors[i],label=f'$p_t={p}$')
ax[0].set(xlabel='Spatial total degree',ylabel='Estimated energy error',title='(a) Polynomial refinement');ax[0].legend(frameon=False);grid(ax[0])
q=read('exp4_degree_convergence/phs/experiment2_phs_summary.csv')
for i,(method,r) in enumerate(q.groupby('method')):
    r=r.sort_values('M');y=r.X_error_estimate_median.to_numpy()
    ax[1].errorbar(r.M,y,yerr=[y-r.X_error_estimate_min,r.X_error_estimate_max-y],fmt='o-',ms=4,color=colors[i],capsize=2,label=method.replace('_',' ').replace('phs','PHS').title())
ax[1].set_yscale('log');ax[1].set(xlabel='Dictionary size $M$',ylabel='Estimated energy error',title='(b) Matched dictionaries');ax[1].legend(frameon=False);grid(ax[1]);end(fig,low/'dictionary_pair.pdf')

q=pd.read_csv(root/'solver/results/stage2_report/summary.csv')
fig,ax=plt.subplots(1,2,figsize=(7.2,3.25),layout='constrained')
methods=[('structured/strong','Structured'),('legacy-union/strong','SI–OA'),('single/strong/cap32','S32'),('many-single/strong/cap32','MS32'),('repeated/strong/cap32','R32'),('repeated/strong/cap64','R64')]
for i,(method,name) in enumerate(methods):
    r=q[(q.d==8)&(q.comparison==method)].sort_values('benchmark')
    r=r[r.n_ok>0]
    ax[0].semilogy(r.benchmark,r.error_median,marker=['o','s','^','v','D','P'][i],linestyle='none',ms=4,color=colors[i],label=name)
ax[0].set(title='(a) Controlled 8D errors',ylabel='Relative RMS error',xlabel='Benchmark');ax[0].legend(frameon=False,ncol=2,loc='lower right');grid(ax[0])
for i,b in enumerate(['B6','B7','B8']):
    r=q[(q.benchmark==b)&(q.comparison=='repeated/strong/cap64')&(q.n_ok>0)].sort_values('d')
    y=r.error_median.to_numpy()
    ax[1].errorbar(r.d,y,yerr=[y-r.error_min,r.error_max-y],fmt='o-',ms=4,color=colors[i],label=b,capsize=3)
ax[1].set_yscale('log');ax[1].set(title='(b) Extension scaling',xlabel='Dimension',ylabel='Relative RMS error',xticks=[8,32,50,100]);ax[1].legend(frameon=False);grid(ax[1]);end(fig,out/'controlled_scaling.pdf')


q=pd.read_csv(root/'report/matched_baselines_summary.csv')
b9=pd.read_csv(root/'report/b9_summary.csv')
fig,ax=plt.subplots(1,2,figsize=(7.2,3.15),layout='constrained')
for i,(case,d) in enumerate([(c,d) for c in ['B6','B7','B8'] for d in [8,100]]):
    r=q[(q.benchmark==case)&(q.d==d)]
    for j,lab in enumerate(['BRACE cap 64',{'B6':'direct-factor-semigroup','B7':'raw-full-ridge-strong','B8':'trace-only-Gaussian'}[case]]):
        v=r[r.label==lab].iloc[0];y=v['median']
        ax[0].errorbar(i+(-.11 if j==0 else .11),y,yerr=[[y-v.minimum],[v.maximum-y]],fmt=['o','s'][j],color=colors[j],ms=4,capsize=2,label=['BRACE R64','Direct control'][j] if i==0 else None)
ax[0].set_yscale('log');ax[0].set_xticks(range(6),['B6\n8D','B6\n100D','B7\n8D','B7\n100D','B8\n8D','B8\n100D']);ax[0].set(title='(a) Model-aware controls',ylabel='Relative RMS error');ax[0].legend(frameon=False);grid(ax[0])
for j,(method,label,mark) in enumerate([('poly-galerkin','Polynomial Galerkin','x'),('full-galerkin','Fourier Galerkin','D'),('single','Product + single','o'),('repeated','Product + repeated','s')]):
    r=b9[(b9.method==method)&b9.study.isin(['b9_confirm','b9_independent'])]
    y=r['median'].to_numpy()
    ax[1].errorbar(r.d+(-.45+j*.3),y,yerr=[y-r.minimum,r.maximum-y],fmt=mark,capsize=2,ms=4,color=colors[j],label=label)
ax[1].set(title='(b) B9 confirmation',xlabel='Dimension',ylabel='Relative RMS error',xticks=[8,16],ylim=(0,.069));ax[1].legend(frameon=False,loc='lower right');grid(ax[1]);end(fig,out/'matched_controls_pair.pdf')

# Each row is a benchmark panel with three reference times and a common scale.
n=81
xx,yy=np.meshgrid(np.linspace(-1,1,n),np.linspace(-1,1,n))
xy=np.c_[xx.ravel(),yy.ravel()]
x8=np.c_[xy,np.tile([.12,-.18,.25,-.30,.15,-.22],(len(xy),1))]
ts=np.array([0,.05,.25]);te=np.array([0,.5,1.])
def original(c,d=2):return PDE(d,c).exact_matrix(x8 if d==8 else xy,ts)
def profiles(rows,t,path):
    fig,axs=plt.subplots(len(rows),3,figsize=(7.0,1.64*len(rows)),squeeze=False,layout='constrained')
    for i,(name,values) in enumerate(rows):
        values=np.asarray(values);lim=max(np.max(np.abs(values)),1e-15)
        neg=values.min()<-1e-13*lim
        for j,ax in enumerate(axs[i]):
            im=ax.imshow(values[:,j].reshape(xx.shape),extent=(-1,1,-1,1),origin='lower',cmap='RdBu_r' if neg else 'viridis',vmin=-lim if neg else 0,vmax=lim,interpolation='nearest')
            ax.set_xticks([-1,0,1]);ax.set_yticks([-1,0,1] if j==0 else [])
            ax.set_title(f'$t={t[j]:g}$',fontsize=9)
            if j==0:ax.set_ylabel(name+'\n$x_2$',fontsize=9)
            if i==len(rows)-1:ax.set_xlabel('$x_1$')
        fig.colorbar(im,ax=axs[i,:],shrink=.83,pad=.025)
    end(fig,path)
profiles([('(a) B1 Heat',original('heat')),('(b) B2 Reaction',original('reaction')),('(c) B3 Correlated',original('correlated'))],ts,out/'profiles_group1.pdf')
profiles([('(a) B4 (2D)',original('nonseparable')),('(b) B4 (8D)',original('nonseparable',8)),('(c) B5 Nonsmooth',original('nonsmooth'))],ts,out/'profiles_group2.pdf')
profiles([('(a) B6 Advection',B6(2).exact_matrix(xy,te,nx=2401,nq=64)),('(b) B7 Ridge',B7(2).reference(xy,te)),('(c) B8 Density',np.column_stack([Data(2).reference_factor(t,xy) for t in te]))],te,out/'profiles_group3.pdf')
profiles([('B9 (8D)',B9(8).reference(x8,ts))],ts,out/'profiles_b9.pdf')
