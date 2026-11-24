"""
Check of the correlated-average formulas used in docs/notes/repulsive_ensembles.tex (test set). Run from the repo root:
JAX_PLATFORMS=cpu PYTHONPATH=. python runs/2026_11_24_nodropout/checks/correlated_average.py
"""
import numpy as np, itertools
from source_jax.eval.metrics import combine
np.set_printoptions(precision=3,suppress=True,linewidth=150)
for n,d in [('dropout','runs/2026_11_11_jax_ensemble/out/beta0_seed0')]+[(f'nodrop s{i}',f'runs/2026_11_24_nodropout/out/beta0_seed{i}') for i in range(3)]:
    t=np.load(d+'/predictions_test.npz'); p,y=t['predictions'].astype(float),t['labels'].astype(float); M=len(p)
    e=p[...,0]-y; z=e/np.sqrt(p[...,1]); pr=list(itertools.combinations(range(M),2)); c=combine(p)
    re=np.array([np.mean([np.corrcoef(e[a,:,j],e[b,:,j])[0,1] for a,b in pr]) for j in range(6)])
    rz=np.array([np.mean([np.corrcoef(z[a,:,j],z[b,:,j])[0,1] for a,b in pr]) for j in range(6)])
    print(n,'\n rho(err)',re,'\n rho(pull)',rz)
    print(' RMSE ratio measured',np.sqrt(((c['mu']-y)**2).mean(0))/np.sqrt((e**2).mean(1)).mean(0),' toy sqrt(rho+(1-rho)/M)',np.sqrt(re+(1-re)/M))
    s2=z.var((0,1)); 
    print(' ens pull measured',((c['mu']-y)/np.sqrt(c['s2_tot'])).std(0),' toy from rho(pull)',np.sqrt(s2*(rz+(1-rz)/M)/(1+s2*(1-rz)*(1-1/M))),' k(test)',(((c['mu']-y)**2)/c['s2_tot']).mean(0))
