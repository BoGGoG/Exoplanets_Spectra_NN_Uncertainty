import numpy as np, jax, jax.numpy as jnp
jax.config.update('jax_enable_x64',True)
from source_jax.atmo import generator as G
z=np.load('data/abc/abc_level1.npz'); T=z['planet_temp_model']
rng=np.random.default_rng(0)
ok=np.where(T<=4000)[0]; 
# spread over T: equal numbers per T decile
e=np.quantile(T[ok],np.linspace(0,1,11)); idx=np.concatenate([rng.choice(ok[(T[ok]>=e[i])&(T[ok]<=e[i+1])],200,replace=False) for i in range(10)])
d,n=z['depth'][idx],z['noise'][idx]; lo=z['lam'][idx]-z['width'][idx]/2; hi=z['lam'][idx]+z['width'][idx]/2
th=np.stack([T[idx]]+[np.log10(z[k][idx]) for k in ['H2O_model','CO2_model','CH4_model','CO_model','NH3_model']],1)
R=z['planet_radius'][idx]*G.R_JUP; gr=G.G_NEWTON*z['planet_mass'][idx]*G.M_JUP/R**2; Rs=z['star_radius'][idx]*G.R_SUN
g=G.make(dtype=jnp.float64)
lo=np.maximum(lo,0.5)
def sim(th=th,R=R,gr=gr,hscale=1.,g=g):
    return np.asarray(G.binned_depth(g,jnp.asarray(th),dict(r0=jnp.asarray(R),g=jnp.asarray(gr/hscale),rstar=jnp.asarray(Rs)),jnp.asarray(lo),jnp.asarray(hi)))
def wmean(x): w=1/n**2; return (x*w).sum(1,keepdims=True)/w.sum(1,keepdims=True)
def rep(name,a,b):
    f=b.max(1)-b.min(1); x=a-b; x=x-np.median(x,1,keepdims=True); y=a-b-wmean(a-b)
    m=np.median(np.abs(x),1)/f; c=np.sqrt((y**2/n**2).mean(1)); cc=[np.corrcoef(p,q)[0,1] for p,q in zip(a,b)]
    print(f'{name:34s} metric median {np.median(m):.3f} (5-95% {np.quantile(m,.05):.3f}-{np.quantile(m,.95):.3f}) | rms err in sigma {np.median(c):.2f} | corr {np.median(cc):.3f}')
    return m
ref=sim()
print('--- made-up generator 011 vs ABC, same planets'); m=rep('011 vs ABC',ref,d)
for i in range(0,10,3): print('   T decile',i,np.round(np.median(m[200*i:200*i+200]),3))
flat=np.repeat(np.median(d,1,keepdims=True),52,1); rep('FLAT line vs ABC',flat,d)
perm=rng.permutation(len(idx)); 
print('--- deliberate mistakes (011 vs 011 with a mistake)')
def t(j,dx): a=th.copy(); a[:,j]+=dx; return a
def tm(f): a=th.copy(); a[:,0]*=f; return a
rep('T x 1.05',sim(tm(1.05)),ref); rep('T x 1.10',sim(tm(1.1)),ref); rep('T x 1.5',sim(tm(1.5)),ref)
rep('no He (H x 1.15)',sim(hscale=1.15),ref)
rep('radius in Earth-size error x1.1',sim(R=R*1.1,gr=gr/1.21),ref)
rep('all X x 2',sim(np.c_[th[:,:1],th[:,1:]+np.log10(2)]),ref); rep('all X x 10',sim(np.c_[th[:,:1],th[:,1:]+1]),ref)
for j,k in enumerate(['H2O','CO2','CH4','CO','NH3'],1): rep(f'{k} missing',sim(t(j,-12)),ref)
rep('H2O and CH4 swapped',sim(th[:,[0,3,2,1,4,5]]),ref)
rep('no CIA',sim(g=g._replace(cia=g.cia*0)),ref); rep('no Rayleigh',sim(g=g._replace(rayleigh=g.rayleigh*0)),ref)
# wrong planet's abundances
rep('abundances of another planet',sim(np.c_[th[:,:1],th[perm,1:]]),ref)
# linear bias: how far do parameters move for mistake-size systematic at ABC noise
x0=ref; J=[]
for j,h in enumerate([20,.05,.05,.05,.05,.05]):
    J.append((sim(t(j,h))-sim(t(j,-h)))/(2*h))
J.append(2*x0) # free radius
J=np.stack(J,2)/n[:,:,None]
pr=np.array([619,1.73,1.44,1.73,.87,1.44]); P=np.diag(np.r_[1/pr**2,0.])
r=(d-ref); r=r-np.median(r,1,keepdims=True); f=ref.max(1)-ref.min(1)
for lev in (.02,.05,.1):
    s=r/np.median(np.abs(r),1,keepdims=True)*(lev*f)[:,None]/n
    A=np.einsum('bij,bik->bjk',J,J)+P+np.diag([0]*6+[1e-9]); b=np.einsum('bij,bi->bj',J,s)
    sh=np.linalg.solve(A,b[...,None])[...,0][:,:6]; sd=np.sqrt(np.linalg.inv(A)[:,range(6),range(6)])
    print('shape error',lev,'-> median |param shift| T[K],logX:',np.round(np.median(np.abs(sh),0),2),' in posterior sd:',np.round(np.median(np.abs(sh)/sd,0),2))
