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

ref=sim(); gases=['H2O','CO2','CH4','CO','NH3']
def off(a): return a-wmean(a)
def rmss(a,b): return np.sqrt((off(a-b)**2/n**2).mean(1))
def slope(a,b): x,y=off(b),off(a); return (x*y/n**2).sum(1)/(x*x/n**2).sum(1)
k=1.380649e-23; mu=np.asarray(G.mean_molecular_weight(jnp.asarray(th))); H=k*T[idx]/(mu*G.M_U*gr); dH=2*R*H/Rs**2
def t(j,dx): a=th.copy(); a[:,j]+=dx; return a
def tm(f): a=th.copy(); a[:,0]*=f; return a
drop=[sim(t(j,-12)) for j in range(1,6)]
mat=np.stack([rmss(x,ref) for x in drop],1)>1
print('fraction of planets where removing the gas changes the spectrum by >1 sigma rms:',dict(zip(gases,mat.mean(0).round(2))))
def rep(name,a,b):
    r=rmss(a,b); per=[np.median(r[mat[:,j]]) for j in range(5)]
    print(f'{name:26s} rms/sigma {np.median(r):5.2f} (95% {np.quantile(r,.95):5.2f}) | slope {np.median(slope(a,b)):.3f} | offset/H {np.median((wmean(a-b)[:,0])/dH):+.2f} | rms where gas matters',np.round(per,2))
rep('made-up 011 vs ABC',ref,d); print('-- mistakes')
rep('T x1.03',sim(tm(1.03)),ref); rep('T x1.05',sim(tm(1.05)),ref); rep('T x1.10',sim(tm(1.1)),ref); rep('no He',sim(hscale=1.15),ref); rep('R x1.1',sim(R=R*1.1,gr=gr/1.21),ref)
rep('all X x2',sim(np.c_[th[:,:1],th[:,1:]+np.log10(2)]),ref); rep('all X x10',sim(np.c_[th[:,:1],th[:,1:]+1]),ref)
for j,x in zip(gases,drop): rep(j+' missing',x,ref)
rep('H2O<->CH4',sim(th[:,[0,3,2,1,4,5]]),ref)
p0=G.P0; G.P0=1e5; G.binned_depth.__wrapped__ if hasattr(G.binned_depth,'__wrapped__') else 0
rep('Rp at 1 bar, not 10',sim(),ref); G.P0=p0
h=T[T>4000]; print('clip T to 4000: label too low by K, median/max',np.median(h-4000),(h-4000).max(),'scale height too small by',np.round(np.median(1-4000/h),3),np.round((1-4000/h).max(),3))
for a in (2000,2500,3000): print('T>',a,(T>a).mean().round(3))
