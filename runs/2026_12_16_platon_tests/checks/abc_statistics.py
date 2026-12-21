import numpy as np
z=np.load('data/abc/abc_level1.npz'); d,n=z['depth'],z['noise']; T=z['planet_temp_model']; lam=z['lam'][0]
q=lambda x:np.round(np.quantile(x,[.01,.05,.25,.5,.75,.95,.99]),4)
pid=z['planet_ID']; print('unique planet_ID',len(np.unique(pid)),'unique T',len(np.unique(T)))
key=np.round(np.stack([T,z['planet_mass'],z['planet_radius'],z['star_radius']],1),6)
u,inv,c=np.unique(key,axis=0,return_inverse=True,return_counts=True); print('unique planets',len(u),'copies',q(c))
for a in (3000,3500,4000,4500,5000): m=T>a; print('T>',a,'spectra',m.sum(),'frac',m.mean(),'planets',len(np.unique(key[m],axis=0)))
m=T>4000
for k in ['planet_mass','planet_radius','star_radius','star_temperature']: print('hot',k,q(z[k][m]),'| all',q(z[k]))
print('share of T variance from T>4000:',((T[m]-T.mean())**2).sum()/((T-T.mean())**2).sum(),'sd all',T.std(),'sd cut',T[~m].std())
feat=d.max(1)-d.min(1); mn=np.median(n,1)
print('feature ppm',q(feat*1e6)); print('noise ppm',q(mn*1e6)); print('feature/noise',q(feat/mn)); 
print('feat/noise hot',q((feat/mn)[m]))
# chi2-like effect of a 10% / 5% / 25% (of feature) rms shape error
for f in (.02,.05,.1,.25): print('shape err',f,'in sigma per bin (median bin)',q(f*feat/mn))
# scale height
k=1.380649e-23;mu=2.3*1.6605e-27;g=6.674e-11*z['planet_mass']*1.898e27/(z['planet_radius']*7.1492e7)**2
H=k*T/(mu*g); dH=2*z['planet_radius']*7.1492e7*H/(z['star_radius']*6.957e8)**2
print('feature in scale heights',q(feat/dH)); print('noise in scale heights',q(mn/dH)); print('H/Rp',q(H/(z['planet_radius']*7.1492e7)))
# is depth noisy? red/adjacent-bin second difference vs noise, for planets with largest noise/feature
s=(d[:,:-2]-2*d[:,1:-1]+d[:,2:])/np.sqrt(n[:,:-2]**2+4*n[:,1:-1]**2+n[:,2:]**2)
print('second-diff/noise sd by bin (min bins)',np.round(np.sort(1.4826*np.median(np.abs(s-np.median(s,0)),0))[:6],3))
lowf=np.argsort(feat/mn)[:300]; print('flattest: second diff pull sd',1.4826*np.median(np.abs(s[lowf])), 'feat/noise there',(feat/mn)[lowf][[0,150,299]])
# base radius vs depth: check Rp def
r=np.sqrt(d.min(1))*z['star_radius']*6.957e8/(z['planet_radius']*7.1492e7); print('min radius / Rp',q(r)); print('(Rmin-Rp)/H',q((r-1)*z['planet_radius']*7.1492e7/H))
# grey absorption by mol range
for c_ in ['H2O_model','CO2_model','CH4_model','CO_model','NH3_model']: print(c_,np.log10(z[c_]).min().round(2),np.log10(z[c_]).max().round(2))
