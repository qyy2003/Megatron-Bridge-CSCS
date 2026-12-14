import numpy as np
mu=0.95; kappa=1/(1-mu); beta=0.9
def run(k, h=1.0, noise=1.0, lr=1.0, steps=20000, seed=0, est='ols', x0=50.0, drift=0.0):
    rng=np.random.default_rng(seed); x=x0; m=0.0; c=0.0
    a=np.zeros(2); b=np.zeros(2); Hs=[]; xs=[]; prev=None; fs=[]
    for t in range(steps):
        c+=drift*rng.standard_normal()     # moving optimum (random walk)
        g=h*(x-c)+noise*rng.standard_normal()
        if prev is not None:
            gp,pp,zp=prev; dg=g-gp
            a=beta*a+(1-beta)*np.array([dg*pp, dg*zp]); b=beta*b+(1-beta)*np.array([pp*pp, pp*zp])
        z=m; m=mu*m+(1-mu)*g; n=(1-mu)*g+mu*m
        ols = a[0]/b[0] if b[0]>0 else 0.0
        iv = a[1]/b[1] if b[1]!=0 else 0.0
        if est=='ols': H=ols
        elif est=='iv': H=iv
        else: H = ols if iv<=0 else min(iv, ols)
        f=1.0
        if H>0: f=min(1.0, k*kappa*abs(n)/(H*lr))
        step=lr*np.sign(n)*f; fs.append(f)
        prev=(g,-step,z); x=x-step; xs.append(x-c); Hs.append(H)
    xs=np.array(xs); Hs=np.array(Hs); fs=np.array(fs); sl=slice(steps//2,None)
    return np.mean(xs[sl]**2), np.median(Hs[sl]), np.mean(fs[sl]<1)
def muon(lr, drift=0.0, steps=20000):
    rng=np.random.default_rng(0); x=50.0; m=0.0; c=0.0; xs=[]
    for t in range(steps):
        c+=drift*rng.standard_normal(); g=x-c+rng.standard_normal(); m=mu*m+(1-mu)*g; n=(1-mu)*g+mu*m; x-=lr*np.sign(n); xs.append(x-c)
    return np.mean(np.array(xs[steps//2:])**2)
for drift in (0.0, 0.3):
  for lr in (0.3, 3.0, 30.0):
    row=[f"drift {drift} lr {lr:4}: Muon {muon(lr,drift):8.2f}"]
    for k in (1.0,0.5):
        for est in ('ols','iv','guard'):
            ex2,Hm,share=run(k,lr=lr,est=est,drift=drift)
            row.append(f"k{k} {est}: {ex2:6.2f} (H {Hm:4.2f}, f<1 {share:.2f})")
    print(" | ".join(row))
