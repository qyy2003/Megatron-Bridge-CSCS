import numpy as np
mu=0.95; kappa=1/(1-mu); beta=0.9
def run(k, D=10, lr=3.0, steps=6000, seed=0, est='ols', fixedH=None):
    rng=np.random.default_rng(seed); x=np.full(D,50.0); m=np.zeros(D)
    a=np.zeros(2); b=np.zeros(2); prev=None; xs=[]; Hs=[]
    for t in range(steps):
        g=x+rng.standard_normal(D)
        if prev is not None:
            gp,pp,zp=prev; dg=g-gp
            a=beta*a+(1-beta)*np.array([dg@pp, dg@zp]); b=beta*b+(1-beta)*np.array([pp@pp, pp@zp])
        z=m.copy(); m=mu*m+(1-mu)*g; n=(1-mu)*g+mu*m
        ols=a[0]/b[0] if b[0]>0 else 0.0; iv=a[1]/b[1] if b[1]!=0 else 0.0
        H={'ols':ols,'iv':iv,'guard':(ols if iv<=0 else min(iv,ols))}[est] if fixedH is None else fixedH
        f=np.ones(D)
        if H>0: f=np.minimum(1.0,k*kappa*np.abs(n)/(H*lr))
        step=lr*np.sign(n)*f; prev=(g,-step,z); x=x-step; xs.append(np.mean(x**2)); Hs.append(H)
    return np.mean(xs[steps//2:]), np.median(Hs[steps//2:])
for lr in (3.0,30.0):
    for k in (1.0,0.5):
        out=[f"lr {lr} k {k}: exactH {run(k,lr=lr,fixedH=1.0)[0]:.2f}"]
        for est in ('ols','iv','guard'):
            e,H=run(k,lr=lr,est=est); out.append(f"{est} {e:.2f} (H {H:.2f})")
        print(" | ".join(out))
