import numpy as np
mu=0.95; kappa=1/(1-mu); beta=0.9
def run(k, h=1.0, noise=1.0, lr=1.0, steps=20000, seed=0, est='ols', x0=50.0):
    rng=np.random.default_rng(seed); x=x0; m=0.0
    num=den=0.0; Hs=[]; xs=[]; prev=None; fs=[]
    for t in range(steps):
        g=h*x+noise*rng.standard_normal()
        if prev is not None:   # secant over the previous step: prev=(g_prev, p_prev, z_prev)
            gp,pp,zp=prev; dg=g-gp
            w = pp if est=='ols' else zp
            num=beta*num+(1-beta)*dg*w; den=beta*den+(1-beta)*pp*w
        z=m   # momentum before g_t (instrument)
        m=mu*m+(1-mu)*g; n=(1-mu)*g+mu*m
        H = num/den if den!=0 else 0.0
        if est=='min' and prev is not None: pass
        step=lr*np.sign(n)
        f=1.0
        if H>0: f=min(1.0, k*kappa*abs(n)/(H*lr))
        step*=f; fs.append(f)
        prev=(g,-step,z); x=x-step; xs.append(x); Hs.append(H)
    xs=np.array(xs); Hs=np.array(Hs); fs=np.array(fs)
    sl=slice(steps//2,None)
    return np.mean(xs[sl]**2), np.median(Hs[sl]), np.percentile(Hs[sl],[10,90]), np.mean(fs[sl]<1)
for lr in (0.3, 3.0, 30.0):
    for k in (1.0,0.5):
        for est in ('ols','iv'):
            ex2,Hm,Hq,share=run(k,lr=lr,est=est)
            print(f"lr {lr:5} k {k} {est:3}: E x^2 {ex2:8.3f}  Hhat median {Hm:6.3f} p10/p90 {Hq[0]:6.2f}/{Hq[1]:6.2f}  share f<1 {share:.2f}")
    # plain Muon (relay)
    rng=np.random.default_rng(0); x=50.0; m=0.0; xs=[]
    for t in range(20000):
        g=x+rng.standard_normal(); m=mu*m+(1-mu)*g; n=(1-mu)*g+mu*m; x-=lr*np.sign(n); xs.append(x)
    print(f"lr {lr:5} Muon relay E x^2 {np.mean(np.array(xs[10000:])**2):8.3f}")
