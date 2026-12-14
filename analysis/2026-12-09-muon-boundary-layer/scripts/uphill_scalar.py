import numpy as np
mu=0.95; kappa=1/(1-mu)
def run(k, lr, noise=1.0, steps=40000, seed=1, H=1.0):
    rng=np.random.default_rng(seed); x=50.0; m=0.0; up=[]; xs=[]; prev=None
    for t in range(steps):
        g=x+noise*rng.standard_normal()
        if prev is not None: up.append(g*prev<0)   # slope after the step against the step's momentum sign
        m=mu*m+(1-mu)*g; n=(1-mu)*g+mu*m
        f=1.0 if k is None else min(1.0,k*kappa*abs(n)/(H*lr))
        x-=lr*np.sign(n)*f; prev=n; xs.append(x)
    return np.mean(up[steps//2:]), np.mean(np.array(xs[steps//2:])**2)
for lr in (3.0,30.0):
    print(f"lr {lr}: " + " | ".join(f"{nm} uphill {u:.2f} Ex2 {e:.2f}" for nm,(u,e) in (("Muon",run(None,lr)),("k1",run(1.0,lr)),("k0.5",run(0.5,lr)),("k0.25",run(0.25,lr)))))
