import numpy as np
mu=0.95
def run(k, kappa, h=1.0, noise=0.0, steps=4000, lr=None, H=None, x0=1.0, seed=0, secant=True):
    rng=np.random.default_rng(seed); x=x0; m=0.0; xs=[]; num=den=0.0; prev=None
    gs=[]; ps=[]
    for t in range(steps):
        g=h*x+noise*rng.standard_normal(); gs.append(g)
        m=mu*m+(1-mu)*g; n=(1-mu)*g+mu*m
        Hu = h if H is None else H
        step = k*kappa*n/Hu
        if lr is not None: step=np.clip(step,-lr,lr)
        ps.append(-step); x=x-step; xs.append(x)
    gs=np.array(gs); ps=np.array(ps)
    dg=gs[1:]-gs[:-1]; p=ps[:-1]   # dg between g_t and g_{t+1}, displacement during step t
    return np.array(xs), (dg*p).sum()/(p*p).sum()
for kappa,name in ((1.0,'kappa=1 (slope, EMA)'),(1/(1-mu),'kappa=1/(1-mu)')):
    xs,_=run(1.0,kappa,steps=60)
    print(name, 'k=1 noiseless |x| at steps 1..4, 20, 60:', np.round(np.abs(xs[[0,1,2,3,19,59]]),4))
for k in (1.3,1.35,1.4):
    xs,_=run(k,1/(1-mu),steps=3000); print('k',k,'|x| at 3000:',abs(xs[-1]))
for k in (0.5,1.0):
    xs,H=run(k,1/(1-mu),noise=1.0,steps=200000); print('noisy k',k,'secant H/h =',round(H,4),'E x^2',round(np.mean(xs[1000:]**2),3))
