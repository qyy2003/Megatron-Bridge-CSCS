import numpy as np
from bl_np import BL, ns5
def bl_linear(k, steps, mu=0.95, lr=0.1, h=2.0, m=64, n=128):
    rng=np.random.default_rng(12); x=1e-3*rng.standard_normal((m,n)); x0=np.linalg.norm(x); mom=np.zeros_like(x); ad=BL(k); r=[]
    ad.hnum[:]=h; ad.hden[:]=1.0
    for t in range(steps):
        g=h*x; mom=mu*mom+(1-mu)*g; nest=(1-mu)*g+mu*mom
        out=ad.update(ns5(nest),nest,g,lr,mu); x=x-lr*out; r.append(np.linalg.norm(x)/x0)
        print(f"  k {k} step {t+1}: max f-share<1 {ad.log[-1]['flt1'].sum()/64:.2f}")
    return r
def scalar(k,mu,steps):
    a,x,mm,out=k/(1-mu),1.0,0.0,[]
    for _ in range(steps):
        mm=mu*mm+(1-mu)*x; x=x-a*((1-mu)*x+mu*mm); out.append(abs(x))
    return out
print(bl_linear(1.0,2), scalar(1.0,0.95,2)); print(bl_linear(0.5,3), scalar(0.5,0.95,3))
