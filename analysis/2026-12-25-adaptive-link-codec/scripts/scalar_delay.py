# Scalar relay toy with delayed gradient information. Units h = c*eta = 1; rho = h*eta/s.
import numpy as np
MU=0.95; A2=1-MU*MU
def run(rho, d, linear_gain=None, R=4000, T=6000, burn=2000, seed=0):
    rng=np.random.default_rng(seed)
    x=rng.uniform(-0.5,0.5,R); M=np.zeros(R)
    hist=[x.copy() for _ in range(d+1)]
    acc=0.0; n=0
    for t in range(T):
        xs=hist[0]                                  # x_{t-d}
        g=xs+rng.standard_normal(R)/rho
        N=A2*g+MU*MU*M
        M=MU*M+(1-MU)*g
        if linear_gain is None: u=np.sign(N)
        else: u=np.clip(linear_gain*N,-1,1)
        x=x-u
        hist.append(x.copy()); hist.pop(0)
        if t>=burn: acc+=np.mean(x*x); n+=1
    return acc/n
print("E[x^2] in units of (c eta)^2; clean hop = 0.25")
print("rho      d=0      d=1      d=2      d=3    | ratio d1/d0  d2/d0  d3/d0 | (d2-d0)/(d1-d0)")
for rho in (100,30,10,5,3,2,1,0.5,0.2,0.1):
    v=[run(rho,d) for d in range(4)]
    r=(v[2]-v[0])/(v[1]-v[0]) if v[1]>v[0] else float('nan')
    print(f"{rho:5g} "+" ".join(f"{a:8.3f}" for a in v)+f" | {v[1]/v[0]:8.2f} {v[2]/v[0]:6.2f} {v[3]/v[0]:6.2f} | {r:6.1f}")
