import numpy as np, sys
from bl_np import BL, ns5
def rank1_toy(k_gain, steps=1500, lr=0.01, r=7, hhi=100.0, hlo=1.0, s0=0.005, mu=0.95, seed=0, est='guard', m=64, n=128, x0=0.3):
    rng=np.random.default_rng(seed)
    A=np.linalg.qr(rng.standard_normal((m,m)))[0]; B=np.linalg.qr(rng.standard_normal((n,n)))[0]
    Uj=A[:,:r]; Vj=B[:,:r]
    X=x0*rng.standard_normal((m,n)); mom=np.zeros((m,n)); ad=BL(k_gain,est=est); L=[]
    for t in range(int(steps)):
        y=np.einsum('ij,ik,kj->j',Uj,X,Vj)            # y_j = u_j^T X v_j
        L.append(0.5*hlo*(X*X).sum()+0.5*(hhi-hlo)*(y*y).sum())
        xi=rng.standard_normal((m,n)); xj=rng.standard_normal(r)
        g=hlo*X+(Uj*((hhi-hlo)*y))@Vj.T + s0*np.sqrt(hlo)*xi + (Uj*(s0*(np.sqrt(hhi)-np.sqrt(hlo))*xj))@Vj.T
        mom=mu*mom+(1-mu)*g; nest=(1-mu)*g+mu*mom
        out=ad.update(ns5(nest),nest,g,lr,mu)
        X=X-lr*out
    return np.array(L), ad
if __name__=="__main__":
    last=300; HH=float(dict(a.split("=") for a in sys.argv[1:]).get("hhi",100)); true=np.array([HH,np.nan,HH,HH,HH,1,1,1.])
    kw=dict(a.split('=') for a in sys.argv[1:]); kw={k:float(v) for k,v in kw.items()}
    for name,kg in (("Muon",1e30),("BL k=1",1.0),("BL k=0.5",0.5)):
        L,ad=rank1_toy(kg,**kw); lg=ad.log[-last:]
        with np.errstate(all='ignore'):
            h=np.nanmean([d['h'] for d in lg],axis=0)/true; ols=np.nanmean([d['ols'] for d in lg],axis=0)/true; iv=np.nanmean([d['iv'] for d in lg],axis=0)/true
            up=np.sum([d['up'] for d in lg],axis=0)/np.sum([d['da'] for d in lg],axis=0); fl=np.sum([d['flt1'] for d in lg],axis=0)/np.sum([d['dirs'] for d in lg],axis=0)
        st=[0,2,3,4]; su=np.sum([d['up'][st].sum() for d in lg])/np.sum([d['da'][st].sum() for d in lg])
        print(f"{name:9s} loss {L[-last:].mean():.3e} | H/true {np.round(h,2)} | OLS {np.round(ols,2)} | IV {np.round(iv,2)}")
        print(f"{'':9s} uphill {np.round(up,2)} stiff {su:.3f} | f<1 {np.round(fl,2)}")
