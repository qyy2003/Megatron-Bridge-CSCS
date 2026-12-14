"""numpy port of BoundaryLayerAdapter + the noisy block toy, to choose the unit-test parameters."""
import numpy as np, sys
FRACS=(0.01,0.02,0.05,0.10,0.25,0.50,1.0)
def bin_index(k):
    idx=np.empty(k,int); lo=0
    for b,hi in enumerate([1]+[max(1,int(np.ceil(f*k))) for f in FRACS]):
        hi=max(hi,lo); idx[lo:hi]=b; lo=hi
    return idx
def ns5(x):
    a,b,c=3.4445,-4.7750,2.0315
    t=x.shape[0]>x.shape[1]
    X=x.T if t else x
    X=X/(np.linalg.norm(X)+1e-7)
    for _ in range(5):
        A=X@X.T; B=b*A+c*A@A; X=a*X+B@X
    return X.T if t else X
class BL:
    def __init__(s,k,beta=0.9,est='guard'):
        s.k=k; s.beta=beta; s.sets=[]; s.hnum=np.zeros((2,8)); s.hden=np.zeros((2,8)); s.est=est; s.log=[]
    def H(s):
        with np.errstate(divide='ignore',invalid='ignore'):
            ols=np.where(s.hden[0]>0,s.hnum[0]/s.hden[0],np.nan); iv=np.where(s.hden[1]!=0,s.hnum[1]/s.hden[1],np.nan)
        if s.est=='ols': return ols
        if s.est=='iv': return iv
        return np.where(iv>0,np.minimum(iv,ols),ols)
    def update(s,upd,nest,grad,lr,mu):
        s.absa=np.zeros(8)
        tall=upd.shape[0]>=upd.shape[1]; side=(lambda x:x) if tall else (lambda x:x.T)
        k=min(upd.shape); idx=bin_index(k); kappa=1/(1-mu)
        g=side(grad); sec=np.zeros((5,8)); pend=[]; up=np.zeros(8); da=np.zeros(8)
        proj=lambda x,S:(S['U']*(x@S['V'])).sum(0)
        for S in s.sets:
            sl=proj(g,S)
            if S['p'] is not None:
                dg=sl-S['s1']
                for r,v in enumerate((dg*S['p'],S['p']**2,dg*S['z'],S['p']*S['z'],np.ones(k))): np.add.at(sec[r],idx,v)
            else:
                S['s1']=sl; a=sl*S['o']; np.add.at(up,idx,(a<0)*1.0); np.add.at(s.absa,idx,np.abs(a)); np.add.at(da,idx,1.0); pend.append(S)
        got=sec[4]>0
        for r,(i,j) in enumerate(((0,1),(2,3))):
            s.hnum[r]=np.where(got,s.beta*s.hnum[r]+(1-s.beta)*sec[i],s.hnum[r]); s.hden[r]=np.where(got,s.beta*s.hden[r]+(1-s.beta)*sec[j],s.hden[r])
        h=s.H(); hb=h[idx]
        n_=side(nest); w,V=np.linalg.eigh(n_.T@n_); V=V[:,::-1]; nv=n_@V; sig=np.linalg.norm(nv,axis=0); U=nv/np.maximum(sig,1e-300)
        o_=side(upd); o=(U*(o_@V)).sum(0)
        with np.errstate(invalid='ignore'):
            ok=(hb>0)&(o>0)&(sig>0)
        f=np.ones(k)
        if lr>0: f=np.where(ok,np.minimum(1,s.k*kappa*sig/np.where(ok,hb*lr*o,1)),1)
        out=upd if np.all(f==1) else (upd-((upd@V)*(1-f))@V.T if tall else upd-V@((1-f)[:,None]*(V.T@upd)))
        oa=side(out)
        for S in pend:
            S['p']=-lr*proj(oa,S); S['z']=(proj(n_,S)-(1-mu*mu)*S['s1'])/(mu*mu)
        s.sets=pend+[dict(U=U,V=V,o=o,s1=None,p=None,z=None)]
        with np.errstate(divide='ignore',invalid='ignore'):
            ols=np.where(s.hden[0]>0,s.hnum[0]/s.hden[0],np.nan); iv=np.where(s.hden[1]!=0,s.hnum[1]/s.hden[1],np.nan)
        s.log.append(dict(absa=s.absa.copy(),h=h,ols=ols,iv=iv,up=up,da=da,flt1=np.bincount(idx,weights=(f<1)*1.0,minlength=8),dirs=np.bincount(idx,minlength=8)))
        return out
def block_toy(k_gain, steps=1500, lr=0.01, r=7, hhi=100.0, hlo=1.0, s0=0.005, mu=0.95, seed=0, est='guard', m=64, n=128):
    rng=np.random.default_rng(seed)
    A=np.linalg.qr(rng.standard_normal((m,m)))[0]; B=np.linalg.qr(rng.standard_normal((n,n)))[0]
    H=np.full((m,n),hlo); H[:r,:r]=hhi
    Y=0.3*rng.standard_normal((m,n))/np.sqrt(H)   # rotated deviation
    mom=np.zeros((m,n)); ad=BL(k_gain,est=est); L=[]
    for t in range(steps):
        L.append(0.5*(H*Y*Y).sum())
        g=A@(H*Y+s0*np.sqrt(H)*rng.standard_normal((m,n)))@B.T
        mom=mu*mom+(1-mu)*g; nest=(1-mu)*g+mu*mom
        upd=ns5(nest)
        out=ad.update(upd,nest,g,lr,mu)
        Y=Y-lr*(A.T@out@B)
    return np.array(L), ad
if __name__=="__main__":
    last=300
    for name,kg in (("Muon (k huge)",1e30),("BL k=1",1.0),("BL k=0.5",0.5)):
        L,ad=block_toy(kg)
        lg=ad.log[-last:]
        h=np.nanmean([d['h'] for d in lg],axis=0); ols=np.nanmean([d['ols'] for d in lg],axis=0); iv=np.nanmean([d['iv'] for d in lg],axis=0)
        up=np.sum([d['up'] for d in lg],axis=0)/np.maximum(np.sum([d['da'] for d in lg],axis=0),1)
        fl=np.sum([d['flt1'] for d in lg],axis=0)/np.sum([d['dirs'] for d in lg],axis=0)
        st=[0,2,3,4]
        print(f"{name:14s} loss(last {last}) {L[-last:].mean():.4e}  H/true per bin {np.round(h/np.array([100,1,100,100,100,1,1,1.]),3)}")
        print(f"{'':14s} OLS/true {np.round(ols/np.array([100,1,100,100,100,1,1,1.]),3)}  IV/true {np.round(iv/np.array([100,1,100,100,100,1,1,1.]),3)}")
        print(f"{'':14s} uphill per bin {np.round(up,2)}  stiff-bins uphill {np.sum([d['up'][st].sum() for d in lg])/np.sum([d['da'][st].sum() for d in lg]):.3f}  share f<1 {np.round(fl,2)}")
