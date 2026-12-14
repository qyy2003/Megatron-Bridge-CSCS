import numpy as np
from rank1_toy import rank1_toy
for h in (1.0,4.0):
    res={}
    for name,kg in (("Muon",1e30),("BL1",1.0),("BL.5",0.5)):
        L,ad=rank1_toy(kg,hhi=h,hlo=h,s0=1e-4,steps=600,x0=0.02,lr=0.01); lg=ad.log[-200:]
        res[name]=(L[-200:].mean(), np.sum([d['absa'][:5].sum() for d in lg]), np.sum([d['absa'].sum() for d in lg]))
    print(f"h {h}: " + " | ".join(f"{k} loss {v[0]:.2e} abs_after top bins {v[1]:.3e} all {v[2]:.3e}" for k,v in res.items()))
