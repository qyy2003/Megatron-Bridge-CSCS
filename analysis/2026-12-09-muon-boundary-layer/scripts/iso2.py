import numpy as np, sys
from rank1_toy import rank1_toy
for h in (1.0, 4.0):
  for s0 in (1e-4, 3e-4):
    for name,kg in (("Muon",1e30),("BL k=1",1.0),("BL k=.5",0.5)):
        L,ad=rank1_toy(kg, hhi=h, hlo=h, s0=s0, steps=600, x0=0.02, lr=0.01)
        lg=ad.log[-200:]
        with np.errstate(all='ignore'):
            hh=np.nanmean([d['h'] for d in lg],axis=0)/h; ols=np.nanmean([d['ols'] for d in lg],axis=0)/h
            up=np.sum([d['up'] for d in lg],axis=0)/np.sum([d['da'] for d in lg],axis=0)
            fl=np.sum([d['flt1'] for d in lg],axis=0)/np.sum([d['dirs'] for d in lg],axis=0)
            tot_up=np.sum([d['up'].sum() for d in lg])/np.sum([d['da'].sum() for d in lg])
        print(f"h {h} s0 {s0} {name:7s} loss {L[-200:].mean():.3e} | H/h {np.round(hh,3)} | OLS/h {np.round(ols,2)} | uphill {np.round(up,2)} all {tot_up:.3f} | f<1 {np.round(fl,2)}")
