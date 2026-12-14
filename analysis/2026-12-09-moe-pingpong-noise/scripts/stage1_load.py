import numpy as np, glob, re, sys, collections
D = sys.argv[1]
def load(r):
    out, tok = {}, {}
    for f in sorted(glob.glob(f"{D}/norms_r{r:03d}_s*.npz")):
        z = np.load(f)
        for i, s in enumerate(z['steps']):
            out[int(s)] = z['data'][i]; tok[int(s)] = z['tokens'][i]
        meta = (z['gids'], z['segs'], z['expert'], z['router_gids'])
    return out, tok, meta
for stage, base in ((0, 0), (1, 16)):
    rows = []
    zero_a = 0; nseg = 0
    for j in range(8):
        d0, t0, (g, s, e, rg) = load(base + j)
        d1, _, _ = load(base + j + 8)
        rmap = {}
        for ri, name in enumerate(rg):
            m = re.search(r'layers\.(\d+)\.', str(name)); rmap[(str(name).startswith('mtp') or 'mtp' in str(name), int(m.group(1)) if m else -1)] = ri
        if j == 0 and stage == 1: print('router gids sample', rg[:2], rg[-2:]); print('expert gid sample', [str(x) for x in g[e][:2]], [str(x) for x in g[e][-2:]])
        for i in np.where(e)[0]:
            gid = str(g[i]); m = re.search(r'layers\.(\d+)\..*\.e(\d+)$', gid)
            L, ex = int(m.group(1)), int(m.group(2)); mtp = 'mtp' in gid
            ri = rmap.get((mtp, L))
            for st in d0:
                a, b, gg = d0[st][i, 0], d1[st][i, 0], d0[st][i, 1]
                nseg += 1; zero_a += (a == 0) + (b == 0)
                tk = t0[st][ri, ex] if ri is not None else np.nan
                rows.append((tk, a, b, gg, mtp, 'fc1' in gid))
    R = np.array(rows, dtype=float)
    print('stage', stage, 'segments x steps', nseg, 'zero own norms', zero_a, 'mtp rows', int(R[:, 4].sum()))
    tk = R[:, 0]; mean = np.nanmean(tk)
    for lo, hi in ((0, 1e-9), (1e-9, 0.01), (0.01, 0.1), (0.1, 0.5), (0.5, 1), (1, 2), (2, 100)):
        sel = (tk >= lo * mean) & (tk < hi * mean) & (R[:, 4] == 0)
        if sel.sum() == 0: continue
        aa, bb, gg = R[sel, 1], R[sel, 2], R[sel, 3]
        ab = 2 * gg - (aa + bb) / 2
        print('  load %.2g-%.2g n=%d rho(sums)=%.3f r=%.3f' % (lo, hi, sel.sum(), ab.sum() / np.sqrt(aa.sum() * bb.sum()), (aa.sum() + bb.sum()) / 2 / gg.sum()))
    sel = R[:, 4] == 1
    if sel.any():
        aa, bb, gg = R[sel, 1], R[sel, 2], R[sel, 3]; ab = 2 * gg - (aa + bb) / 2
        print('  MTP experts rho(sums)=%.3f' % (ab.sum() / np.sqrt(aa.sum() * bb.sum())))
