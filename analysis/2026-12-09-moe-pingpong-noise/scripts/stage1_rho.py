import numpy as np, glob, re, sys, collections
D = sys.argv[1]
def load(r):
    out = {}
    for f in sorted(glob.glob(f"{D}/norms_r{r:03d}_s*.npz")):
        z = np.load(f)
        for i, s in enumerate(z['steps']):
            out[int(s)] = z['data'][i]
        meta = (z['gids'], z['segs'], z['expert'], z['names'])
    return out, meta
def kind(g, e):
    if g.startswith('mtp'): k = 'mtp:'
    else: k = ''
    if e: return k+'routed'
    if 'shared_expert' in g and 'gate' not in g: return k+'shared'
    if 'router' in g: return k+'router'
    if 'self_attention' in g and ('linear_qkv.weight' in g or 'linear_proj.weight' in g): return k+'attn'
    if ('in_proj.weight' in g or 'out_proj.weight' in g): return k+'gdn'
    if 'embedding' in g or 'output_layer' in g: return k+'emb/out'
    return k+'other'
res = collections.defaultdict(lambda: [[], [], [], []])  # sum aa, bb, gg per kind/stage
for stage, base in ((0, 0), (1, 16)):
    for j in range(8):
        r0, r1 = base + j, base + j + 8
        d0, (g0, s0, e0, n0) = load(r0)
        d1, (g1, s1, e1, n1) = load(r1)
        assert (g0 == g1).all() and (s0 == s1).all(), (r0, r1)
        for st in sorted(d0):
            A, B = d0[st], d1[st]
            if not np.allclose(A[:, 1], B[:, 1], rtol=1e-5): print('gg differs', r0, st)
            for i in range(len(g0)):
                k = (stage, kind(str(g0[i]), bool(e0[i])))
                res[k][0].append(A[i, 0]); res[k][1].append(B[i, 0]); res[k][2].append(A[i, 1])
for k in sorted(res):
    aa, bb, gg = (np.asarray(x) for x in res[k][:3])
    ab = 2 * gg - (aa + bb) / 2
    rho = ab / np.sqrt(aa * bb)
    print(k, 'n=%d' % len(aa), 'ratio-of-sums r=%.3f' % ((aa.sum() + bb.sum()) / 2 / gg.sum()),
          'rho(sums)=%.3f' % (ab.sum() / np.sqrt(aa.sum() * bb.sum())),
          'rho q10/50/90 = %.3f %.3f %.3f' % tuple(np.percentile(rho, [10, 50, 90])))
