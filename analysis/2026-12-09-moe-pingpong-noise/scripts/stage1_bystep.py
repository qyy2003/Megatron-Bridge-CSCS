import numpy as np, glob, sys
D = sys.argv[1]
def load(r):
    out = {}
    for f in sorted(glob.glob(f"{D}/norms_r{r:03d}_s*.npz")):
        z = np.load(f)
        for i, s in enumerate(z['steps']): out[int(s)] = z['data'][i]
        e = z['expert']; g = z['gids']
    return out, e, g
for stage, base in ((0, 0), (1, 16)):
    acc = {}
    for j in range(8):
        d0, e, g = load(base + j); d1, _, _ = load(base + j + 8)
        dense = np.array(['self_attention.linear_qkv.weight' in str(x) for x in g])
        for st in d0:
            for lab, m in (('routed', e), ('attn', dense)):
                A, B = d0[st][m], d1[st][m]
                t = acc.setdefault((lab, st), np.zeros(3)); t += [A[:, 0].sum(), B[:, 0].sum(), A[:, 1].sum()]
    for lab in ('routed', 'attn'):
        line = []
        for st in sorted(s for l, s in acc if l == lab):
            aa, bb, gg = acc[(lab, st)]; ab = 2 * gg - (aa + bb) / 2
            line.append('%d:%.2f' % (st % 100, ab / np.sqrt(aa * bb)))
        print('stage', stage, lab, ' '.join(line))
