import numpy as np, glob, re, sys, collections
D = sys.argv[1]
acc = collections.defaultdict(lambda: np.zeros(2))
for f in sorted(glob.glob(f"{D}/norms_r*_s*.npz")):
    z = np.load(f); g = z['gids']; segs = z['segs']; e = z['expert']
    gg = z['data'][:, :, 1].mean(0)
    for i in range(len(g)):
        s = str(g[i]); m = re.search(r'decoder\.layers\.(\d+)\.', s)
        if not m: continue
        L = int(m.group(1))
        if not 12 <= L <= 30: continue
        if e[i]: k = 'routed'
        elif 'shared_experts.linear_fc1' in s: k = 'shared_fc1'
        elif 'router' in s: k = 'router'
        elif 'linear_qkv.weight' in s or 'in_proj.weight' in s: k = 'attn/gdn_in'
        else: continue
        acc[(k, L)] += [gg[i], segs[i, 1] - segs[i, 0]]
for k in ('routed', 'shared_fc1', 'router', 'attn/gdn_in'):
    print('%-12s' % k, ' '.join('L%d:%.3g' % (L, acc[(k, L)][0] / acc[(k, L)][1]) for L in range(12, 31) if acc[(k, L)][1]))
