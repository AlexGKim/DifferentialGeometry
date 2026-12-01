"""Separated basins, or one ridge traversed slowly?  The two are not the same
failure and only one of them a change of span could address."""
import glob, sys, numpy as np
def load(p, warm=500):
    names, rows = None, []
    for ln in open(p):
        if ln.startswith('#'): continue
        q = ln.rstrip('\n').split(',')
        if names is None: names = q; continue
        if len(q) != len(names): continue
        rows.append([float(x) for x in q])
    return names, np.asarray(rows)[warm:]
def look(run, prog, keys, warm=500):
    fs = sorted(glob.glob(f'{run}/{prog}-*.csv'))
    D = [load(f, warm) for f in fs]; names = D[0][0]
    ix = {k: i for i, k in enumerate(names)}
    n = min(len(d[1]) for d in D)
    print(f'\n===== {run}  ({len(fs)} chains, {n} post-warmup draws) =====')
    for k in keys:
        if k not in ix: continue
        X = np.stack([d[1][:n, ix[k]] for d in D])
        w = X.std(1, ddof=1)
        b = X.mean(1)
        # separation: gap between the two most distant chain means, in pooled within-sd
        sep = (b.max() - b.min()) / w.mean()
        # drift: how far each chain moved from its own first half to its second
        h = n // 2
        drift = (X[:, h:].mean(1) - X[:, :h].mean(1)) / w
        # overlap: does every pair of chains share any of the 5-95 range?
        lo = np.percentile(X, 5, axis=1); hi = np.percentile(X, 95, axis=1)
        disjoint = sum(1 for i in range(len(fs)) for j in range(i+1, len(fs))
                       if hi[i] < lo[j] or hi[j] < lo[i])
        print(f'  {k:10s} chain means ' + ' '.join(f'{v:+8.3f}' for v in b)
              + f'   within-sd {w.mean():6.3f}')
        print(f'  {"":10s} between/within {sep:6.2f}   half-to-half drift '
              + ' '.join(f'{v:+5.2f}' for v in drift)
              + f'   disjoint 5-95 pairs {disjoint}/{len(fs)*(len(fs)-1)//2}')
keys = ['lp__', 'd.1', 'd.2', 'd.3', 'd.5', 'd.8', 'd.11', 'kappa0', 'mu_x_psi', 'b.1', 'a.1']
look('runs/qbar-gfix-k812-n60', 'hier_rot', keys)
look('runs/kc8-k812-n60', 'hier_rot', keys)
