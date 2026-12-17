"""Package the last state of warm_nuts.py chains as a seed for scripts/xgq_scale.py.

    python jax/export_seed.py --data DATA.json --chains c1 c2 c3 c4 --out jax/seeds/NAME.json

Writes, per chain, the last draw's constrained parameters (w_coef in rot_xgq's
rotated coordinates, as sampled), the adapted step size and diagonal inverse
metric (rot_xgq's unconstrained order); and from the data, R, Kc and the
likelihood keys, plus sums of the flux arrays so that the receiving machine can
check that its recipe rebuilds the same data.  No light-curve data are written.
"""
import argparse, json, os
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True); ap.add_argument('--chains', nargs='+', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--drop-chip', action='store_true',
                help='leave out the per-chip coordinates (z_zp, z_off): the point and metric are those of '
                     'the density without them, for xgq_scale.py, whose recipe has no chip groups')
A = ap.parse_args()
d = json.load(open(A.data))
BLOCKS = ('w_coef', 'm_peak', 'c_bar', 'c_dev', 'b_0', 'x_s', 'x_p_dev', 'x_psi_dev', 'mu_delta', 'd_dev', 'sigma_b')
chains = []
for c in A.chains:
    df = pd.read_csv(os.path.join(c, 'draws.csv')); row = df.iloc[-1]
    pt = {}
    for b in BLOCKS:
        cols = [h for h in row.index if h == b or h.startswith(b + '.')]
        v = row[cols].to_numpy(float); pt[b] = v.tolist() if (len(v) > 1 or b == 'sigma_b') else float(v[0])
    ad = json.load(open(os.path.join(c, 'adapt.json')))
    im = list(map(float, ad['inv_metric']))
    ng = int(d.get('N_grp', 0))
    if ng and A.drop_chip: im = im[:len(im) - 2 * ng]          # z_zp, z_off are the last 2 N_grp coordinates
    elif ng:
        for b in ('z_zp', 'z_off'): pt[b] = row[[h for h in row.index if h.startswith(b + '.')]].to_numpy(float).tolist()
    chains.append(dict(source=os.path.abspath(c), draw=int(row['draw']), lp=float(row['lp__']), point=pt,
                       stepsize=float(ad['stepsize']), inv_metric=im))
seed = dict(data_keys={k: d[k] for k in ('Kc', 'R', 'mix_eps', 'mix_k', 'xpsi_box')},
            checksums={k: float(np.sum(np.asarray(d[k], float))) for k in ('f', 'sig_f', 'dt', 'z')},
            N_sn=d['N_sn'], N=d['N'], chains=chains)
os.makedirs(os.path.dirname(A.out) or '.', exist_ok=True)
json.dump(seed, open(A.out, 'w'))
print(f"{A.out}: {len(chains)} chains at draws {[c['draw'] for c in chains]}, Kc {d['Kc']}, mix_eps {d['mix_eps']}")
