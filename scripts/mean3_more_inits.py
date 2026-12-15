"""More dispersed starts for an existing rot_mean3 seed, the same way as scripts/iband_inits.py (2026-12-15).

    python scripts/mean3_more_inits.py --seed-dir jax/seeds/conv/n60bw2 --chains 8 --out jax/seeds/conv/n60bw2/inits8

iband_inits.start_point with the seed's own SALT2 placement (inits/place.json)
and mean curve (init-1.json is the unjittered start, so its b_til, d_til,
e_til and b_0 are the SALT2 track's), with the anchor d_til.1 set to 0 as
in the existing Bishop starts.  Chain c uses rng seed c, as
iband_inits does, so init-1..4 reproduce the existing starts; the script
checks that before writing.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from iband_inits import start_point

ap = argparse.ArgumentParser()
ap.add_argument('--seed-dir', required=True); ap.add_argument('--chains', type=int, default=8)
ap.add_argument('--out', required=True)
ap.add_argument('--place', default=None, help='placement file if the seed has none (default SEED/inits/place.json)')
a = ap.parse_args()
sd = Path(a.seed_dir); d = json.loads((sd / 'data-gri-b.json').read_text())
names = json.loads((sd / 'names.json').read_text()); pf = Path(a.place) if a.place else sd / 'inits' / 'place.json'; pl = json.loads(pf.read_text())
place = [pl[n] for n in names]
i1 = json.loads((sd / 'inits' / 'init-1.json').read_text())
sq = np.sqrt(np.arcsinh(d['pmax'] / d['delta_p']) - np.arcsinh(d['pmin'] / d['delta_p']))
S = dict(b_til=i1['b_til'], d_til=i1['d_til'], x_s_tot=[np.ravel(i1['b_0'])[0] / sq])
if 'e_til' in i1: S['e_til'] = i1['e_til']
salt = {f"n{d['n_band']}": S}
P = {c: {k: np.asarray(v).tolist() for k, v in start_point(d, salt, np.random.default_rng(c), 0.0 if c == 1 else 1.0, place).items()}
     for c in range(1, a.chains + 1)}
for p in P.values():   # the Bishop seeds start the anchor d0 = d_til.1 at 0 (g max, 2026-12-15); the existing inits do
    p['d_til'][0] = 0.0
for c in range(1, 5):
    f = sd / 'inits' / f'init-{c}.json'
    if not f.exists(): continue
    old = json.loads(f.read_text())
    err = max(float(np.max(np.abs(np.ravel(old[k]) - np.ravel(P[c][k])))) for k in old)
    assert set(old) == set(P[c]), f'init-{c}: keys differ {set(old) ^ set(P[c])}'
    print(f'init-{c}: max |new - existing| {err:.2e}')
    assert err < 1e-12, f'init-{c} does not reproduce'
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
(out / 'place.json').write_text(pf.read_text())
for c, p in P.items(): (out / f'init-{c}.json').write_text(json.dumps(p))
print(f'{out}: {a.chains} starts for {len(names)} objects')
