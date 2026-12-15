import json, sys, numpy as np
from pathlib import Path
sys.path.insert(0, 'scripts')
from iband_inits import start_point
src, out = Path(sys.argv[1]), Path(sys.argv[2])
d = json.loads((src / 'data-gri-b.json').read_text())
nw = len(d['w0']); d.update(w0=[0.0] * nw, L=np.eye(nw).tolist(), tvec=1, tvec_a=0.05, bishop=0, d0_sd=0.0, smin=-6.5, smax=6.5, lin_ext=1)
names = json.loads((src / 'names.json').read_text())
pf = src / 'inits8' / 'place.json'; pl = json.loads(pf.read_text()); place = [pl[n] for n in names]
S = json.loads(Path('runs/conv/salt-start-tvec-s6.5-a0.05-n3.json').read_text())
salt = {'n3': dict(b_til=S['b_til'], d_til=S['d_til'], e_til=S['e_til'], x_s_tot=S['x_s_tot'])}
(out / 'inits8').mkdir(parents=True, exist_ok=True)
(out / 'data-gri-v.json').write_text(json.dumps(d)); (out / 'names.json').write_text(json.dumps(names))
(out / 'inits8' / 'place.json').write_text(pf.read_text())
for c in range(1, 9):
    p = start_point(d, salt, np.random.default_rng(c), 0.0 if c == 1 else 1.0, place)
    (out / 'inits8' / f'init-{c}.json').write_text(json.dumps({k: np.asarray(v).tolist() for k, v in p.items()}))
print(out, d['N_sn'], d['n_band'], d['Ke'], nw)
