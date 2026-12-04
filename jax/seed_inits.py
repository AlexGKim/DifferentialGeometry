"""Write each chain of a seed (jax/export_seed.py) as warm_nuts inputs: inits-c.json
(constrained point) and adapt-c.json (step size and inverse metric).

    python jax/seed_inits.py jax/seeds/kc12-mix-n60.json OUTDIR
"""
import json, os, sys
seed = json.load(open(sys.argv[1])); out = sys.argv[2]; os.makedirs(out, exist_ok=True)
for c, ch in enumerate(seed['chains'], 1):
    json.dump(ch['point'], open(f'{out}/inits-{c}.json', 'w'))
    json.dump({'stepsize': ch['stepsize'], 'inv_metric': ch['inv_metric']}, open(f'{out}/adapt-{c}.json', 'w'))
print(f'{len(seed["chains"])} chains written to {out}')
