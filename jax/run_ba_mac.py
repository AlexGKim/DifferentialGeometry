"""n60ba / n73ba (2026-12-15): t_ref data, gauge by the tangent (mu0 = 0, d0_sd = 0.05).  8 start phases each
(at most SLOTS jobs), select dry run on pool, whiten at the best start (--abs-eig) into poolw, select (drop 10,
nkeep 4) on poolw, 4 chains each: warm_nuts --start-x, 500+1000, --freeze-metric 1, seeds 1-4, data-gri-bw.json."""
import os, subprocess, sys, time
SLOTS = 5
PY = '/Users/akim/Projects/DG-speed/.venv-jax/bin/python'; W = '/tmp/conv-an'
R = '/Users/akim/Projects/DifferentialGeometry/runs/conv-out'
ENV = dict(os.environ, PYTHONPATH='src', XLA_FLAGS='--xla_cpu_multi_thread_eigen=false', OMP_NUM_THREADS='1')
SETS = ('n60ba', 'n73ba'); t = lambda: time.strftime('%H:%M:%S')
jobs = []
for k in range(1, 9):
    for ds in SETS:
        jobs.append((f'{ds} start-{k}', ds, 'start', [PY, 'jax/multistart.py', 'run', '--data', f'jax/seeds/conv/{ds}/data-gri-b.json',
                     '--init', f'jax/seeds/conv/{ds}/inits8/init-{k}.json', '--out', f'{R}/{ds}/pool/start-{k}', '--map-iters', '20000',
                     '--map-ident', '1', '--screen', '1'], f'{R}/{ds}/pool/start-{k}.log'))
for c in range(1, 5):
    for ds in SETS:
        sd = f'jax/seeds/conv/{ds}'
        jobs.append((f'{ds} c{c}', ds, 'chain', [PY, 'jax/warm_nuts.py', '--model', 'mean3', '--data', f'{sd}/data-gri-bw.json',
                     '--init', f'{sd}/inits8/init-1.json', '--start-x', f'{R}/{ds}/poolw/seed-{c}.npy', '--warmup', '500', '--draws', '1000',
                     '--freeze-metric', '1', '--seed', str(c), '--out', f'{R}/{ds}/c{c}'], f'{R}/{ds}/c{c}.log'))
ready = set(); running = {}; done = set(); pidlog = open(f'{R}/pids-ba.txt', 'a')
def prep(ds):
    sd = f'jax/seeds/conv/{ds}'
    steps = [('select-dry', [PY, 'jax/multistart.py', 'select', '--pool', f'{R}/{ds}/pool', '--nkeep', '4', '--drop', '10', '--dry-run', '1'], f'{R}/{ds}/pool/select-dry.log'),
             ('whiten', [PY, 'scripts/mean3_whiten_at.py', '--abs-eig', '--data', f'{sd}/data-gri-b.json', '--pool', f'{R}/{ds}/pool',
                         '--out', f'{sd}/data-gri-bw.json', '--pool-out', f'{R}/{ds}/poolw'], f'{R}/{ds}/whiten.log'),
             ('select', [PY, 'jax/multistart.py', 'select', '--pool', f'{R}/{ds}/poolw', '--nkeep', '4', '--drop', '10'], f'{R}/{ds}/poolw/select.log')]
    for nm, argv, lf in steps:
        os.makedirs(os.path.dirname(lf), exist_ok=True)
        r = subprocess.run(argv, cwd=W, env=ENV, stdout=open(lf, 'w'), stderr=subprocess.STDOUT)
        print(t(), ds, nm, 'exit', r.returncode, flush=True)
        if r.returncode: sys.exit(f'{ds} {nm} failed')
    ready.add(ds)
while len(done) < len(jobs):
    for n, p in list(running.items()):
        if p.poll() is not None:
            print(t(), n, 'finished, exit', p.returncode, flush=True); del running[n]; done.add(n)
            if p.returncode: print(t(), n, 'FAILED', flush=True)
    for ds in SETS:
        if ds not in ready and all(j[0] in done for j in jobs if j[1] == ds and j[2] == 'start'): prep(ds)
    for n, ds, kind, argv, lf in jobs:
        if len(running) >= SLOTS: break
        if n in done or n in running or (kind == 'chain' and ds not in ready): continue
        os.makedirs(os.path.dirname(lf), exist_ok=True)
        running[n] = subprocess.Popen(argv, cwd=W, env=ENV, stdout=open(lf, 'w'), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        print(t(), n, 'started pid', running[n].pid, flush=True); pidlog.write(f'{n} {running[n].pid}\n'); pidlog.flush()
    time.sleep(10)
print(t(), 'all done', flush=True)
