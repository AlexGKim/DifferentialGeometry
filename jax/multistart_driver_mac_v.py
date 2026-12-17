"""Multi-start runs for n60v and n73v (tvec tangent) on the Mac (2026-12-15): 8 start phases, select (drop 10, nkeep 4),
4 chains of warm_nuts --start-x, 500+1000, --freeze-metric 1.  At most SLOTS jobs at once (~230% CPU each);
a free slot takes the first ready job in order: 60 starts, 60 chains, 73 starts, 73 chains."""
import os, subprocess, time, sys
SLOTS = 5
PY = '/Users/akim/Projects/DG-speed/.venv-jax/bin/python'; W = '/tmp/conv-an'
R = '/Users/akim/Projects/DifferentialGeometry/runs/conv-out'
ENV = dict(os.environ, PYTHONPATH='src', XLA_FLAGS='--xla_cpu_multi_thread_eigen=false', OMP_NUM_THREADS='1')
SETS = [('n60v', 'jax/seeds/conv/n60v'), ('n73v', 'jax/seeds/conv/n73v')]
jobs = []   # (name, set, kind, argv, logfile)
for ds, sd in SETS:
    for k in range(1, 9):
        jobs.append((f'{ds} start-{k}', ds, 'start', [PY, 'jax/multistart.py', 'run', '--data', f'{sd}/data-gri-v.json',
                     '--init', f'{sd}/inits8/init-{k}.json', '--out', f'{R}/{ds}/pool/start-{k}',
                     '--map-iters', '20000', '--map-ident', '1', '--screen', '1'], f'{R}/{ds}/pool/start-{k}.log'))
    for c in range(1, 5):
        jobs.append((f'{ds} c{c}', ds, 'chain', [PY, 'jax/warm_nuts.py', '--model', 'mean3', '--data', f'{sd}/data-gri-v.json',
                     '--init', f'{sd}/inits8/init-1.json', '--start-x', f'{R}/{ds}/pool/seed-{c}.npy', '--warmup', '500',
                     '--draws', '1000', '--freeze-metric', '1', '--seed', str(c), '--out', f'{R}/{ds}/c{c}'], f'{R}/{ds}/c{c}.log'))
selected = set(); running = {}; done = set(); pidlog = open(f'{R}/pids-multistart-v.txt', 'a')
def say(m): print(time.strftime('%H:%M:%S'), m, flush=True)
def select(ds):
    pool = f'{R}/{ds}/pool'
    r = subprocess.run([PY, 'jax/multistart.py', 'select', '--pool', pool, '--nkeep', '4', '--drop', '10'],
                       cwd=W, env=ENV, capture_output=True, text=True)
    say(f'{ds} select exit {r.returncode}\n' + r.stdout + r.stderr[-2000:])
    if r.returncode: sys.exit(f'{ds}: select failed')
    selected.add(ds)
while len(done) < len(jobs):
    for n, p in list(running.items()):
        if p.poll() is not None:
            say(f'{n} finished, exit {p.returncode}'); done.add(n); del running[n]
            if p.returncode: say(f'{n} FAILED')
    for ds, _ in SETS:
        st = [j[0] for j in jobs if j[1] == ds and j[2] == 'start']
        if ds not in selected and all(s in done for s in st): select(ds)
    for j in jobs:
        if len(running) >= SLOTS: break
        n, ds, kind, argv, lf = j
        if n in done or n in running or (kind == 'chain' and ds not in selected): continue
        os.makedirs(os.path.dirname(lf), exist_ok=True)
        running[n] = subprocess.Popen(argv, cwd=W, env=ENV, stdout=open(lf, 'w'), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        pidlog.write(f'{n} {running[n].pid}\n'); pidlog.flush(); say(f'{n} started pid {running[n].pid}')
    time.sleep(10)
say('all done')
