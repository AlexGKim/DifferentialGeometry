"""n60bd / n73bd chains (2026-12-15): select (drop 10, nkeep 4) on the whitened pool (poolw), then 4 chains each of
warm_nuts --start-x, 500+1000, --freeze-metric 1, seeds 1-4, data-gri-bw.json.  At most SLOTS chains at once."""
import os, subprocess, sys, time
SLOTS = 5
PY = '/Users/akim/Projects/DG-speed/.venv-jax/bin/python'; W = '/tmp/conv-an'
R = '/Users/akim/Projects/DifferentialGeometry/runs/conv-out'
ENV = dict(os.environ, PYTHONPATH='src', XLA_FLAGS='--xla_cpu_multi_thread_eigen=false', OMP_NUM_THREADS='1')
t = lambda: time.strftime('%H:%M:%S')
jobs = []
for ds in ('n60bd', 'n73bd'):
    r = subprocess.run([PY, 'jax/multistart.py', 'select', '--pool', f'{R}/{ds}/poolw', '--nkeep', '4', '--drop', '10'],
                       cwd=W, env=ENV, capture_output=True, text=True)
    open(f'{R}/{ds}/poolw/select.log', 'w').write(r.stdout + r.stderr[-3000:]); print(t(), ds, 'select exit', r.returncode, flush=True)
    if r.returncode: sys.exit(f'{ds}: select failed')
    sd = f'jax/seeds/conv/{ds}'
    for c in range(1, 5):
        jobs.append((f'{ds} c{c}', [PY, 'jax/warm_nuts.py', '--model', 'mean3', '--data', f'{sd}/data-gri-bw.json', '--init', f'{sd}/inits8/init-1.json',
                     '--start-x', f'{R}/{ds}/poolw/seed-{c}.npy', '--warmup', '500', '--draws', '1000', '--freeze-metric', '1',
                     '--seed', str(c), '--out', f'{R}/{ds}/c{c}'], f'{R}/{ds}/c{c}.log'))
jobs = [j for k in range(4) for j in (jobs[k], jobs[4 + k])]     # interleave the two sets
running = {}; pidlog = open(f'{R}/pids-chains-bd.txt', 'a')
while jobs or running:
    for n, p in list(running.items()):
        if p.poll() is not None: print(t(), n, 'finished, exit', p.returncode, flush=True); del running[n]
    while jobs and len(running) < SLOTS:
        n, argv, lf = jobs.pop(0)
        running[n] = subprocess.Popen(argv, cwd=W, env=ENV, stdout=open(lf, 'w'), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        print(t(), n, 'started pid', running[n].pid, flush=True); pidlog.write(f'{n} {running[n].pid}\n'); pidlog.flush()
    time.sleep(10)
print(t(), 'all done', flush=True)
