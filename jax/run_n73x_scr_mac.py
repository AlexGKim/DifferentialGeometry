"""n73x (2026-12-16): extended g/r (rot_xgq1n) on the 73 with t_ref data, lin_ext 1, s +-4.5.  8 start phases
(multistart run --model xgq1n, map-iters 20000), select (drop 10, nkeep 4), 4 chains of warm_nuts --model xgq1n
--start-x, 500+1000, --freeze-metric 1, seeds 1-4.  Shares the 5-job cap with anything else running (pgrep)."""
import os, subprocess, sys, time
PY = '/Users/akim/Projects/DG-speed/.venv-jax/bin/python'; W = '/tmp/conv-an'
R = '/Users/akim/Projects/DifferentialGeometry/runs/conv-out'; SD = 'jax/seeds/conv/n73x'; O = f'{R}/n73x'
ENV = dict(os.environ, PYTHONPATH='src', XLA_FLAGS='--xla_cpu_multi_thread_eigen=false', OMP_NUM_THREADS='1')
t = lambda: time.strftime('%H:%M:%S')
nrun = lambda: len(subprocess.run(['pgrep', '-f', 'warm_nuts.py|prior_variant.py|multistart.py run'], capture_output=True, text=True).stdout.split())
jobs = [(f'start-{k}', 'start', [PY, 'jax/multistart.py', 'run', '--model', 'xgq1n', '--data', f'{SD}/data-xgq1n.json',
         '--init', f'{SD}/inits8/init-{k}.json', '--out', f'{O}/ms-scr/start-{k}', '--map-iters', '20000', '--screen', '1'], f'{O}/ms-scr/start-{k}.log') for k in range(1, 9)]
CHAINS = [(f'c{c}', 'chain', [PY, 'jax/warm_nuts.py', '--model', 'xgq1n', '--data', f'{SD}/data-xgq1n.json', '--init', f'{SD}/inits8/init-1.json',
          '--start-x', f'{O}/ms-scr/seed-{c}.npy', '--warmup', '500', '--draws', '1000', '--freeze-metric', '1', '--seed', str(c),
          '--out', f'{O}/r1/c{c}'], f'{O}/r1/c{c}.log') for c in range(1, 5)]
ready = False; running = {}; done = set(); pidlog = open(f'{R}/pids-n73x-scr.txt', 'a')
while not ready or len(done) < len(jobs):
    for n, p in list(running.items()):
        if p.poll() is not None: print(t(), n, 'finished, exit', p.returncode, flush=True); del running[n]; done.add(n)
    if not ready and all(j[0] in done for j in jobs if j[1] == 'start'):
        r = subprocess.run([PY, 'jax/multistart.py', 'select', '--pool', f'{O}/ms-scr', '--nkeep', '4', '--drop', '10'], cwd=W, env=ENV, capture_output=True, text=True)
        open(f'{O}/ms-scr/select.log', 'w').write(r.stdout + r.stderr[-3000:]); print(t(), 'select exit', r.returncode, flush=True)
        if r.returncode: sys.exit('select failed')
        ready = True; break
    for n, kind, argv, lf in jobs:
        if nrun() >= 5: break
        if n in done or n in running or (kind == 'chain' and not ready): continue
        os.makedirs(os.path.dirname(lf), exist_ok=True)
        running[n] = subprocess.Popen(argv, cwd=W, env=ENV, stdout=open(lf, 'w'), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        time.sleep(3); print(t(), n, 'started pid', running[n].pid, flush=True); pidlog.write(f'n73x {n} {running[n].pid}\n'); pidlog.flush()
    time.sleep(10)
print(t(), 'all done', flush=True)
