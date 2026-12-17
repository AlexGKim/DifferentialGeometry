"""Common recipe on the 73 (2026-12-16): plain g/r, extended g/r, g/r/i, in that order, at most SLOTS jobs.
Each: 8 start phases with the per-object screen (map-iters 20000), select (drop 10, nkeep 4); mean3 whitens at the
best start (--abs-eig) and selects on the re-expressed pool; 4 chains warm_nuts --start-x, 500+1000,
--freeze-metric 1, seeds 1-4.  Priors: d_sd 10, dev_sd 0 (x_s, c_dev), ci_sd 1, mpk_sd 1; xgq1n d_sd 10."""
import os, subprocess, sys, time
SLOTS = 5
PY = '/Users/akim/Projects/DG-speed/.venv-jax/bin/python'; W = '/tmp/conv-an'
R = '/Users/akim/Projects/DifferentialGeometry/runs/conv-out/rc73'
ENV = dict(os.environ, PYTHONPATH='src', XLA_FLAGS='--xla_cpu_multi_thread_eigen=false', OMP_NUM_THREADS='1')
t = lambda: time.strftime('%H:%M:%S')
M = {'gr': dict(model='mean3', seed='jax/seeds/conv/n73gr', data='data-gr.json', wdata='data-gr-w.json'),
     'xgq': dict(model='xgq1n', seed='jax/seeds/conv/n73x', data='data-xgq1n-rc.json', wdata=None),
     'gri': dict(model='mean3', seed='jax/seeds/conv/n73ba', data='data-gri-b-rc.json', wdata='data-gri-bw-rc.json')}
ORDER = ('gr', 'xgq', 'gri')
jobs = []
for m in ORDER:
    c = M[m]; extra = ['--map-ident', '1', '--screen', '1'] if c['model'] == 'mean3' else ['--model', 'xgq1n', '--screen', '1']
    for k in range(1, 9):
        jobs.append((f'{m} start-{k}', m, 'start', [PY, 'jax/multistart.py', 'run', '--data', f"{c['seed']}/{c['data']}", '--init', f"{c['seed']}/inits8/init-{k}.json",
                     '--out', f'{R}/{m}/pool/start-{k}', '--map-iters', '20000'] + extra, f'{R}/{m}/pool/start-{k}.log'))
    pool = 'poolw' if c['wdata'] else 'pool'; dat = c['wdata'] or c['data']
    for ch in range(1, 5):
        jobs.append((f'{m} c{ch}', m, 'chain', [PY, 'jax/warm_nuts.py', '--model', c['model'], '--data', f"{c['seed']}/{dat}", '--init', f"{c['seed']}/inits8/init-1.json",
                     '--start-x', f'{R}/{m}/{pool}/seed-{ch}.npy', '--warmup', '500', '--draws', '1000', '--freeze-metric', '1', '--seed', str(ch),
                     '--out', f'{R}/{m}/c{ch}'], f'{R}/{m}/c{ch}.log'))
ready = set(); failed = set(); running = {}; done = set(); pidlog = open(f'{R}/pids.txt', 'a')
def prep(m):
    c = M[m]; steps = []
    if c['wdata']:
        steps += [('whiten', [PY, 'scripts/mean3_whiten_at.py', '--abs-eig', '--data', f"{c['seed']}/{c['data']}", '--pool', f'{R}/{m}/pool',
                              '--out', f"{c['seed']}/{c['wdata']}", '--pool-out', f'{R}/{m}/poolw'], f'{R}/{m}/whiten.log'),
                  ('select', [PY, 'jax/multistart.py', 'select', '--pool', f'{R}/{m}/poolw', '--nkeep', '4', '--drop', '10'], f'{R}/{m}/poolw/select.log')]
    else:
        steps += [('select', [PY, 'jax/multistart.py', 'select', '--pool', f'{R}/{m}/pool', '--nkeep', '4', '--drop', '10'], f'{R}/{m}/pool/select.log')]
    if c['wdata']: steps.insert(0, ('select-dry', [PY, 'jax/multistart.py', 'select', '--pool', f'{R}/{m}/pool', '--nkeep', '4', '--drop', '10', '--dry-run', '1'], f'{R}/{m}/pool/select-dry.log'))
    for nm, argv, lf in steps:
        os.makedirs(os.path.dirname(lf), exist_ok=True)
        r = subprocess.run(argv, cwd=W, env=ENV, stdout=open(lf, 'w'), stderr=subprocess.STDOUT)
        print(t(), m, nm, 'exit', r.returncode, flush=True)
        if r.returncode: failed.add(m); return
    ready.add(m)
os.makedirs(R, exist_ok=True)
while len(done) < len([j for j in jobs if j[1] not in failed]):
    for n, p in list(running.items()):
        if p.poll() is not None:
            print(t(), n, 'finished, exit', p.returncode, flush=True); del running[n]; done.add(n)
    for m in ORDER:
        if m not in ready and m not in failed and all(j[0] in done for j in jobs if j[1] == m and j[2] == 'start'): prep(m)
    for n, m, kind, argv, lf in jobs:
        if len(running) >= SLOTS: break
        if n in done or n in running or m in failed or (kind == 'chain' and m not in ready): continue
        os.makedirs(os.path.dirname(lf), exist_ok=True)
        running[n] = subprocess.Popen(argv, cwd=W, env=ENV, stdout=open(lf, 'w'), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        print(t(), n, 'started pid', running[n].pid, flush=True); pidlog.write(f'{n} {running[n].pid}\n'); pidlog.flush()
    time.sleep(10)
print(t(), 'all done; failed:', sorted(failed), flush=True)
