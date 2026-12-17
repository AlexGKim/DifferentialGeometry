"""Common recipe on the 73, second driver (2026-12-16): replaces run_recipe.py after plain g/r's mean curve moved to
a fit of n73x r1's (n73gr/curve-from-xgq.json, inits8c).  State comes from files, not memory: a start is done when
its end.json exists, a chain when its process has exited; anything already running (pgrep on its --out) is waited
for, not relaunched.  Cap: at most SLOTS 'warm_nuts.py' / 'multistart.py run' processes in all (pgrep).
Order: plain g/r (gr2), extended g/r (xgq), g/r/i (gri)."""
import os, subprocess, sys, time
SLOTS = 5
PY = '/Users/akim/Projects/DG-speed/.venv-jax/bin/python'; W = '/tmp/conv-an'
R = '/Users/akim/Projects/DifferentialGeometry/runs/conv-out/rc73'
ENV = dict(os.environ, PYTHONPATH='src', XLA_FLAGS='--xla_cpu_multi_thread_eigen=false', OMP_NUM_THREADS='1')
t = lambda: time.strftime('%H:%M:%S')
M = {'gr2': dict(model='mean3', seed='jax/seeds/conv/n73gr', data='data-gr.json', wdata='data-gr-w2.json', inits='inits8c'),
     'xgq': dict(model='xgq1n', seed='jax/seeds/conv/n73x', data='data-xgq1n-rc.json', wdata=None, inits='inits8'),
     'gri': dict(model='mean3', seed='jax/seeds/conv/n73ba', data='data-gri-b-rc.json', wdata='data-gri-bw-rc.json', inits='inits8')}
ORDER = ('gr2', 'xgq', 'gri')
jobs = []
for m in ORDER:
    c = M[m]; extra = ['--map-ident', '1', '--screen', '1'] if c['model'] == 'mean3' else ['--model', 'xgq1n', '--screen', '1']
    for k in range(1, 9):
        jobs.append((f'{m} start-{k}', m, 'start', f'{R}/{m}/pool/start-{k}', [PY, 'jax/multistart.py', 'run', '--data', f"{c['seed']}/{c['data']}",
                     '--init', f"{c['seed']}/{c['inits']}/init-{k}.json", '--out', f'{R}/{m}/pool/start-{k}', '--map-iters', '20000'] + extra, f'{R}/{m}/pool/start-{k}.log'))
    pool = 'poolw' if c['wdata'] else 'pool'; dat = c['wdata'] or c['data']
    for ch in range(1, 5):
        jobs.append((f'{m} c{ch}', m, 'chain', f'{R}/{m}/c{ch}', [PY, 'jax/warm_nuts.py', '--model', c['model'], '--data', f"{c['seed']}/{dat}",
                     '--init', f"{c['seed']}/{c['inits']}/init-1.json", '--start-x', f'{R}/{m}/{pool}/seed-{ch}.npy', '--warmup', '500', '--draws', '1000',
                     '--freeze-metric', '1', '--seed', str(ch), '--out', f'{R}/{m}/c{ch}'], f'{R}/{m}/c{ch}.log'))
pg = lambda pat: subprocess.run(['pgrep', '-f', pat], capture_output=True, text=True).stdout.split()
nrun = lambda: len(pg('warm_nuts.py|multistart.py run'))
alive = lambda out: bool(pg(f'--out {out}( |$)'))
ready = set(); failed = set(); mine = {}; done = set(); pidlog = open(f'{R}/pids.txt', 'a')
def prep(m):
    c = M[m]; steps = []
    if c['wdata']:
        steps += [('select-dry', [PY, 'jax/multistart.py', 'select', '--pool', f'{R}/{m}/pool', '--nkeep', '4', '--drop', '10', '--dry-run', '1'], f'{R}/{m}/pool/select-dry.log'),
                  ('whiten', [PY, 'scripts/mean3_whiten_at.py', '--abs-eig', '--data', f"{c['seed']}/{c['data']}", '--pool', f'{R}/{m}/pool',
                              '--out', f"{c['seed']}/{c['wdata']}", '--pool-out', f'{R}/{m}/poolw'], f'{R}/{m}/whiten.log'),
                  ('select', [PY, 'jax/multistart.py', 'select', '--pool', f'{R}/{m}/poolw', '--nkeep', '4', '--drop', '10'], f'{R}/{m}/poolw/select.log')]
    else:
        steps += [('select', [PY, 'jax/multistart.py', 'select', '--pool', f'{R}/{m}/pool', '--nkeep', '4', '--drop', '10'], f'{R}/{m}/pool/select.log')]
    for nm, argv, lf in steps:
        os.makedirs(os.path.dirname(lf), exist_ok=True)
        r = subprocess.run(argv, cwd=W, env=ENV, stdout=open(lf, 'w'), stderr=subprocess.STDOUT)
        print(t(), m, nm, 'exit', r.returncode, flush=True)
        if r.returncode: failed.add(m); return
    ready.add(m)
def is_done(n, kind, out):
    if n in done: return True
    if kind == 'start' and os.path.exists(f'{out}/end.json') and not alive(out): done.add(n); return True
    return False
while True:
    for n, p in list(mine.items()):
        if p.poll() is not None: print(t(), n, 'finished, exit', p.returncode, flush=True); del mine[n]; done.add(n)
    for m in ORDER:
        if m not in ready and m not in failed and all(is_done(n, k, o) for n, mm, k, o, _, _ in jobs if mm == m and k == 'start'): prep(m)
    todo = [j for j in jobs if j[1] not in failed and not is_done(j[0], j[2], j[3])]
    if not todo: break
    for n, m, kind, out, argv, lf in todo:
        if nrun() >= SLOTS: break
        if n in mine or alive(out) or (kind == 'chain' and m not in ready): continue
        os.makedirs(os.path.dirname(lf), exist_ok=True)
        mine[n] = subprocess.Popen(argv, cwd=W, env=ENV, stdout=open(lf, 'w'), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        print(t(), n, 'started pid', mine[n].pid, flush=True); pidlog.write(f'{n} {mine[n].pid}\n'); pidlog.flush(); time.sleep(2)
    time.sleep(15)
print(t(), 'all done; failed:', sorted(failed), flush=True)
