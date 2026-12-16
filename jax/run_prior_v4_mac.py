"""V4 of n73ba r2 (2026-12-16): dev_sd 0 (no N(0,1) priors on x_s, c_dev, ci_dev). Waits until run_prior_variants.py has started all its jobs, then counts running jobs against the cap.
Per variant: the 8 poolw2 end points re-optimised under the variant (jax/prior_variant.py), select (drop 10,
nkeep 4), 4 chains of 500+1000, --freeze-metric 1, seeds 1-4, r2 coordinates.  At most 5 jobs at once; V1 first."""
import os, subprocess, sys, time
PY = '/Users/akim/Projects/DG-speed/.venv-jax/bin/python'; W = '/tmp/conv-an'
R = '/Users/akim/Projects/DifferentialGeometry/runs/conv-out'; SD = 'jax/seeds/conv/n73ba'
ENV = dict(os.environ, PYTHONPATH='src', XLA_FLAGS='--xla_cpu_multi_thread_eigen=false', OMP_NUM_THREADS='1')
VARS = ('v4',); t = lambda: time.strftime('%H:%M:%S')
jobs = []
for v in VARS:
    o = f'{R}/n73ba-{v}'
    jobs += [(f'{v} start-{k}', v, 'start', [PY, 'jax/prior_variant.py', '--data', f'{SD}/data-gri-bw2-{v}.json',
              '--x', f'{R}/n73ba/poolw2/start-{k}/x.npy', '--out', f'{o}/pool/start-{k}'], f'{o}/pool/start-{k}.log') for k in range(1, 9)]
    jobs += [(f'{v} c{c}', v, 'chain', [PY, 'jax/warm_nuts.py', '--model', 'mean3', '--data', f'{SD}/data-gri-bw2-{v}.json',
              '--init', f'{SD}/inits8/init-1.json', '--start-x', f'{o}/pool/seed-{c}.npy', '--warmup', '500', '--draws', '1000',
              '--freeze-metric', '1', '--seed', str(c), '--out', f'{o}/c{c}'], f'{o}/c{c}.log') for c in range(1, 5)]
while open(f'{R}/run_prior_variants.log').read().count('started') < 24: time.sleep(30)
print(t(), 'V1/V3 jobs all started', flush=True)
nrun = lambda: len(subprocess.run(['pgrep', '-f', 'warm_nuts.py|prior_variant.py'], capture_output=True, text=True).stdout.split())
ready = set(); running = {}; done = set(); pidlog = open(f'{R}/pids-prior-v4.txt', 'a')
while len(done) < len(jobs):
    for n, p in list(running.items()):
        if p.poll() is not None:
            print(t(), n, 'finished, exit', p.returncode, flush=True); del running[n]; done.add(n)
    for v in VARS:
        if v not in ready and all(j[0] in done for j in jobs if j[1] == v and j[2] == 'start'):
            r = subprocess.run([PY, 'jax/multistart.py', 'select', '--pool', f'{R}/n73ba-{v}/pool', '--nkeep', '4', '--drop', '10'],
                               cwd=W, env=ENV, capture_output=True, text=True)
            open(f'{R}/n73ba-{v}/pool/select.log', 'w').write(r.stdout + r.stderr[-3000:]); print(t(), v, 'select exit', r.returncode, flush=True)
            if r.returncode: sys.exit(f'{v} select failed')
            ready.add(v)
    for n, v, kind, argv, lf in jobs:
        if nrun() >= 5: break
        if n in done or n in running or (kind == 'chain' and v not in ready): continue
        os.makedirs(os.path.dirname(lf), exist_ok=True)
        running[n] = subprocess.Popen(argv, cwd=W, env=ENV, stdout=open(lf, 'w'), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        time.sleep(3); print(t(), n, 'started pid', running[n].pid, flush=True); pidlog.write(f'{n} {running[n].pid}\n'); pidlog.flush()
    time.sleep(10)
print(t(), 'all done', flush=True)
