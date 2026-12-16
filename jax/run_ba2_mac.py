"""Second n60ba / n73ba run (2026-12-15): draw re-whitened data-gri-bw2.json, starts from poolw2 (select offset 4,
already done), 4 chains each, 500+1000, --freeze-metric 1, sampler seeds 5-8, into DS/r2/cK.  At most 5 at once."""
import os, subprocess, time
PY = '/Users/akim/Projects/DG-speed/.venv-jax/bin/python'; W = '/tmp/conv-an'
R = '/Users/akim/Projects/DifferentialGeometry/runs/conv-out'
ENV = dict(os.environ, PYTHONPATH='src', XLA_FLAGS='--xla_cpu_multi_thread_eigen=false', OMP_NUM_THREADS='1')
t = lambda: time.strftime('%H:%M:%S')
jobs = [(f'{ds} r2 c{c}', [PY, 'jax/warm_nuts.py', '--model', 'mean3', '--data', f'jax/seeds/conv/{ds}/data-gri-bw2.json',
         '--init', f'jax/seeds/conv/{ds}/inits8/init-1.json', '--start-x', f'{R}/{ds}/poolw2/seed-{c}.npy', '--warmup', '500',
         '--draws', '1000', '--freeze-metric', '1', '--seed', str(c + 4), '--out', f'{R}/{ds}/r2/c{c}'], f'{R}/{ds}/r2/c{c}.log')
        for c in range(1, 5) for ds in ('n60ba', 'n73ba')]
running = {}; pidlog = open(f'{R}/pids-ba2.txt', 'a')
while jobs or running:
    for n, p in list(running.items()):
        if p.poll() is not None: print(t(), n, 'finished, exit', p.returncode, flush=True); del running[n]
    while jobs and len(running) < 5:
        n, argv, lf = jobs.pop(0); os.makedirs(os.path.dirname(lf), exist_ok=True)
        running[n] = subprocess.Popen(argv, cwd=W, env=ENV, stdout=open(lf, 'w'), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        print(t(), n, 'started pid', running[n].pid, flush=True); pidlog.write(f'{n} {running[n].pid}\n'); pidlog.flush()
    time.sleep(10)
print(t(), 'all done', flush=True)
