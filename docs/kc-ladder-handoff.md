# The Kc ladder: how to run it, and how it came to be the thing worth running

Written 2026-12-01 for a session that has none of the context. Everything here
is either a command, a number taken from a file on disk, or a pointer into
`docs/runs-ledger.md`. Read `CLAUDE.md` first — its traps bind, and three of
them have already produced withdrawn numbers on this ladder.

`docs/tex/model-definition.tex` overrides both.

---

## 1. State at the time of writing

Four rungs at fixed `Kpsi = 12`, `Kq = 8`, `Ka = 8`, sixty objects, 3682
epochs. Only `Kc` — the truncation order of the turning departure mode `Psi_1`
— changes.

| rung | directory | `Kc` | `R` | `len(w_coef)` | state |
|---|---|---|---|---|---|
| 1 | `runs/kc6-k812-n60` | 6 | 32x32 = I | 32 | **running**, ~250 of 1000 per chain |
| 2 | `runs/kc8-k812-n60` | 8 | 34x34 = I | 34 | finished 2026-11-29 |
| 3 | `runs/kc10-k812-n60` | 10 | 36x36 = I | 36 | **running**, ~240 of 1000 per chain |
| 4 | `runs/qbar-gfix-k812-n60` | 12 | 38x38 = I | 38 | finished 2026-11-26 |

Verified on disk, not quoted from memory: every rung's `data.json` carries
`Kq = 8`, `Kpsi = 12`, `Ka = 8`, `N = 3682`, `N_sn = 60`, `qbar_on = 1`, and an
identity `R` of the size above.

The two running rungs started 2026-11-30 10:42 and were at 248–256 draws of
1000 at 14 h 48 m, so about 17 draws per hour per chain and **about two more
days** — expect them around 2026-12-02 evening. Eight chains share six
performance cores. They are not harness-tracked: nothing will notify you when
they land, so check.

```bash
for d in kc6-k812-n60 kc10-k812-n60; do echo "== $d"; for i in 1 2 3 4; do printf " chain %s  " $i; grep -c '^-\?[0-9]' runs/$d/hier_rot-$i.csv; done; done
```

```bash
ps -eo pid,etime,command | grep -c "[h]ier_rot sample"
```

Eight is the healthy answer. The chains run under `screen -dmS dgsn-kc<K>-<c>`
with PPID 1, so they survive a closed terminal but not a reboot.

**Do not restart, re-launch, or re-point either running rung** without the
user's word. There is no checkpoint: a restart costs the 44 h already spent.
The one reason that was floated for restarting them — a claimed 6.5x from
whitening the coefficient block — was measured and withdrawn on 2026-11-30
(`docs/runs-ledger.md`, `### R is the identity in every run on the ladder`,
and the `**Corrected, same day.**` block inside it).

Nothing is readable from the running rungs yet, and this is not impatience.
With `num_warmup = 500` the metric updates at the end of iterations 100, 150,
250 and 450 and is frozen from 451; draws either side of one of those
boundaries come from different samplers. Before iteration 451 there is no
comparison to make.

---

## 2. How a rung is built and launched

### Launch

Exactly this, per chain, from the repository root with `./stan/hier_rot`
already built:

```bash
./stan/hier_rot sample num_samples=500 num_warmup=500 save_warmup=1 \
  adapt delta=0.8 algorithm=hmc engine=nuts max_depth=12 \
  id=$c random seed=1 \
  data file=$R/data.json init=$R/inits-$c.json \
  output file=$R/hier_rot-$c.csv refresh=100 > $R/chain-$c.log 2>&1
```

`R` is the rung directory, `c` the chain id 1..4. Seed 1 and `max_depth=12` at
every rung. The cap stays at 12 even though `Kc = 8` saturated it at 99.4 to
100 percent of transitions: comparability with the two finished rungs is worth
more than a bigger cap, and the depth-13 continuation (`runs/depth-k812-n60`)
showed that doubling the cap doubles the realised trajectory length and does
not improve mixing.

`scripts/stage3_hier.py` is the normal driver and it *can* launch this
configuration, but the four rungs on disk were launched by hand as above so
that all four are bit-comparable. If you launch through the script instead, say
so in the ledger — it is a different launch path and the warmup schedule,
threading and metric handling are its own.

### The rung directory

Each rung needs exactly `data.json` and `inits-{1,2,3,4}.json`. The recipe,
which is how `Kc = 8` was built and then how 6 and 10 were built from it:

- **`data.json`** is `qbar-gfix-k812-n60/data.json` with `Kc` changed and `R`
  resized to `(Ka-1) + (Kq-1) + Kc + Kpsi` — 32, 34, 36, 38 — identity at every
  rung. Equivalently, and this is the path that was actually used:

  ```python
  from dgsn.data.sample import stage3_sample
  from dgsn.stan.hier_data import build
  names = list(stage3_sample(n_per_fifth=12))      # the sixty, deterministic
  d = build(names, 12, 8, rot=True, k_c=KC)        # (k_psi, k_q) = (12, 8)
  d.update(qbar_on=1, qbar_npan=4)
  ```

- **The floor, run it first.** Build the dict at `Kc = 12` and compare it key
  by key against `runs/qbar-gfix-k812-n60/data.json`. It must be identical,
  including `start`/`stop`/`N`. If it is not, the selection or the epoch set has
  moved under you and no rung built this way is on the ladder. This gate is in
  the scratchpad copy of the builder and is the reason the four rungs are known
  to differ in `Kc` alone.

- **`inits-c.json`** are the same four starting points with the `z_c` tail
  dropped — entries `Kc+1 .. Kpsi` of `Psi_1`'s coefficients removed from
  `w_coef`, nothing else touched. In the `Kc = 12` layout `w_coef` is, 0-based,
  `z_a` 0:7, `b_til` 7:14, `z_c` 14:26, `d_til` 26:38, and entry 1 of `z_c` is
  Eq. (basispsi)'s constant, so orders 8..11 of `Psi_1` are indices 22:26.
  **Gate: the recipe reproduces the `Kc = 8` inits already on disk to zero
  difference in every chain.** That is what puts the two finished rungs on the
  ladder rather than near it.

Starting `lp__` is not monotone in `Kc` — -38728.6 at 6, -40543.9 at 8,
-33548.9 at 10, -31455.4 at 12 — and `Kc = 8` recovered from the worst start to
-31443.0. Where a truncated start lands says nothing about the rung.

---

## 3. The readout

In this order, for each of the four rungs:

1. **ESS per 1e6 gradients** on `lp__` and `kappa0`.
2. **Global max split R-hat** and the count over 1.05.
3. **R-hat of the `d` block** — `Psi_0`'s coefficients, the slow direction.
4. **Pooled `lp`** as the in-sample fit loss in nats.
5. **Median crossing count** per chain on the `x_psi` coordinates, plus a
   two-sided path barrier for any object whose chains separate.
6. The **pre-registered** `min(n_g, n_r)` comparison, below.

A readout of (1) to (4) in CmdStan's own definitions:

```bash
export S=$TMPDIR/kc && mkdir -p $S
conda run -n dgsn python scripts/ridge-2026-11-30/two.py kc6-k812-n60
```

**`two.py` takes the second half of the rows it finds on disk**, which is the
post-warmup half only for a finished 1000-draw run. On a partial run it hands
you draws 125 to 250 of warmup and calls them samples. Wait for the rung to
finish, or slice `[500:]` yourself.

`scripts/ridge-2026-11-30/README.md` maps
every script in that directory to the ledger section and the number it
produced, and gives the running order. `scripts/rhat_global.py` splits R-hat
into global and per-supernova, which is the gate (global only, at 1.05).
`src/dgsn/stan/diag.py` is validated against `stansummary` by
`scripts/check_diag.py`.

**Wall clock is not a readout.** Eight chains share six cores and the
per-gradient time is load-contaminated: `kc8` reported 0.104 to 0.112 s per
gradient against `qbar-gfix`'s 0.068 to 0.069 on a model with four *fewer*
coordinates, purely because of what else was on the machine. Gradients per
effective sample is the machine-independent quantity.

### One discrepancy you must not paper over

The 2026-11-30 ledger table records, for the two finished rungs, ESS per 1e6
gradients of 35.95 (`lp__`) and 27.73 (`kappa0`) at `Kc = 8` against 4.61 and
2.98 at `Kc = 12`. Recomputed on 2026-12-01 as ESS_bulk over the 500
post-warmup draws divided by the post-warmup `n_leapfrog__` sum, the same runs
give **42.63 and 31.93 against 10.60 and 3.32**. The recomputation matches
`stansummary` on the same CSVs to better than 1.5 percent in ESS and exactly in
R-hat (`lp__` 348.08, `kappa0` 260.09, R-hat 1.0073 and 1.0162), so it is the
CmdStan-faithful number; the estimator or gradient count behind the table's
figures is **not identified**, and counting warmup gradients does not reproduce
them either (that gives 10.55 and 24.75).

Consequences for the ladder, and they are the practical point:

- Use **one** estimator for all four rungs and recompute the two finished rungs
  with it. Do not mix new rungs against the table's numbers.
- The conclusion is unaffected: the gap at `lp__` is 4.0x under the new
  definition against the table's 7.8x, and at `kappa0` 9.6x against 9.3x, with
  the same ordering and the same winner.
- Max global R-hat and the `d` block move the same way (1.1110 against the
  table's 1.1122 at `Kc = 8`; 1.7007 against 1.6164 at `Kc = 12`, with the
  count over 1.05 reproducing exactly at 147 of 204), which is consistent with
  a different R-hat implementation rather than different draws. Pooled `lp`
  reproduces to the digit: -31443.00 and -31399.06.

This belongs in the ledger as a correction when the ladder is written up.

### The pre-registered test

Per-object `x_psi` R-hat does **not** track data quality: twenty metrics over
two runs, nothing survives correction, and the signs flip. The ceiling is the
statistic itself — per-object R-hat reproduces between the two finished runs at
rho = +0.241, under 6 percent shared variance. The one suggestive thing was
`min(n_g, n_r)` of 7.5 against 20.5 for the four objects bad in both runs, at
p = 0.010 — but that was post-hoc over 14 metrics, so it is not established.

The pre-registration, to be run **once per new rung, one metric, one
comparison, no post-hoc selection**: the worst-R-hat objects against the other
56, on `min(n_g, n_r)` alone. `scripts/ridge-2026-11-30/qual.py` builds the
quality table and gates the object order against `start`/`stop`/`N` from the
run's own `data.json`.

### The crossing-count statistic

Count how often each chain crosses the pooled median of each `x_psi`
coordinate. At `Kc = 8` this is 265/240/203/219; at `Kc = 12` it is 0/0/0/0
with chains 7 sd apart (`cross.py`). An earlier statistic — "how many objects
of sixty have a disjoint 95 percent `x_psi` interval between chains" — was
**withdrawn**: a disjoint interval cannot distinguish a barrier from an
optimum that moves with the globals. Use the crossing count, and for any object
whose chains separate, `barrier_path4.py`, which profiles the path from both
ends. A barrier that appears from one base only is local structure conditional
on that base's globals, not a shared double well.

---

## 4. What the ladder cannot settle

`Kc` is not chosen here. **Evaluation is out-of-sample** and has not been
re-established on this branch (`CLAUDE.md`, standing commitments); the ladder
measures what each `Kc` costs to sample and what it costs in-sample, and
nothing more. The 46.04 nats that `Kc = 12` buys over `Kc = 8` across 3682
epochs say the capacity is used in-sample, not that it should be kept.
**SALT2 strictly downstream** is also not re-established. No choice of `Kc` is
a result until both are.

---

## 5. How this became the thing worth running

Two weeks, in order, from `docs/runs-ledger.md`. The short version: a
three-rung sample-size ladder failed at rung 2; five months of candidate fixes
were all aimed at conditioning; every one of them was measured and refuted; and
the thing that finally moved the sampler by a factor of several was truncating
one basis — which nobody had predicted, because the instrument used to rank the
candidates cannot see mixing at all.

**2026-11-18 — rung 1 converged.** `ladder-base-k812-n60`: `hier_base`, sixty
objects, no departure modes. Max global R-hat 1.0097, zero divergences, median
511 leapfrogs, 0 percent at the cap. Clean. Its apparent early pathology was
Stan's own warmup schedule, not the model.

**2026-11-23 — rung 2 failed, and failed validly.** `ladder-full-k812-n120`:
the departure modes at 120 objects, position and metric seeded from rung 1, run
to completion deliberately. Max global R-hat 1.1772, six divergences in 2000
draws — so not a cusp — and 99.7 percent of transitions truncating at 4095
leapfrogs without a U-turn, unchanged from iteration 26 through five days of
adaptation. One chain held an `lp` deficit of 7 to 9 for all 500 sampling draws
and no single supernova accounted for it: 68 objects fit worse, 52 better,
gross movement 44.71 against a net of -9.78. Dropping the chain leaves 23 global
coordinates above 1.05, all in `c`/`d`.

**The same day, four predicted fixes were refuted.** Whitening, re-gauging, a
`kappa` reparameterisation, depth 14 — predicted from the posterior covariance
to help by 4x to 1370x. **None moved the sampler at all.** The reason is the
one sentence that governs the rest of this history: nothing encoding a constant
quadratic form — no metric, dense or diagonal, and no linear reparameterisation
— can address a curvature that varies by a factor of several between typical
draws. Recorded at the end of that entry, untested: at large `|x_psi|`, `psi`
winds through `+3pi/2`, `cos psi = 0` acquires a second solution, and with it a
second approximate anchor.

**2026-11-25 — the gauge's Gram is badly conditioned (cond 8442), and
whitening it is a free reparameterisation worth 1.53x in a cost proxy.** The
same entry carries **six retractions**, including a claimed 26x from a
`Psi_2/Psi_3` rotation that is 2 to 26 percent *worse* once measured, and the
step-size comparison that compared mid-warmup to final. It also establishes the
noise floor that has governed every comparison since: **two runs of one model,
same seed, same inits, differing only in the order of two floating-point
operations, differ by 2x in gradients per clean draw**, so no pair of sampling
runs resolves 1.5x.

**2026-11-26 — `qbar-gfix-k812-n60` finished and failed its gate.** The
mean-anchor gauge plus the normalised gauge-prior Jacobian, at sixty objects.
ESS of 11 for `mu_delta` and 16 for `kappa0` out of 1500 draws. That run is now
rung 4 of the ladder; its numbers are recorded for comparison and not for
quotation.

**2026-11-26 — Eq. (gauge) restated as a point on a Grassmannian.** 34
coordinates where the projection form needed 36, both gauge conditions true by
construction, and the invariant measure means **no orientation condition can
reach the posterior** — which retires the question of what to anchor the frame
to. `runs/grass-k812-n60` reached the lowest divergence rate of any run and
recovered the projection form's stability. It is partial (318 to 640 draws of
1000) and not running; the comoving-frame family it replaced
(`frame-k812-n60`, `white-k812-n60`, `whiteR-k812-n60`) is partial too, and
`whiteR` never showed its predicted 1.57x.

**2026-11-27 — `rot_xg`, the turning pair's other gauge.** Trades
`<Psi_0, Psi_1> = 0` for `sum(x_psi) = 0`: one coordinate fewer, no direction
pinned by a prior alone, the same posterior to 9e-13, every run's sign
convention preserved. Worth adopting on its merits; predicted at 1.5x, which is
below the 2x noise floor, so **no sampling run of it has been made**.

**2026-11-27 — the arclength scale `delta` is not a lever.** The suggestion to
raise it came from the conditioning statistic and was wrong about which way the
Gram moves. Larger `delta` is monotonically worse, representability costs 2 to
4 percent of `Psi_0` per factor of two, and the curvature shows no trend.

**2026-11-30 — a power tail is worse than the log tail at every exponent**
(`soft_gram.stan`), and the refit at four values of `delta` settles it: the
softer map fits monotonically worse at two L-BFGS budgets with identical
ranking, costing 59.2 nats at `delta = 0.1` and 363 at 0.5, with the fitted
per-band model error inflating to absorb what the map misses. **The arclength
map thread is closed** at `asinh`, `delta = 5e-3`.

**2026-11-30 — `Kc = 8` beat `Kc = 12` sevenfold, and the prediction had said
it would not.** Same program, same data but for `Kc`, same seed, same inits.
Divergence 0.000/0.006/0.000/0.000 against 0.940/0.016/0.002/0.008; global max
R-hat 1.11 against 1.62; the `d` block's median R-hat **1.0131 against 1.3025**
— truncating `Psi_1` fixed `Psi_0`'s mixing; 46.04 nats of in-sample fit given
up. It is not the collapsed chain: three chains against three, the gap is 7.0x
on `lp` and 12.6x on `kappa0`. The prediction had come from a single-draw
finite-difference Hessian, which called the step size right to 1.28x against a
predicted 1.01 to 1.04 and said nothing about mixing — **it could not**: a
Hessian describes the stiffest directions, the four dropped coordinates carried
0.2 percent of the stiffest one, and mixing is set by the slowest. The
instrument's record now reads: it predicts `eps` and the trajectory length a
posterior wants, and it does not predict effective sample size per gradient.
Every outstanding prediction made with it — including `rot_xg`'s 1.4x —
inherits that caveat.

**2026-11-30 — the ladder launched**, because `Kc` is the only lever with a
measured effect on mixing, and because four rungs cost two runs.

**2026-11-30, after the launch — four more withdrawals**, all recorded in the
ledger from `### kc8 has no second solution anywhere` onwards, with the code in
`scripts/ridge-2026-11-30/`:

- The second anchor "observed" at `Kc = 12` and "removed" by `Kc = 8` was
  **withdrawn**. Reversing the path profile shows no shared double well: it is
  one tilted ridge, and a disjoint 95 percent interval cannot tell a branch from
  an optimum that moves with the globals. The 2026-11-25 degeneracy flag returns
  to untested.
- Two objects called flat ridges are **data-constrained** — posterior sd 0.116
  and 0.033 of the prior box.
- A rank-6 cross-block shear projected at 9x measures **1.08x**: the
  `(1+rho)/(1-rho)` formula prices a plane in isolation, and the extreme
  eigenvalues live elsewhere, 99.2 and 96.9 percent inside the coefficient
  block.
- "`R = I` and that is where the prize is" was **withdrawn** on challenge: the
  `steps ~ 1` row was in-sample whitening by the sample covariance of the very
  draws being measured. The honest figure is the code comment's own — condition
  2.4e5 to 7.0e3, 485 steps to 84 — and `whiteR` realised 1.57x against it.

What survives as live and unspent: tempering is the **wrong** tool (only one
object shows a barrier at all, 11.4 nats, one-sided, and tempering would unbind
`x_psi_dev`, held only by its box, into the chaotic region); the residual
joint-space conditioning after per-block whitening is 1,403 and **high-rank** —
86 of 191 directions below eigenvalue 0.1 — which wants a supplied dense
`metric_file` from a pilot run, not a low-rank shear; and whether the leading
`d_dev` canonical direction (held-out rho 0.975) is the same vector at every
`Kc`, which decides whether one `R` could serve the whole ladder, is unmeasured.

---

## 6. Traps that have already bitten on this ladder

All of `CLAUDE.md` applies. These are the ones specific to reading these runs:

- **At `max_depth` saturation the leapfrog count carries no information.** Every
  clean draw costs 4095 and every divergent one costs almost nothing, so
  gradients per clean draw is just 4095/(1 - div) and chain-to-chain agreement
  in it is arithmetic. It also means the trajectory length the posterior wants
  is unmeasured and above 4095 — or above 8191, which the depth-13 continuation
  also saturated.
- **A falling `n_leapfrog__` beside a rising `divergent__` is truncation, not
  speed.** `qbar-gfix` chain 1 ran at median 1149 leapfrogs while 94 percent
  divergent.
- **`accept_stat__` is worthless once the metric is frozen** — it improves as a
  chain fails.
- **`stepsize__` is in the adapted metric's units.** Compare
  `eps * n_leapfrog__`, or compare within one program.
- **Measure the floor first**, and **two resolutions, always**. Four
  conclusions about basis size were withdrawn for want of the first.
- **Verify the edit landed.** Results identical to many digits across a
  supposed change are evidence that nothing changed.

---

## 7. Where the record is

| | |
|---|---|
| `docs/runs-ledger.md` | every run and every withdrawal; the Kc sections start at `## 2026-11-30 — kc8-k812-n60 finished` |
| `scripts/ridge-2026-11-30/` | the 25 diagnostic scripts behind the 2026-11-30 entries, with a README mapping script to section to number |
| `scripts/stage3_hier.py` | the normal driver; `--help` documents every structure flag |
| `src/dgsn/stan/hier_data.py` | `build()`, which makes a rung's data dict |
| `src/dgsn/stan/diag.py` | R-hat and ESS straight off partial CSVs |
| `stan/hier_rot.stan` | the program; `R`'s declaration and its measured effect are in the comment at lines 97–108 |

Uncommitted at the time of writing: `stan/frame_map.stan` (modified),
`stan/rot_xg.stan` and `stan/soft_gram.stan` (untracked, both referenced by
ledger entries), `docs/figs/`.

Data: ZTF SN Ia DR2 is collaboration-restricted. `data/` and `runs/` are
gitignored and photometry must never be committed or sent anywhere.
