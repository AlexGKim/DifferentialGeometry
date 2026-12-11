# Runs ledger

`runs/` is gitignored, so a run is 11 MB of CSVs on one disk with nothing in the
repository saying what produced it. This file is that record: for each run worth
deriving from, the inputs by hash, the command, and the diagnostics claimed, so a
later re-run can be *checked* rather than trusted. Entries are append-only; a
superseded entry is marked, not deleted.

What belongs here is a run later work starts from or measures against. Ordinary
exploratory runs do not — `docs/model-note-backlog.md` is where their lessons go.

---

## stage3-k88-free — the first converged fit

`runs/stage3-k88-free`, finished 2026-11-03.

The first fit here that CmdStan's `diagnose()` clears without a complaint. It is
a reference point and a starting condition for later work. It is **not** a
result, and nothing in it establishes that `K = (8, 8)` is the right order —
see Known gaps.

### Inputs

| | |
|---|---|
| commit | `024fd46` — the code state the run was launched from; `plot_fit.py` changed after it and does not affect the fit |
| program | `stan/hier_common.stan` — Eq. (curvlin) and Eq. (travlog) with no departure modes |
| `free_mean` | 1, so ⟨Δ⟩ is sampled |
| orders | `Kq = 8`, `Kpsi = 8` |
| selection | `dgsn.data.sample.stage3_sample()` — 30 objects, 1568 epochs |
| `data.json` | sha256 `c3c4b953b3216e89…` |
| `inits-1..4.json` | sha256 `f45ea0f42fb1d98f…` — **all four identical**, one SALT2-placed start |
| CmdStan | 2.39.0 |

The object list is identified by reproducing `data.json`'s per-object epoch
counts, not by which script is presumed to have made the run:
`scripts/plot_fit.py:resolve_names` does this and raises otherwise. It matters —
`stage3_sample()` and a thirty-object `stratified()` are both thirty long and
share one object, and the plots were wrong until this was checked.

### Sampler

```
seed 1, 4 chains, 500 warmup + 500 sampling, max_treedepth 11,
diag_e, adapt_delta at CmdStan's default
```

```bash
python scripts/stage3_hier.py --no-trav-mode --k-psi 8 --k-q 8 \
  --iter 500 --max-treedepth 11 --out runs/stage3-k88-free
```

### Diagnostics

| | |
|---|---|
| `diagnose()` | no problems detected |
| R-hat, max | 1.01425 at `lp_sn[18]`, a generated quantity |
| R-hat, worst sampled parameter | 1.00991 at `x_s[5]` |
| treedepth | mean 8.02, max 9, none at the cap |
| divergences | 0 of 2000 |
| realised `sqrt(cond)` | 119 over 138 sampled coordinates |
| wall time | 6615–7293 s warmup per chain |

`sqrt(cond)` is taken over the sampled coordinates with one slot dropped from
each of the three `sum_to_zero_vector` blocks (`x_s`, `c_dev`, `d_dev`).
Including the redundant slots, or the transformed parameters, leaves exact zero
eigenvalues and reports 1.2e17.

### Values

| | |
|---|---|
| `sum lp_sn` | −5769.297 mean, −5745.255 best draw |
| chi²/epoch | 7.359 |
| ⟨Δ⟩ | −0.3951 ± 0.0959 d, 4.1 sd from zero |
| population spread of Δ | 0.3029 d |
| `c_bar` | +0.0728 ± 0.0024 |
| `b_0` | −7.99 ± 0.05 |
| `tau_psi` | 2.046 ± 0.712 — single mode, no sign of the two-mode split at (24,16) |
| `alpha_q` | 1.219 mean; `alpha_psi` 0.923 mean, neither against its ½ floor |
| `kappa0` | positive throughout, so Eq. (peakcond) holds |

### Known gaps

1. **No dispersed-start check.** All four `inits` are byte-identical, so R-hat
   here measures momentum-seed dispersion and not start dispersion. The SALT2
   start is exempt from "templates never to fit" only because dispersed-start
   agreement checks it (CLAUDE.md), and that check has not been run. This
   model was bimodal at (24, 16), where agreement proved to be within-mode.
2. **One resolution.** The `K_psi` ladder at 12 and 16 was not run, so "two
   resolutions, always" is unmet on the parameter that matters most here.
3. **Fit quality.** 1680 nats behind `runs/ref-k2416-eps3` at (24, 16) on the
   same 30 objects and 1568 epochs, and the misfit is visible rather than
   statistical: ZTF18abkhcwl's r-band shoulder at phase 18–27 is systematically
   under-predicted. The reference never converged and is down to two readable
   chains, so its likelihood is from a truncated sampler, but the gap is far too
   large to be an artifact of that.
4. **No out-of-sample score.** `src/dgsn/eval/` is empty, so nothing here says
   this predicts better than anything else. "SALT2 strictly downstream" and
   "evaluation is out-of-sample" both remain to be re-established.

### Companion

`runs/stage3-k88-dzero` is the same configuration with `free_mean = 0`, run to
price ⟨Δ⟩ = 0 and nothing else. It also converged; the constraint costs 8.9
nats of `sum lp_sn` at the best draw and buys no mixing. That figure replaces
the 1.96 nats quoted around the source tree, which came from a comparison in
which both arms sampled a free mean.

---

## stage3-k88-n60 — the same orders at twice the objects

`runs/stage3-k88-n60`, finished 2026-11-04.

The second fit here that `diagnose()` clears without a complaint, and the first
at sixty objects. It is a reference point and a starting condition. It is
**not** a result: its fit quality is materially worse than
`stage3-k88-free`'s and the misfit is systematic rather than statistical —
see Known gaps.

### Inputs

| | |
|---|---|
| commit | `05dbb73` plus `scripts/stage3_hier.py`'s `--save-warmup` flag, committed immediately after as part of this work |
| program | `stan/hier_common.stan` — unchanged from `stage3-k88-free` |
| `free_mean` | 1, so ⟨Δ⟩ is sampled |
| orders | `Kq = 8`, `Kpsi = 8` — identical to `stage3-k88-free` |
| selection | `stage3_sample(n_per_fifth=12)` — 60 objects, 3682 epochs |
| `data.json` | sha256 `00e0cd556ecfd05f…` |
| `inits-1..4.json` | sha256 `98b7a2d8c4859351…` — **all four identical** |
| initialised from | `runs/stage3-k88-free` — 30 objects carried by name, 30 placed from \salt; all 14 coefficients carried directly, no padding, since the orders match |
| CmdStan | 2.39.0 |

The object list is identified by reproducing `data.json`'s per-object epoch
counts, as `scripts/plot_fit.py:resolve_names` does. Note that `resolve_names`
calls `stage3_sample()` at its default `n_per_fifth = 6` and so cannot identify
this run; the check here passed `n_per_fifth = 12` explicitly.

### Sampler

```
seed 1, 4 chains, 500 warmup + 500 sampling, max_treedepth 12,
save_warmup on, diag_e, adapt_delta at CmdStan's default
```

```bash
python scripts/stage3_hier.py --no-trav-mode --k-psi 8 --k-q 8 \
  --n-per-fifth 12 --init-from runs/stage3-k88-free \
  --iter 500 --max-treedepth 12 --save-warmup --out runs/stage3-k88-n60
```

### Diagnostics

| | |
|---|---|
| `diagnose()` | no problems detected |
| R-hat | 0 of 653 coordinates above 1.01; median 1.0000, worst 1.0084 at `lp_sn[8]` |
| treedepth | mean 9.48, max 10, none at the cap of 12 |
| divergences | 0 of 2000 |
| ESS | minimum 787 at `mu_delta`, median 1904 |
| realised `sqrt(cond)` | 1396 over 258 sampled coordinates |
| wall time | 23502–26347 s warmup, 14281–16371 s sampling, 37783–42553 s total |

`sqrt(cond)` is taken over exactly the coordinates the `parameters` block
declares, with one slot dropped from each of the three `sum_to_zero_vector`
blocks (`x_s`, `c_dev`, `d_dev`): $14 + 4 + 60 + 1 + 59 + 1 + 59 + 59 = 258$,
the same accounting that gives 138 at thirty objects. Including the
transformed parameters or the redundant slots leaves exact zero eigenvalues
and reports a NaN.

**Warmup divergences are not a defect here, and nearly caused a wrong call.**
47 to 62 divergences per chain arrived during warmup and persisted with the
step size apparently settled, which was read as a funnel. All of them were
gone post-warmup — zero in 2000 draws — once the term buffer finished tuning
the step size against the final metric. Divergence counts, like tree depth,
are not to be read from warmup; see the backlog entry of the same date.

### Values

| | |
|---|---|
| `sum lp_sn` | −32615.589 mean, −32580.192 best draw |
| chi²/epoch | 17.716 over 3682 epochs |
| ⟨Δ⟩ | **+0.4118 ± 0.0428 d** — positive, where `stage3-k88-free` gave −0.3951 ± 0.0959 |
| population spread of Δ | 0.2873 d, per-object means in $[-0.321, +1.029]$ |
| posterior sd of Δ | 0.0560 d, median over objects |
| `c_bar` | +0.1106 ± 0.0017, against +0.0728 ± 0.0024 at thirty |
| `b_0` | −8.1440 ± 0.0222 |
| `tau_psi` | 2.5277 ± 0.8831 — single mode, agreeing across all four chains |
| `tau_q` | 1.2299 ± 0.4511 |
| `alpha_q` | 1.1994 ± 0.4572; `alpha_psi` 0.8585 ± 0.2690, neither against its ½ floor |
| `kappa0` | +6.4374 ± 1.0133, positive throughout, so Eq. (peakcond) holds |

### What doubling the objects cost, at fixed order

| | 30 objects (`k88-free`) | 60 objects (this run) |
|---|---|---|
| sampled coordinates | 138 | 258 |
| `sqrt(cond)` | 119 | 1396 |
| treedepth | mean 8.00, max 8 | mean 9.48, max 10 |
| step size | 1.64e−2 | 5.5–5.8e−3 |
| divergences | 0 of 2000 | 0 of 2000 |
| chi²/epoch | 7.359 | 17.716 |

`sqrt(cond)` rose by a factor of 11.7 while the realised trajectory grew by
about 1.5 doublings, i.e. 2.8× the leapfrogs — so $\sqrt{\mathrm{cond}}$
is a loose upper guide here, over-predicting the leapfrog count by 2× (1396
against the 714 that depth 9.48 implies). Worth remembering before any
$\sqrt{\mathrm{cond}}$ estimate is used as a wall-clock budget.

### Known gaps

1. **Fit quality, and it is systematic.** chi²/epoch 17.716 against 7.359 at
   thirty. The 30 carried objects are the *identical* objects and epochs and
   now fit at 9.205, a 25% degradation, so the global functions are being
   pulled; the 30 new objects fit at 24.029. The misfit is a tail, not a
   uniform loss — the median object is at 7.98, close to `k88-free`'s 7.359,
   while one object holds 29% of the total chi² and eleven hold 69%:

   | name | epochs | chi²/epoch | z | x1 | c |
   |---|---|---|---|---|---|
   | ZTF18aasdted | 222 | 85.79 | 0.0181 | +0.71 | +0.152 |
   | ZTF18aaxcntm | 247 | 39.32 | 0.0268 | −1.44 | +0.041 |
   | ZTF19aarlefl | 22 | 33.76 | 0.0435 | +0.18 | +0.003 |
   | ZTF20abeywdn | 80 | 32.48 | 0.0254 | +0.78 | −0.130 |

   `ZTF18aasdted` is the lowest-redshift object in the sample with 222 epochs,
   so it carries the smallest error bars anywhere in the fit and dominates
   chi² because the model's systematic error there exceeds its statistical
   error. `(8, 8)` is converging on a sample it cannot describe.
2. **⟨Δ⟩ changed sign.** +0.4118 ± 0.0428 here against −0.3951 ± 0.0959 in
   `stage3-k88-free`, on the same program at the same orders with only the
   object count changed, and all four chains agreeing to ±0.006 so it is not a
   mode artifact. Zero remains excluded in both, so nothing here disturbs
   ⟨Δ⟩ ≠ 0; what it disturbs is the *value*, which does not transfer across
   sample size and is plausibly absorbing systematic error from the badly-fit
   objects above. Any quoted figure for ⟨Δ⟩ must carry its sample and orders.
3. **No dispersed-start check.** All four `inits` are byte-identical, so R-hat
   here measures momentum-seed dispersion and not start dispersion — the same
   gap as `stage3-k88-free`. Momentum seeds alone split
   `runs/stage3-k1216-n60` into two basins, so this is not a formality.
4. **One resolution in K.** `(8, 8)` only. The ladder measured +1653 nats from
   `(8, 8)` to `(16, 24)` at thirty objects, so the fit quality above is
   expected and the order is the suspect; but `(12, 16)` saturated the depth
   cap at these sixty objects and `(12, 12)` is unresolved rather than
   refuted. "Two resolutions, always" is unmet.
5. **No out-of-sample score.** `src/dgsn/eval/` is still empty. "SALT2
   strictly downstream" and "evaluation is out-of-sample" both remain to be
   re-established.

---

## stage3-k88-n60-floor — a fitted per-band model error, and what it bought

`runs/stage3-k88-n60-floor`, finished 2026-11-05.

The same orders, the same sixty objects and the same `data.json` as
`stage3-k88-n60` — sha256 `00e0cd556ecfd05f…` in both — with one change to the
likelihood: a fitted per-band Gaussian model error added in quadrature,
Eq. (like). It is a controlled comparison of that one term.

It fixes what it was built to fix and it is substantially cheaper to sample.
It is **not** converged to the bar `stage3-k88-n60` met, and the geometry it
finds is a long way from that run's — see Known gaps.

### Inputs

| | |
|---|---|
| commit | the floor added to `stan/dgsn_functions.stan`, `stan/hier_common.stan`, `src/dgsn/stan/hier_data.py` on top of `bb2bc93` |
| program | `stan/hier_common.stan` with `sigma_b` sampled and `partial_sum_floor` in `reduce_sum` |
| `free_mean` | 1, so ⟨Δ⟩ is sampled |
| orders | `Kq = 8`, `Kpsi = 8` |
| selection | `stage3_sample(n_per_fifth=12)` — 60 objects, 3682 epochs |
| `data.json` | sha256 `00e0cd556ecfd05f…` — **identical to `stage3-k88-n60`** |
| `inits-1..4.json` | sha256 `54f24c7744d6c0a8…` — all four identical, `sigma_b` entering at 0.05 mag in each |
| initialised from | `runs/stage3-k88-n60` |
| CmdStan | 2.39.0 |

### Sampler

```
seed 1, 4 chains, 500 warmup + 500 sampling, max_treedepth 12,
save_warmup on, diag_e, adapt_delta at CmdStan's default
```

```bash
python scripts/stage3_hier.py --no-trav-mode --k-psi 8 --k-q 8 \
  --n-per-fifth 12 --init-from runs/stage3-k88-n60 \
  --iter 500 --max-treedepth 12 --save-warmup --out runs/stage3-k88-n60-floor
```

### Diagnostics

| | |
|---|---|
| `diagnose()` | no problems detected — **but see the R-hat row; `diagnose()` complains at 1.05, not at this project's 1.01** |
| R-hat | **62 of 778 coordinates above 1.01**; median 1.0024, worst 1.0141 at `w_coef[6]` |
| treedepth | 8.00 in every one of 2000 draws, max 8, cap 12 |
| divergences | 0 of 2000 |
| ESS | minimum 364 at `b_0`, median 1422 |
| realised `sqrt(cond)` | 248 over 260 sampled coordinates |
| wall time | 17635 s warmup, 6936 s sampling, 23739–24571 s total |

The 260 coordinates are the 258 of `stage3-k88-n60` plus `sigma_b[1..2]`, taken
from the `parameters` block with one slot dropped from each
`sum_to_zero_vector`. `sqrt(cond)` was read at three draw counts — 310 at 596,
301 at 646, 248 at 2000 — so it is still falling with draws and 248 is an upper
bound, as 1396 is for the unfloored run.

**Tree depth of exactly 8 in every draw is not a cap.** Every draw also spends
exactly $2^8-1 = 255$ leapfrogs, which is the signature of a depth cap, and was
read as one here before `stage3-k88-n60` settled it: that run occupied depths 9
and 10 and *nothing else* in 2000 draws. Once the step size is frozen after
warmup this model's depth is concentrated in one or two bins, and
`n_leapfrog__` is exactly $2^d - 1$ in 100% of this run's draws and 82–84% of
the unfloored run's, so it carries nothing beyond the depth.

### Values

| | |
|---|---|
| `sigma_b` (g) | **0.0469 ± 0.0014 mag** |
| `sigma_b` (r) | **0.0679 ± 0.0014 mag** — 45% larger than g, so the per-band form earns its place |
| chi²/epoch on $V$ | 1.1089 over 3682 epochs; per object, median 1.035, max 2.733 |
| chi²/epoch on archive errors | 40.538, against 17.716 unfloored |
| `sum lp_sn` | −74630.811 mean, −63616.994 best draw (archive errors, no floor, so comparable with the unfloored −32615.589) |
| ⟨Δ⟩ | +0.4345 ± 0.1979 d — the mean agrees with the unfloored +0.4118, the error bar is 4.6× wider |
| population spread of Δ | 0.3460 d, per-object means in $[-0.551, +0.947]$ |
| posterior sd of Δ | 0.2251 d median over objects, against 0.0560 unfloored |
| `c_bar` | +0.0922 ± 0.0065, against +0.1106 ± 0.0017 |
| `b_0` | −7.7681 ± 0.1416, against −8.1440 ± 0.0222 |
| `tau_psi` | 2.2028 ± 0.7846 — single mode, all four chains |
| `tau_q` | 0.9036 ± 0.3429 |
| `alpha_q` | 1.6645 ± 0.6675; `alpha_psi` 0.9099 ± 0.3058 |
| `kappa0` | **+52.7097 ± 5.3852**, positive in 100% of draws, against +6.4374 ± 1.0133 unfloored |

### What the floor fixed

The term was added because the misfit in `stage3-k88-n60` tracked how well each
supernova was *observed* rather than anything about the supernova — the
signature of model error being absorbed by whichever objects had the smallest
error bars. Measured on all 2000 draws:

| Spearman correlation of chi²/epoch with | unfloored | floored |
|---|---|---|
| peak S/N | **+0.862** | **−0.086** |
| median `sig_f`/`f` | −0.797 | +0.134 |
| number of epochs | +0.316 | +0.004 |

The dependence is not reduced, it is gone. One object held 29% of the total
chi² before; it now takes five to hold 33.1%.

### What the floor cost, and what it bought

| | `stage3-k88-n60` | this run | factor |
|---|---|---|---|
| `sqrt(cond)` at 2000 draws | 1396 | 248 | 5.6× easier |
| leapfrogs per draw | ~767 | 255 | 3.0× fewer |
| step size | 5.5e−3 | 1.41–1.60e−2 | 2.7× larger |
| treedepth | 9.50, bins 9–10 | 8.00, bin 8 only | |
| wall time | 37783–42553 s | 23739–24571 s | 1.6–1.8× faster |
| divergences | 0 of 2000 | 0 of 2000 | |
| coordinates above R-hat 1.01 | 0 of 653 | 62 of 778 | **worse** |
| minimum ESS | 787 | 364 | **worse** |

Better conditioning and worse mixing at once. The misses concentrate in the
per-object phase quantities — 30 of the 62 are `s_pmin`, 19 are `delta_t` — and
`mu_delta` itself sits at R-hat 1.0113 with ESS 535. That is coherent with the
mechanism: the floor caps how tightly any single epoch can pin a phase, which
is exactly how it flattens the stiff directions, and the same cap leaves the
per-object phases less determined. The 4.6× inflation of ⟨Δ⟩'s error bar and
the 4× inflation of Δ's per-object posterior sd are the same effect priced in
the parameter it matters for.

Also note that `sqrt(cond)` now predicts the leapfrog count to 18% (248 against
255) where it over-predicted by 1.8× unfloored. The earlier warning that
`sqrt(cond)` is a loose guide was measured on a posterior whose stiffness came
from a handful of over-precise objects; with those capped, the diagonal-metric
argument applies.

### Known gaps

1. **Not converged by this project's bar.** `diagnose()` passing means only
   that nothing exceeds 1.05. Sixty-two coordinates exceed 1.01 and the
   minimum ESS is 364. This is a reference point, not a result, and a longer
   run or a reparameterisation of the per-object phase block is wanted before
   anything is claimed from it.

2. **`kappa0` moved by a factor of eight**, from +6.44 ± 1.01 to +52.71 ± 5.38,
   and `b_0` and `c_bar` moved by 17 and 11 of the unfloored run's standard
   deviations. The floor is not a cosmetic reweighting; it relocates the
   geometry. Which location is right is not settled here, and `lp__` cannot
   settle it because the two runs have different likelihoods.

3. **A per-band constant absorbs phase-structured error uniformly.** A
   well-fitted `sigma_b` says the error budget is honest, not that the curve is
   right. Per-epoch residuals as a generated quantity are what would show
   *where* the model fails; they are not implemented.

4. **No out-of-sample score**, so nothing here says the floored model predicts
   better. With a fitted scatter this matters more than before: held-out
   chi²/σ_f² no longer ranks orders, and selection must use the held-out log
   score with its $\sum \ln V$ term. `src/dgsn/eval/` is still empty.

## stage3-k1216-n60-floor — restoring the orders, and why it failed

`runs/stage3-k1216-n60-floor`, launched 2026-11-06, **stopped by hand 2026-11-07**
at 529/928/545/564 draws of 1000. A negative result, kept because it localises
the obstruction.

The hypothesis under test was that the Eq. (like) model error removes the
convergence failure of `stage3-k1216-n60`, which was abandoned at 22 h a chain
with 99.6% of transitions at a `max_treedepth` of 11 and a 2–2 split in
`mu_delta` against `c_bar`. Three things differed from that run, not one: the
likelihood, `max_treedepth` 12 rather than 11, and a start taken from a
converged sixty-object fit rather than a thirty-object one.

**The hypothesis is false as stated.** Both failure modes survived. One thing
did improve, and it is attributable to the model error.

### Inputs

| | |
|---|---|
| commit | `199978a` plus the uncommitted `k_a`/`k_c` additions; the program itself is `199978a`'s |
| program | `stan/hier_common.stan` — no departure modes, `sigma_b` sampled |
| `free_mean` | 1, so ⟨Δ⟩ is sampled |
| orders | `Kq = 12`, `Kpsi = 16` |
| selection | `stage3_sample(n_per_fifth=12)` — 60 objects, 3682 epochs |
| `data.json` | sha256 `36751d7858ef9a40…` |
| `inits-1..4.json` | sha256 `7ae4f684f983112e…` — all four identical, so no dispersed-start check |
| initialised from | `runs/stage3-k88-n60-floor` |
| sampled coordinates | 272, against the reference's 260 |

### Sampler end state, post-warmup

| | ch 1 | ch 2 | ch 3 | ch 4 |
|---|---|---|---|---|
| draws past warmup | 29 | 428 | 45 | 64 |
| fraction at depth ≥ 11 | **1.00** | 0.39 | **1.00** | **1.00** |
| fraction at the cap of 12 | 0.70 | 0.00 | 0.10 | 0.00 |
| mean `n_leapfrog__` | 3564 | 1598 | 2535 | 2081 |
| frozen step size | 1.48e-3 | 2.95e-3 | 1.56e-3 | 1.66e-3 |
| divergences in warmup | 75 | 67 | 79 | 76 |
| divergences post-warmup | 0 | 0 | 0 | 0 |
| `mu_delta` | −1.76 | **+0.23** | −1.81 | −1.77 |
| `c_bar` | +0.032 | **+0.130** | +0.050 | +0.028 |

Against the reference `stage3-k88-n60-floor`: depth 8.00 in all 2000 draws with
nothing at the cap, step size 1.4–1.6e-2, `mu_delta` +0.4345. **The step size
froze an order of magnitude smaller and three chains sit at depth ≥ 11 in every
post-warmup draw.** The extra treedepth granted over `stage3-k1216-n60` was
spent, not saved.

The warmup divergence counts in the table above are **not** a failure
signature: `stage3-k88-n60-floor` converged with 65/68/71/63 over its own first
500 rows and `stage3-k1212-n60-floor` failed with 61/69/64/68, so all three are
the same to within their scatter. See the correction in
`stage3-k1212-n60-floor`. The discriminating columns are step size, treedepth
and leapfrog count.

`treedepth__` *means* are a trap here and were briefly misread as healthy: a
divergent transition terminates at once and is recorded at depth 0–6, so a
window with half its draws at the cap of 12 and five divergences reports a mean
of 9.92 while using 2667 leapfrogs. Read the histogram, or the leapfrog count,
never the mean depth alone.

### The split returned, as 1–3

Chains 1, 3, 4 fell to `mu_delta` ≈ −1.8 by draw 150 and stayed; chain 2
random-walks over ±1.5 across the whole of warmup and never settles. Chain 2 is
also the only chain not pinned at depth, and ran 1.7× faster.

What improved: the `lp__` gap between the groups is 6–14 nats, against 58 nats
in `stage3-k1216-n60`, and the majority now holds the higher-density region
(`lp__` −32134/−32126/−32129 against chain 2's −32140). Narrowing that gap is a
real effect of the model error. It is not sufficient.

R̂ over the 275 CSV columns of the sampled blocks, dropping one slot per
`sum_to_zero_vector`, on the 27 common post-warmup draws: **9.59 over four
chains, and 3.01 over chains 1, 3, 4 alone**, with 120 of 275 above 1.01 inside
that agreeing subset and every worst offender a `w_coef` slot. The three chains
that agree on the anchor disagree on the global shape. At n = 27 the R̂ noise
floor is near 1.1, so 3.0 is not a small-sample artefact.

### Where the obstruction is — the Fisher spectrum over the coefficients

Computed at draws of this run, with the Eq. (like) weight `f²/V` rather than
the archive weight (see Known gaps), prior precision included:

| block | coefficients | sqrt(cond) | λ_min |
|---|---|---|---|
| `b_til` (q₀, Kq = 12) | 11 | 55.2 | 1.07e+2 |
| `d_til` (Ψ₀, Kpsi = 16) | 15 | 720.1 | 7.31e−1 |
| both | 26 | 966.3 | 4.96e−1 |

**The cost is entirely the turning order.** The four lowest eigendirections put
99.0–99.9% of their weight on `d_til`; the lowest, at λ = 0.496, loads on
alternating odd-index turning coefficients (`d7` −0.52, `d5` +0.41, `d3` −0.40,
`d9` +0.34, `d11` −0.29) — an oscillatory combination the data cannot resolve.
`Kq = 12` is nearly free: on its own it conditions at 55, against 43.9 for the
whole coefficient block at `(8,8)`.

Truncating Ψ₀ while holding `Kq = 12`, at three points of this run:

| | Kpsi=8 | Kpsi=10 | Kpsi=12 | Kpsi=14 | Kpsi=16 |
|---|---|---|---|---|---|
| best `lp__` | 106 | 172 | 271 | **805** | 966 |
| median `lp__` | 76 | 136 | 195 | **331** | 605 |
| best with `mu_delta` > 0 | 94 | 176 | 240 | **558** | 683 |
| λ_min, best `lp__` | 37.7 | 14.5 | 6.15 | **0.71** | 0.50 |

**The cliff is between Kpsi = 12 and 14**, at all three points, and it survives
forcing `tau_psi` to the reference run's 1.267 in place of this run's inflated
value (260 → 590 instead of 271 → 805). So it is a property of the data and the
basis, not of the hyperparameter. `Kpsi = 12` is the highest turning order that
stays conditioned — and it is the order at which `stage3-fisher` and
`stage3-dense` did detect both departure modes.

### The hyperparameters press the boundary

Over all draws:

| | mean | sd | min | max | fraction below 0.05 |
|---|---|---|---|---|---|
| `tau_q` | 0.6311 | 0.1845 | 0.2442 | 1.7393 | 0.000 |
| `tau_psi` | 5.6500 | 2.4313 | 0.6399 | 14.6377 | 0.000 |
| `alpha_q_m` | 0.5222 | 0.3902 | 0.0007 | 2.6480 | 0.067 |
| `alpha_psi_m` | 0.2663 | 0.2234 | 0.0000 | 1.7949 | **0.141** |

`alpha_psi_m` is declared `real<lower=0>`, so a posterior that wants zero runs
to −∞ on the unconstrained log scale. It reaches 0.0000 and spends 14% of draws
below 0.05, against 0.212 at `(8,8)`; `tau_psi` meanwhile inflated 4.5× to 5.65
from 1.267. Together these flatten the coefficient prior exactly where the
near-null direction lives, and the flat direction in turn pulls the exponent
down — the two findings above are one feedback, not two. Whether `alpha_psi_m`
should be bounded away from zero is a question for `model-definition.tex`, not
for the driver.

### A fixed Fisher rotation is not the remedy

`precondition.rotation` gives `R'FR = I` at its build point by construction.
Built at the best draw and evaluated elsewhere in the same posterior:

| evaluated at | sqrt(cond) unrotated | rotated by `R` |
|---|---|---|
| the build draw | 966.3 | 1.000 |
| median `lp__` draw | 605.0 | 240.7 |
| lowest `lp__` draw | 518.7 | **907.4** |

At the lowest-density draw the rotation leaves the geometry **worse than it
found it**. The curvature varies too much across this posterior for one linear
rotation, so `--precondition-from` is measured not to be the first remedy to
reach for at these orders. This removes the leading item from the fallback list.

### Known gaps

- **`precondition.fisher` weights by the archive error alone.** Its docstring
  states this as current — "the variance is the archive's error alone, as the
  fit's now is" — which `199978a` made false when it added the fitted per-band
  term. `sigma_b` is absent from `HYPER`, so `pieces` never returns it and
  `fisher` cannot see it. The Fisher spectra above therefore had to be recomputed
  by hand with `V_i = σ_f,i² + (0.4 ln10 · σ_b(i) · f_i)²`; under the stale
  archive weight the same point reads 1227.1 rather than 966.3. Both
  `--precondition-from` and `--precondition-optimize` build their rotation from
  the superseded likelihood.
- **`precondition._draws` returned 2558 of the 2566 rows** of this interrupted
  run, i.e. warmup included, despite documenting itself as post-warmup only. The
  points used above are legitimate points of the space and the highest-`lp__`
  one is not a warmup artefact, but `best_draw` on an unfinished run is not
  selecting what its docstring says.
- Starts were byte-identical across chains, so nothing here is a dispersed-start
  check.
- Nothing is out of sample; `src/dgsn/eval/` is still empty.
- The run never reached 1000 draws, so none of its parameter values are quoted
  here as measurements of anything but its own failure.

## gauge-nullity — the gauge construction costs sqrt(cond) proportional to tau_psi

A measurement across archived runs, **not a run**. Made 2026-11-07 while
diagnosing `stage3-k1216-n60-floor`, to answer whether fixing Eq. (gauge) by
projection is itself a cause of the convergence failures.

### Only the mode-bearing programs fix the gauge at all

`stan/hier_common.stan` sets `b = b_til; d = d_til;` — no normalisation, no
projection. With one function per pair there is no gauge freedom to fix, q₀
having no partner to be orthogonal to. So **no failure of `hier_common` can be
attributed to the gauge**, which disposes of the question for
`stage3-k1216-n60-floor` and for the `(12,12)` run that followed it.

`stan/hier.stan` and `stan/hier_modes.stan` carry the construction in full:
`a = at/‖at‖`, `b = b_til − (b_til·a)a`, `c = ct/√(ct'G_s ct)`,
`d = d_til − (d_til'G_s c)c`.

### The projection leaves exactly four redundant coordinates

Those four maps are invariant under: the scale of `at` (hence of `z_a`),
`b_til → b_til + s·a`, the scale of `ct`, and `d_til → d_til + s·c`. So the
likelihood has four directions of exactly zero curvature. Measured as the
nullity of `J'WJ` with no prior, at the highest- and median-`lp__` draws of
three archived runs:

| run | (Kq, Kpsi) | coefficients | nullity, best `lp__` | nullity, median `lp__` |
|---|---|---|---|---|
| `stage3-fisher` | (8,12) | 36 | 4 | 4 |
| `stage4-100` | (8,12) | 36 | 4 | 4 |
| `stage3-k2416` | (16,24) | 76 | 4 | 4 |

Four at every order and every point, independent of the coefficient count, and
the four predicted generators carry Rayleigh quotients of 1e-16 to 4e-10
relative to λ_max — they *are* that null space.

### λ_min of the coefficient Fisher is the prior on a coordinate the data cannot see

Adding the prior precision back, the smallest eigenvalue of the full
coefficient Fisher is carried by **one** of the four — `d_til`'s `G_s`-component
along `c` — and equals the prior precision along it:

| run | point | τ_ψ | λ_min | prior precision along `d_til along c` | \|cos\| with the λ_min eigenvector |
|---|---|---|---|---|---|
| `stage3-fisher` | best | 1.182 | 9.9713e−01 | 1.0021e+00 | 0.9956 |
| `stage3-fisher` | median | 6.187 | 3.2002e−02 | 3.2034e−02 | 1.0000 |
| `stage4-100` | best | 3.213 | 1.7173e−01 | 1.7175e−01 | 1.0000 |
| `stage4-100` | median | 40.483 | 1.3781e−03 | 1.3781e−03 | 1.0000 |

The likelihood contributes exactly nothing there, so the prior sets it alone, and
the prior's scale on `d_til` is `tau_psi`. Hence **λ_min ∝ τ_ψ⁻² and
sqrt(cond) ∝ τ_ψ** — a redundant coordinate, invisible to the data and
discarded by the projection, controls the step size, with its width set by a
sampled hyperparameter that drifts large. At the `stage4-100` median draw τ_ψ
had reached 40.5 and sqrt(cond) 1.8e6.

What removing the four directions buys, as the ratio of sqrt(cond) with them to
without:

| run | (Kq, Kpsi) | best `lp__` | median `lp__` |
|---|---|---|---|
| `stage3-fisher` | (8,12) | 1.00 | **5.62** |
| `stage4-100` | (8,12) | 1.38 | **9.84** |
| `stage3-k2416` | (16,24) | 1.00 | 1.00 |

**Two points were essential and one would have misled.** At the best-`lp__`
draw the ratio is 1.00 and the honest reading would have been "the gauge costs
nothing"; that conclusion was in fact drawn and withdrawn here. τ_ψ happens to
sit near 1 at the best draw of both `(8,12)` runs, which is exactly where the
tau-scaled prior precision is of order the unit scale and the effect vanishes.

### This is not the funnel the non-centring already fixed

`corr(log τ, log‖z‖)`, the recorded diagnostic for the stage-3 funnel, over all
draws:

| run | corr(log τ_q, log‖z_a‖) | corr(log τ_ψ, log‖z_c‖) |
|---|---|---|
| `stage3-fisher` | +0.032 | +0.064 |
| `stage3-dense` | +0.007 | −0.011 |
| `stage4-100` | −0.198 | +0.057 |
| `stage3-k2416` | −0.018 | +0.028 |

All but one below 0.07, so centring the data-pinned `b̃, d̃` and non-centring the
gauge-scaled `ã, c̃` is holding. The coupling found here is a different one: it
is between τ_ψ and the *redundant* component of `d_til`, which non-centring does
not touch because that component is not scaled by `z`.

### The fix is exact and cheap

The component is discarded — `d = d_til − (d_til'G_s c)c` throws it away — so it
need not carry the coefficient prior at all. Decomposing `d_til` into its
`G_s`-orthogonal part plus `s·c` and giving `s` a unit-scale prior pins λ_min at
1 regardless of τ_ψ, at no cost in expressiveness, since nothing downstream reads
`s`. The same applies to `b_til along a` with τ_q, whose prior precision was
measured at 1.26, 3.22, 0.32 and 0.13 across the four points above — smaller
swings, same mechanism. Removing the coordinate outright would be cleaner still
but needs a basis of `c`'s complement that varies with `c`.

This is a change to how Eq. (gauge) is realised, so it belongs to
`model-definition.tex` before it belongs to a program.

### A trap, recorded because it produced a wrong number here

`precondition.pieces` assembles `x_p` from `mu_p` and `u_p`, not from a column
named `x_p`. A point built by reading `x_p` and `x_psi` directly leaves both
amplitudes at zero, so `b + x_p a = b` and `d + x_psi c = d`, the mode vectors
never reach the forward map, and **the whole `z_a` and `z_c` blocks go null**.
That reported a nullity of 18 of 36 and 38 of 76 — in each case exactly
`dim(z_a) + dim(z_c)`, which is the tell. Assert `rms(x_p) > 0` before trusting
any spectrum from this path. Relatedly, `precondition._named` harvests only a
curated name list and silently omits `colr`, `x_s_tot` and `b_0`, so a point
built with it from an older run raises `KeyError` rather than returning a
partial point — the safer failure of the two.

## stage3-k1212-n60-floor — the conditioning cliff is Kpsi, and what is left is multimodality

> **Corrected 2026-11-08, after the entry was first written the same day.** This
> entry originally concluded that what remained after the conditioning cliff was
> a funnel in `(log tau_psi, d_til)`, and proposed non-centring as the fix. That
> was wrong, and the sections below have been rewritten. The posterior is
> multimodal, the barriers are measured, and `tau_psi` labels which mode a chain
> landed in rather than a ridge it slides along. The observations in the tables
> stand; the mechanism they were read as supporting does not. What produced the
> error is recorded under "How the funnel reading went wrong", because the
> pattern is reusable and cost most of a day.

`runs/stage3-k1212-n60-floor`, launched 2026-11-07 09:20, **chain 4 stopped by
hand 2026-11-08 10:47** at 817 rows of 1000; chains 1–3 ran to completion. A
negative result on convergence and a positive one on where the obstruction is
not.

Launched to split the two failures of `stage3-k1216-n60-floor` apart by changing
one thing, `Kpsi` 16 → 12, with `Kq` left at 12. The truncation scan in that
entry put the cliff between `Kpsi` 12 and 14 from the Fisher spectrum alone;
this run tests the prediction in a sampler.

**The prediction holds.** The conditioning failure is `Kpsi`, and at `Kpsi = 12`
it is gone: step sizes and treedepths return to the converged reference's range.
The run still does not converge, for a different and now identifiable reason.

### Inputs

| | |
|---|---|
| commit | `199978a` plus the uncommitted `k_a`/`k_c` additions; the program itself is `199978a`'s |
| program | `stan/hier_common.stan` — no departure modes, `sigma_b` sampled |
| `free_mean` | 1, so ⟨Δ⟩ is sampled |
| orders | `Kq = 12`, `Kpsi = 12` |
| selection | `stage3_sample(n_per_fifth=12)` — 60 objects, 3682 epochs |
| `data.json` | sha256 `8faa8d006936e746…` |
| `inits-1..4.json` | sha256 `401588fdd2b40595…` — all four identical, so again no dispersed-start check |
| initialised from | `runs/stage3-k88-n60-floor`; 15 blocks carried, lp at the transferred point −32426.30 |
| gradient check | worst of 20 coordinates 1.9e-07 |
| sampled coordinates | 268 |
| wall time | 37395 s, 58395 s, 41075 s for chains 1–3; chain 4 stopped at ~26 h |

### Sampler end state, each chain's own post-warmup draws

| | ch 1 | ch 3 | ch 2 | ch 4 |
|---|---|---|---|---|
| draws past warmup | 500 | 500 | 500 | 316 |
| mean `treedepth__` | 9.00 | 9.00 | 10.00 | **12.00** |
| fraction at the cap of 12 | 0.00 | 0.00 | 0.00 | **1.00** |
| mean `n_leapfrog__` | 511 | 520 | 1023 | 4095 |
| frozen step size | 8.56e-3 | 6.60e-3 | 4.64e-3 | 1.05e-3 |
| divergences post-warmup | 0 | 0 | 0 | 0 |
| `tau_q` | 0.566 | 0.515 | 0.665 | 0.632 |
| `tau_psi` | 1.853 | 1.979 | 4.319 | 5.646 |
| `alpha_q_m` | 0.675 | 0.753 | 0.370 | 0.426 |
| `alpha_psi_m` | 0.236 | 0.212 | 0.226 | 0.245 |
| `mu_delta` | −2.2246 | −2.7507 | −2.2232 | −2.4858 |
| `c_bar` | +0.0508 | +0.0681 | +0.0204 | +0.0583 |
| `sigma_g` | 0.0474 | 0.0473 | 0.0492 | 0.0492 |
| `sigma_r` | 0.0615 | 0.0612 | 0.0589 | 0.0582 |
| χ²/epoch over V | 1.1059 | 1.1051 | 1.1051 | 1.1057 |
| `lp__` | −32223.0 | −32213.7 | −32207.1 | **−32195.5** |

Columns are ordered by `tau_psi`, not by chain id, because that is the order
everything else follows.

Against `stage3-k88-n60-floor`: depth 8.00, step size 1.4–1.6e-2. Against
`stage3-k1216-n60-floor`: depth ≥ 11 in every post-warmup draw on three chains
of four, step size 1.5–1.7e-3. **Three of the four chains here are at depth 9–10
with step sizes within a factor of two of the converged reference.** `tau_psi`
is 1.9–5.6 against that run's 4.6–8.1, and `alpha_psi_m` no longer presses zero:
0.212–0.245, with the reference at 0.389–0.428 and nothing near the boundary.

### It does not converge, and it is not converging

| | over the common 316-draw window |
|---|---|
| sampled coordinates | 616 |
| max split R-hat | **4.368** |
| above 1.01 | 521 |
| above 1.05 | 467 |

The project's bar is 1.01 and `diagnose()`'s is 1.05; this misses both by a
factor, not a margin. **More draws would not have helped, and that is measured
rather than asserted.** Split R-hat's limit is set by the between-chain term `B`
against the within-chain term `W`; on the worst coordinate `d.5`:

| draws used | W | B | **B/W** | split R-hat |
|---|---|---|---|---|
| 50 | 0.167 | 232 | **1392** | 7.53 |
| 100 | 0.169 | 520 | **3071** | 7.90 |
| 150 | 0.313 | 704 | **2250** | 5.57 |
| 200 | 0.464 | 792 | **1707** | 4.25 |
| 250 | 0.393 | 920 | **2344** | 4.44 |
| 296 | 0.316 | 1042 | **3301** | 4.83 |

`B/W` ends higher than it began. The fall in R-hat from 7.90 to 4.25 between 100
and 200 draws is `W` growing, not `B` shrinking, and `W` has since fallen back
while `B` kept climbing. With the offsets real and fixed the asymptote is
√(1 + B/W) ≈ 57. The count above 1.01 sat at 521–528 of 616 in every window from
50 draws to 316 and never moved. **A falling R-hat is not evidence of
convergence unless B/W is what is falling.**

### At least three modes, with the barriers measured

**The four chains are in separate modes, and `tau_psi` labels which one.** Walk
the full parameter vector in a straight line from one chain's median draw to
another's and evaluate Eq. (18)'s log-likelihood along it. The test calibrates
itself: for two independent draws from the *same* mode in `D` dimensions the
midpoint sits **above** both endpoints by `D/4`, and this run samples `D = 268`
coordinates, so the same-mode prediction is +67 nats.

| path | midpoint vs the better endpoint | same-mode prediction | implied barrier |
|---|---|---|---|
| ch1 ↔ ch3 | **+72.7** | +67 | none — one mode |
| ch3 ↔ ch2 | −27.4 | +67 | ≈ 94 |
| ch1 ↔ ch2 | −107.5 | +67 | ≈ 174 |
| ch2 ↔ ch4 | −526.8 | +67 | ≈ 594 |
| ch3 ↔ ch4 | −1230.4 | +67 | ≈ 1297 |
| ch1 ↔ ch4 | −1366.6 | +67 | ≈ 1434 |

`ch1 ↔ ch3` reproduces the same-mode prediction to 5.7 nats of 67, which is what
makes the contrast trustworthy; the lower four rows are nothing like it. A
straight-line path bounds the barrier from above, so a lower curved route between
modes is not excluded; the contrast against the calibrated same-mode row is the
result, not the absolute heights.

**The control: the same walk on `stage3-k88-n60-floor`, which is converged.**
All six paths between its four chains give a midpoint gain of +54.7 to +65.7
nats against its own `D/4 = 65` (260 sampled coordinates), with `tau_psi`
spanning 2.174–2.246 and `‖d_til‖` 6.72–6.79. That run is unimodal and the walk
says so, reproducing what R-hat 1.014 already established. **So the test is
calibrated against a known answer, and the multimodality is a `Kpsi = 12`
phenomenon rather than a property of sixty objects.**

**The barriers are a property of the population, not of this sample**, which is
what decides whether more objects would remove them. Decomposing each midpoint
dip object by object — a noise barrier being a sum of mixed signs and a real one
a vote most objects join:

| path | objects voting against the midpoint | dip / its own sampling error |
|---|---|---|
| ch1 → ch3 | 12 of 60 | **−5.7** (midpoint better: one mode) |
| ch3 → ch2 | 36 of 60 | 1.2 |
| ch1 → ch2 | 36 of 60 | 3.5 |
| ch2 → ch4 | 47 of 60 | 5.6 |
| ch3 → ch4 | 53 of 60 | 6.0 |
| ch1 → ch4 | 54 of 60 | 5.8 |

So the separations that survive are `{ch1, ch3}` against `{ch4}` and `{ch2}`
against `{ch4}` — **two modes, not three**, since ch2 against ch3 is 1.2 standard
errors. `‖d_til‖` is 5.83, 6.49, 9.00 and 14.72 across the four chains and chain
4 holds the highest likelihood (−32294.86 against −32324.41). Because the
log-likelihood is a sum over objects, a barrier the objects agree on scales with
the sample: more supernovae sharpen these modes and deepen the barriers rather
than dissolving them.

This is the two-modes-in-`tau_psi` phenomenon already on record for the
mode-bearing programs, now at `hier_common` and with barrier heights attached.

The observations below stand as observations, and they are what the mode labels
look like from inside each chain. The turning coefficients are an affine function
of `tau_psi` across the four chains pooled — which is a between-mode regression,
not a ridge:

| coefficient | slope against `tau_psi` | corr |
|---|---|---|
| `d.1` | −0.814 | −0.845 |
| `d.3` | +0.980 | +0.823 |
| `d.5` | −1.110 | −0.834 |
| `d.8` | +0.656 | +0.844 |
| `d.11` | −0.189 | −0.738 |

| chain | `tau_psi` mean | `tau_psi` range | step size | depth |
|---|---|---|---|---|
| 1 | 1.60 | [0.68, 4.31] | 8.6e-3 | 9.00 |
| 3 | 2.06 | [0.98, 5.27] | 6.6e-3 | 9.00 |
| 2 | 3.19 | [1.05, 8.04] | 4.6e-3 | 10.00 |
| 4 | 5.69 | [2.82, 14.54] | 1.1e-3 | 12.00 |

The signs alternate with index, the same alternating-odd-index pattern the Fisher
λ_min eigenvector loaded on at `Kpsi = 16` (d7 −0.520, d5 +0.405, d3 −0.402,
d9 +0.343, d11 −0.287). The modes therefore differ from one another along that
pattern, and the chain in the highest-`tau_psi` mode is also the stiffest: chain
4 was pinned at the cap for every one of its 316 sampling draws. What is *not*
established by this table is any motion along a ridge — pooling draws from four
modes produces a between-mode regression whatever the within-mode geometry is.

**Chain 1 is not stationary within itself**, so within its own mode it had also
not finished:

| within-chain split on `d.5` | first half | second half | split R-hat |
|---|---|---|---|
| ch 1 | −0.164 | −2.494 | **4.28** |
| ch 2 | −3.801 | −4.291 | 1.12 |
| ch 3 | −2.780 | −2.916 | 1.01 |
| ch 4 | −8.092 | −7.576 | 1.21 |

Chains 2–4 are locally stationary, each inside its own mode, which is the worst
case for R-hat: well-behaved locally and wrong globally, so no additional
sampling repairs it.

### The prior is not the mechanism, and that is measured

The obvious suspect is `stan/hier_common.stan:275`,

```stan
d_til ~ normal(0, tau_psi * pow(kpsi / kbar_psi, -(alpha_psi_m + 0.5)));
```

whose precision goes as `tau_psi⁻²`, and the program's own comment at line 95
records `corr(log tau_psi, log‖d‖) = +0.82` as this posterior's worst direction.
**It is not the cause here.** Solve the generalised eigenproblem
`F_like u = λ P u` on the `d_til` block, with `P` the diagonal prior precision
and `F_like` the Fisher with the per-object block profiled out:

| run | draw | `tau_psi` | generalised spectrum, ascending | directions with λ < 1 |
|---|---|---|---|---|
| `stage3-k1212-n60-floor` | best lp | 3.169 | 1.6e5 … 2.8e8 | **0 of 11** |
| `stage3-k1212-n60-floor` | median lp | 2.563 | 1.1e5 … 1.1e8 | **0 of 11** |
| `stage3-k88-n60-floor` | best lp | 2.058 | 1.3e5 … 2.7e7 | **0 of 7** |
| `stage3-k88-n60-floor` | median lp | 1.692 | 5.6e4 … 6.4e7 | **0 of 7** |

The likelihood dominates the prior by five to eight orders of magnitude in every
direction of the block, at both orders and both draws. **Non-centring is the
remedy for prior-dominated coordinates and there are none**, so it is not the
fix, and neither is any reparameterisation of Eq. (coefprior)'s scale. The
`λ_min ∝ τ_ψ⁻²` identity of `gauge-nullity` applies to a gauge-redundant
direction the data cannot see; nothing here is that direction.

Nor is the width a per-object or traversal degeneracy. Widths along the leading
principal direction of the chain's own `d_til` motion, at the median-lp draw:

| | sd | × conditional | share of the log gap |
|---|---|---|---|
| conditioning on everything | 0.0107 | 1.0 | 0% |
| profiling the 240 per-object parameters | 0.0225 | 2.1 | 14% |
| profiling `b_til` | 0.0131 | 1.2 | 4% |
| profiling `b_til` **and** per-object | 0.0624 | 5.9 | 33% |
| sampled spread within chain 1 | 2.4554 | 230.4 | 100% |

Everything available to a linear analysis accounts for a factor of 6 out of 230.
The residue is the between-mode separation, which no local matrix can see.

### How the funnel reading went wrong

Recorded because it cost most of a day and the pattern recurs.

1. Four chains at four `tau_psi` values with overlapping ranges and a clean
   affine `d_til`–`tau_psi` relation (|corr| 0.74–0.85) read as one ridge. Pooled
   across modes, that relation is what multimodality always looks like.
2. A conditional curvature was then compared against a marginal spread: the
   Fisher width along the direction is 0.021 and the chain's spread is 2.46, and
   the gap was attributed first to the hyperparameters, then to the per-object
   block. Measured, those account for 1.5× and 2.1×.
3. The step that looked decisive and was not: chain 1 travels 2.46 along the
   direction and loses 16.3 nats where a Gaussian of width 0.021 would lose 6707,
   which was read as the Fisher overstating the curvature 400-fold. A direct
   1-D profile of the log density settles it the other way — half-width 0.043 at
   a 0.5-nat drop, in agreement with the Fisher to a factor of two. **A chain can
   span many conditional widths without any curvature being wrong, if it is not
   sampling one mode.**

The general lesson is the cheap test that ends it. **Before explaining a wide
marginal, walk between the chains.** The midpoint of two same-mode draws is
`D/4` nats *above* both endpoints, so the walk is self-calibrating and costs one
forward map per step. It should have been the first measurement, not the sixth.

### What differs between the modes, and what does not

| quantity | corr with `tau_psi` |
|---|---|
| `sigma_r` | **−0.619** |
| `sigma_g` | +0.419 |
| `mu_delta` | −0.115 |
| `c_bar` | +0.026 |
| χ²/epoch over V | +0.031 |

**`sigma_r` varies between the modes, so the reduction it shows cannot be quoted
as a result.** `sigma_r` fell to 0.0582–0.0615 against the reference's
0.0678–0.0679, and `sigma_g` moved only 0.0470 → 0.0473–0.0492, at χ²/epoch over
V essentially unchanged (1.1051–1.1059 against 1.1084–1.1101) — so the restored
orders do appear to absorb structure the per-band error was carrying in r, with
the residuals shrinking alongside V rather than V alone. But it tracks the mode
label at −0.62, so what is measured is that the modes disagree about `sigma_r`,
not that `Kpsi = 12` lowers it. It must be re-read once one mode is known to be
the right one.

**`mu_delta` and `c_bar` do not distinguish the modes**, at −0.115 and +0.026, so
their behaviour is a separate matter. All four chains put `mu_delta` at −2.22 to −2.75
against the reference's +0.408 to +0.484 — a genuine order effect and not a ridge
artefact. ⟨Δ⟩ was already recorded as disagreeing in sign between the thirty- and
sixty-object samples; the orders now disagree on it too, and by far more than any
quoted precision. This is unexplained.

### Two corrections to earlier entries

**Warmup divergence counts do not separate these runs and must not be read as a
failure signature.** The `stage3-k1216-n60-floor` entry quotes 75/67/79/76 as
part of its end state. Over the same first 500 rows:

| run | warmup divergences |
|---|---|
| `stage3-k88-n60-floor`, converged | 65 68 71 63 |
| `stage3-k1216-n60-floor`, failed | 75 67 79 76 |
| `stage3-k1212-n60-floor`, failed | 61 69 64 68 |

All three are the same to within their own scatter. The discriminating columns
are step size, treedepth and leapfrog count.

**`tau_psi = 1.267` and `mu_delta = +0.4345`, quoted from
`stage3-k88-n60-floor` throughout this ledger, are best-draw values, not
posterior means.** The post-warmup means are `tau_psi` 2.17–2.25 and `mu_delta`
+0.408–0.484. Comparing a mean to a best draw made `(12,12)`'s `tau_psi` look
inflated when it is sitting on the reference. Means go with means.

### Known gaps

- **Nothing here is converged, so no value above is a measurement of the
  posterior.** The tables describe where four chains sat, which is what localises
  the obstruction and nothing more.
- **No remedy has been tested, and reparameterisation is ruled out rather than
  untried.** With 0 of 11 directions prior-dominated there is nothing for
  non-centring to act on. Multimodality is addressed by where chains start and
  how they are tempered, not by coordinates: dispersed starts,
  `scripts/ref_both_modes.py`, or starting every chain in the highest-likelihood
  mode and checking it is stable there.
- **Which mode is right is not known, and the margin is not significant.**
  Chain 4's mode leads chain 1's by 29.6 nats of Eq. (18) log-likelihood, but
  only 33 of 60 objects favour it and the per-object scatter is 3.17 against a
  mean of 0.493, so the margin is **1.2** times its own sampling error over the
  object population. Against chain 3 it is 1.0, against chain 2 it is 0.2. The
  lead comes from a handful of objects, not from the sample.

  An earlier version of this entry said the full 30150-epoch training sample
  would resolve this "decisively — about 240 nats if it holds". That scaled the
  margin and not its error. Both go as the sample, the margin as `N` and the
  error as `sqrt(N)`, so 442 objects buys `sqrt(442/60) = 2.7` in significance:
  1.2 becomes about **3.3 σ**. Worth having, not decisive.
- **The barriers, unlike the margin, are a population property**, so more data
  will not remove the modes — it sharpens them. 47 to 54 objects of 60 vote
  against the midpoint on the three paths involving chain 4, at 5.6 to 6.0
  standard errors, and the barrier scales as the sample: ch1↔ch4 would be near
  9300 nats at 442 objects against 1263 here. The modes cannot merge either,
  sitting at `‖d_til‖` 5.83 and 14.72.
- **The defensible mode count is two, not three.** The ch2↔ch3 separation is
  1.2 standard errors on 36 of 60 objects, so those two may be one mode with a
  shallow dip between the draws; ch1↔ch2 is 3.5. What survives is {ch1, ch3}
  against {ch4}, and {ch2} against {ch4}. And it remains a lower bound: four
  chains from byte-identical inits is the worst possible design for counting
  modes.
- **Chain 4 contributes 316 draws against the others' 500**, so the common
  window used for R-hat is 316 and the per-chain table mixes two lengths.
- **All four inits are identical**, so the dispersed-start check that
  `model-definition.tex` §5 requires of an initialisation from \salt\ is still
  not done, in this run or any other on record.
- **`Kpsi` between 12 and 14 is bracketed but not resolved.** The cliff was
  located by a Fisher scan at three points and confirmed at 12 by this run; 13
  and 14 are untested in a sampler.
- Evaluation remains in-sample; `src/dgsn/eval/` is empty.

## stage3-abox-k88-n60 — the exponential prior on the decay exponents, removed

`runs/stage3-abox-k88-n60`, finished 2026-11-12. **The reference fit of
`model-v1.2`.**

A controlled comparison of one prior against `stage3-k88-n60-floor`, the
`model-v1.1` reference. The whole of the difference, with comments stripped:

```
<   real<lower=0> alpha_q_m;          >   real<lower=0, upper=8> alpha_q_m;
<   real<lower=0> alpha_psi_m;        >   real<lower=0, upper=8> alpha_psi_m;
<   alpha_q_m ~ exponential(1);       (removed)
<   alpha_psi_m ~ exponential(1);     (removed)
```

Everything else — the forward map, the gauge, the likelihood, the quadrature,
the data, the orders, the seed — is `hier_common.stan`'s.

**Convergence is not lost.** On every diagnostic it matches or beats v1.1, and
no physical quantity moves. What moves is α itself, which is the point: the
`exponential(1)` was pulling both decay exponents down by most of a posterior
standard deviation and doing nothing else.

### Inputs

| | |
|---|---|
| commit | `7fa2216`, where the change entered as `stan/hier_abox.stan`; folded into `stan/hier_common.stan` immediately after, so that `--no-trav-mode` gives model-v1.2 and the old program is reached by the `model-v1.1` tag |
| program | `stan/hier_abox.stan` as run; now `stan/hier_common.stan`, whose code differs from the `model-v1.1` tag's by the four lines above and nothing else |
| `free_mean` | 1, so ⟨Δ⟩ is sampled |
| orders | `Kq = 8`, `Kpsi = 8` |
| selection | `stage3_sample(n_per_fifth=12)` — 60 objects, 3682 epochs |
| `data.json` | sha256 `3a017877acbd860d…` against v1.1's `00e0cd556ecfd05f…`. **Every key the program reads is bit-identical**; the dict carries two extra keys, `Ka` and `Kc`, which the program does not declare and Stan therefore ignores. Checked key by key, not by sha. |
| `inits-1..4.json` | sha256 `312a7d110d5b9e3d…` — all four identical |
| initialised from | `runs/stage3-k88-n60-floor`, its best-`lp__` draw |
| metric | **none transferred, deliberately** — v1.1 adapted its own from a unit start, and a warm metric would pre-solve the conditioning this run exists to test |
| CmdStan | 2.39.0 |

### Sampler

```
seed 1, 4 chains, 500 warmup + 500 sampling, max_treedepth 12,
save_warmup on, diag_e, adapt_delta at CmdStan's default
```

```bash
# as run, when the change lived in its own program:
python scripts/stage3_hier.py --no-trav-mode --alpha-box --k-psi 8 --k-q 8 \
  --n-per-fifth 12 --init-from runs/stage3-k88-n60-floor \
  --iter 500 --max-treedepth 12 --save-warmup --out runs/stage3-abox-k88-n60

# the same run at HEAD, --alpha-box having been retired with the duplicate:
python scripts/stage3_hier.py --no-trav-mode --k-psi 8 --k-q 8 \
  --n-per-fifth 12 --init-from runs/stage3-k88-n60-floor \
  --iter 500 --max-treedepth 12 --save-warmup --out runs/stage3-abox-k88-n60
```

### Diagnostics, against v1.1

| | v1.1 (`Exp(1)`) | this run (flat box) |
|---|---|---|
| max split R̂, 776 coordinates | 1.014 | **1.011** |
| coordinates > 1.05 | 0 | 0 |
| coordinates > 1.01 | 60 | **2** |
| post-warmup divergences | 0, 0, 0, 0 | **0, 0, 0, 0** |
| treedepth | 8 on every draw | 8; two chains touch 9 |
| median post-warmup leapfrog | 255 | 255 |
| step size | 1.41–1.60e-2 | 1.27–1.37e-2 |
| min ESS over 24 globals | 375 (`b_0`) | 313 (`b_0`) |
| median ESS over those 24 | 985 | 781 |
| gradients, 4 chains incl. warmup | 2,368,026 | 2,399,043 |

Wall was 53,699–55,090 s per chain against v1.1's 24,571 s, but **that is
contention and not the model**: three runs shared twelve cores, load average 23.
The gradient counts above are the cost that belongs to the model, and they agree
to 1.3%.

### What it measured

α rises, and nothing else moves. Shifts in units of the pooled posterior sd:

| | v1.1 | this run | shift |
|---|---|---|---|
| α_q | 1.665 ± 0.668 | **2.198 ± 0.725** | **+0.77σ** |
| α_ψ | 0.910 ± 0.306 | **1.047 ± 0.366** | **+0.41σ** |
| κ₀ | 52.710 ± 5.384 | 52.676 ± 5.540 | −0.01σ |
| b₀ | −7.768 ± 0.142 | −7.767 ± 0.133 | +0.01σ |
| σ_g | 0.0469 ± 0.0014 | 0.0469 ± 0.0014 | −0.01σ |
| σ_r | 0.0679 ± 0.0014 | 0.0679 ± 0.0015 | −0.01σ |
| b₁…b₇ | — | — | all within 0.16σ |
| d₁…d₇ | — | — | all within 0.06σ |

The box never binds: the largest draw is α_q = 5.00 and α_ψ = 3.12 against a
ceiling of 8.5, about ten posterior sd above either.

Read the sign carefully. `exponential(1)` on `alpha_m` decays with `alpha_m`,
so it pulls α toward its ½ floor — toward *rougher* q₀ and Ψ₀. The data prefer
smoother ones. The prior was not a tail bound; it was a preference, and it acted.

### What it does not establish

- **It starts from v1.1's solution.** `--init-from` takes the best-`lp__` draw,
  so this shows the solution *holds* without the prior, not that it is *found*
  from a cold, SALT2-placed start. A cold run is the stronger test and has not
  been done.
- **ESS is ~20% worse**, consistently across every b coefficient, at equal
  gradient count. The direction is uniform enough that it is unlikely to be
  noise: α's posterior is wider, and α sets the b prior widths. Reported as a
  cost, not explained away.
- Everything in-sample, as ever. `src/dgsn/eval/` is still empty.

## stage3-k88-n255-warm — the sample widened to 255, with a transferred metric

`runs/stage3-k88-n255-warm`, finished 2026-11-12.

Answers whether the sample can be widened: **it can.** `hier_common.stan`, 255
objects, 19027 epochs, `data.json` sha256 `61c7d163d6b5d7eb…`, initialised and
preconditioned from `runs/stage3-k88-n60-floor` with `--init-buffer 15`.

```bash
python scripts/stage3_hier.py --no-trav-mode --k-psi 8 --k-q 8 --n-per-fifth 51 \
  --init-from runs/stage3-k88-n60-floor --metric-from runs/stage3-k88-n60-floor \
  --init-buffer 15 --iter 500 --max-treedepth 12 --save-warmup \
  --out runs/stage3-k88-n255-warm
```

| | this run (255) | v1.1 (60) |
|---|---|---|
| max split R̂ | **1.017** (3117 coords) | 1.014 (776) |
| coordinates > 1.05 | 0 | 0 |
| coordinates > 1.01 | 8 | 60 |
| post-warmup divergences | **0, 0, 0, 0** | 0, 0, 0, 0 |
| treedepth | 9 on every draw | 8 on every draw |
| median post-warmup leapfrog | 511 | 255 |
| step size | 8.49–9.55e-3 | 1.41–1.60e-2 |

One doubling more than v1.1 for 4.25× the objects and 5.17× the epochs. The
metric transfer is what made it affordable: the cold attempt sat pinned at the
treedepth cap, and at matched iteration 11 the warm start ran at a step size
179× larger. Wall 230,195–236,415 s per chain, under contention.

## stage3-flat-k88-n60 — the hierarchy removed and the amplitudes reparameterised

`runs/stage3-flat-k88-n60`, finished 2026-11-12. **Does not clear the bar.**

`stan/hier_flat.stan`, renamed `stan/hier_full.stan` after this run (the run's CSVs
keep the old basename): τ and α dropped entirely, `at = z_a` and `ct = z_c` with
only the gauge-fixing normals left on b and d, *and* `x_p`, `x_psi` moved from
`mu + u` to flat boxed ±20. 390 sampled dimensions.

| | this run | v1.1 | `hier_modes` (stopped) |
|---|---|---|---|
| max split R̂ | **1.077** (8433 coords) | 1.014 | 1.234 on the traversal globals, run stopped before completion |
| coordinates > 1.05 | **49** | 0 | — |
| post-warmup divergences | 6, 7, 4, 2 | 0 | 17–51 |
| treedepth | 7–11, median 11 | 8 | 12, 83–90% at cap |
| median post-warmup leapfrog | 2047 | 255 | 2748–3913 |
| step size | 2.62–3.24e-3 | 1.41–1.60e-2 | — |

Much better than `hier_modes` and still not converged. The residue is `d_dev`
(19 of 60 objects above 1.05, worst 1.077) and `delta_t` (7 of 60); the
traversal globals `a` and `b` sit at 1.069 and 1.070.

**It changed two things at once** — the hierarchy removal and a 120-coordinate
amplitude reparameterisation — so it attributes neither. `stage3-abox-k88-n60`
now partly resolves this from the other side: removing the α prior *alone* costs
nothing geometrically (depth 8, unchanged), so this run's depth-11 geometry is
**not** attributable to the hierarchy removal.

One correction worth keeping. At 67 post-warmup draws `x_p.10` read R̂ 1.400 and
looked like a per-object failure; at 500 draws it reads 1.029. The 67-draw floor,
measured on runs known to converge — max 1.107 on n255, 1.056 on v1.1 — is what
said not to interpret it. Measure the floor first.

## stage3-base-k812-n255 — hier_base at 255 objects, and the first clean converged fit at Kψ = 12

`runs/stage3-base-k812-n255`, finished 2026-11-15 01:20. **Converged.**

`stan/hier_base.stan`: `hier_full` with both departure modes removed and nothing
else changed — no `q₁`, no `Ψ₁`, no `x_p`, no `x_psi`, no gauge redundancy, and
`b` and `d` carrying no prior at all. 255 objects, 19027 epochs, Kq = 8,
Kψ = 12, seed 1, 500 + 500, max_treedepth 12. Started from
`stage3-k88-n255-warm`'s position and adapted metric with `--init-buffer 15`.

Convergence was gated on **global** coordinates only, max split R̂ < 1.05, per-SN
coordinates excluded:

```
GLOBAL      60 coords  max 1.0122  >1.05 0  >1.01 12
  worst: w_coef.8 1.012, d_til.1 1.012, d.1 1.012, w_coef.9 1.012, d_til.2 1.012
PER-SN   41114 coords  max 1.0153  >1.05 0  >1.01 25   (does not gate)
```

The per-SN block would have passed the same bar unaided.

| | this run | stage3-k88-n255-warm (its source) |
|---|---|---|
| orders | (Kq, Kψ) = (8, 12) | (8, 8) |
| max global split R̂ | **1.0122** (60 coords) | — |
| post-warmup divergences | **0, 0, 0, 0** | 0, 0, 0, 0 |
| post-warmup treedepth | 9–10 | 8 |
| median post-warmup leapfrog | 511 | 255 |
| post-warmup step size | 5.86–7.42e-3 | — |
| global ESS | min 266, median 416 of 2000 | — |

Raising Kψ from 8 to 12 at 255 objects costs one doubling of the path length and
nothing else. The (12, 12) failure at sixty objects was therefore not Kψ = 12 as
such.

**Warmup divergences cleared completely.** They ran at 48–59 cumulative and a
steady 2–10 per fifty iterations right through adaptation, and the count after
warmup is zero on every chain. A divergence rate during warmup, with the step
size still being tuned, is not a finding; only the post-warmup count is.

Two readings taken during the run and recorded because they were nearly
misread. Chain 2's step size fell to 8.76e-04 near iteration 50, an order of
magnitude below its siblings, and recovered to 4.99e-03 by iteration 350.
Chain 3 read 1.014e-01 at iteration 452, ten times its siblings; that is the
terminal buffer's step-size reinitialisation against the final metric, and it
settled to 6.46e-03 within hours. Neither was a signal.

The matched-window R̂ check that cleared it mid-run: on the last 100 warmup
draws the global max read 1.108, and on the last 150 it read 1.035. A longer
window giving a *smaller* R̂ is autocorrelation, not a between-chain offset —
an offset persists or sharpens as the within-chain variance is better
estimated. Per-chain block means over 50 iterations reshuffled their ordering
every block, spread/sd 0.42–1.30 with no trend, against a floor of 1.021
measured on the converged (8, 8) n255 run at the same window length.

`⟨Δ⟩ = -0.530 ± 0.139` d here, against `-0.55 ± 0.035` at sixty objects.
`b_0 = -7.622 ± 0.086`, `c_bar = +0.0238 ± 0.0049`,
`σ_b = (0.0557 ± 0.0008, 0.0579 ± 0.0006)`.

## stage3-full-k812-n255 — the departure modes at 255 objects, stopped

`runs/stage3-full-k812-n255`, launched 2026-11-15 01:20 by the gate above,
stopped 2026-11-16 08:53 after 31 h 33 m and 179–195 of 1000 iterations.
**Does not converge; q₁ does not earn its place.**

`stan/hier_full.stan` at 255 objects, 19027 epochs, (Kq, Kψ) = (8, 12),
Ka = 8, Kc = 12, 1568 sampled dimensions. Position and metric from
`stage3-base-k812-n255`, the four blocks `hier_base` does not have — `z_a`,
`z_c`, `x_p`, `x_psi` — supplied by `--metric-fill-from stage3-flat-k88-n60`.

| | this run | stage3-base-k812-n255 |
|---|---|---|
| max global split R̂ | **2.427** (77 coords, last 100 draws) | 1.0122 |
| global coords > 1.05 | **69 of 77** | 0 |
| chain-mean spread / within-sd | **2.4–3.6, ordering stable** | 0.42–1.30, reshuffling |
| divergences, last 50 | **17–34 (34–68%)** | 2–10% in warmup, 0 after |
| treedepth | **0–12, median leapfrog 3718–4095** | 9–10, 511 |
| step size | **5.8e-4 to 1.5e-3** | 5.9–7.4e-3 |
| `lp__` split R̂ | 1.043 | 1.004 |

All of it still warmup, and stopped there deliberately: the divergence rate by
blocks of 25 ran 28–36%, 24–48%, 24–56%, 32–76%, 24–92% — flat to rising over
175 iterations, never decaying — the median leapfrog has been pinned at the
treedepth-12 cap of 4095 since iteration 26, and `lp__` has been flat at
≈ −161520 since iteration 26. Finishing would have taken a further ~8.6 days at
the measured 17.5 gradients/s.

**The traversal mode is what fails, not the turning mode:**

```
b 2.43   a 2.32   z_a 1.88   b_til 1.80 | d_til 1.69  c 1.56  d 1.52  z_c 1.34
```

Everything outside the global functions is fine — `mu_delta` 1.04, `b_0` 1.03,
`σ_b` 1.02, `c_bar` 1.01. This is consistent with what was measured at sixty
objects: `corr(x_p, x_s) = -0.854` across objects, and `rms(x_p q₁) = 0.648`
against `rms(q₀) = 0.642`, so `q₁` and `q₀` contribute equally to the log rate
and are very nearly interchangeable. Four times the objects does not separate
them.

`x_psi` meanwhile drifted from rms 0.907 at the first saved draw to 4.40–4.70,
for a mode measured at sixty objects to be worth 1.8σ_g and 0.7σ_r. A large
amplitude on a mode that barely shows is a poorly identified direction.

**Two things that are not the cause.** The supplied metric was correct: 1568
coordinates, condition number 1.21e+04 — identical to the source's own — with
zero entries at the identity and every block at its adapted scale. And the
start's amplitudes were not stuck at the nesting point: the first saved draw
already has rms `x_p` 0.907, so they left zero on the first transition.

**The transfer path had never been exercised and failed in four places**, all
found by `--check-only` before this run and all fixed first: the lp report
evaluated the density on a dict missing `x_p` and `x_psi`, which meant
`--full --init-from` could not start *from any source*; the metric transfer
raised `KeyError: 'x_p'`; the `z_a` and `z_c` slices of `w_coef` were padded at
1.0 against an adapted scale of 3e-2 to 5e-2, 20× to 150× out, the same
mechanism that pinned the first transfer attempt at the treedepth cap; and
`stage3-flat-k88-n60` was unreadable as a metric source at all because its CSVs
keep the pre-rename `hier_flat` basename. `--check-only` also returned before
the metric block, so the one path that can refuse a launch was the one path the
check never reached; it does now.

## ladder-base-k812-n60 — hier_base at sixty objects under the anchored gauge, converged

`runs/ladder-base-k812-n60`, finished 2026-11-18. **Converged.** Rung 1 of a
three-rung ladder, run to supply a position and an adapted metric to rung 2.

`stan/hier_base.stan` as of `30acb09`, the traversal gauge anchored at the
origin and `Δ` given a Gaussian prior. 60 objects, 3682 epochs, (Kq, Kψ) =
(8, 12), seed 1, 500 + 500, `max_treedepth 12`, `save_warmup`. Here `b` is q₀
(7 coefficients) and `d` is Ψ₀ (11); `a` and `c` do not exist, the forward call
passes `a_zero, b, c_zero, d`, and Eq. (gauge) is vacuous. `w_coef` is
n_b + n_d = 18.

```
GLOBAL      60 coords  max 1.0097  >1.05 0  >1.01 0
  worst: w_coef.13 1.010, d_til.6 1.010, d.6 1.010, w_coef.17 1.009
PER-SN    8084 coords  max 1.0093  >1.05 0  >1.01 0   (does not gate)
```

| | value |
|---|---|
| max global split R̂ | **1.0097**, median 1.0033 |
| post-warmup divergences | **0, 0, 0, 0** |
| post-warmup treedepth | median 9, **0.0% at the cap** |
| median post-warmup leapfrog | 511 |
| post-warmup step size | 5.0–7.6e-3 |
| global ESS | min 361, median 562 of 2000 |
| wall | 33594–48797 s per chain |

**The apparent pathology in early warmup was Stan's schedule, not the model.**
All four chains sat at 4095 leapfrogs and a step size of 1.59e-4 through the
first hundred iterations, which was read at the time as a failing run. At
`num_warmup = 500` the init buffer is 75 and the first adaptation window closes
at 100, so no metric exists before iteration 101; the sampler was using what it
was handed. The first update took the run to 1023 leapfrogs at 4.88e-3 — half
the path length of the Kψ = 8 control — and it fell to 511 by the end.

`mu_delta = -2.8867 ± 0.0894` is **pressed against its `<lower=-3>` box**
(`hier_base.stan:268`): the minimum draw is exactly -3.0000 and 5.7% of draws
lie within 0.01 of the wall. The number is a bound, not a measurement, and it
sits oddly against the `-0.55 ± 0.035` d on record for `⟨Δ⟩`. The hypothesis —
untested — is that anchoring the gauge at the origin moved where `s = 0` sits.
`b_0 = -8.9447 ± 0.2590`, `c_bar = 0.0404 ± 0.0120`,
`σ_b = (0.0472 ± 0.0014, 0.0622 ± 0.0014)`, `κ₀ = -5.71 ± 40.86`.
`corr(c_bar, κ₀) = -0.722`.

The worst object by −2 lp per epoch, ZTF18aasdted (z 0.0181, 222 epochs, 291.4),
under-predicts the r decline from +15 to +40 d systematically. That is model
error, not sampling error, and it is the kind of departure `Ψ₁` exists to absorb
and `hier_base` cannot.

## ladder-full-k812-n120 — the departure modes at 120 objects, run to completion, failed

`runs/ladder-full-k812-n120`, launched 2026-11-18 05:36, finished 2026-11-23.
**Does not converge in 1000 iterations.** Rung 2. Run to completion deliberately
rather than stopped, because `stage3-full-k812-n255` was stopped early and the
question of whether it would have converged could not afterwards be answered.

`stan/hier_full.stan` at 120 objects, 7915 epochs, (Kq, Kψ) = (8, 12), seed 1,
500 + 500, `max_treedepth 12`. Position and metric from `ladder-base-k812-n60`,
with `--metric-fill-from runs/stage3-gauss-k88-n60` supplying only the blocks
rung 1 does not have at all. Of 758 metric coordinates, 500 came from rung 1 and
258 from the fill (`z_a` 7, `z_c` 11, `mu_x_p` 1, `x_p_dev` 119, `mu_x_psi` 1,
`x_psi_dev` 119); none was left at the identity. `d_til` came 11/11 from rung 1
against the fill's own 7/11, which is what running rung 1 at Kψ = 12 bought.
Supplied metric condition number 5.55e+04.

```
GLOBAL     139 coords  max 1.1772  median 1.0504  >1.05 74  >1.01 119
  worst: c_rel.8 1.177, c.8 1.177, d.8 1.161, c_rel.11 1.147, c.11 1.147
PER-SN   17990 coords  max 2.9604  >1.05 215  (does not gate)
  worst: s_epoch.2250 2.960, x_psi_rel.26 2.788, x_psi_dev.26 2.683
```

| | rung 2 | rung 1 |
|---|---|---|
| max global split R̂ | **1.1772** | 1.0097 |
| post-warmup divergences | 1, 1, 1, 3 of 2000 (**0.3%**) | 0, 0, 0, 0 |
| post-warmup treedepth | median 12, **99.7% at the cap** | median 9, 0.0% |
| median post-warmup leapfrog | 4095 | 511 |
| post-warmup step size | ~1.0–1.2e-3 | 5.0–7.6e-3 |
| global ESS | min 77, median 206 of 2000 | min 361, median 562 |
| wall | 423500–427930 s (4 d 22 h) | 33594–48797 s |

**It samples validly and still fails.** Six divergences in 2000 draws is well
inside the bar; the failure is not a cusp the sampler falls off. What never
cleared is the treedepth cap: 99.7% of transitions truncate at 4095 leapfrogs
without completing a U-turn, unchanged from iteration 26 onward through five
days of adaptation. The seeded metric did not condition the enlarged posterior —
where rung 1's step size rose thirtyfold at its first metric update, rung 2's
*fell*, from 2.22e-3 at block 76–100 to 1.24e-3 at 151–175, and recovered only
to ~1.34e-3.

**The failure is one chain, and it is stable.** Chain 3 held an `lp__` deficit
of 7–9 units for all 500 sampling draws without once rejoining, and is displaced
on every global: `κ₀` 190 against 210–212, `mu_x_psi` -2.78 against -2.96 to
-3.02, `b_0` -14.67 against -14.40 to -14.51. Split in half, its two halves
agree with each other and not with the others.

```
all 4 chains   max 1.1772  median 1.0504  >1.05 74
chains 1,2,4   max 1.0674  median 1.0263  >1.05 23
chains 1,2,3   max 1.1906                 >1.05 74
chains 2,3,4   max 1.1989                 >1.05 72
```

R̂ did not fall as the run lengthened — 1.1804 at 110 draws, 1.2064 at 149,
1.2118 at 329, 1.1772 at 500 — which is a between-chain offset and not a slow
direction still equilibrating. **Dropping chain 3 does not rescue it**: 23 global
coordinates remain above 1.05, all in the `c`/`d` blocks, so the major mode's own
Ψ coefficients are under-mixed independently of the minor mode.

**No individual supernova is responsible.** Decomposing chain 3's `lp__` deficit
over objects: 68 fit worse and 52 fit better, gross movement `Σ|Δll| = 44.71`
against a net of `-9.78`, so only 22% survives cancellation, and the mean
per-object penalty is `-0.08 ± 0.05`. Per-object parameters are barely displaced
at all — median |z| 0.17–0.35 against the spread of chains 1, 2, 4, with one
coordinate of 720 beyond 2σ. The difference lives in the global functions and
each object pays a little. The largest single mover, ZTF19abbvzgr at -3.83
(z = -6.5), is 39% of a residual and not a cause.

**The box is no longer inert, and this run is not sampling the unsplit model.**
Splitting `x_p` into `mu_x_p + x_p_dev` replaced one `-20 < x_p < 20` box with
two bounds whose sum can leave it. It now does: `max |x_p| = 25.974`, with 375
of 240000 draw-object pairs outside ±20 across 13 objects — object 14 is outside
10.1% of the time, object 71 3.5%, object 26 2.5%. `mu_x_p` ranges
[5.705, 7.683] and `x_p_dev` [-9.998, 18.937], each inside its own bound.
`x_psi` is unaffected (max 10.53, no excursions). `model-definition.tex` does
not say which bound is meant; until it does, comparisons against pre-split runs
are not like-for-like.

Posterior under chains 1, 2, 4 only (1500 draws), recorded so the run is not a
total loss, and **not to be quoted as a result** — the run failed its gate:
`mu_x_p` 6.697 [6.405, 7.033], `mu_x_psi` -3.055 [-3.340, -2.729],
`c_bar` 0.0323 [0.0280, 0.0366], `b_0` -14.454 [-14.836, -14.079],
`mu_delta` **0.1978 [0.0970, 0.3111]**, `κ₀` 213.7 [175.4, 258.2],
`σ_b` (0.0377, 0.0474). Adding the departure modes moved `mu_delta` off the
`<lower=-3>` wall rung 1 was pressed against, into the interior.

Left open: whether the minor mode is a gauge image of the major one (`flip_q`
and `flip_psi` are in the output and were not examined); whether Kψ = 12 is
simply too many turning coefficients at 120 objects, rung 1 having converged at
the same Kψ without departure modes; and `s_epoch.2250–2253` at R̂ 2.96 with
object 26's `x_psi` at 2.79, the per-object failures, unexplained.

## 2026-11-23 — why ladder-full-k812-n120 is expensive: four fixes tested and refuted

Five short probes and a set of measurements on `ladder-full-k812-n120`'s posterior,
all run from its own last draws with adaptation off and the step size fixed at the
value it adapted to, 1.190520e-03. Probe output is under `runs/white-probe-dense`,
`runs/regauge-probe`, `runs/kappa-probe`, `runs/depth14-probe` and
`runs/step-scan-x{1,2,4,8}`. **Four candidate fixes were predicted from the posterior
covariance to help by 4x to 1370x. None moved the sampler at all.** That is the
result; what follows is why.

### The target was wrong

`max_treedepth` raised from 12 to 14, everything else identical:

```
max_depth = 14, 14 draws:  treedepth histogram {12: 14}
  reached 13 or 14: 0        leapfrog 4095 (one 8191)
  accept_stat median 0.8832
```

Given two extra doublings the sampler does not use them. **4095 leapfrogs is where
the NUTS U-turn criterion is actually satisfied, not a truncation.** The "99.7% at
the cap" that the ladder-full entry reports, and that this day's work was aimed at
breaking, was never a cap being hit. Every conclusion below that reads "did not
come off the cap" should be read as "did not change a trajectory length that was
already correct".

The step size is the binding constraint, and it is maximal:

```
  arm   stepsize    draws  med treedepth  med leapfrog   div%  med accept
   x2  2.381e-03       30              2             5  100.0      0.0537
   x4  4.762e-03       60              1             3  100.0      0.0000
   x8  9.524e-03       60              0             1  100.0      0.0000
```

Doubling it makes **every** transition diverge. The median `accept_stat` of 0.883
is not headroom: the acceptance distribution is sharply bimodal and the rare
catastrophic transitions set the limit. Both ends are tight, so 4095 gradients per
draw is the honest price of this posterior.

### The four fixes, and the single reason they failed

| probe | what it changed | predicted | measured |
|---|---|---|---|
| `white-probe-dense` | dense metric on the 36 `w_coef` coords, from the posterior covariance | 4.29x | 16 draws, **100% at depth 12**, 0 div |
| `regauge-probe` | block-dense metric encoding `x_s' = x_s + 0.4085 x_p_dev` | ~50x | 40 draws, **95.0%** (38 at 12, one 11, one 10), 2 div |
| `kappa-probe` | `stan/hier_kappa.stan`, the same shear applied **exactly** in Stan | ~1370x on the pairs | 16 draws, **100% at depth 12**, 0 div |
| Kψ truncation | coefficients deleted (submatrix of the measured Hessian) | — | Kψ = 10 gives **1.01x** |

`hier_kappa.stan` is `hier_full` with `x_s = r_s - kappa * x_p_dev`, a unit-diagonal
triangular map whose Jacobian is constant. It reproduces `hier_full`'s density
exactly — 0.00e+00 at a common point, 2e-8 to 9e-7 across all four chains after
re-centring `r_s` — so it is a change of coordinates and nothing else. It is the
cleanest of the four tests and the most negative: the approximate metric version
managed two off-cap draws in forty, the exact version none in sixteen.

**The reason is that the posterior covariance does not describe the local curvature.**
Measuring `Sigma @ H` over the `w_coef` block at four real draws, where a Gaussian
posterior would give the identity:

```
                  draw     eig min     eig max    median
         chain 1, last  -9.100e-01   3.602e+03     4.631
         chain 2, last  -6.475e+00   3.597e+03     6.110
         chain 4, last  -1.896e+00   4.578e+03    10.888
     chain 1, draw 250  -6.103e-01   1.845e+03     7.791
```

Three to four orders of magnitude, and **different from draw to draw** — the median
runs 4.6 to 10.9. A metric or a linear reparameterisation can only encode a constant
quadratic form, and this curvature is neither constant nor matched by the covariance.
That is one reason for four failures, not four reasons.

The negative eigenvalues are *not* evidence of non-log-concavity; see the gauge
section below, where a direct test overrides them.

### Where the stiffness is, and that it cannot be truncated away

Power iteration on the diagonally-preconditioned Hessian of `w_coef`:

```
  lambda_max = 6.347e5 / 9.314e5 / 1.570e6  (three draws)  -> eps_max 2.07e-03
  largest axis-aligned lambda 2.126e5       -> eps_max 4.34e-03
  off-axis amplification 2.99x
  stiffest direction: 70.4% d_til, 18.5% z_c, 10.8% b_til, 0.2% z_a
    led by d_til.1 (+0.554), d_til.5 (-0.520), z_c.5 (+0.264), z_c.1 (-0.264)
```

So the curvature is off-axis, which a diagonal metric cannot rotate to, and it lives
in the **turning** block. Truncating the basis does not remove it:

```
  Kpsi       2       4       5       6       8      10      12
  lmax  4.38e5  5.02e5  5.19e5  8.49e5  9.06e5  9.21e5  9.31e5
```

Kψ = 10 buys 1.01x and Kψ = 8 buys 1.03x. Everything from 12 down to 6 lies within
10%; the only step is between 6 and 5. Truncating Ψ₁ alone (`Kc`) is weaker still —
`Kc = 8` gives 1.02x, `Kc = 2` gives 1.39x — because the stiff direction's largest
`z_c` components are `z_c.1` and `z_c.5`, which `Kc = 8` keeps. **The curvature is
carried by turning modes 1 to 4**, which are the model's substance.

By Cauchy interlacing this is one-directional: the restricted Hessian is a principal
submatrix of the unrestricted one, so **adding** coefficients can only raise
`lambda_max`. The ladder above is monotone, as it must be. No basis change is a
route to a larger step size.

Identifiability is a separate axis and is untouched by this. Kψ = 12 supports about
three or four usable turning directions — participation ratio 1.48 over the 22
`c`,`d` coefficients, correlations to 0.989, `c.9` decoupled at |r| < 0.45 — so a
smaller Kψ may still help R̂ while doing nothing for cost per draw. The two symptoms
of the rung 2 failure are not one symptom.

### The gauge of psi is sound; what is unfixed is a sign

Prompted by the above, the turning gauge was audited three ways — the note alone,
the Stan code alone, and a finite-difference SVD of the predicted-flux Jacobian.

**The null space of the flux Jacobian is exactly four-dimensional**, with a six-order
gap (last genuine singular value 4.5e-2, first null 1.0e-7), and the dimension does
not grow with object count (4 objects / 52 parameters and 8 / 76 both give 4). All
four are Eq. (gauge)'s own directions. Checked directly on `ladder-full-k812-n120`,
each carries exactly its prior and no likelihood dependence at all:

```
direction                      t    actual d lp  prior predicts    excess
z_a -> (1+t) z_a           0.050      -0.484603       -0.484603  -0.000000
z_c -> (1+t) z_c           0.050      -0.608732       -0.608732   0.000000
b_til -> b_til + t a       0.050      -0.014485       -0.014485  -0.000000
d_til -> d_til + t c       0.050       0.083108        0.083108   0.000000
```

This also disposes of the negative Hessian eigenvalues: against `lambda_max` 3.18e6
they are relative 1e-6 effects in a finite-difference estimate, and the exact test
above overrides them. **Non-log-concavity is not a finding.**

**What is unfixed is discrete.** `(c, x_psi) -> (-c, -x_psi)`, and the traversal
twin, leave `lp__` unchanged to 0.00e+00 on all four chains (1.46e-11 for the
traversal, round-off). `c' Gs c = 1` fixes the magnitude, not the sign, and every
prior term is even. Four mirror modes. All four chains of `ladder-full-k812-n120`
sit in the same branch — `flip_psi = 1`, `flip_q = 0`, `x_psi_bar` -2.33 to -3.68 —
so this is **not** the R̂ 1.1772 failure. **The live hazard is that `w_coef` is never
relabelled while `c_rel`, `x_psi_rel` and friends are, and `w_coef` is exactly what
`--metric-from` transfers.** A metric carried from a source run in the opposite
branch would arrive sign-flipped in its `z_a` and `z_c` blocks, and nothing in
`scripts/stage3_hier.py` checks. No run on record has tripped it.

### The near-degeneracy, in closed form

With `s_n(p) = int_0^{v(p)} exp(x_s_n + qtilde_n) delta_p cosh w dw` and
`qtilde_n = (b + x_p_n a).(P - P(0))` the anchored traversal function, perturbing
the per-object rate by `eps` and the global coefficients by `db` gives

```
  delta s_n(p) = s_n(p) [ eps + < db.(P - P(0)) >_{n,p} ]
```

with the average taken along the traversal under `ds`. Both terms multiply the same
function of `p`, so the cancellation is exact for every epoch **iff
`db.(P - P(0))` is constant along the traversal**. It cannot be exactly constant,
every anchored basis function vanishing at the anchor; the residual is how badly the
anchored span fails to contain a constant under the arclength measure:

```
  db = -eps G^-1 m,   residual 1 - m' G^-1 m = 0.036
    m_k = <P_k - P_k(0), 1>,  G_jk = <P_j - P_j(0), P_k - P_k(0)>, both at the epochs
```

**A per-object rate shift is 96.4% absorbable by the global traversal function.**
Variance inflation 1/(1 - R²) = 27.8, about 5.3x in length — the largest single
near-degeneracy found, and far short of the ~1.6e7 effective condition number the
step size implies. One contribution, not the explanation.

Two things follow. The compensation runs through the **shared** coefficients `b`,
not through any per-object parameter, which is why the κ shear — `x_s` against
`x_p_dev`, a per-object pairing — could not reach it. And the turning basis imitates
a constant equally well, R² = 0.966, yet produces no degeneracy at all, because a
constant in `psi` is a rigid rotation and `(m_peak, colr)` span only translations.
Identical geometry, opposite consequence, decided by whether a compensating
parameter exists.

An SVD-based estimate of the same quantity at 4 and 8 objects gave 0.6% to 1.1%
irreducible rather than 3.6%. The analytic form at the full 120 is the one to use:
with 7 traversal coefficients against 4 objects the shared `b` can imitate nearly
anything, and the small-sample figure is an upper bound on absorbability.

### Smaller findings, each verified

**The gauge measure is not the data's.** `cond(G_gauge^-1/2 G_data G_gauge^-1/2)`,
where 1 means the measures agree: turning 106.92 here and 135.72 on
`ladder-base-k812-n60`; traversal 17.40 and 108.80. The direction the data constrain
least overlaps the widest posterior direction at |cos| = 0.846. But **rung 1 has the
larger mismatch and converged cleanly**, so this is a real defect that is not the
cause of rung 2's failure. Re-orthonormalising under the data measure improves
`cond(cov d)` 7.9x here and only 1.3x on rung 1, and barely touches the joint
`[c,d]` block, 4.60e5 -> 2.52e5.

**Psi_0 and Psi_1 stay nearly orthogonal where the data are.** 90.00 degrees under
the gauge measure by construction; **95.95 +- 1.49 degrees at the epochs**, with
98.9% of Ψ₁'s norm orthogonal to Ψ₀. The 0.989 correlations among `c` and `d` are
induced by the gauge projection, not by the functions resembling each other — and
they are correlations of *derived* quantities. The sampled coordinates read median
|r| 0.468 for `z_c`,`d_til` and 0.075 for `z_a`,`b_til`.

**`Psi_0(0) = Psi_1(0) = 0` are restrictions, not gauge conditions.** The turning
pair has two freedoms, not four, because it carries one per-object amplitude where
the traversal carries two; a constant in Ψ₁ is a per-object rotation and nothing
absorbs it. Eq. (gauge)'s two conditions already close the count, so the anchors
remove capacity. `Psi_1(0) = 0` asserts that the g-maximum sits at the same
arclength origin for every supernova — a modelling assumption that
`model-definition.tex` carries as a trailing clause of Eq. (curvlin) and never
counts. Lifting it cannot loosen the Hessian (interlacing again).

**The note's traversal gauge is stale in three places.** Line 232 says the anchored
modes carry `G = I + (v_max - v_min) P(0)'P(0)` "rather than the identity"; lines
299-305, 709 and 724-743 still read `||a||^2 = 1` Euclidean. The code sides with
line 232. Measured: `a' Gv a = 1.00000000 +- 1.1e-10` but `||a||^2 = 0.26542`, so
line 742's "unit Jacobian, `a` being a unit vector" is false. The missing term,
`log||Gv a||`, varies by 0.027 nats across the whole posterior (sd 0.0045) against
`lp__` spread 23 — a correctness defect with no numerical consequence. Related:
`hier_full.stan:391` puts the prior on `dot_product(b_til, a)` while the projection
at `:326` removes `b_til' Gv a`. The direction is still properly constrained.

**`kappa0` names two different quantities.** `forward.stan:44` and
`single_sn.stan:57` use `(d + x_psi * c)`; all eleven `hier_*` programs use `d`
alone. Here that is 217.744 against 209.250 at the population mean — 4% against a
posterior sd of 42.7, so the `kappa0 = 213.7 [175.4, 258.2]` in the
`ladder-full-k812-n120` entry stands. Cross-program comparisons of `kappa0` do not.

**The clamp is not biting.** `frac_clamped` 0.01%, `frac_tapered` 0.00%, nine epochs
of 7915 outside `[smin, smax]`, five objects with any clamping and none above 1%.
The saturated-clamp flat direction is real in principle and absent here.

### What this leaves

The obstruction is the model's own geometry. Nothing that encodes a constant
quadratic form — no metric, dense or diagonal, and no linear reparameterisation —
can address a curvature that varies by a factor of several between typical draws.
What could: `adapt_delta` raised so adaptation targets the curvature it meets;
Riemannian HMC, which Stan does not offer; or accepting 4095 gradients per draw as
the price and budgeting for it. A Kψ ladder remains worth running for
identifiability and for the out-of-sample question `model-definition.tex` actually
asks, but not as a sampler fix.

Untested and recorded: for objects with large `|x_psi|`, `psi` winds through
`+3pi/2` and `cos psi = 0` has a second solution, so a second approximate anchor may
exist and with it a discrete near-degeneracy in `(delta_t, x_s, d)`. Flagged against
the two modes in `tau_psi` on record from 2026-10-27.

## qbar-gfix-k812-n60 — the mean-anchor gauge at sixty objects; chain 1 lost in the terminal buffer, and the other three failed the gate

`stan/hier_rot`, four chains, 500 warmup + 500 sampling, `adapt delta=0.8`,
`max_depth=12`, seed 1, sixty objects, `Kq = 8`, `Kpsi = 12`, `qbar_on = 1`. The
run carries two fixes committed on `comoving-frame`: Eq. (gauge)'s traversal pair
anchored at the measure's mean rather than at `v = 0` (`634c4c6`), and the
gauge-prior Jacobian `+log||Gvq a||` declared in the inner product `a` is
normalised in (`06cef5f`).

Chain 1 finished in 107604 s (72639 warmup, 34966 sampling). Chains 2, 3, 4 ran
to 855/855/840 of 1000 at 44.1 h with 0.13/0.11/0.10 divergence over the whole
run, zero divergences after about draw 620, every draw at the 4095 cap, steps
frozen at 8.288e-4, 6.334e-4, 8.876e-4.

### Chain 1 failed numerically, not by sitting in a second mode

| draws | step | leapfrog | cap(12) | divergent |
|---|---|---|---|---|
| 401-500 | 1.337e-3 | 4070 | 0.47 | 0.48 |
| 501-600 | 1.044e-3 | 1526 | 0.13 | 0.87 |
| 701-800 | 1.044e-3 | 1248 | 0.09 | 0.91 |
| 901-1000 | 1.044e-3 | 980 | 0.01 | 0.99 |

93% of its 500 sampling draws are divergent. The falling leapfrog count is not
efficiency: trajectories terminate on divergence rather than at a U-turn. The
chain contributes nothing and the run delivers three chains, not four.

**Dual averaging hit its target and the target is the wrong thing to control
here.** Mean `accept_stat__` by window, chain 1: 0.724, 0.794, 0.766, 0.791,
0.789, 0.785; chain 2: 0.730, 0.760, 0.766, 0.778, 0.789, 0.770. Every window of
every chain lands on 0.8. The tenth percentile over the same windows of chain 1
is 0.076, 0.543, 0.031, 0.262, 0.130, 0.232. A mean of 0.79 with a tenth
percentile of 0.03: most draws accept at ~0.95, 15-25% accept at ~0.03 and are
recorded as divergences. A scheme that matches the mean cannot see that tail.

**The threshold is a cliff, bracketed to 17%.** Frozen step and sampling-phase
divergence: c3 6.334e-4 → 0.00, c2 8.288e-4 → 0.00, c4 8.876e-4 → 0.00, c1
1.044e-3 → 0.93. Leapfrog above `eps sqrt(lambda_max) ~ 2` is unstable, not
merely inaccurate, so there is no intermediate regime to land in.

**The metric is exonerated.** Geometric means of the four adapted diagonal
inverse metrics: 8.9105e-3, 9.5715e-3, 1.0096e-2, 8.7834e-3 — within 15%.
Condition numbers 2.860e5, 4.207e5, 3.553e5, 2.812e5. Chain 1's per-coordinate
ratio against the geometric mean of the other three has median 0.967, p5 0.647,
p95 1.329. Same model, same metric, step differing by 18-65%, opposite outcomes.

**The break is at draw 451, when the metric freezes, not at 501.** Chain 1 goes
from div 0.14 / 4095 leapfrogs over 251-450 to 0.78 / 1320 over 451-500; chain 2
goes 0.18 → 0.24 with leapfrogs unchanged. Both chains' steps rose ~30% during the
50-iteration terminal buffer; chain 1 entered it 40% higher and came out above the
cliff. The run is decided by 50 dual-averaging updates on a bimodal signal.

**`accept_stat__` is worthless after the freeze.** Chain 1's sampling-phase mean
is 0.829-0.927 with tenth percentile 0.478-0.814 while 87-99% divergent: once the
divergent subtree is discarded, what remains is short, local and accepts well.
Read `divergent__` and `n_leapfrog__`.

### The three survivors, and the chain-3 offset narrowed rather than closed

Posterior means over the last 100 draws available at 44.1 h (sampling draws
~128-227):

| | kappa0 | mu_x_psi | mu_delta | c_bar |
|---|---|---|---|---|
| c2 | 287.460 +- 38.579 | -3.621 +- 0.225 | 0.785 +- 0.239 | 0.080 |
| c3 | 234.876 +- 40.131 | -3.471 +- 0.314 | 0.529 +- 0.139 | 0.075 |
| c4 | 291.593 +- 37.780 | -3.485 +- 0.260 | 0.785 +- 0.224 | 0.081 |

`mu_x_psi` and `c_bar` agree. `kappa0` and `mu_delta` do not: chain 3 sits 1.4 and
1.3 within-chain sd low, in the same direction as the `ladder-full-k812-n120`
split. **Correcting an earlier reading in this session**: at 88 and at ~650 draws
the displacement looked closed; with 100 more draws it is narrowed, not closed.
The mean-anchor gauge did not remove it.

### Finished 2026-11-26, and it failed

193843 s per chain, 75519 warmup and 118324 sampling. `stansummary` over chains
2, 3 and 4 — 1500 post-warmup draws, chain 1 excluded as unusable:

**Max split R-hat 1.6811** (`x_psi_dev[38]`, with `x_psi[14]` at 1.6671), **441
parameters above 1.1**, 1105 above 1.05, 3528 above 1.01. The per-object
`x_psi` are the worst; among the globals,

| | mean | sd | split R-hat | ESS bulk |
|---|---|---|---|---|
| `mu_delta` | 0.78497 | 0.23899 | **1.1908** | **11.0** |
| `kappa0` | 276.47 | 44.931 | **1.1263** | **16.3** |
| `c_bar` | 0.080416 | 0.0075344 | 1.0639 | 32.0 |
| `lp__` | -31397 | 16.753 | 1.0427 | 213.5 |
| `mu_x_psi` | -3.5395 | 0.24526 | 1.0189 | 183.7 |
| `mu_x_p` | 2.9724 | 0.21039 | 1.0123 | 98.4 |
| `b_0` | -8.2768 | 0.10981 | 1.0219 | 121.7 |
| `sigma_b[1]`, `[2]` | 0.033663, 0.044491 | 0.0011757, 0.0011378 | 1.0015 | 859, 1022 |

ESS of 11 for `mu_delta` and 16 for `kappa0` out of 1500 draws is the measurement
that matters: the posterior is not being explored, and the chain-3 displacement
tracked through this run is that failure showing up as a between-chain offset.
Per-chain means over the full 500 sampling draws, with the between-chain spread
of means in units of the mean within-chain sd:

| | c2 | c3 | c4 | spread / sd |
|---|---|---|---|---|
| `kappa0` | 285.94 +- 39.33 | **249.92** +- 42.53 | 293.56 +- 40.24 | 1.07 |
| `mu_delta` | 0.8973 +- 0.2073 | **0.6316** +- 0.2103 | 0.8260 +- 0.2156 | 1.26 |
| `mu_x_psi` | -3.5885 | -3.4949 | -3.5350 | 0.39 |
| `c_bar` | 0.0821 | 0.0776 | 0.0815 | 0.62 |
| `b_0` | -8.2699 | -8.2969 | -8.2637 | 0.31 |

Chain 3 is low on both of the two that fail, as it was at every checkpoint. Only
`sigma_b` is converged.

**So the mean-anchor gauge and the gauge-prior Jacobian did not deliver chain
agreement.** That was the stated objective of this run and it is not met. No
posterior from it is a result. It joins `ladder-full-k812-n120` as a run whose
numbers are recorded for comparison and not for quotation, and for the same
reason: two or three chains that never mix in `mu_delta` and `kappa0`.

## 2026-11-25 — the gauge's inner product is badly conditioned, and what whitening it is worth

### Gse, not Gvq, is the defect

Both gauge Gram matrices read out of `stan/frame_map` (diagnostics added this
date, which also emit the Jacobian split below):

| | condition number | worst off-diagonal, correlation form |
|---|---|---|
| `Gvq`, traversal | 1.2319 | 0.0932 |
| `Gse`, turning | **8.4416e3** | **0.9693**, components 1 and 3 |

`Gvq` is essentially the identity; nothing to fix on the traversal side. `Gse` has
diagonal spanning 11.0 to 0.608, eigenvalues 0.001607 to 13.57, and its first and
third basis functions are 97% collinear under it.

The cause is a mismatch of inner products, not a bug. `dgsn_functions.stan:71`
builds `T = inv(R)'` from the **plain Lebesgue Gram** on `[ulo, uhi]`, so
`turning_row` is orthonormal under that. Eq. (gauge) uses `turning_gram_ext` — the
Gram of `[1, P~T]` in **arclength measure** `delta cosh(u)` over the extended span,
with a constant prepended. Different measure, different interval, one extra
component. The basis is orthonormal under the wrong one of the two, and the 11.0
diagonal entry is simply the total arclength.

This matters because the stiff direction lives there: the top eigenvector of the
diagonally preconditioned 38x38 `w_coef` Hessian puts 87-89% of its energy in the
`Psi_3` subspace, with `cos(c, d) = -0.999` to `-1.000`.

### Whitening against Gse: a reparameterisation, verified

`stan/rot_white.stan` is `stan/rot_frame.stan` with one line changed — the sampled
coordinate becomes `c'' = L' c` with `Gse = L L'`, and `z_c = L^-T c''` is the same
coefficient the old program fed to `Gse`, under the same `z_c ~ std_normal()`.
A linear map owes no offset, so the test is sharp: **lp must be identical**.

| draw | lp difference | g_white - L^-1 g_frame on z_c | other 24 components |
|---|---|---|---|
| draw1 | 0.000e+00 | 1.64e-9 (vs \|g\| ~ 2.3e3) | 5.8e-10 |
| c3 | -7.28e-12, one ulp | 1.65e-9 | 6.0e-10 |
| c2w | +7.28e-12 | 5.99e-10 | 1.2e-10 |

The residual on the shared components is the round trip `L^-T(L' z_c)` through a
cond-8442 matrix: 1e-16 x 8442 ~ 1e-12 relative.

Equivalently and at no cost in tape, the map folds into `R`, which the program
already applies as `raw = R * w_coef`: `R` block-diagonal with `L^-T` in the `z_c`
block (rows/cols 14-25), identity elsewhere, `det R = 3.1496e3`,
`cond R = 91.88 = sqrt(8442)`. `rot_frame` under that `R` and `rot_white` under
`R = I` agree in lp to 0, 0, one ulp, 0 at the four dispersed inits and in every
gradient component to 1.01e-10 — 1.11e-9. They also reproduce each other's sampler
trajectories exactly through the first 8 draws.

Realised geometry matches the predicted conjugation to four or five figures and is
stable across `FDH` = 1e-4 and 3e-4:

| | lmax | rank-6 | rank-10 | sqrt(lmax/r10) |
|---|---|---|---|---|
| draw1 `rot_frame` | 10.076 | 2.766e-3 | 1.322e-2 | 27.6 |
| draw1 `rot_white`, both h | 9.642 | 9.559e-3 | 2.625e-2 | 19.2 |
| c3 `rot_frame` | 10.177 | 2.062e-3 | 1.258e-2 | 28.4 |
| c3 `rot_white` | 9.526 | 8.856e-3 | 2.327e-2 | 20.2 |
| c2w `rot_frame` | 10.228 | 1.417e-3 | 9.647e-3 | 32.6 |
| c2w `rot_white` | 9.997 | 5.827e-3 | 2.364e-2 | 20.6 |

### Sixteen posterior draws: the excursions in lambda_max are coordinate artefacts

Draws 500, 515, ... 725 of `qbar-gfix` chain 2's sampling phase — the chain with
zero divergences — mapped through `frame_map` and then `L'`:

| | `rot_frame` | `rot_white` |
|---|---|---|
| lmax mean | 10.587 | 9.740 |
| lmax sd | 0.782 | **0.266** |
| lmax min / max | 9.902 / **12.656** | 9.281 / **10.210** |
| coefficient of variation | 7.4% | **2.7%** |

The sd falls 2.9x, and it falls by removing the excursions: draws 575, 635, 680
read 12.656, 11.974, 11.599 under `rot_frame` and 10.100, 9.694, 9.375 under
`rot_white`, mid-distribution. The implied step cap `2/sqrt(lmax)` has
worst/mean 0.913 under `rot_frame` and 0.976 under `rot_white`, so the safety
margin a single step size must carry to survive the worst visited point falls from
9.5% to 2.4%. Cost proxy gain 1.28x to 1.76x, median 1.57x, geometric mean 1.53x,
positive at all sixteen. Rank-6 lifts 3.5-4.3x.

**This is not the refuted class.** `Gse` is transformed data, constant over the
whole posterior; nothing is fitted to a draw. The fixed Fisher rotation of
2026-11-23 gave sqrt(cond) 1.000 / 240.7 / 907.4 at build / median / lowest-lp
draws because the soft directions rotate with position — measured here at |cos|
0.891, 0.962, 0.963 between the three probe draws, against 0.997-0.999 for the
stiff direction.

### The sampling test has a noise floor of 2x and cannot resolve 1.5x

`runs/white-k812-n60` (`rot_white`, `R = I`) and `runs/whiteR-k812-n60`
(`rot_frame`, folded `R`) are the same model, same seed, same inits, differing
only in last-bit arithmetic. They part company at draws 10, 9, 8, 12 with lp
differing in the seventh figure, and by draw 42:

| chain | `rot_white` lf per clean draw | `whiteR` | ratio |
|---|---|---|---|
| c1 | 4662 (div 0.36) | 4174 (0.29) | 1.12 |
| c2 | 4592 (0.36) | 4749 (0.40) | 0.97 |
| c3 | 4109 (0.26) | 4110 (0.29) | 1.00 |
| c4 | **9870 (0.81)** | **4971 (0.50)** | **1.99** |

Two realisations of one model differ by 2x in cost per usable draw. The effect
sought is 1.53x. **Every warmup-window comparison of parameterisations at four
chains and tens of draws in this ledger is therefore underpowered**, including the
ones recorded above as evidence against the comoving frame. What can resolve 1.5x
is the finished run: ESS per leapfrog in the sampling phase.

`hier_rot`'s apparent uniformity over the same window — 4097, 4097, 4096, 4130 at
div 0.24-0.31 — is not low noise but saturation: all four chains sit at the 4095
cap, so lf per clean draw is 4095/(1-div) and nothing varies. The frame-family
chains are truncated by divergence instead and their statistic moves freely.

Per-gradient cost, for budgeting: `hier_rot` 50.2-50.5 ms/leapfrog, `rot_frame`
~52-54, `rot_white` 58.7-59.9, `whiteR` 58.9-62.1. The whitened programs are ~18%
dearer and folding into `R` changed nothing, so the cause is not the extra tape
node; untested candidate is that the whitened chains visit larger arclength extent
and the forward map's panel count scales with it.

### Six retractions

1. **The Psi_2/Psi_3 rotation does not help; the 26x does not reproduce.**
   `Psi_2 = Psi_0 + Psi_1`, `Psi_3 = Psi_0 - Psi_1`, and `delta d = -delta c` is
   confirmed as the stiff direction (87-89% of the top eigenvector). But rotating
   there takes lmax from 13.301 to 12.915, 14.076 to 13.680, 13.900 to 13.686 —
   1.5 to 2.9% — while lowering the soft end at every rank at all three draws, so
   sqrt(lmax/r10) goes 59.3 to 74.6, 82.7 to 93.1, 91.5 to 93.1: **2 to 26%
   worse**. On the c,d sub-block alone the measured gain is 1.07x, 0.83x, 0.74x.
   The reason: a per-order 2x2 rotation axis-aligns the c-versus-d split, but the
   stiff mode is a combination across the twelve orders within the `Psi_3`
   subspace, and lmax is precisely what a diagonal metric cannot absorb.
2. **The comoving frame's step size is not 3.4-6.4x `hier_rot`'s.** That compared
   mid-warmup to final. At the matched window 76-104 the median steps are
   1.42-1.62e-4 against 1.33-1.51e-4 — the same to within 10% — and the frame's
   divergence is 0.28-0.59 against 0.14-0.21.
3. **The frame's prior does not differ from the projection's "by a constant."**
   `lp(frame) - lp(rot) = 1.837877 + (t_b^2 + t_d^2)/2 - log(||Gvq a|| ||Gse ce||)`,
   verified to full double precision. The `t` part integrates out exactly. The
   remainder is 0.3776, 0.3976, 0.3834 nats at the three probe draws — a prior
   reweighting spanning 1.020, too small to move a number and not zero. The
   comment in `dgsn_functions.stan` was corrected on this date.
4. **The 18% per-gradient overhead is not the in-tape `block()` call.** Folding
   the map into `R`, where a dense 36x36 product already happens, left it at
   58.9-62.1 ms/leapfrog against 58.7-59.9. Cause unidentified.
5. **Chain 3's displacement in `qbar-gfix` narrowed, it did not close.** See above.
6. **The near-null mode count is not a read on unconstrained flexibility.**
   Whitening lifts the rank-6 eigenvalue 3.5-4.3x, so several modes at the frame's
   null floor are artefacts of the cond-8442 Gram. Counting them in the
   unwhitened coordinates and calling the excess "flexibility g and r cannot
   constrain" would have been wrong.

### What this leaves

The free clean gauge is a reparameterisation with no modelling cost, worth a
measured 1.53x in the cost proxy and a 2.9x reduction in the spread of lmax, which
is the quantity dual averaging cannot see and which killed chain 1. Whether that
converts is open and cannot be settled from warmup windows. `runs/whiteR-k812-n60`
is running to answer it on ESS per leapfrog.

Not free and not done: orthonormalising `turning_row` against `Gse` itself, so
that `Gse = I` and the gauge conditions become Euclidean with no Cholesky and no
Householder. That changes the basis, hence the prior that `z_c ~ std_normal()`
states — the implied prior sd on the current coefficients becomes `1/sqrt(lambda)`,
24.9 down to 0.271, a 92x anisotropic reshaping. The conditioning gain and the
prior change are the same operation and cannot be separated: diagonal rescaling of
`Gse` buys exactly zero, 59.3 to 59.3, 82.7 to 82.7, 91.6 to 91.6, because
lmax/lmin of a diagonally preconditioned Hessian is invariant under diagonal
reparameterisation. The underlying defect is that the prior is isotropic in
whatever basis the code uses, so every basis choice is a model choice. Restoring
Eq. (coefprior)'s explicit per-order scale decouples them, and is prerequisite.

Also recorded, from the same measurements: a Chebyshev turning expansion is the
**identical** basis. `turning_row` already orthonormalises, and Cholesky
orthonormalisation in degree order is unique up to sign on a given degree
filtration under a given inner product, so shifted Legendre and shifted Chebyshev
produce the same functions — `max|phi_leg - sign phi_cheb| = 5.1e-14` at
`n = 11`. For the traversal the spans genuinely differ, the constant being
excluded: the relative residual of `T_k` outside `span{P_1..P_n}` is 0.488 at
`k = 2`, 0.095 at 4, 0.041 at 6, 0.022 at 8, 0.014 at 10, so `span{T_k}` is the
zero-Chebyshev-mean polynomials where `span{P_k}` is the zero-Lebesgue-mean ones.
Switching there would move the anchor `634c4c6` deliberately set.

## 2026-11-26 — Eq. (gauge) as a point on a Grassmannian: the screen, the run, and one alternative refuted

### What the reformulation is

The gauge-invariant content of a pair is the affine line `{f_0 + x f_1}`: a
2-plane in the coefficient space, plus the direction of `f_1` within it and the
perpendicular extent of `f_0`. Counting, `2K - 2` invariants against
`Gr(2,K)`'s `2(K-2)` plus an angle plus a length. `stan/rot_grass.stan` samples
those three directly, so both conditions of Eq. (gauge) hold by construction
with no normalisation of a sampled vector, no projection and no frame carried by
a moving partner: 34 coordinates where the projection form needed 36. Prior flat
under the O(n)-invariant measure, which in the chart is
`det(I + X'X)^{-n/2} dX`; theta flat on its fundamental domain, h flat on the
line as b and d already were.

Because the invariant measure is a measure on planes and does not see frames,
**no orientation condition can reach the posterior**. That retires the question
of what to anchor it to: it is fixed intrinsically by the in-plane projection of
the first basis vector and needs no external reference. Measured for interest,
the SALT2 `Psi_1` direction sits 56.3 to 59.3 degrees from the posterior's under
`Gse` (|cos| 0.510, 0.541, 0.552 across the three clean chains of
`qbar-gfix-k812-n60`, per-draw scatter 11 to 13 degrees), so anchoring there
would have placed the frame nowhere near the data's own mode direction. It was
worth 2 percent in conditioning against the intrinsic choice.

### The screen that chose it

Sixteen sampling draws of `qbar-gfix-k812-n60` chain 2 — the chain with zero
divergences — with each draw's Hessian conjugated into the candidate frame and
the prior restated, not inherited:

| frame | dim | lmax (mean +- sd) | rank-10 (med) | proxy (med) | gain |
|---|---|---|---|---|---|
| `rot_frame` baseline | 36 | 10.587 +- 0.782 | 1.086e-2 | 30.4 | — |
| Gse-whitened (`whiteR`) | 36 | 9.740 +- 0.266 | 2.458e-2 | 19.9 | 1.57x |
| turning pair only | 35 | 8.932 +- 0.278 | 4.337e-2 | 14.4 | 2.16x |
| **both pairs** | 34 | 9.096 +- 0.423 | 5.443e-2 | **13.0** | **2.36x** |

The flat invariant prior gives 2.16x where the borrowed `std_normal` gave 2.17x,
so the gain is in the likelihood geometry and not an artefact of the prior. The
traversal half is a wash on its own terms — it buys at the soft end and costs at
the stiff one, `lmax`'s spread rising 0.278 to 0.423 — and that spread is what
dual averaging cannot see. Both are reformulated at the user's direction;
turning-only is the fallback if the chains scatter in step size.

**The Grassmannian form subsumes the whitening.** Parameterising the plane by a
`Gse`-orthonormal frame already absorbs `Gse`, so the whitening adds exactly
nothing on top: identical to four figures in `lmax`, rank-10 and the proxy. The
92x prior-reshaping question that the non-free whitening would have raised is
therefore moot.

### One alternative parameterisation, refuted

The obvious structural alternative removes both of the chart's risks at once:
sample `M` in R^{Kx2} with iid standard normal entries and take the plane to be
its column span, which is exactly uniform on the Grassmannian — no Jacobian term
to get wrong, no chart boundary. Measured on the same sixteen draws it is
**12x worse**: proxy 158.7 against 13.0, `lmax` 13.933 +- 0.960 against
9.096 +- 0.423, rank-10 5.446e-4 against 5.443e-2, and worse at every draw
(0.032 to 0.166x).

Not a bug in the Jacobian: it has rank exactly 22 per pair — 20 for the plane,
plus theta and h — with a clean four-dimensional null space annihilating the four
gl(2) fibre generators to 1e-10.

The mechanism is intrinsic and cannot be tuned away. With `M = sigma M_0`, the
likelihood depends on `M` only through its column span so its curvature in `M`
coordinates scales as `1/sigma^2`, and the prior's precision scales as
`1/sigma^2` too; the ratio, and hence the preconditioned spectrum, is
sigma-independent. The four redundant dimensions dilute the likelihood's
curvature against a prior that is the only thing holding the fibre, and the soft
plane directions pay for it. So: no Jacobian requires redundancy, and redundancy
costs an order of magnitude here. The remaining alternatives — Cayley,
Householder products, the geodesic chart — parameterise the same 20-dimensional
manifold with the same measure and differ from the affine chart only by a smooth
map, so they are reparameterisations of one another and screenable the same way.

**The chart is not the binding constraint.** `||X||` over the sixteen draws is at
most 0.162 for the turning plane and 0.519 for the traversal against a reference
taken from one of them, and 0.72 to 0.80 and 0.10 to 0.56 at the four dispersed
inits. The boundary is far. The free lever, since the measure does not depend on
the chart, is re-centring the reference plane on this run's own posterior once it
produces one.

### What the posterior's shape says

Covariance of the 22 turning coefficients, 1149 pooled sampling draws from the
three clean chains of `qbar-gfix-k812-n60`:

| | top mode | 2 | 4 | modes > 1e-3 | participation ratio |
|---|---|---|---|---|---|
| raw coefficient basis | 75.9% | 93.4% | 98.2% | 7 of 22 | 1.64 |
| `Gs`-orthonormal basis | **94.2%** | 97.0% | 99.6% | 6 of 22 | **1.12** |

To 94 percent the posterior on the turning pair is motion along a single
direction. Its condition number is 5.1e6, so `sqrt(cond)` is 2258: **the turning
block alone demands about 2300 leapfrog steps** with an optimal diagonal metric,
against a cap of 4095. That is where the cost is, and it is a second reason the
`max_depth` cap is the binding constraint rather than a detail.

Two consequences. A post-hoc decorrelating rotation is sharply determined for the
top mode and fits MCMC noise below the third — with 1149 draws in 22 dimensions,
eigenvalues closer than about 4 percent are not separated. And "uncorrelated" is
undefined until the inner product is named: the same posterior gives
participation ratio 1.64 or 1.12 and a top mode of 76 or 94 percent depending on
whether it is read in the raw coefficient basis or the `Gs`-orthonormal one, and
those two Grams differ by cond 8442.

Also: the direction carrying 94 percent of the variance is the Hessian's
*softest*, and that is the one measured not to hold still — |cos| 0.891, 0.962,
0.963 between the three probe draws, 16 to 27 degrees. So a single decorrelating
rotation describes an average of a direction that moves. For reporting that is
acceptable and worth stating; it is also why the same rotation cannot serve as a
fitting frame, which is what the refuted Fisher-rotation entry found from the
other side.

### Verification

`lp(rot_grass) - lp(rot_frame)` at the four mapped inits equals the intended
prior difference to 1e-11 absolute on `lp ~ 3e4` — so the likelihood is the same
function of the same `a, b, c, d`. Inverting the construction reproduces
`(c, d)` to 3.4e-15. Eq. (gauge) on sampled draws, read from the CSV:
`|a' Gvq a - 1|` at most 9.7e-9, `|b' Gvq a|` 2.3e-8, `|ce' Gse ce - 1|` 2.1e-8,
`|de' Gse ce|` 1.9e-7, all below the roughly 5e-6 those quadratic forms can show
at six significant figures.

### runs/grass-k812-n60, in progress

Four chains, 500 warmup + 500 sampling, `adapt delta=0.8`, `max_depth=12`, seed
1, the same four dispersed inits as `frame-k812-n60` and `whiteR-k812-n60`
mapped through the chart inversion, reference planes from draw 500 of
`qbar-gfix` chain 2.

At the matched window of draws 1 to 76, every chain pinned at the cap and the
metric still the identity:

| | divergence, c1 to c4 | spread | gradients per clean draw |
|---|---|---|---|
| `hier_rot` | 0.21 0.24 0.21 0.24 | 0.03 | 4097 to 4113 |
| `rot_frame` | 0.34 0.57 0.24 0.55 | 0.33 | 4123 to 5578 |
| `whiteR` | 0.29 0.33 0.22 0.54 | 0.32 | 4170 to 5481 |
| `rot_grass` | 0.20 0.20 0.18 0.21 | **0.03** | 4096 to 4098 |

The lowest divergence rate of any run, marginally under `hier_rot`'s, with the
chain-to-chain spread back to `hier_rot`'s 0.03 from the frame family's 0.32.
Chain 4, which collapsed to 1.00 divergence in both frame-family runs from the
identical init, sits with its siblings here. So the comoving frame's damage is
gone and the Grassmannian form recovers the projection form's stability while
carrying the better-conditioned geometry. Note the caveat above: at four chains
this window screens for a collapsed chain and does not rank.

Per gradient the program costs 62.5 ms against `hier_rot`'s 50.2, a 1.25x
penalty, so a 2.36x geometric gain would net about 1.9x if it converts. That
figure read 107 to 143 ms at eight draws and 78.8 to 88.6 at fourteen, when most
draws carried a single leapfrog and per-draw overhead dominated; it is quoted
here only because it has settled to within 1 ms across all four chains.

`whiteR` was stopped at 96 to 115 draws to free cores, with divergence 0.27 to
0.47 and 4365 to 5332 gradients per clean draw — it never showed the predicted
1.57x, which at this noise floor is not evidence against the whitening and is
moot now that the Grassmannian form subsumes it.

## 2026-11-27 — the turning pair's other gauge, `<x_psi> = 0`, and what a basis change could and could not fix

`stan/rot_xg.stan`, new. `hier_rot` with Eq. (gauge)'s second turning condition
traded: `<Psi_0, Psi_1>_Gse = 0` becomes `sum(x_psi) = 0`. Seven substantive
lines — `mu_x_psi` deleted, the orthogonalisation of `d_til` against `ce`
deleted, the `std_normal` on the discarded component deleted, the oblique
Jacobian `+log||Gse ce||` kept, and `x_psi_bar` in generated quantities read as
`d_til' Gse ce` so the branch label still means what it meant in every earlier
run. The Jacobian must stay: `d_til` is flat on `R^Kpsi` here and flat on the
hyperplane there, and `|det[B | ce]| = 1/||Gse ce||` relates the two measures.
Dropping it would silently be a different prior on `c`.

**Why.** `<Psi_0, Psi_1> = 0` forbids `Psi_0` from carrying any part of the
mode's shape, so the mean amplitude has to carry it, and `mu_x_psi` came out
-3.59 to -3.83 across the draws below. That mean is the lever multiplying every
`Psi_1` coefficient into every object's `psi`. Both conditions are bases of the
same 2-plane; neither is more physical.

**The gate: an exact reparameterisation.** Stan reports 399 unconstrained
coordinates against `hier_rot`'s 400 — the redundant direction gone. Mapping a
stored draw across by `d_til(xg) = de + mu_x_psi * ce` with `x_psi_dev` shared
leaves `alpha_n` and `Psi_0 + x_psi,n Psi_1` bit-identical, so `log_prob` must
differ by exactly `-std_normal_lpdf(t)` with `t = d_til' Gse ce`:

```
  jacobian=0        measured            predicted           error
  c2last     +0.967771911335   +0.967771911334   +9.3e-13
  c3last     +0.920630313969   +0.920630313971   -2.4e-12
  c4last     +1.016676907864   +1.016676907861   +3.4e-12
  c2mid      +1.027403664426   +1.027403664416   +1.0e-11
```

Four draws, three chains. `E[x_psi^2]` falls 19.6->6.7, 23.0->8.3, 23.5->9.0,
20.2->8.6: a 2.62 to 2.92x lever reduction with `sd(x_psi)` unchanged.

### What it does, over nine draws of runs/depth-k812-n60

Full Hessian of `-lp` in the sampler's own unconstrained coordinates,
`jacobian=1`, central differences on the reported gradients at `h = 1e-4`, with
`h = 2e-4` agreeing to 1e-6 on the largest eigenvalue and 4e-3 on the smallest.
Nine draws from chains 2, 3, 4. Ratio `<PsiPsi>=0 -> <x_psi>=0`, per draw:

| quantity | median | range | n improved |
|---|---|---|---|
| global `max|l|` | 0.991 | 0.968 to 0.995 | — |
| `max|l|` of the `w_coef` block | 0.180 | 0.155 to 0.263 | 9/9 |
| the lever, diag `z_c` over diag `d_til` | 0.196 | 0.166 to 0.277 | 9/9 |
| `H[z_c, d_til]` scaled, rms | 0.221 | 0.200 to 0.317 | 9/9 |

The mechanism is confirmed: the turning block's largest curvature falls 5.6x,
the lever 5.1x and the `Psi_0`/`Psi_1` reinforcement 4.5x, every draw, with
spreads of 1.5 to 1.7x on quantities that moved by 5x. At `c2last` the stiff
turning direction leaves the top five of the full spectrum altogether — second
stiffest `1.37e7` with `w_coef` weight 0.866 becomes `5.24e6` with weight 0.214.

**The step size cannot move.** The global `max|l|` is `b_0` in both gauges —
weight 0.935 on the stiffest eigenvector, diagonal curvature `8.87e7`, identical
to five figures across the gauge change. `eps ~ 1/sqrt(max|l|)` is therefore
untouched.

### Cost: 1.5x, measured once the per-object valleys are excluded

`sqrt(cond)` after preconditioning by `diag(H)^-1/2`, the best a diagonal metric
can do, in three windows:

| window | median ratio | geometric mean | range | n improved |
|---|---|---|---|---|
| all 400/399 coordinates | 0.548 | 0.663 | 0.282 to 4.063 | 7/9 |
| the five softest dropped | 0.665 | 0.665 | 0.529 to 0.815 | 9/9 |
| the 38 `w_coef` coordinates alone | 0.714 | 0.827 | 0.395 to 3.556 | 6/9 |
| **softest five and the `z_c` radial direction both dropped** | **0.746** | **0.695** | **0.468 to 0.887** | **9/9** |

The last row is the one to quote. It removes both the per-object valleys and the
gauge-redundant coordinate identified below, and it is the only window in which
every draw agrees and the range is narrower than the effect: **1.4x.**

The full window is noise: its five softest directions are per-object amplitude
valleys — `x_psi_dev` 0.78 to 0.93 with `w_coef` 0.03 to 0.05, and `mu_x_psi`
weight 0.0000 in every one of them — so they are the same physics in both gauges
and their eigenvalues swing by 0.24 to 11.0x between the two. Dropping them
leaves a clean 1.5x reduction, nine draws of nine, range narrower than the
effect. The `w_coef`-only window is also noisy, because removing the per-object
coordinates removes the compensation the coefficients lean on.

**Withdrawn: the variance-collapse claim.** At four draws the preconditioned
condition number of `hier_rot` spanned 2.96e3 to 1.34e4, a 4.54x swing, against
`rot_xg`'s 3.26e3 to 5.72e3, 1.76x, and that was reported here as the likely
route by which the gauge could help a frozen metric. Five further draws refute
it: on the full spectrum `rot_xg` spans 2.10e3 to 2.02e4, **9.59x against
4.54x**, driven by one draw (`c3a`, ratio 4.06). In the trimmed window the two
are indistinguishable, 2.25x against 2.14x. The gauge does not stabilise the
curvature; it lowers it by 1.5x.

### What a different function basis could and could not fix

`H[d_til, d_til]` is the turning basis's Gram under the measure AND the
inverse-variance weights the likelihood actually uses, so its condition number
is the basis's own conditioning with the gauge and the sampler factored out.
Over the same nine draws:

```
  cond(d_til)      8.67e6 .. 1.25e7     x  1.44     the Psi_0 basis
  cond(b_til)      3.40e5 .. 3.74e5     x  1.10     the q_0 basis
  cond(z_c)        2.11e7 .. 1.20e9     x 56.75     the normalised mode
  cond(w_coef)     5.81e7 .. 6.94e8     x 11.95
```

**The basis contributes the stable part.** ~1e7 in the turning block and ~3.5e5
in the traversal block, both steady to 1.1 to 1.4x across the posterior, and a
stable quadratic form is exactly what `R` removes. So a better basis attacks what
a rotation already handles.

**Corrected the same day: `cond(z_c)` is not a diagnostic and the 56.75x is
mostly an artefact.** The radial direction of `z_c` is gauge-redundant --
`c = ct/sqrt(ct' Gse ct)` divides it out of the forward map and only
`z_c ~ std_normal()` sees it -- so `cond(z_c)` depends on a coordinate the
likelihood cannot read. The delta scan below proves it at its control point: the
same physical point with `z_c` rescaled by 1.706 moves `cond(z_c)` by 25x and
`lp`, `max|l|`, `cond(d_til)` and `cond(b_til)` by under 1e-4. Projecting that one
direction out, over the same nine draws:

```
  cond(z_c)  <PsiPsi>=0   2.11e7 .. 1.20e9  x 56.75  ->  3.10e5 .. 1.19e6  x 3.84
  cond(z_c)  <x_psi>=0    7.39e6 .. 1.24e8  x 16.77  ->  2.11e5 .. 1.17e6  x 5.58
  trim       <PsiPsi>=0    414.6 ..  934.6  x  2.25  ->    292.9 ..  754.5  x 2.58
  trim       <x_psi>=0     289.8 ..  621.5  x  2.14  ->    248.6 ..  560.7  x 2.26
```

So the curvature varies by 2.3 to 2.6x between draws, not by 50x, which is what
the 2026-11-25 entry's "a factor of several between typical draws" already said.
Nothing here names a single unstable block.

Three consequences for basis choice.

**Same span is a no-op.** Chebyshev, Fourier in a rescaled variable, symmetric
rather than triangular orthonormalisation, Gram-Schmidt in another order,
re-orthonormalising under the data measure: all span the same functions, so each
is a fixed linear change of coordinates, which is `R`. The data-measure variant
is already priced in the 2026-11-25 entry at 1.8x on the joint `[c,d]` block.

**The resolution is still misplaced, and `delta` is the knob.** The `Psi_0`
information spectrum decays smoothly over seven orders across twelve modes —
ratios to the largest `1.0, 9.5e-2, 2.7e-2, 8.9e-3, 5.9e-3, 3.3e-3, 9.1e-4,
5.0e-4, 2.4e-4, 5.0e-5, 2.2e-6, 1.1e-7` — and the epochs are bimodal in
`u = asinh(s/delta)` with an empty middle. Per tenth of `[-8.07, +8.07]`, left
to right: `376 410 247 131 97 53 89 269 797 1213`. At `delta = 5e-3`, `|s| <
0.01` mag is 17.9 percent of each half-interval and holds 3.69 percent of the
3682 epochs. `src/dgsn/stan/data.py` raised `delta` from 3e-4 to 5e-3 for this
exact reason and states that at `Kpsi = 12` the basis cannot form a feature
narrower than about 1e-2 mag — which, taken at its word, is an argument that
`delta` should be at or above 1e-2, since below that it spends interval on
structure it cannot represent. Untested; one number in `data.json`, no new Stan
code, and the Hessian instrument prices it in minutes. Note also that
`model-definition.tex` Eq. (umap) still states `delta = 3e-4` and is stale
against every run on disk since.

**The one genuinely different family is local support.** B-splines in `u` with
knots at the epoch quantiles flatten that spectrum by construction, each
coefficient being informed by a comparable number of epochs. Eq. (gauge) carries
over untouched, both conditions being inner products and `turning_gram_ext` the
same integral against a different row. By the table above it would buy the
stable part only, so it is not worth building before the `delta` scan.

### `b_0` and `mu_x_p` are outside `R`, and theirs is the tightest coupling found

```
  (b_0, mu_x_p), nine draws
  normalised Hessian coupling   +0.9552 .. +0.9795
  cond of the 2x2 block          340.5 .. 729.7      sqrt 18.45 .. 27.01
```

`b_0` sits outside the rotated block because `traversal_row` drops the constant
so that `q_1(0) = 0` can be imposed, and `mu_x_p` because it is a hierarchical
mean, so the preconditioner cannot rotate the pair against each other. `sqrt`
18 to 27 against an overall 2.9e3 to 1.3e4 is a small share, but it is steady to
2x and costs one widened `R`. A basis-handling defect, not a basis choice.

### What this leaves

`rot_xg` is worth adopting on its own merits independent of speed: one
coordinate fewer, no direction pinned by a prior alone, the same posterior to
9e-13, and the sign convention of every run on record preserved exactly. On
cost it predicts 1.5x, which is below what a pair of sampling runs can resolve —
the 2026-11-23 entry records two runs of one model differing by 2x — so a
paired run is justified only alongside a second change. The `delta` scan is the
cheapest candidate for that second change and is the next measurement.

No sampling run of `rot_xg` has been made.

## 2026-11-27 — the delta scan: the asinh scale is not a lever

Asked after the entry above suggested `delta` should be raised. It should not.
`delta = 5e-3` is where it belongs, and the argument that produced the
suggestion was wrong about which way the Gram moves.

**Method.** The turning basis is Legendre in `u = asinh(s/delta)`, so `delta`
changes the span and there is no exact map between two values of it. Three
things make a clean comparison possible anyway. The traversal sector and `s(p)`
do not involve `delta`, so the epoch arclengths and `(z_a, b_til)` carry over
unchanged. `c' Gse c = int Psi_1^2 ds` over the gauge span in ARCLENGTH, which
is `delta`-independent as a functional of `Psi_1`, so a fit that reproduces
`Psi_1` automatically satisfies Eq. (gauge)'s normalisation -- checked below at
0.92 to 1.03 against the `c_0` the program emits. And `rot_xg` does not project
`d_til`, so `d_til` IS `Psi_0`'s coefficient vector and the fit lands directly in
the sampled coordinates. So: take one draw, read `Psi_0` and `Psi_1` at the 3682
epoch arclengths off `forward.stan`'s `Xu` at the old `delta`, least-squares them
onto `forward.stan`'s `Xu` at the new one, and the result is the nearest point
carrying the same physical curve. Stan evaluates every basis row; this is linear
algebra on what it produced.

**The floor.** At `delta = 5e-3` the projection is the identity to 1.1e-14 in
both functions, and the only difference from the point it was rebuilt from is the
radial scale of `z_c`, which the gauge divides out:

```
  ||z_c|| original 3.648520, rebuilt 2.138278
  half the difference of squares   4.3697 nats
  measured lp gap                  4.3697 nats
  max|l| 1.00009x   cond(d_til) 1.00001x   cond(b_til) 1.00000x   trim 1.00573x
  cond(z_c) 0.04055x   <- and this is why cond(z_c) is not a diagnostic
```

Four decimals on the lp gap, so the forward map is identical and the harness is
exact. The `cond(z_c)` line is the correction folded into the entry above.

### The screen: larger delta is monotonically worse

`G = sum_i r_i' r_i` over the epoch arclengths, `r = [1, Ptilde_1..Ptilde_11]`,
one weight per epoch -- the basis's conditioning under the measure the data
impose, with no fit and no sampler in it:

```
   delta   |u| range at the epochs   cond(G_ep)    sqrt
   1e-03       -9.41 ..  9.38        1.5505e+03   39.38
   2e-03       -8.72 ..  8.69        1.2656e+03   35.58   <- minimum
   5e-03       -7.80 ..  7.77        1.4364e+03   37.90   <- current
   1e-02       -7.11 ..  7.08        1.8231e+03   42.70
   2e-02       -6.42 ..  6.39        2.4215e+03   49.21
   5e-02       -5.50 ..  5.47        3.6667e+03   60.55
   1e-01       -4.81 ..  4.78        5.1100e+03   71.48
   5e-01       -3.20 ..  3.17        1.3299e+04  115.32
```

Monotone above 2e-3 and 9x worse by 0.5. **`delta = 5e-3` is within 1.14x of the
optimum.** The argument it was raised against -- that at 5e-3 the central three
tenths of the `u` interval hold 6.5 percent of the epochs, and `|s| < 0.01` mag
takes 17.9 percent of each half-interval for 3.69 percent of them -- is a true
statement about interval occupancy and not an argument about conditioning. The
modes are orthonormal under flat `du`, so an interval stretch carrying few epochs
costs little; compressing the interval concentrates the epoch measure against
that flat one and makes the mismatch larger. Occupancy is the wrong functional.

**Second finding from the same screen.** `cond(G_ep)` is ~1.4e3 against ~1e7 for
`H[d_til, d_til]`. So roughly four orders of the `Psi_0` block's conditioning
come from the likelihood's per-epoch weighting -- `delta cosh u` alone spans four
orders across the window, as Section 5.1 records -- and not from where the basis
puts its modes. Any basis can address the 1.4e3 and no basis can address the
rest.

### Representability: a factor of two in delta costs 2 to 4 percent of Psi_0

```
   delta  rms resid Psi_0  rms resid Psi_1  dense grid Psi_0   lp at the projected point
   2e-03       7.618e-02       1.603e-02         1.117e-01        -31672.67
   5e-03       1.093e-14       7.394e-16         8.998e-15        -31389.99
   1e-02       7.522e-02       1.222e-02         7.349e-02        -31715.60
   2e-02       1.524e-01       2.199e-02         1.171e-01        -31941.62
   5e-02       2.360e-01       2.907e-02         1.188e-01        -31846.69
```

`Psi_0` spans 4.11 rad over the epochs, so a factor of two either way loses 2 to
4 percent of its range. Two resolutions agree -- the 3682 epochs and a 1201-point
dense grid on the gauge span, within 50 percent of each other -- so the residual
is the basis and not the sample. The `lp` column is 280 to 550 nats below the
control and is an UPPER bound on the loss, no refit having been done.

### The curvature shows no trend with delta, and the scan cannot resolve one

Full 399-coordinate Hessian of `-lp` in `rot_xg`'s unconstrained coordinates at
each projected point, `jacobian=1`, `h = 1e-4`:

```
   delta     max|l|   trim sqrt(cond)   cond(d_til)   cond(b_til)
   2e-03  9.221e+07         3.8248e+02    5.0258e+05    3.4797e+05
   5e-03  9.418e+07         3.0756e+02    4.7747e+05    3.5215e+05
   1e-02  9.455e+07         2.9643e+02    9.2118e+06    3.4503e+05
   2e-02  9.413e+07         4.2967e+02    2.9828e+05    3.4531e+05
   5e-02  9.325e+07         2.5557e+02    2.5808e+07    3.5175e+05
```

`max|l|` is flat to 2 percent -- it is `b_0`, which does not involve `delta`.
The trimmed condition number runs 256 to 430, a 1.68x range with no monotone
trend, against the 2.14 to 2.26x that the same quantity spans across nine draws
at FIXED `delta`. So the `delta` dependence is smaller than the draw-to-draw
variation and one draw cannot resolve it; what the scan does establish is that
there is no large gain sitting there. `cond(d_til)` scatters 86x with no trend and
is not interpretable at a point 280 to 550 nats off its own posterior.

### What this leaves

`delta` is not a lever: the screen puts the current value within 1.14x of the
best available, raising it costs representability, and the curvature shows no
trend. The entry above suggested the opposite and is wrong on that point.

What survives of the basis question: a different basis can address `cond(G_ep)`
~1.4e3 and nothing beyond it, because the remaining four orders are the
likelihood's weighting. Local support with knots at the epoch quantiles would
flatten the spectrum, and 1.4e3 is the whole prize -- against a realised
preconditioned condition number of 2.5e2 to 7.5e2 on the window that matters, so
the prize is not obviously larger than what is already paid. Nothing here
recommends building it.

No refit was done at any `delta`, and no sampling run.

## 2026-11-30 — a power tail is worse than the log tail at every exponent

`stan/soft_gram.stan`, new, `fixed_param` only. Asked whether a softer map than
Eq. (umap)'s `asinh` -- a power rather than a logarithm in the tail -- conditions
the turning basis better against the epochs.

**The family.** `u_n(s) = n sinh(asinh(s/delta)/n)`, inverse
`s = delta sinh(n asinh(u/n))`. Odd, analytic at the anchor, strictly
increasing, `u = s/delta` to first order there, tail
`u ~ (n/2)(2s/delta)^(1/n)`: a power law of exponent `1/n`. `n = 1` is exactly
linear in `s` and `n -> infinity` is exactly Eq. (umap), so one parameter joins
the two ends with no discontinuity at either, and both directions are closed
form -- which the quadrature needs as much as the epochs do. Analytic at zero
is the binding requirement and rules out the obvious candidates: a plain
`sign(s)|s/delta|^beta`, or `((1+|s|/delta)^q - 1)/q`, has a jump in its second
derivative at `s = 0` and so a kink in `kappa` at the anchor, where `kappa0` is
reported. This family has `du/ds = 1/delta` at `s = 0` for every `n`.

Nothing in `dgsn_functions.stan` is touched and nothing is copied out of it:
`turning_row`, `turning_shift` and `turning_transform` take `u` and an interval
and are map-agnostic, so the basis is the same construction on a different
coordinate and the map is an inline expression. The one thing not reusable is
`turning_gram_s`, whose measure factor `delta*cosh(u)` is Eq. (umap)'s Jacobian,
so the Gram is integrated in ARCLENGTH over the gauge span instead, where the
measure is plain and no Jacobian appears; `grid_edges`, `grid_nodes` and
`grid_weights` build that rule.

**Two floors, both passed.** `s -> u -> s` round trips to 1.3e-14. Against
`forward.stan` at the same `delta`, with `n_soft` large:

```
  n_soft = 1e4   max|dXu| 2.148e-07   max|dGs| 3.698e-07  (rel 2.1e-07)
  n_soft = 1e6   max|dXu| 2.148e-11   max|dGs| 3.698e-11  (rel 2.1e-11)
```

Exactly the 1/n^2 of the family's own truncation, so the program reduces to
Eq. (umap) and not to something near it. The arclength quadrature is identical
to every printed digit at `mg` = 1000, 2000 and 4000 panels a side, so the rule
is converged and the two resolutions agree.

### The scan

`cond(Gs^-1/2 G_ep Gs^-1/2)` over the 3682 epoch arclengths of
`runs/depth-k812-n60`, the 2026-11-25 entry's statistic, where 1 means the gauge
measure and the epoch measure agree:

```
  n_soft      5e-03     2e-02     5e-02     1e-01     3e-01     5e-01     1e+00
    1.00    58026.3   58026.3   58026.3   58026.3   58026.3   58026.3   58026.3
    1.25     5303.0    5309.5    5331.0    5381.6    5683.0    6086.4    7424.7
    1.50      979.3     984.4     997.6    1024.1    1161.4    1339.0    1961.9
    2.00      120.2     122.5     127.3     135.6     175.0     226.4     429.5
    3.00       61.9      55.3      49.6      44.9      44.0      58.8     130.9
    5.00       90.7      70.1      57.5      48.9      37.7      37.0      72.1
   10.00      117.5      81.9      63.4      52.3      38.2      35.2      57.3
   30.00      127.3      86.0      65.4      53.5      38.4      35.0      53.8
Eq.(umap)     128.5      86.6      65.6      53.7      38.5      35.0      53.3
```

At `n = 1` the statistic is `delta`-independent, as it must be: a linear map
makes `delta` an affine rescaling of `u` and Legendre is affine-invariant. That
row is the check that the scan is wired correctly, and it is also Section 2.3's
own argument quantified -- **a polynomial in arclength is 1660x worse against
the data's measure than the current map.**

**The minimum over the whole surface is at `n -> infinity`: the log tail.**
34.97 at Eq. (umap) with `delta = 0.5`, against 128.53 at the run
configuration. Every power tail is worse than the log tail at the `delta` that
suits it, and the approach is monotone in `n` for `delta >= 0.3`. There are
interior optima in `n` at small `delta` -- 61.9 at `n = 3`, `delta = 5e-3`,
which is 2.08x better than the current configuration -- so if `delta` were held
at 5e-3 a cube-root tail would help. But raising `delta` alone does better than
any shape change, so the shape is not where the gain is.

**The whole available gain is 3.68x and it is in `delta`.** The direction is the
opposite of what the 2026-11-27 delta entry concluded; that entry screened on
the raw `cond(G_ep)`, which the 2026-11-25 entry explicitly warns confounds the
measure with the basis, and its conclusion that softening is monotonically worse
is withdrawn. Corrected: on the whitened statistic `delta` improves monotonically
from 3e-4 (270.2) through 5e-3 (128.5) to a minimum near 0.5 (35.0), then rises
sharply -- 53.3 at 1.0, 282 at 2.0, 1100 at 3.0. So the data want a linear core
out to roughly 0.5 mag with a logarithmic tail beyond it, which is `asinh` at
`delta = 0.5`; both ends of the family are much worse.

### What is still not established

The mismatch is a weak predictor and this entry does not claim a sampler gain
from it. Two things stand against: the 2026-11-25 entry records rung 1 having the
larger mismatch and converging cleanly, and the 2026-11-27 Hessians found no
trend in the trimmed preconditioned condition number over `delta` = 2e-3 to
5e-2, where the mismatch improved 2.5x with no response. Those Hessians were at
projected points rather than at each map's own posterior, which is the gap. A
refit at `delta` in {5e-3, 1e-1, 3e-1, 5e-1} is running; until it lands, the
3.68x is a statement about the basis's inner products and not about cost.

No sampling run at any `delta` or any `n_soft`.

## 2026-11-30 — kc8-k812-n60 finished and beat its Kc = 12 pair sevenfold; the Hessian prediction was wrong where it mattered

`stan/hier_rot`, `Kq = 8`, `Kpsi = 12`, **`Kc = 8`** -- Eq. (basispsi)'s
coefficients of `Psi_1` held at zero past order 8, `Psi_0` untouched. Four
chains, 500 warmup + 500 sampling, `adapt delta=0.8`, `max_depth=12`, seed 1,
`qbar_on = 1`, sixty objects. The pair is `qbar-gfix-k812-n60`, same program,
same data dict but for `Kc`, same seed, same inits. Both finished.

### The prediction, and which part of it failed

Made from a single-draw FD Hessian before either run: about 4 percent cheaper
per draw, treedepth saturation unchanged, a real loss of fit, and **no reason to
expect better R-hat**. Three of the four hold. The fourth is the one that
decides whether the model converges, and it is wrong.

```
                                   Kc = 8            Kc = 12
  divergence, chains 1-4     0.000 0.006 0.000 0.000   0.940 0.016 0.002 0.008
  fraction at the cap        0.996 0.994 1.000 1.000   0.060 0.984 0.998 0.992
  median n_leapfrog           4095  4095  4095  4095    1149  4095  4095  4095
  eps * n_leapfrog            5.66  4.81  3.51  4.17    1.20  3.39  2.59  3.64
  lp mean, pooled                 -31443.00              -31399.06
  global max R-hat                   1.1122                 1.6164
  global coords > 1.05             15 of 188              147 of 204
  R-hat of the d block, median       1.0131                 1.3025
  ESS per 1e6 gradients: lp           35.95                   4.61
                     kappa0           27.73                   2.98
                  x_psi_bar           27.22                   3.51
                      c_bar           42.08                   8.16
                   mu_delta           12.37                   2.21
```

Saturation unchanged: both pinned at 4095. Loss of fit real: **46.04 nats**
over 3682 epochs, 0.0125 nats per epoch, which is the capacity the Kc = 8 test
was built to price and which the gauge-fixed `c.8`, `c.9`, `c.11` at 5.1, 14.6
and 6.6 sigma said was in use. **Mixing seven to fourteen times better per
gradient.**

**It is not the collapsed chain.** `qbar-gfix` chain 1 carries the truncation
signature -- 0.940 divergent, median 1149 leapfrogs, 6 percent at the cap -- and
dropping it is the obvious confound to remove:

```
                                  chains  max R-hat  >1.05   d med   ESS/1e6g lp  kappa0
  Kc = 8,  all four                   4     1.1122   15/188  1.0131      35.95    27.73
  Kc = 12, all four                   4     1.6164  147/204  1.3025       4.61     2.98
  Kc = 12, chain 1 dropped            3     1.3685   96/204  1.1814       4.99     1.97
  Kc = 8,  chain 1 dropped            3     1.1557   20/188  1.0117      34.69    24.78
```

Removing the collapsed chain moves `Kc = 12` from 1.6164 to 1.3685 and its ESS
per gradient not at all. Three chains against three, the gap is 7.0x on `lp` and
12.6x on `kappa0`.

**What moved is the `d` block.** `Psi_0`'s coefficients -- the slow direction the
depth run localised, median R-hat 1.122 there with all twelve above 1.05 -- come
back at **1.0131** under `Kc = 8` against 1.3025 (1.1814 without chain 1).
Truncating `Psi_1` fixed `Psi_0`'s mixing. The worst global block is now `b`
(median 1.0584) and `a` (median 1.0367, max 1.1122), the traversal pair, which
no previous run had at the top.

### Why the instrument missed it, stated as a limit on the instrument

The single-draw Hessian called the cost correctly in order of magnitude -- the
realised step-size ratio is 1.28x against a predicted 1.010 to 1.043 -- and said
nothing about mixing. It could not: a Hessian describes the STIFFEST directions,
and the four dropped coordinates carried 0.2 percent of the stiffest one, which
is why they read as harmless. Mixing is set by the SLOWEST directions, and
nothing in a single-draw curvature measures those. The instrument's record is
now: it predicts `eps` and the trajectory length a posterior wants, and it does
not predict effective sample size per gradient. The `rot_xg` gauge's predicted
1.4x inherits that caveat in full.

**Wall clock is not comparable between these two runs and is not quoted.**
`kc8` reports 0.104 to 0.112 s per gradient against `qbar-gfix`'s 0.068 to
0.069, 1.55x apart on a model with four FEWER coordinates, because `kc8` shared
the machine with `depth-k812-n60` and several Hessian batches. Gradients per
effective sample is the machine-independent quantity and is what the table
carries.

### depth-k812-n60 — the treedepth cap at 13, finished

Three chains continuing `qbar-gfix` chains 2, 3, 4 from their frozen metrics and
last draws, `adapt engaged=0`, `max_depth=13`, 300 draws, no warmup. So it is a
continuation at a larger cap and not an independent run.

```
  divergence          0.033  0.007  0.050
  fraction at 8191    0.790  0.993  0.720
  median n_leapfrog    8191   8191   8191
  eps * n_leapfrog    6.788  5.189  7.271     (against 2.59 to 3.64 at the cap of 4095)
  lp mean           -31396  -31401  -31396
  global max R-hat    ~1.18 (b);  mu_delta 1.1497 over 300 draws
```

Doubling the cap doubles the realised trajectory length in each chain's own
units and the cap is **still saturated**, so the length the posterior wants
remains unmeasured and is above 8191. Divergences stay in the few-percent band
rather than falling, so against `qbar-gfix`'s healthy chains the cap was not
what was causing them; it was causing chain 1's collapse. Mixing did not
improve. Raising the cap is not the fix.

### What this changes

`Kc` is the live lever, ahead of the gauge (1.4x predicted, unmeasured) and well
ahead of the arclength map (no realised effect found). A `Kc` ladder at fixed
`Kpsi = 12` -- 6, 8, 10, 12 -- is the next run to make, and the quantity to read
is ESS per gradient on `lp` and `kappa0` with the fit loss in nats beside it.
Note what the 46.04 nats do and do not say: they say the capacity is used
in-sample, not that it should be kept. **Evaluation is out-of-sample** and has
not been re-established, so no choice of `Kc` is claimed here.

### Correction the same day: the 3.68x is one draw, and the statistic does not separate the two runs

Three measurements against the entry above, all on `gram_empirical.stan`'s
Grams, linear algebra outside.

**The gain over fourteen draws of two runs, not one.**

```
  delta = 0.1:  median 1.81x  geometric mean 1.74x  range 1.01-2.42  improved 14/14
  delta = 0.5:  median 2.05x  geometric mean 1.74x  range 0.67-3.40  improved 11/14
```

Same geometric mean, but `delta = 0.5` is worse than the current 5e-3 at three
of fourteen draws, one as bad as 0.67x. The 3.68x and the location of the
optimum both came from a single draw. **If `delta` changes, 0.1 is the
defensible value**, improving at every draw for a median 1.81x.

**The prize is smaller where it would now be applied.** At `delta = 0.1`, median
2.29x (range 2.10 to 2.42) on `depth-k812-n60`'s epochs at `Kc = 12`, against
1.59x (1.01 to 1.87) on `kc8-k812-n60`'s at `Kc = 8`.

**The block that is slow now has no prize.** After `Kc = 8` the worst global
blocks are `b` (median R-hat 1.0584) and `a` (1.0367), the traversal pair. Its
own scale sits at mismatch 17.60 at `delta_p = 1` against a minimum of 14.13 at
`delta_p = 0.5`: 1.25x available. And `delta` is the arclength scale and does not
enter the traversal basis at all.

**The statistic is the same in the run that mixes and the run that does not.**
Both finished runs sit at `delta = 5e-3`:

```
  kc8-k812-n60         turning mismatch  median 113.6  range  96.8-132.8  (8 draws)
  qbar-gfix-k812-n60   turning mismatch  median 112.2  range 104.8-126.1  (6 draws)
```

1.2 percent apart, against 7.8x in ESS per gradient and max R-hat 1.11 against
1.62. So the measure mismatch cannot be what gates convergence here, which is
what the 2026-11-25 entry's rung-1 observation already said and is now said with
a 7.8x contrast to explain.

What still argues for it: the mismatch is a condition number whose denominator is
the least-informed direction, so unlike `max|l|` it does carry slow-end
information, and it is therefore not the error that made the `Kc = 8` prediction
wrong. But it does not separate these two runs and `Kc` does. **A `Kc` ladder
ranks ahead of a `delta` arm.** `delta` costs one number in `data.json`, so it
loses nothing by waiting, and it should be its own arm rather than folded into a
`Kc` run.

## 2026-11-30 — the Kc ladder, launched

Two new rungs, `Kc = 6` and `Kc = 10`, at `Kpsi = 12`, `Kq = 8`, `Ka = 8`, sixty
objects. `Kc = 8` (`kc8-k812-n60`) and `Kc = 12` (`qbar-gfix-k812-n60`) are
already on disk at the identical configuration, so the ladder is four rungs for
the cost of two runs.

Everything but `Kc` is held. Each rung's `data.json` is
`qbar-gfix-k812-n60/data.json` with `Kc` changed and `R` resized to
`(Ka-1)+(Kq-1)+Kc+Kpsi` -- 32, 34, 36, 38 -- and identity as it is at every rung.
Each rung's inits are the same four starts with the `z_c` tail dropped, entries
`Kc+1 .. Kpsi`, which is exactly how the `Kc = 8` rung was built. **Gate: the
recipe reproduces the `Kc = 8` inits already on disk to zero difference in every
chain**, so the two existing rungs are on the ladder and not merely near it.

```
  ./stan/hier_rot sample num_samples=500 num_warmup=500 save_warmup=1 \
    adapt delta=0.8 algorithm=hmc engine=nuts max_depth=12 \
    id=$c random seed=1 data file=$R/data.json init=$R/inits-$c.json \
    output file=$R/hier_rot-$c.csv refresh=100
```

Four chains each, seed 1, identical to both finished rungs. `max_depth` stays
at 12 although `Kc = 8` saturated it at 99.4 to 100 percent: comparability with
the two rungs already run is worth more than a bigger cap, and under saturation
every clean draw costs 4095 at every rung, so gradients per effective sample is
still a fair comparison. The depth-13 continuation showed raising the cap does
not fix mixing anyway.

Starting `lp__`: -38728.6 at `Kc = 6`, -40543.9 at 8, -33548.9 at 10, -31455.4
at 12. Not monotone in `Kc` -- where a truncated start lands is not ordered by
how much was truncated -- and `Kc = 8` recovered from the worst of them to
-31443.0, so the spread is not informative about the rungs.

**What will be read**, in this order: ESS per gradient on `lp__` and `kappa0`,
global max R-hat and the count over 1.05, the R-hat of the `d` block, and the
pooled `lp` as the in-sample fit loss in nats. `Kc = 8` against `Kc = 12` gave
35.95 against 4.61 ESS per 1e6 gradients, 1.1122 against 1.6164, 1.0131 against
1.3025, and 46.04 nats. Wall clock will not be quoted: eight chains and a
`rot_xg` optimisation share six performance cores, and the per-gradient time is
load-contaminated, which is why the readout is per gradient.

What the ladder cannot settle: **evaluation is out-of-sample** and has not been
re-established, so the ladder measures what each `Kc` costs to sample and what
it costs in-sample, and does not choose `Kc`.

### The refit: the softer map fits monotonically worse, and delta stays at 5e-3

`runs/dscan-refit`, `stan/rot_xg`, four values of `delta` from the same starting
curve, L-BFGS at an identical budget per rung so that the comparison is of the
bases and not of how long each was allowed to search. Two budgets, 1500 and 3000
iterations, as the two-resolutions check. Wall time doubles with the budget at
every rung (ratio 1.90 to 2.04), so the full budget ran and no rung stopped early
on a tolerance.

The fit measure is `sum(ll_sn)`, what the target receives under Eq. (18).
**Not `lp__`**: that carries the gauge Jacobian `log||Gse ce||`, which is a
function of `delta`, so it is not comparable across rungs.

```
   delta      ll @1500       ll @3000   cost vs 5e-3   sigma_b g  sigma_b r
   5e-03      -31300.9       -31286.3            0.0     0.03030    0.04202
   1e-01      -31372.4       -31345.6          -59.2     0.03050    0.04278
   3e-01      -31503.5       -31473.7         -187.3     0.03367    0.04647
   5e-01      -31691.2       -31649.6         -363.2     0.03990    0.04792

  ranking at 1500 iterations:  0.005 > 0.1 > 0.3 > 0.5
  ranking at 3000 iterations:  0.005 > 0.1 > 0.3 > 0.5
```

Monotone in `delta`, identical ranking at both budgets, so the ordering is not a
budget artefact. `delta = 0.1`, the value the fourteen-draw screen picked out as
the only robust improvement, **costs 59.2 nats**; 0.3 costs 187 and 0.5 costs
363. The per-band model error rises with it -- `sigma_b` in g from 0.03030 to
0.03050, 0.03367, 0.03990 and in r from 0.04202 to 0.04278, 0.04647, 0.04792 --
which is the calibrated reading: a softer map cannot describe the turn, and the
fitted floor inflates to absorb what it misses.

**So `delta` stays at 5e-3.** The case for raising it rested on
`cond(Gs^-1/2 G_ep Gs^-1/2)` improving by a robust 1.81x at `delta = 0.1`. Set
against that: the statistic is identical in `kc8-k812-n60` and
`qbar-gfix-k812-n60` (113.6 against 112.2) while their ESS per gradient differs
7.8x, so it does not track mixing on this model; the full-Hessian scan found no
trend in the trimmed condition number over `delta` = 2e-3 to 5e-2; and the fit
cost is now measured at 59 nats. A measured loss against an unmeasured gain in a
statistic with no demonstrated connection to the thing being bought.

Caveats, stated rather than buried: these are equal-effort optima and not
converged modes, and 59 nats is in-sample. **Evaluation is out-of-sample** and
has not been re-established, so the 59 nats says the softer basis describes the
training photometry worse, not that it predicts worse. The direction is
unambiguous at two budgets and that is enough to stop pursuing `delta`.

The arclength map thread is closed: Eq. (umap)'s `asinh` at `delta = 5e-3` is
kept, a power tail is worse at every exponent (2026-11-30, above), and a softer
`delta` is worse in fit. What remains open from the basis question is local
support, whose entire prize the 2026-11-30 entry bounds at `cond(G_ep)` ~1.4e3
against a realised 2.5e2 to 7.5e2, which is not obviously a prize.

### The second anchor is real, and it is `Kc` that removes it

Asked whether a change of `delta` could connect the inconsistent chains, which
is a different question from conditioning: `R` and the gauge are linear and
preserve any barrier exactly, while `delta` changes the span and so could in
principle remove one. It does not, and the reason is worth recording because it
also resolves the "untested and recorded" flag of the 2026-11-25 entry.

**The global blocks are a ridge, not basins.** `qbar-gfix`, post-warmup:

```
  lp__      chain means -31405.3 -31393.6 -31403.2 -31394.1   within-sd 15.9
            between/within 0.74   half-to-half drift +0.18 +0.02 +0.01 +0.09   disjoint 0/6
  d.1       chain means   +1.628   +1.875   +2.116   +1.884   within-sd 0.141
            between/within 3.47   half-to-half drift -0.51 -0.04 -0.35 -0.46   disjoint 1/6
  mu_x_psi  between/within 1.00   half-to-half drift -0.86 +0.01 +0.10 -0.36   disjoint 0/6
```

`lp__` overlaps across all four chains and every chain drifts 0.3 to 1.1
within-sd between its own halves while the means sit 1 to 3.5 sd apart.
Separated basins would show an `lp` offset and stationary chains. `kc8` has the
same structure with between/within 0.14 to 0.74 and nothing disjoint.

**The per-object block does have two sets.** Three objects of sixty have `x_psi`
with disjoint 95 percent intervals between chains:

```
  qbar-gfix  x_psi.38  R-hat 4.259  disjoint 3/6  sd 0.413   +0.368  -0.284  -4.089  -0.280
             x_psi.14  R-hat 4.136  disjoint 4/6  sd 0.461   +3.181  -0.782  +2.261  -0.867
             x_psi.30  R-hat 1.700  disjoint 1/6  sd 1.780  +15.101  +9.996  +9.008  +9.865
```

`x_psi.14` is a 2--2 split about 7 sd wide with drift under 0.3 in every chain:
chains 1 and 3 in one branch, 2 and 4 in the other, each stationary. This is
the degeneracy the 2026-11-25 entry flagged and could not test -- at large
`|x_psi|`, `psi` winds through `+3pi/2`, `cos psi = 0` acquires a second
solution, and a second approximate anchor comes with it. **Observed.** It also
explains that entry's `s_epoch` max R-hat of 4.19: epochs 1844 to 1847 are one
object whose arclengths differ between chain 1 and the rest.

**`delta` cannot reach it.** The branch is a property of the curve geometry, not
of how `psi` is coordinatised in arclength: any reparameterisation of `s`, soft
or hard, admits the same winding, so the second anchor survives it. This was the
one failure mode where changing the span could have helped where a linear change
cannot, and it does not.

**`Kc = 8` removes it.**

```
  kc8        objects with any disjoint 95% pair: 0 of 60
             max per-object x_psi R-hat 1.041   (against 4.259)
             x_psi.14  R-hat 1.041  disjoint 0/6  sd 1.651  +0.391 +0.752 +1.351 +0.768
```

The mechanism is in the numbers: the mean amplitude falls from -3.59 to -2.28
and `x_psi.14`'s within-chain sd grows 0.461 to 1.651, so `psi` no longer winds
far enough for the second anchor to be reachable and two narrow branches become
one broad distribution. So the `Kc = 8` result is not only 7x in ESS per
gradient; it also removes a discrete per-object degeneracy that no
reparameterisation could. The ladder should be read with that in mind: the
quantity to watch alongside ESS per gradient is **how many objects of sixty show
a disjoint `x_psi` between chains**, which is 3 at `Kc = 12` and 0 at `Kc = 8`.

### `kc8` has no second solution anywhere, and the crossing count is the statistic

Asked whether `Kc = 8` itself showed two solutions across its four chains. It
does not, and the check above was too narrow to have settled it -- it tested
per-object `x_psi` 95 percent intervals plus three named globals. Widened to
**all 4952 varying coordinates** of `kc8-k812-n60` post-warmup (1269 model
coordinates and 3683 `s_epoch`), the largest between-chain mean separation is
**0.74 pooled within-sd** and nothing is disjoint at 95 percent. The worst are
`a.1` and `a.5` at 0.74 and the `b` block at 0.57 to 0.66 -- the traversal pair,
slow but overlapping. `flip_q` and `flip_psi` are constant at 0 and 1 in all four
chains, so no chain carries a different branch label.

Nor was there a split that later merged. Max separation by warmup window,
including the 451--500 segment where the metric is frozen:

```
                 w 100-250  w 250-450  w 451-500  s 500-750  s 750-1000
  lp__              0.37       0.24       0.72       0.34       0.23
  d.1               0.56       0.35       1.48       0.59       0.31
  mu_x_psi          0.33       0.37       0.92       0.42       0.40
  x_psi.14          0.89       0.84       1.50       0.58       0.63
  sigma_b.1         0.29       0.28       0.82       0.18       0.20
  kappa0            0.44       0.31       0.71       0.41       0.48
```

**Crossings of the pooled median are a better statistic than R-hat or
disjointness** for this question, because they separate a traversed ridge from a
barrier without reference to interval width:

```
                       x_psi.14    chain means   within-sd   median crossings
  qbar-gfix (Kc = 12)             +3.181 -0.782   0.405 0.526        0   0
                                  +2.261 -0.867   0.266 0.646        0   0
  kc8       (Kc = 8)              +0.391 +0.752   1.120 1.526      265 240
                                  +1.351 +0.768   2.331 1.630      203 219
```

Four stationary chains 7 sd apart with zero crossings is the two-solution
signature, and it belongs to `Kc = 12`. At `Kc = 8` every chain spends 0.44 to
0.54 of its draws on each side. The two runs are reported in one entry above,
which is where they are easy to transpose. The other four-chain two-mode result
on record is `stage3-k1212-n60-floor`'s, at `hier_common` with `Kq = Kpsi = 12`
and barrier heights attached -- a different program and a different basis size
from this ladder.

### `kc8`'s R-hat tail: one global direction, then twenty-one objects, ending at 1.11

Rank-normalised split R-hat, max of bulk and tail, over all 8633 non-constant
quantities of `kc8-k812-n60` post-warmup. The entry above quoted the global
blocks only (max 1.1122, 15 of 188 over 1.05); this is the whole run.

```
  median 1.0031   75% 1.0070   90% 1.0152   95% 1.0221
     99% 1.0439  99.5% 1.0599  99.9% 1.0857   max 1.1112
  > 1.01  1478 (17.1%)    > 1.05  66 (0.76%)    > 1.10  4 (0.05%)    > 1.20  0
```

De-aliased -- dropping the `_rel` copies and `w_coef`, which repeat
`z_a`/`b_til`/`z_c`/`d_til` -- 61 quantities exceed 1.05, 10 exceed 1.08 and two
exceed 1.10. The max agrees with the global-block figure of 1.1122 to 0.001,
the difference being tie handling in the rank transform.

**The tail is entirely bulk-driven.** All 61 have `R-hat_bulk > R-hat_tail`,
median 1.0638 against 1.0089, and the largest `R-hat_tail` anywhere in the run
is **1.0355** at `b.2`. The chains disagree on where these coordinates sit, not
on their spread -- slow traversal, consistent with the crossing counts above.

**Composition of the >1.05 set:**

```
  a.1 1.111  z_a.1 1.104     the same coordinate, pre- and post-R; the only two above 1.10
  b.1 1.097  b_til.1 1.088  b.5 1.084  b.4 1.061  b.7 1.059
  d_dev    21 objects   4 5 7 8 9 10 12 13 15 19 20 21 31 37 41 45 46 50 53 58 60
  delta_t  11 objects   13 17 20 25 37 41 45 46 50 53 60   (9 shared with d_dev)
  s_epoch  19 epochs    runs 3501-3508, 2663-2667, 2956-2958, 1364-1366
  lp_sn     1 object    50
```

The `s_epoch` entries are not independent: each run is consecutive epochs of one
object -- 3501-3508 is object 60, 2663-2667 is 46, 2956-2958 is 53, 1364-1366 is
20 -- and all four are already in the `d_dev` and `delta_t` lists. The
per-object part of the tail is therefore twenty-one objects of sixty counted in
up to four blocks, with `delta_t` and `d_dev` moving together in nine of them: a
time offset trading against a `Psi_0` deviation.

Shape of the high end: one global direction at 1.11, the traversal pair `(a, b)`
behind it at 1.06 to 1.10, a per-object plateau at 1.05 to 1.09, and nothing
above 1.12.

### Per-object `x_psi` R-hat does not track data quality, and the statistic barely tracks itself

Asked whether a per-supernova data quality issue correlates with high `x_psi`
R-hat. It does not, on either finished run, and the null has a cause worth
recording.

**The join is gated.** `stage3_sample(n_per_fifth=12)` regenerated from
`dgsn.data.sample` reproduces `kc8-k812-n60`'s `start`, `stop` and `N = 3682`
exactly, so object `i` in the CSV is object `i` in the quality table. Metrics
come through `likelihood_epochs`, so the mask `flag & 31 == 0`, the
`in_baseline` exclusion, `lc["filter"]` and the phase window are the run's own.

**Twenty metrics, two runs, nothing survives and the signs flip.** Spearman of
per-object `x_psi` R-hat against per-band epoch counts, pre-peak `g` counts,
detections, median/max/summed SNR, phase limits, largest gaps, `z`, `mwebv`,
SALT2 `x1` and `c`, and `m_bright`:

```
  strongest   kc8 (Kc = 8)    x1  -0.262  p 0.043      |  x1:  -0.262 vs +0.049
              qbar  (Kc = 12)  c  -0.278  p 0.032      |  c:   -0.056 vs -0.278
                                                        |  n:   +0.246 vs +0.022
```

Twenty tests puts the threshold near 0.0025 and neither reaches it. Where `kc8`
is strongest the sign is backwards from a data-quality story: more epochs and
smaller `g` gaps go with worse R-hat.

**The ceiling that explains the null.** Per-object R-hat reproduces between the
two runs at rho `+0.241` (p 0.064), bulk ESS at `+0.213` (p 0.102). Under 6
percent shared variance in the response, no covariate can correlate strongly
with it; much of the per-object spread is noise in R-hat itself. Any future
attempt at this question must quote that number first.

**The one suggestive thing, and why it is not a result.** Four objects mix badly
in both runs, and their weaker band is thin:

```
  obj 14  ZTF19acjtkha  n=23  n_g=8   n_r=15  n_g_pre=3    R-hat 1.021 / 2.057
  obj 30  ZTF19aadoocn  n=17  n_g=10  n_r=7                      1.034 / 1.524   fewest epochs in the sample
  obj 56  ZTF20abeywdn  n=80  n_g=6   n_r=74                     1.029 / 1.383   clears min_epochs=5 by one
  obj  2  ZTF18abvejbm  n=33  n_g=18  n_r=15  n_g_pre=15         1.022 / 1.520
  min(n_g, n_r): these four median 7.5, the other fifty-six 20.5, MW p = 0.010
```

Object 56 rests its colour direction on six `g` epochs against seventy-four `r`.
But the set was chosen after seeing the R-hats, fourteen metrics were tested on
it, so p = 0.010 is about 0.14 corrected; `min(n_g, n_r)` over all sixty
correlates `+0.183` (kc8) and `-0.043` (Kc = 12), both null; and object 2 is a
counterexample with fifteen pre-peak `g` epochs and mid-pack coverage. At most a
threshold among the thinnest objects, not a gradient. **Not established.**

**Pre-registered test, for the ladder.** One metric, one comparison per run, no
post-hoc selection: `min(n_g, n_r)` of the objects with the worst `x_psi` R-hat
in `kc6-k812-n60` and `kc10-k812-n60` against the other fifty-six. Low in both
makes it real; either one not low means the four-object signal was the hand-picked
set.

### Only one object has a barrier, it is 11.4 nats, and the globals' slowness is the per-object block seen edge-on

Asked whether annealing the per-supernova parameters would give them enough
freedom to explore. Three measurements, and they point away from annealing and
towards a wider `R`.

**The barrier, measured.** Object `i`'s `x_psi` moved from one chain's branch to
another's, everything else frozen at that chain's median-`lp` non-divergent
draw, the other 59 absorbing the sum-to-zero compensation (-D/59, about 0.04
each); `lp` from `./stan/hier_rot log_prob constrained_params=... jacobian=1`,
so Stan evaluates every basis, quadrature and clamp. Every constraint in the
`parameters` block is convex, so the interpolated points are valid.

```
  Kc = 12  object 14   +2.114 -> -0.494   barrier 11.4 nats at t = 0.33
           object 38   +0.101 -> -5.107   none: monotone, 41 nats of pure slope
           object 30  +10.604 -> +15.842  none: monotone, 11.5 nats of slope
  control  two draws of chain 3, object 14         none
  control  kc8 object 14, chain 1 -> 3             none (2.1 nats uphill throughout)
  two resolutions: 11.38 (21 points) / 11.43 (41 points), argmin t = 0.350 / 0.325
```

**This retracts part of the entry above.** Objects 38 and 30 are not two sets.
They are flat ridges -- object 30 sits at `x_psi` +10 to +16 with within-chain sd
1.8 and the chains are at different places on a slope. The disjoint-95-percent
test cannot separate a barrier from a slope; this path measurement can, and
should have been run before that entry was written. **One object of sixty has a
genuine barrier, not three.**

**Annealing would cross that one and damage the other two.** 11.4 nats needs
only `T ~ 11.4/ln(100) = 2.5` for about one crossing per hundred draws, so a
four-rung ladder would do it. But `x_psi_dev ~ uniform(-20, 20)`: the box is the
only thing bounding those coordinates, so tempering the per-SN likelihood leaves
the box alone and lets objects 30 and 38 random-walk out towards |x_psi| ~ 20 --
the region `stan/hier_rot.stan:264-270` records as numerically chaotic, where
`x_p`'s chi2 plateaus. Annealing flattens, and two of the three problem objects
are already flat.

**The coupling, which is larger than the barrier.** kc8, 2000 post-warmup draws,
R-squared of each slow global regressed on the per-object blocks:

```
                                           d_dev   all 360   max |r| with one coord
  z_a.1    (R-hat 1.104, worst in the run)  0.793     0.908          0.861
  b_til.1  (R-hat 1.088)                    0.836     0.895          0.883
  mu_delta                                  0.496     0.801          0.644
  mu_x_psi                                  0.129     0.800          0.505
  b_til.5  (control, mixes well)            0.095     0.281          0.262
  null R-squared for 360 regressors on 2000 draws is about 0.18
  top correlation eigenvector: 9.6% of its norm^2 in the 19 globals, 90.4% in the 360 per-object
```

The worst-mixing coordinate in the run is 86 percent correlated with a single
per-object coordinate and 79 percent determined by `d_dev` alone. The global
ridge is the per-SN block seen edge-on.

**Which makes rotation the lever, not temperature.** The coupling is linear, and
a tilted ridge is equally tilted at every temperature; tempering flattens and
does not decorrelate. `R` is today 34x34 (`Ka-1 + Kq-1 + Kc + Kpsi` = 7+7+8+12)
and acts on `w_coef` only, so the whole global-to-per-object correlation that
carries the slowest direction lies outside what `R` can reach. Widening `R` to
span `d_dev` beside `d_til` is exact -- a linear reparameterisation preserves the
posterior -- and attacks the measured 0.79 to 0.84 directly. Not built; to be
priced from the Hessian at stored draws, not from a sampling comparison, per the
2026-11-25 entry.

**A note on method.** A straight line between two typical draws in the full
space measures nothing: in `d` dimensions the midpoint of two independent draws
is about `d/4` nats closer to the mode whatever the geometry, and the first pass
here read +51 nats of that shell effect as a high-density corridor between the
branches. Barrier paths must move few coordinates, and chain means must not be
used as endpoints -- the `qbar-gfix` chain-1 mean is 47.6 nats below chain 2's,
which is that chain being 94 percent divergent, not a barrier.

### Reversing the path kills the second anchor: it is one tilted ridge, not branches

The barrier above was measured from one chain's draw only. Profiled from both
ends -- base = chain A's draw, move object `i`'s `x_psi` to chain B's value, and
then the reverse -- there is no shared double well anywhere:

```
  object 14  base ch3 -> ch2's value   dip 11.4 nats
             base ch2 -> ch3's value   no dip; ch3's value 23.7 nats worse
  object 38  base ch2 -> ch3's value   no dip; 41.1 nats worse
             base ch3 -> ch2's value   no dip; 48.1 nats worse
  object 30  base ch2 -> ch1's value   no dip; 11.5 nats worse
             base ch1 -> ch2's value   no dip; 21.3 nats worse
```

Each chain's per-object value is strongly preferred **given that chain's own
globals**, by 41 and 48 nats in opposite directions for object 38. The
per-object coordinate is not trapped; it sits at its conditional optimum and is
carried by the globals. A barrier must appear from both sides; object 14's dip
appears from one base and not the other, so it is local structure conditional on
chain 3's globals, not a branch.

**Withdrawn, therefore:** the second-anchor reading of 2026-11-30 (`psi` winding
past `+3pi/2` giving `cos psi = 0` a second solution, "Observed"). The
disjoint-interval test that produced it cannot distinguish a branch from a
conditional optimum that moves with the globals, and the path measurement says
it is the latter. The 2026-11-25 entry's flag on that degeneracy goes back to
untested. Also withdrawn: "flat ridges" for objects 30 and 38 from the entry
above -- nothing here is flat. `x_psi.30` has posterior sd 1.344 against 11.547
for the uniform box, 0.116 of the prior, 2.3x the 60-object median of 0.586;
`x_psi.38` is 0.380, BELOW that median.

**The vocabulary, fixed, with the discriminator for each.** A *ridge* is one
connected high-density region, long in some directions and narrow in others,
with no density minimum along it: slow but not trapped, cured by rotation or
metric. A *barrier* is two local maxima with lower density between them, seen
from either side: needs tempering or enumeration. A *flat direction* has its
width set by the prior rather than the data. *Conditional dependence* is one
block's optimum moving when another block moves: cured by a rotation spanning
both. Anisotropy, on the non-degenerate subspace -- each `sum_to_zero` block
contributes an exact null direction, and leaving it in gave a spurious 1.9e8:

```
  14 global coefficients                      148 : 1
  + d_dev                        (73 free)    167 : 1
  + d_dev + x_psi_dev           (132 free)    383 : 1
```

So the whole thing is **one ridge in the joint space at 383:1**, its long axis
mixing global with per-object coordinates -- the same object as the 0.79 to 0.86
coupling. The four chains are at different points along that one axis. This
makes the wider `R` the only one of the three candidate levers that addresses
what is actually there, and it removes the per-object branch-counting statistic
proposed for the ladder: crossing counts and anisotropy replace it.

### What to rotate is not `R`: six cross-block directions, and a shear rather than a rotation

`R` is `(Ka-1)+(Kq-1)+Kc+Kpsi` square -- 34 at `Kc = 8` -- and multiplies
`w_coef` alone (`stan/hier_rot.stan:374`), so every direction it reaches lies
inside the coefficient block. The comment at line 103, that whitening the
per-object blocks changes nothing, is true and beside the point: the slow axis
is the cross term between the blocks, which neither whitening touches.

**The coupling is low rank and survives cross-validation.** Canonical
correlations between the 14 coefficient coordinates (`z_a`, `b_til`) and each
per-object block's 59 free directions, fitted on chains {1,2} and evaluated on
{3,4} and swapped, `kc8-k812-n60` post-warmup:

```
   block        mode  in-sample  held-out  swapped
   d_dev          1      0.978     0.975    0.975
                  2      0.678     0.643    0.611
   x_s            1      0.949     0.946    0.939
                  2      0.794     0.677    0.729
   x_p_dev        1      0.926     0.915    0.909
                  2      0.783     0.676    0.717
   x_psi_dev      1      0.609     0.491    0.455    marginal
   c_dev          1      0.550     0.329    0.266    marginal
   null, per-object rows permuted: 0.238   (analytic (sqrt p + sqrt q)/sqrt n = 0.26)
```

Three blocks, one strong direction each and a weaker second: **six directions,
not 180.** The global side of the leading pair is dominated by `z_a.1` at
-0.633, then `z_a.5` and `b_til.1` -- the coordinate with the run's worst R-hat,
1.104. Canonical correlations are biased upward on autocorrelated draws, which
is why the held-out column is the one quoted; `x_psi_dev` and `c_dev` lose most
of their leading correlation out of sample and are not candidates.

**The implementation is a shear, and needs no declaration changed.** Rotating
across the per-object blocks would mean replacing `sum_to_zero_vector` with free
vectors and rebuilding the constraint and its Jacobian by hand. Instead keep
every declaration and make the coefficient block a residual:

```stan
vector[6] u = [dot_product(Ld1, d_dev), dot_product(Ld2, d_dev),
               dot_product(Ls1, x_s),   dot_product(Ls2, x_s),
               dot_product(Lp1, x_p_dev), dot_product(Lp2, x_p_dev)]';
vector[n_a + n_b + n_c + n_d] raw = R * (w_coef + L * u);
```

`(w_coef, u) -> (raw, u)` is triangular with unit diagonal, so the determinant
is 1 and the Jacobian constant -- the same argument the line-103 comment makes
for `R`. The posterior over every derived quantity is unchanged and `w_coef`
becomes the part of the coefficient block not predictable from the per-object
coordinates. `w_coef` carries no declared bound, so no box and no sum-to-zero
constraint is disturbed.

**Expected gain, as conditioning only.** A plane at correlation `rho` has
condition `(1+rho)/(1-rho)`: 79 at 0.975, 36 at 0.946, 22 at 0.915 -- up to ~79
in that plane, ~9 in step size. The 2026-11-30 `kc8` entry's caveat stands: the
curvature instrument predicts `eps` and trajectory length and has a measured
record of not predicting effective sample size per gradient. Not built.

### `R` is the identity in every run on the ladder, and that is where the prize is

Asked why a constant matrix in the `data` block can help convergence when the
posterior is invariant under it. It helps because **the sampler is not
reparameterisation-invariant although the posterior is.** `R` does not act on
data; it multiplies the parameter vector (`raw = R * w_coef`,
`stan/hier_rot.stan:374`) and is declared as data only to be constant. The
metric is `diag_e` (`runs/kc8-k812-n60/chain-1.log`), which rescales coordinates
but cannot rotate them, so HMC here is invariant under coordinate-wise rescaling
and not under general linear maps. `R` turns a rotation the metric cannot
perform into a rescaling it can. Under `dense_e` it would buy nothing.

Condition of the diagonally-preconditioned covariance on `kc8-k812-n60`'s draws,
and the leapfrog count it implies as `sqrt(cond)`:

```
  coefficient block alone (34 coords), R = I            cond   294,201   steps ~  542
  coefficient block alone, R whitens it IN-SAMPLE       cond         1   steps ~    1   <- idealisation, see below
  joint (34 + d_dev, x_s, x_p_dev, x_psi_dev, c_dev)
                                          R = I         cond 1,631,870   steps ~ 1277
  joint, R whitens the coefficients                     cond    39,081   steps ~  198
  joint, R whitens + each per-object block whitened      cond     1,403   steps ~   38
```

The posterior over every derived quantity is identical in all five rows.

**Corrected, same day.** Two claims in the paragraph this replaces were wrong.
(1) The `cond 1 / steps 1` row is **in-sample** whitening, by the sample
covariance of the very draws then measured; no fixed `R` from a pilot delivers
it. The figure the line-102 comment already carries is the honest one: 2.4e5 to
**7.0e3**, steps 485 to 84, **5.8x**. (2) `R = I` in `kc6`, `kc8`, `kc10` and
`qbar-gfix` is verified in each `data.json`, but it is the documented default --
line 97 reads "identity unless a preconditioner has been built" -- and this
change has already been built and run: the 2026-11-25 entry's table has `whiteR`
realising **1.57x** and line 2351 prices the data-measure variant at **1.8x** on
the joint `[c,d]` block. So this is a tried change with a realised 1.57 to 1.8x,
not an unclaimed 6.5x, and the suggestion that it might justify restarting the
two running rungs is withdrawn. The predicted-6x against realised-1.57x gap is
the standing caveat itself: conditioning predicts `eps`, not ESS per gradient.

**Withdrawn: the rank-6 cross-block shear of the entry above.** Direct
measurement gives **1.08x** in steps, not the ~9x projected from
`(1+rho)/(1-rho)`. That formula prices a plane in isolation; the condition
number is set by the extreme eigenvalues of the whole space, and removing one
tilted plane does not move them. The two most constrained directions are 99.2
and 96.9 percent **inside** the coefficient block, where `R` already reaches, so
the cross-block coupling was the wrong target. The 1,403 left after every block
is internally whitened is cross-block and high rank -- 86 of 191 directions
below eigenvalue 0.1 -- so no low-rank shear reaches it; that part wants a
supplied dense `metric_file` from a pilot, not `dense_e`'s adaptation of a
400x400 metric from 500 warmup draws.

The conditioning caveat stands: this predicts `eps` and trajectory length, not
effective sample size per gradient.

---

## 2026-12-03 — xgq-kc8-k812-n60: the centred gauge on both pairs, finished

`runs/xgq-kc8-k812-n60`, launched 2026-12-01, finished 2026-12-03 10:29 UTC.
**`stan/rot_xgq.stan` is the program of record from this entry on**; `hier_rot`
stays in `stan/` as the comparison it was measured against.

### Inputs

| | |
|---|---|
| commit | `32b40f5` — `stan/rot_xgq.stan`, `scripts/xgq_inits.py` |
| program | `stan/rot_xgq.stan` — `hier_rot` with Eq. (gauge)'s two orthogonality conditions replaced by `sum x_p = 0` and `sum x_psi = 0`; `mu_x_p`, `mu_x_psi` deleted |
| data | `kc8-k812-n60/data.json` copied unchanged: 60 objects, 3682 epochs, `Kpsi = 12`, `Kq = 8`, `Ka = Kc = 8`, `qbar_on = 1`, `R = I` |
| inits | `kc8`'s four, mapped by `b_til = b + mu_x_p a`, `d_til = (d_0, d) + mu_x_psi (c_0, c)` |
| gate | per-object `ll_sn` equal to 1e-8 and `log_prob` (jacobian=0) differing from `hier_rot`'s by exactly `2 * 0.5 log(2 pi)`, all four chains, before launch |
| command | `./stan/rot_xgq sample num_samples=500 num_warmup=500 save_warmup=1 adapt delta=0.8 algorithm=hmc engine=nuts max_depth=12 id=$c random seed=1 ...` |

Same posterior as `kc8` in other coordinates: the forward map is bit-identical
at corresponding points, 398 unconstrained coordinates against 400.

### Result, 500 sampling draws per chain, same estimator on both

| | xgq | kc8 (`hier_rot`) |
|---|---|---|
| max split R-hat, 44 globals | 1.064 | 1.111 |
| globals above 1.01 / 1.05 / 1.1 | 24 / 2 / 0 | 30 / 7 / 1 |
| min / median bulk ESS | 78 / 410 | 27 / 285 |
| max R-hat, per-object `x_psi_rel` | 1.027 | 1.034 |
| max chain separation z / min median crossings | 0.64 / 78 | 0.74 / 66 |
| sampling divergences | 0 | 3 |
| gradients | 7.70M | 8.18M |
| ESS per 1e6 gradients: `lp__`, summed ll, `d_0` | 50, 48, 64 | 43, 43, 46 |
| ESS per 1e6 gradients: `mu_delta`, `x_p_bar`, `x_psi_bar` | 14, 22, 59 | 13, 20, 32 |

`kappa0`, `d` and `x_psi` are not compared: they are defined about a different
reference curve in the two gauges.

**Verdict.** One solution, converged in the bulk (`lp__` and summed ll R-hat
1.007; second-half ll of the four chains within 3.3 of each other against a
within-chain sd of about 17). It misses R-hat <= 1.01 on 24 of 44 globals; the
worst are the traversal departure shape and its partners, `a_rel.4` 1.064,
`a_rel.1` 1.056, `a_rel.3` 1.045, `mu_delta` 1.043, `b.1` 1.038. Better than
`hier_rot` on every measure, but by 1.1x per gradient only on the slowest
directions; the clear gains are `x_psi_bar` 1.8x, `d_0` 1.4x and no divergences.
Centring removed the copy of the departure-shape wobble into the mean functions;
it did not speed the departure shapes themselves. Chain 3 sat at the 4095 cap on
100 percent of its sampling draws and chain 1 on 96, against 74 to 82 for 2 and 4,
so the trajectory this direction wants is still unmeasured.

**Not burn-in.** Dropping the first 50, 100, 200 sampling draws raises the max
R-hat, 1.062 -> 1.088 -> 1.097 -> 1.103 at 476 draws (`kc8` does the same), and
quarter-by-quarter summed ll shows no approach from below in any chain. The
visible drifts are late excursions along the slow direction (chain 2's
`mu_delta` 0.94 -> 0.69 in the last quarter).

**One bimodal object.** Of 360 per-object quantities only `x_psi` of
ZTF19acjtkha (object 14) is bimodal: x_psi about -2.6 (70 to 93 percent of draws)
and -7.7 with `delta_t` 0.9 against 1.2 d, the minor mode 2 nats better in ll.
Its g light curve has no epoch between +18.5 and +35 d. `kc8` shows the same
split; every chain visits both modes, switching 3 to 8 times, so the minor mode's
weight (0.07 to 0.30 by chain) is poorly measured. A posterior feature, not a
sampler defect; watch for more such objects at the full training set.

Decision (Alex, 2026-12-02/03): promoted on "clearly beats `hier_rot`" with the
1.01 bar carried to the full training set; stage 4 held while sampler efficiency
along the traversal mode is searched for. The warm start for a larger sample is
`scripts/xgq_scale.py` (`38f5003`), gated to 1e-11 in per-object ll at 120 and
442 objects.

## 2026-12-03 — speed and convergence of `rot_xgq` without changing the model: a 2.25x cheaper gradient, and a rotation `R` worth 13 to 21x in ESS per gradient

All measured against `runs/xgq-kc8-k812-n60` (2000 sampling draws, 7.52M
gradients). ESS is rank-normalised split bulk ESS (Vehtari et al. 2021), and it
reproduces that entry's xgq figures: `lp__`, `mu_delta` and `x_p_bar` read 50, 15
and 22 per 1e6 gradients against 50, 14 and 22.

### 1. Vectorised forward map: same density, 2.25x cheaper gradient

`partial_sum_floor_rot_fast` (`stan/dgsn_functions.stan`) is the scalar path
with the Legendre series summed by Clenshaw over all of an object's quadrature
nodes at once, and `T pc` formed once per object instead of an 11 x 11 product
at each of `J` nodes per epoch. `rot_xgq`'s model block now calls it; generated
quantities keep the scalar path.

| gate | result |
|---|---|
| `scripts/check_fast_forward.py`, CmdStan `log_prob`, 6 draws | max \|d lp\| 7.3e-12, relative gradient 5.6e-13 |
| two NUTS transitions, same init, seed, metric, step | identical `lp__`: -31419.496, -31416.862 |

CmdStan 2.39, `STAN_THREADS`, 4095-leapfrog transitions, 4-core 2.3 GHz Xeon:
63.7 ms per gradient scalar, **28.3 vectorised**, 7.3 vectorised at 4 threads.

### 2. The step size is set by one fixed direction, and `R` removes it

The `-Hessian` of `lp` at 24 xgq draws (JAX, below), in posterior-sd units:

```
  top eigenvalue        3.9e5 +- 3%      direction d_til.1 +0.70, d_til.3 +0.67 (98.9% d_til)
  |cos| between draws   >= 0.997 over all 24
  second               1e4 to 6e4         z_c.1 + z_c.3, direction NOT stable (|cos| down to 0.07)
  softest (> 0)        3e-3 to 7e-2       x_p_dev, x_s, x_psi_dev, d_dev: the traversal mode
```

`eps ~ 1/sqrt(lmax)` is 1.6e-3, and xgq adapted 1.4e-3 to 1.9e-3. Under the
centred gauge, unlike the 2026-11-23 measurement at `hier_full`, the stiff
direction is fixed, so a constant rotation reaches it. `R` (data that `rot_xgq`
already reads, `R = I` in every run so far) is set block-diagonal from the
eigenvectors of the mean `-Hessian` in each of the four slices `z_a`, `b_til`,
`z_c`, `d_til`: orthogonal, constant Jacobian, same posterior.
`scripts/xgq_rotation.py` builds it from a run's draws, or with `--at` from a
directory's starts (stage 4: `xgq_scale.py`'s output); from xgq's kc8-mapped
start it finds the same two stiff directions to |cos| 0.998 and 0.985.

Screen (largest eigenvalue, posterior-sd units, median of 24 draws): `R = I`
3.97e5; eig of `d_til` only 2.25e4; `d_til` and `z_c` 7.35e3; all four slices
4.89e3 (max 5.05e3); whole 34-block 4.09e3; whitening by the coefficient
posterior covariance 5.52e3.

**Why the 2026-11-23 probes saw nothing.** Every probe in that entry ran with the
step size held at the value adapted under the old metric (1.19e-3). A metric or
rotation that removes the stiff direction pays off only through a larger step,
which those probes did not allow.

**Sampled.** Metric = variance of xgq's draws in the rotated coordinates, step
fixed; a scan from xgq's last draw gave accept 0.99 / 0.99 / 0.92 / 0.78 at
0.003 / 0.006 / 0.012 / 0.024 with 2047 / 1023 / 511 / 255 leapfrogs. Two runs at
step 0.018:

| | xgq | CmdStan, `R` | JAX, `R` |
|---|---|---|---|
| draws per chain | 489 | 116 to 150 | 600 |
| gradients per draw | 3845 | 323 | 297 |
| divergences | 0 | 0 | 0 |
| max R-hat, 365 constrained parameters | 1.064 | 1.188 | **1.042** (0 > 1.05) |
| min ESS | 69 | 15 | 93 |
| ESS / 1e6 grad: `mu_delta` | 16 | — | **208** |
| `a.1` (\|a.1\|) | 12 | — | 218 |
| `d_dev.6` / `.10` / `.12` | 9 / 10 / 11 | — | 189 / 187 / 168 |
| `b_0` | 60 | — | 522 |
| `lp__` | 50 | — | 512 |
| worst quantity | `d_dev.6` | `d_dev.12` | `x_psi_dev.14` (bimodal) |

JAX means of those quantities sit within 0.09 xgq posterior sd of xgq's. The
CmdStan arm was stopped short to free cores; its gains read 9 to 29x on the
same quantities at 116 draws, R-hat not yet settled. Neither arm used Stan's own
adaptation: `runs/xgq-R-k812-n60` (Mac, 500 + 500, adaptation on, from xgq's
last draws, metric initialised as above) is the run that tests that.

**What is left.** Object 14's two solutions (`x_psi_dev` near +2.8 and +8.0
here) are now the slowest quantity. A Metropolis move translating that object's
six parameters by the mean offset between its modes was accepted 1 time in 2400:
the modes differ in shape as well as place, so a fixed translation lands off the
typical set. Not pursued.

### 3. The Grassmannian, in the centred gauge: one chart left, worth about 1.4x

Under `<x> = 0`, `Psi_0` and `q_0` are free vectors, so what `rot_grass` fixed in
the orthogonal gauge (projection, a frame dragged by its partner) is already
absent. What remains is each mode's direction, a point of projective space,
which `rot_xgq` reaches by normalising a std_normal vector whose radius spans
1.4 to 3.9 (5 to 95 percent) and scales the angular curvature by 1/r^2.
`stan/rot_xgq_chart.stan` samples the direction on a gnomonic chart about the
posterior mean direction, density `(1 + |y|^2)^(-n/2)`, the same law: lp
differs from `rot_xgq`'s by exactly the two restated prior terms (to 1e-11 at 16
mapped draws), and the `(c, x) -> (-c, -x)` mirror is gone. Hessian screen:
lmax unchanged (3.89e5 against 3.9e5), median sqrt(cond) 5793 to 4165, about
1.4x. Recorded, not recommended over `R`; the two compose.

### 4. A JAX port, for GPUs and for samplers Stan does not offer

`rot_xgq`'s transformed data, constraints, model block and forward map in JAX
(on the speed branch under `jax/`): lp agrees with Stan to 1e-11 and the gradient
to 1e-12 at stored draws, and BlackJAX NUTS from xgq's last draws with xgq's
metric and step reproduces its posterior (all 394 unconstrained means within
0.18 posterior sd at about 85 draws per chain). On one CPU core a gradient costs
4.6 to 6.6 ms against the vectorised Stan's 28.3; with `R`, a 600-draw chain
takes 12 minutes on one core. Chains vmap, which is the route to many chains on
a GPU; not yet measured on one.

### 5. `runs/xgq-R-k812-n60`: `R` under Stan's own adaptation

CmdStan `rot_xgq` (vectorised map), `R` from `scripts/xgq_rotation.py` on xgq's
draws, starts = xgq's last draws, metric initialised to the variance of xgq's
draws in the rotated coordinates, then 500 warmup (adaptation on, Stan's
default windows) + 500 sampling, `max_depth 12`, one thread per chain, four
chains on the Mac alongside other runs. Same estimator as xgq's entry, xgq at
its 489 clean draws per chain:

| | xgq | xgq-R |
|---|---|---|
| adapted step | 1.4e-3 to 1.9e-3 | 1.21e-2 to 1.33e-2 |
| gradients per draw | 3845 | 502 |
| divergences, sampling | 0 | 0 |
| max R-hat (constrained, excl. `w_coef`) | 1.064 | 1.056 (7 > 1.05, 74 > 1.01) |
| min ESS / 1e6 grad | 9.2 (`d_dev.6`) | 90.5 (`x_psi_dev.14`) |
| ESS-per-gradient gain, all quantities | — | median 8.5x, min 4.0x |
| gain on `mu_delta` / `a.1` / `x_p_bar` / `d_dev.6` / `lp__` | — | 12.2 / 11.5 / 9.5 / 13.5 / 5.8x |
| object 14, minor-mode switches (4 chains) | 33 | 17 |
| object 14, `x_psi` ESS / 1e6 grad | 14.8 | 96.2 |

Same R-hat as xgq for 13 percent of the gradients. Wall time per chain was 3.5
to 3.7 h (warmup 2.1 h) on shared cores, against 38 to 40 h for xgq (scalar map, also on shared cores).
Stan's windows adapt a step 15 percent smaller than the
hand-set 0.018 of section 2, which accounts for 502 against 297 gradients
per draw. Object 14 crosses between its two modes about four times as
often per gradient, and is the binding quantity. One of four chains (4) spent
under 1 percent of its draws in the minor mode, so the minor mode's weight
(xgq 0.145, here 0.087 pooled) is not yet measured to better than a factor of
two by either run.

### 6. `Kc = 12` (Ψ₁ at the same order as Ψ₀) with `R`: the bulk mixes, object 14 does not

JAX NUTS (`jax/warm_nuts.py`, cloud), `rot_xgq` data with `Kc = 12`, `R` rebuilt
from the `-Hessian` at the four starts (`z_c` slice now 11 wide), starts = xgq's
last draws with `z_c` padded by four zeros, Stan-style windowed warmup of 300
(75 | 25, 50, 100 | 50) from metric `1/diag(-H)`, then 600 draws, one chain per
core. Two sets: `adapt_delta` 0.8 (600 draws) and 0.9 (190 to 380 draws, cut
short by a container restart).

| chain (start) | delta 0.8: step, grads/draw, div / 600 | obj 14 `x_psi_dev` | delta 0.9: step, div |
|---|---|---|---|
| 1 | 0.0110, 520, 10 | ~2.8, 2 switches | 0.0106, 3 / 200 |
| 2 | 0.0106, 523, 6 | **~5.6, never left** | 0.0058, 91 / 340 (88 in the first 100), ~5.7, never left |
| 3 | 0.0105, 527, 14 | ~2.8, 2 switches | 0.0120, 5 / 190 |
| 4 | 0.0121, 149, **575** | ~3.6, 63 switches while divergent | 0.0092, 6 / 380 |

Chains 1 to 3 at delta 0.8, everything but object 14: `lp__` ESS 357 per 1e6
gradients (xgq at `Kc = 8`: 50), `b_0` 258, `c_bar` 153, `mu_delta` 59; max
R-hat excluding object 14 is 1.10 (`d_dev.10`), 1.66 on object 14's
`x_psi_dev`. Object 14's minor solution (lp about 2 nats below) is close to
absorbing at `Kc = 12`, where at `Kc = 8` the chains crossed 2 to 18 times each,
and the divergences sit with it: chain 2 diverges in its first 100 draws at both
deltas, and chain 4 at delta 0.8 failed in the same way as `hier_rot` chain 1
(step adapted on a divergent signal, short trees). The stiffest direction at
`Kc = 12` (scaled lmax 6e3 to 1e4) mixes one `b_til` eigen-coordinate with one
`c_dev` coordinate, so it falls outside `R`'s blocks.

Reading: with `R` the cost of `Kc = 12` is no longer the bulk geometry. It is one
object's two-solution structure, which needs a move between the modes (or a
measured mode weight), not a longer run.

### 7. `Kc = 12` with `R` and a jump move for object 14: object 14 fixed, objects 38 and 30 next

`jax/modejump.py`: Metropolis-within-Gibbs move on object 14's six local
parameters (`m_peak`; `c_dev`, `x_s`, `x_p_dev`, `x_psi_dev`, `d_dev` each along
`S^T e_14`, so each sum stays zero), applied once after every NUTS transition.
Proposal: equal mixture of two Laplace Gaussians (covariance x 1.3^2), each found
by Levenberg-Marquardt ascent of the conditional from a fixed start (each
solution's mean `t` in section 6's chains 1 and 2). The proposal depends only on
the other parameters, so the move leaves the posterior invariant. Same data,
starts and warmup as section 6, `adapt_delta` 0.8, 300 + 600 per chain,
`jax/warm_nuts.py --modejump`.

| chain | jumps accepted | obj 14 switches (0 to 2 in sec. 6) | obj 14 in minor solution | divergences / 600 |
|---|---|---|---|---|
| 1 | 241 / 900 | 34 | 0.14 | 0 |
| 2 | 289 / 900 | 76 | 0.14 | 363 (all after draw 200) |
| 3 | 227 / 900 | 18 | 0.02 | 12 |
| 4 | 203 / 900 | 10 | 0.01 | 20 |

Object 14 now crosses freely, including from chain 2, which started in its minor
solution and in section 6 never left it. Overall convergence did not improve, because two
other objects show the same kind of problem at `Kc = 12`:

- **Object 38.** Chain 1 sat for all 600 draws in a second solution,
  `x_psi_dev` about -0.4 against 3.3 in every other chain, with `lp` about 8
  nats lower. Max R-hat 2.3 is on this object.
- **Object 30.** Chain 2 drifted at draw about 200 from `x_psi_dev` about 13.6 to
  18 to 19, and from then on 77 to 97 of every 100 draws were divergent. The
  divergences track that region, not object 14 (82 of its 87 minor-solution
  draws fall after draw 200).

Reading: at `Kc = 12` the multimodality is per object and not confined to object
14. A per-object move would need to find every object's solutions rather
than use two known starts for one object. Object 30's drift is a separate,
divergent region at large `x_psi`, and that is a geometry problem, not a
labelling one. It is the model's box: at the divergent draws object 30's `x_psi_dev` has median 19.1
and max 20.0, against the `uniform(-20, 20)` wall on the deviations (median 14.0 at the clean draws).
`rot_xgq.stan`'s comment that "neither wall has been approached" holds at `Kc = 8` (|x_psi| to 9.6) and
fails at `Kc = 12`, consistent with the amplitude spread doubling from `Kc` 8 to 12 (2026-12-01).

### 8. `Kc = 12` with the jump on every object (`jax/modejump_all.py`): 14 and 38 mix, 59 is coupled to the globals

The per-object move runs every second link. For each object, its proposal is a mixture of
Laplace Gaussians from three fixed starts. The starts are the object's mean over sections 6
and 7, with `x_psi_dev` offset by -5, 0 and +5. They are fitted in one batched
Levenberg-Marquardt pass on the separable per-object density (that object's likelihood, the
`d_dev` prior, and the `m_peak` Jacobian). Acceptance uses the exact `logp`. About 25 percent
of object moves were accepted. Two chains were lost to an out-of-memory kill at 410 and 380
draws, caused by a diagnostic run beside them; all four are compared at 370 draws.

- Object 14 is in the minor solution 0.01 to 0.21 of the time per chain, and object 38 0 to
  0.06. Neither is stuck any more.
- Max R-hat is 1.57, now on **object 59**: chain 2 holds `x_psi_dev` near 3.6 throughout,
  chains 1 and 4 switch once from 1.2 to 3.6, and chain 3 stays at 1.1. The conditional of
  object 59's six parameters given the rest has two peaks, at `x_psi_dev` 1.0 to 1.6 and 3.9.
  Their relative height depends on the globals: at a chain-3 state the upper peak is 1.25
  nats lower, and at a chain-2 state it is 18.5 nats higher. At the chain-3 state, 45 sweeps
  of the move with 12 or 30 Newton iterations and three or five starts made no jump. A
  per-object move cannot reach a solution whose weight is set by slowly moving globals.
- Object 30 again drifted to the `x_psi_dev` wall in chain 4 (202 of its 370 draws were
  divergent, with `x_psi_dev.30` at median 19.1 at the divergences).
- ESS per 1e6 gradients over the four chains: `lp__` 87, `b_0` 223, `mu_delta` 13, `c_bar`
  24. `mu_delta`'s chain means are 0.73 to 1.13, with posterior sd 0.24.

Next: the `x_psi_dev` box widened to +-50 (Alex, 2026-12-03), with the same move.

### 9. `Kc = 12`, jump on every object, second seed set (the intended `x_psi_dev` box of +-50 did NOT take effect)

**Correction 2026-12-04.** `jax/dgsn_jax.py`'s `build` did not copy `xpsi_box` from the data into the transformed data, so `make_logp` fell back to 20 and this run had the same +-20 wall as section 8: it is section 8 with new seeds. Object 30 still reached 20.0 (chain 2). The paragraph below on object 30 is withdrawn; the object 59 reading stands. Fixed in `build`; checked: with `xpsi_box = 50`, `lp` at object 30's `x_psi_dev` = 19, 21, 25 (others fixed) reads -31372.1, -31380.8, -31431.2, against -31372.1, -inf, -inf at 20.


Same setup as section 8 (wall effectively +-20, see the correction above), new seeds. 300 + 600 per chain.

- ~~**Object 30.** It is data-bounded inside the wider box:~~ (withdrawn, wall was still 20): median 13.5 to 14.0, 90th percentile 16.6 to 17.2, max 19.3 to 20.0. Divergences are 17 to 36 per 600 draws, against 202 to 575 in a chain that reached the wall in sections 6 to 8.
- **Objects 14 and 38.** Both still mix (object 14 in its minor solution 0 to 0.18 of the time per chain).
- **Object 59.** It is the only blocker. Max R-hat 1.54 sits on its six parameters. Every switch went the same way, from `x_psi_dev` about 1.2 to about 3.6: chain 1 once (at draw ~200), chain 3 once (~350), chain 2 always high, chain 4 always low. Mean `lp__` is 6 to 10 nats higher in the high solution in the same chain. So the low solution is a metastable state inherited from the `Kc = 8` starts, not a second posterior mode of comparable weight.
- **Excluding the low solution.** Over the last 200 draws of chains 1 to 3, all in the high solution, max R-hat is 1.22 (`x_p_dev.60`, 53 > 1.05). That is too short to call converged.
- **ESS per 1e6 gradients (all four chains).** `lp__` 50, `b_0` 371, `c_bar` 86, `mu_delta` 20, `x_psi_dev.14` 73.

Next: 4 x 1000 draws continuing from the high solution (chains 1 to 3's final states, and an earlier chain-2 state), each with its chain's adapted metric and step, no warmup, same move (`warm_nuts.py --warmup 0 --adapt-from`).

### 10. `Kc = 12` continued 810 draws per chain (wall still +-20): three chains converge, one is held in object 59's low solution

Continuation of section 9 (`warm_nuts.py --warmup 0 --adapt-from`, jump on every object, the
same effective +-20 wall). Chain 1 started from a state with object 59 in its low solution
(`x_psi_dev` about 1.2). The other three started in the high solution (about 3.6).

- Chain 1 stayed in the low solution for all 810 draws, with mean `lp__` -31399 against
  -31388 to -31390 in the others. No chain in sections 8 to 10 has gone from high to low.
- **Chains 2 to 4, 810 draws each, 486 gradients per draw:** max R-hat **1.094** (`x_psi_dev.28`,
  the only parameter above 1.05; 18 above 1.01), min ESS 22. Object 28 also left an early
  transient at -7.4 to -6.1 for -4.5 within the first 100 to 200 draws, and those draws are
  included. ESS per 1e6 gradients: `lp__` 570, `mu_delta` 238, `b_0` 351, `c_bar` 533,
  `x_psi_dev.14` 178, `x_psi_dev.59` 579. Against xgq at `Kc = 8` (50 and 15 on `lp__` and
  `mu_delta`), that is 11x and 16x.
- Divergences: 34 to 51 per chain, about 5 percent. Object 30 reached 19.6 to 19.9 in every chain.
- Reading: at `Kc = 12` the posterior is one solution with metastable side states inherited
  from the `Kc = 8` starts (objects 59 and 28). The low state is about 11 nats below, so its
  posterior weight is negligible unless its volume is far larger.

Next (running): 4 x 1000 draws with the +-50 wall actually applied, from chains 2 to 4's states.

### 11. `Kc = 12` with the +-50 wall applied: object 30 needs it, object 59's two states are both real

4 x 1000 draws from section 10's chains 2 to 4 (three in object 59's high state, plus one
earlier chain-2 state), jump on every object, `xpsi_box = 50` (checked effective),
`--adapt-from`, 524 gradients per draw, 2.09M gradients in total.

- **Divergences: 14 in 4000 draws** (sections 6 to 10: 5 percent and up).
- **Object 30's `x_psi_dev` goes past the old wall.** Per chain: median 14.9 to 17.8, 99th
  percentile 23.9 to 25.5, max 25.8 to 28.4. The +-20 wall truncated real posterior mass at
  `Kc = 12`, and the divergences in sections 6 to 10 were that truncation.
- **Object 59: high to low happens too.** Chain 4 started high and went low at about draw 250,
  then switched 11 times in all and spent 0.24 of its draws high. `lp__` in the low state is
  about 10 nats lower, but the state is not negligible, so it is a second solution of real
  weight. Section 10's "leftover" reading is withdrawn.
- Max R-hat 1.315 (object 59, then `d_dev.7` 1.16), 51 above 1.05. ESS per 1e6 gradients:
  `lp__` 43, `mu_delta` 50, `b_0` 284, `c_bar` 210, minimum 4.9.

Reading: with `R`, the per-object jump and a wide enough wall, everything at `Kc = 12` mixes
except one slow switch. That switch moves object 59 together with the globals (`mu_delta`,
`d_dev.7`), at about one transition per several hundred draws per chain. A per-object move
cannot make it, because object 59's preferred solution is set by the globals (section 8).
It needs a joint move (object 59 with the globals) or tempering. If `Kc = 12` is adopted,
the `x_psi_dev` wall in `rot_xgq.stan` must widen (to 40 or more): at 20 it binds.

### 12. Object 59 at fixed globals: the Gaussian proposal is accurate, and the second solution's weight is set by the globals

`jax/m59_mass.py`: at a stored state from three chains (`Kc = 12`, `xpsi_box = 50`), each of
object 59's conditional peaks (exact `logp` on the six-parameter slice) is found by
Levenberg-Marquardt, and its mass is estimated by importance sampling, 1500 draws from a
Gaussian (Laplace covariance x 1.5^2) and from a Student-t with 3 degrees of freedom.

| globals from | log mass, high minus low (Gaussian / t) | IS ESS fraction |
|---|---|---|
| section 8 chain 3 (sitting low) | -6.02 / -6.10 | 0.34 to 0.41 |
| section 8 chain 2 (sitting high) | +18.23 / +18.23 | 0.33 to 0.41 |
| section 11 chain 4 (after going low) | upper peak absent (ascent from 3.9 reaches 1.17) | 0.30 to 0.38 |

The Laplace mass agrees with both importance-sampling estimates to within 0.1 nat at every
peak, so the proposal shape is not the limit and a heavy-tailed proposal gains nothing. At fixed
globals, object 59 is effectively unimodal: the minority solution carries e^-6 or less of its
conditional mass. The two states are two global configurations, and moving between them needs a
joint move with the globals, or tempering. (Section 8's "1.25 nats" compared peak heights of
the approximate separable density, and is superseded by these mass ratios.)

### 13. `Kc = 12` with Cauchy measurement errors, no jump moves: all four chains agree on every object

A model change, tested at Alex's suggestion. The likelihood's Gaussian in each epoch's flux
residual `r = (f - fhat)/sqrt(V)` becomes a Student-t with `nu = 1` (Cauchy), with the same
scale `sqrt(V)` and the same taper weight: `-(nu+1)/2 log(1 + r^2/nu) - log(V)/2` in place of
`-(r^2 + log V)/2` (`jax/dgsn_jax.py`, data `nu`). `xpsi_box = 50`, `R` as before, no jump
move. Starts are the section 6 starts (xgq's `Kc = 8` draws, which put object 59 low and
object 14 in either solution). 300 + 600 per chain.

**Why.** At fixed globals, object 59's 18.5-nat preference between its solutions under the
Gaussian (section 12) comes mostly from six early-rise epochs at -15 to -8 d. Their residuals
are 3 to 5 sigma in one solution and 1 to 3.7 in the other, and the top 5 epochs of 108 carry 41
percent of the |delta log L| (`jax/m59_epochs.py`).

| | Gaussian + R + jump, sec. 11 | Cauchy + R, no jump |
|---|---|---|
| divergences (sampling) | 14 / 4000 | **0 / 2400** |
| object 59, fraction in upper solution, per chain | 0.24 to 1.00 | 0.03, 0.03, 0.03, 0.03 |
| object 14, `x_psi_dev > 4.2`, per chain | 0.07 to 0.41 | 0.58 to 0.62 |
| object 38, lower solution, per chain | 0 to 0.03 | 0.98 to 0.99 |
| max R-hat | 1.315 (object 59) | **1.109** (`x_s` of several objects; 43 > 1.05) |
| gradients per draw | 524 (plus about 1x for the jump) | 539 to 585 |
| seconds per draw, one core | about 10 | about 2.6 |
| ESS / 1e6 grad: `lp__`, `mu_delta`, `b_0`, `c_bar` | 43, 50, 284, 210 | 49, 121, 201, 323 |

Under Cauchy the per-object solutions are no longer barriers. Object 59 crosses 26 to 36 times
per chain, and all four chains agree to two figures on every object's solution fractions,
from starts that under the Gaussian stuck for 1000 draws. Max R-hat 1.11 over 600 draws sits
in the `x_s` block, with no chain separation in the object fractions; more draws are needed to
call it converged. The posterior is different, because this is a different model: object 38
moves to the solution the Gaussian rejected, object 14's two solutions become nearly equal, and
object 30's `x_psi_dev` median rises from about 15 to 19.6 (max 24.8 to 28.6, so the +-50 wall
is still needed). Mean `lp__` differs from the Gaussian's by definition and is not comparable.

### 14. `Kc = 12` with Student-t (`nu = 4`) measurement errors, no jump moves: best mixing of any `Kc = 12` run

Same as section 13 with `nu = 4`. 300 + 600 per chain, 0 divergences (warmup 17 to 27 per
chain), 480 to 519 gradients per draw.

- Max R-hat **1.069** (`x_psi_dev.38`), only 2 above 1.05 and 47 above 1.01, from the `Kc = 8`
  starts with no jump move.
- ESS per 1e6 gradients: `lp__` 598, `mu_delta` 250, `b_0` 429, `c_bar` 747, `x_psi_dev.59`
  1545. Against xgq at `Kc = 8` (`lp__` 50, `mu_delta` 15), that is 12x and 17x.
- Solution crossings per chain: object 14 234 to 245, object 38 55 to 68, object 59 18 to 41.
  Fractions per chain: object 14 upper 0.54 to 0.59; object 59 upper 0.02 to 0.04; object 38
  lower 0.64 to 0.86, which is the slowest quantity and the max R-hat.
- Object 30's `x_psi_dev`: median 19.5 to 19.8, max 24.0 to 26.7. The +-50 wall is needed.

Compared with Cauchy (section 13), the object fractions are close (object 38 is less
lopsided), with fewer `x_s` R-hat problems and about 5x better `lp__` ESS per gradient. Both
change the posterior relative to the Gaussian in the same direction. Whether the early-rise
residuals that the heavy tail discounts are photometric outliers or model misfit is not settled
by this test.

### 15. `Kc = 12` with a Gaussian + outlier mixture likelihood, no jump moves: mixes as well as Student-t and keeps the quoted errors

Residuals by rest-frame phase over all 3682 epochs, averaged over posterior draws
(`jax/resid_phase.py`), show no systematic early-rise misfit: the mean residual is within
0.1 of zero in every phase bin under both the Gaussian and the Student-t. The Gaussian's 3-sigma
outliers (0.8 percent) sit mostly in the 45 epochs before -15 d (6.7 percent there). Student-t
`nu = 4` raises the beyond-3-sigma fraction to 3.1 percent at every phase and the rms by about
30 percent, so it loosens every light curve, not just the outliers.

Mixture: each epoch's likelihood is `(1 - eps) N(r; sigma) + eps N(r; k sigma)`, with
`eps = 0.01`, `k = 10` (`jax/dgsn_jax.py`, data `mix_eps`, `mix_k`). Same starts and setup as
sections 13 and 14, 300 + 600 per chain.

| | Gaussian + jump (sec. 11) | Student-t 4 (sec. 14) | mixture 1% x 10 |
|---|---|---|---|
| divergences | 14 / 4000 | 0 / 2400 | **0 / 2400** |
| max R-hat (> 1.05) | 1.315 (51) | 1.069 (2) | **1.059 (2)** |
| ESS / 1e6 grad: `lp__`, `mu_delta` | 43, 50 | 598, 250 | 306, 207 |
| object 14 upper, per chain | 0.07 to 0.41 | 0.54 to 0.59 | 0.23 to 0.33 |
| object 38 lower, per chain | 0 to 0.03 | 0.64 to 0.86 | 0.14 to 0.28 |
| object 59 upper, per chain | 0.24 to 1.00 | 0.02 to 0.04 | 0.00 to 0.02 |
| object 30 `x_psi_dev` median | 15 to 18 | 19.6 | 20.2 to 20.6 |

Crossings per chain: object 14 160 to 245, object 38 19 to 65, object 59 2 to 22. The mixture
keeps the Gaussian for 99 percent of the likelihood weight and still removes the barriers.
Its object fractions sit between the Gaussian's and Student-t's. Object 30 needs the +-50
wall under every likelihood tried.

### 16. The mixture run carried on: R-hat does not fall towards 1.01 at 730 draws

Section 15's chains continued with the metric frozen (`--adapt-from`), seeds changed, to 1130,
1000, 870 and 730 draws. The cloud container was reclaimed three times, so the chains stop at
different lengths. Every statistic below uses the first 730 draws of each chain.

| | 600 draws (sec. 15) | 730 draws |
|---|---|---|
| divergences | 0 / 2400 | 0 / 2920 |
| max R-hat (> 1.05, > 1.01) | 1.059 (2, 65) | 1.089 (8, 81) |
| worst | `x_psi_dev.38` | `x_psi_dev.13` 1.089, `x_psi_dev.38` 1.089, `d_dev.60` 1.063 |
| min bulk ESS | 69 (`x_psi_dev.38`) | 36 (`x_psi_dev.38`) |
| ESS / 1e6 grad: `lp__`, `mu_delta`, `x_psi_dev.30` | 306, 207, 161 | 334, 201, 48 |
| object 38 lower, per chain | 0.14 to 0.28 | 0.15 to 0.27 |

Object 38 crosses its two states 29 to 67 times per chain, and the per-chain fractions still
differ by a factor of two. Object 13 is broad and two-sided (10th to 90th percentile -3.4 to
+3.3 in every chain). Object 30 sits against no wall (maximum 28 against +-50), but its ESS per
gradient fell to a third. The global quantities mix well. What holds R-hat above 1.01 is the
slow switching of a few objects' `x_psi` between two states, and 2920 draws does not reach
the 1.01 bar. Trees stayed at 511 leapfrogs, with no draw saturating at depth 12.

The full training set (442 objects) was started from these chains' last states on
2026-12-04 (`scripts/xgq_scale.py --seed jax/seeds/kc12-mix-n60.json`). Carried objects
reproduce their `ll_sn` to 2e-12, and the JAX log density matches Stan's `log_prob` to 2.5e-9
against an `lp` of 3.2e5 at all four starts, 8e-15 relative. The port gate in CLAUDE.md is
now stated relative (1e-12), since `lp` grows with the sample.

### 17. Per-chip calibration terms (`kc12-mix-chip-n60`): the bulk unchanged, objects 13 and 38 still switch

Same-night pairs (under 72 min, same band) across ZTF fields/chips disagree beyond their errors.
Same-chip pairs are the control. `scripts/multifield_pairs.py` collects the pairs and
`scripts/multifield_varcomp.py` fits the variance terms, over 12,111 disjoint pairs of the
552-object analysis sample. Each extra (object, band, field/rcid) group is fitted a scale of 2.61%
(g) / 1.70% (r) and an offset of 584 / 1412 counts, beside a per-exposure 1.8% / 2.1%. Together
the two group terms are worth 2 dlnL = 526 (g) and 414 (r). `rot_xgq` now samples them per
non-reference group (`z_zp`, `z_off`, N(0, 1); Eq. chip); `N_grp = 0` is the old density.
`jax/check_chip.py` passes on the real sixty: relative lp 5.7e-16, gradient 8.4e-13, and z = 0
gives the old density exactly.

Run: the sixty from `jax/seeds/kc12-mix-n60.json` (section 16's last states) with z = 0, the
seed's metric padded with 1, 300 warmup + 730 draws per chain, mixture 1% x 10, box 50.
There are 73 groups over 35 objects.

| | sec. 16 (no chip terms), 730 draws | with chip terms, 730 draws |
|---|---|---|
| divergences | 0 / 2920 | 0 / 2920 |
| max R-hat (> 1.05, > 1.01) | 1.089 (8, 81) | 1.096 (4, 84) |
| worst | `x_psi_dev.13`, `.38` | `x_psi_dev.13` 1.096, `.28` 1.089, `.38` 1.075 |
| min bulk ESS | 36 | 29 (`x_psi_dev.28`) |
| ESS / 1e6 grad: `lp__`, `mu_delta` | 334, 201 | 408, 230 |
| object 38: lower-state fraction per chain | 0.15 to 0.27 | 0.36, 0.29, 0.00, 0.00 |
| object 38: crossings per chain | 29 to 67 | 9, 14, 2, 0 |
| sigma_b g, r (mag) | 0.029-0.031, 0.039-0.042 (seed's last states) | 0.0258, 0.0393 (median) |

For this run, the lower state is cut at the density minimum of the pooled draws: 2.58 for
object 38 and 1.05 for object 13. Section 16 gives no cut, so the fractions compare only roughly.

The per-chip terms do not resolve the slow switching.
- Object 13 sits on one chip, so they cannot act on it.
- Object 38 now switches less, and two chains never visit its lower state. Its upper mode moved
  from about 3.3 to 4.7.
- Its g offset is the sample's most significant group term, z_off = -2.17 +- 0.83, about -1270 counts.
- Most group terms stay near their prior: the posterior sd has median 0.80 for z_zp and 0.86 for
  z_off.
- sigma_b falls by about 0.004 mag in g.
- The global ESS-per-gradient gains are inside the 2x run-to-run spread, so they are not a
  measurement.

#### 17b. The same run at 8 chains x 3000 draws: max R-hat 1.050, two genuine two-state objects

c1-c4 continue from 730 draws on their frozen metric. c5-c8 start fresh from the same starts with
seeds 5-8 and 300 warmup. Every chain has 3000 draws, 0 divergences and 511 leapfrogs per draw.

| 8 chains, first | 730 | 1500 | 3000 |
|---|---|---|---|
| max R-hat | 1.132 | 1.059 | 1.050 |
| count > 1.05, > 1.01 (of 550) | 4, 85 | 1, 11 | 0, 4 |
| min bulk ESS | 45 | 104 | 216 |

At 3000 draws the worst are `x_psi_dev.38` 1.050, `c_dev.38` 1.038, `x_psi_dev.13` 1.032,
`d_dev.38` 1.012 and `z_off.48` 1.009. c1-c4 alone reach max 1.029.

ESS per 1e6 gradients at 3000 draws (12.3e6 gradients):

| `lp__` | `b_0` | `c_bar` | `mu_delta` | `sigma_b` g, r | `w_coef` min |
|---|---|---|---|---|---|
| 364 | 319 | 393 | 168 | 1250, 1640 | 101 |

Each lower state is cut at the density minimum of the pooled draws.
- **Object 28 is unimodal.** The density at the putative cut is 0.99 of the lower peak, and each
  chain crosses it 1000+ times. Its R-hat is 1.007 with ESS 911, so its 730-draw showing was only
  short-chain ESS.
- **Objects 13 and 38 are genuinely two-state.** At the cut the density falls to 0.11 of the
  lower peak, and every chain visits both states.
  - Object 13: modes -3.6 and +2.8. The lower fraction is 0.29 pooled, 0.13 to 0.43 per chain,
    with 12 to 81 crossings.
  - Object 38: modes +0.25 and +4.6. The lower fraction is 0.16 pooled, 0.04 to 0.31 per chain,
    with 6 to 45 crossings.
- **sigma_b** is g 0.0257 [0.0247, 0.0269] and r 0.0393 [0.0381, 0.0405] mag.

With the per-chip terms, length alone brings the sixty under 1.05 everywhere. 1.01 is not reached,
and what remains is the slow switching of objects 13 and 38. Output:
`/tmp/dg-chip/runs/kc12-mix-chip-n60` on the Mac, report `scratch/chip_report_8x3000.txt`.

## 2026-12-04 — the validation sample out of sample, at the K = 8 globals

`runs/oos-xgq-R-k812-n60` (gitignored; a copy is kept outside the repository).
The 110 objects of `training_split()`'s validation set, none of them in the
training run's 60, each fitted by `stan/rot_oos.stan` at 40 stored draws of
`xgq-R-k812-n60` (10 per chain), the globals held fixed and the traversal anchor
rebuilt from the training epochs: the cut posterior, the object never acting on
the globals. `scripts/oos_fit.py --G 40 --samples 10 --warmup 120`: 1600 draws
per object, 10166 s on four cloud cores.

**The harness first.** At the training run's own parameters `rot_oos` gives the
same `ll_sn`, `chi2_sn` and `resid_z` as `rot_xgq` to 1e-13, and `viz_rot.stan`
with the anchor passed as `anc_*` reproduces `rot_oos`'s `resid_z` to 2e-9.
Training objects 1, 14, 30 and 50 refitted out of sample
(`runs/oos-check-k812`, `scripts/oos_check_train.py`) land within 0.23 training
sd of their training means on every local, with widths 0.90 to 1.06 of the
training ones; object 14's `x_psi` is 1.24 wider, its second solution.

**The fits.** No divergences; worst R-hat across chains 1.024; no copy at the
`x_p` or `x_psi` wall (largest |x| below 15); posterior `delta_t - mu_delta`
mean 0.06, sd 0.63 d. Standardised residuals of the held-out epochs are flat in
phase and arclength with binned rms 0.8 to 1.3, as in training.

**A far solution in Delta t.** The per-object density has optima where Delta t
moves the data out of the phase window, the taper then dropping each departed
epoch's chi2 *and* its log V, which outweighs N(0, 3 d). The starts are placed at
Delta t = 0 and optima beyond 3 d_sd are discarded, as training's SALT2-placed
starts never reach them. Two of 110 have one: ZTF18abuqugw (+22.4 d, 444 nats
above the kept optimum, 96 percent of epochs tapered) and ZTF19aathcvn (-59.4 d,
1141 nats). ZTF18abuqugw's kept solution is itself poor: Delta t +5.4 d with 13
percent of epochs tapered, x_s 1.5 below every other object. The likelihood
rewards leaving the window; the d prior is what holds it.

**Against SALT2, downstream.** Pearson r with catalogue x1: x_s +0.05, x_p
-0.75, x_psi +0.28; model colour with catalogue c +0.84 (n = 110).

**Absolute g at the kappa zero.** `scripts/oos_dispersion.py`. The mean track's
zero of kappa in [+10, +20] d is +16.71 d (16-84 percent +16.55 to +16.89 over
the 40 copies, one zero in every copy). mu(z) flat LambdaCDM Om = 0.3; Milky Way
R_g = 3.267, R_r = 2.204 synthesised for the P48 curves on SF11's scale (F99,
R_V = 3.1, 7000 K, x 0.86, x 1.0408 so that Bessell B, V reproduce SF11's
Landolt values); the model colour de-reddened by (R_g - R_r) E(B-V). ML intrinsic
sigma with per-object posterior and peculiar-velocity errors, median over
copies (stat error; spread over copies), at v_pec = 250 km/s:

| standardised on            | sigma_int | stat  | globals |
|----------------------------|-----------|-------|---------|
| nothing                    | 0.649     | 0.044 | 0.007   |
| colour (beta 2.64)         | 0.391     | 0.028 | 0.009   |
| colour, x_p                | 0.295     | 0.023 | 0.011   |
| colour, x_p, x_psi         | 0.294     | 0.022 | 0.010   |

v_pec 150 to 300 km/s moves these by under 0.003. Robust (MAD) sd of the
colour + x_p residuals 0.25; two objects are 1.3 to 1.5 mag bright,
ZTF19aafmfxg (91T) and ZTF18abuqugw (above); without |r| > 0.6 (4 objects) the sd
is 0.24. The residuals still correlate with catalogue x1 (-0.35) and with z
(-0.29). Not 0.14: at this phase and K the model's own parameters standardise to
about 0.29, and the statistical error at N = 110 is 0.022, close to
sigma / sqrt(2N).

Addendum, same day. **x_s and x1.** x_s alone does not follow catalogue x1
(r = 0.05), but each object's ln ds/dp at fixed phase does: -0.81 at -12 d, -0.85
at -6 d, +0.68 at 0 d, -0.84 at +6 d, -0.72 at +20 d, and arclength travelled
from -12 to +30 d -0.89. x_s is the log speed against an anchor averaged over
epochs on both sides of peak, where a time stretch moves the speed in opposite
directions; x1 regressed on (x_s, x_p) gives r = 0.85, x_s and x_p themselves
correlated -0.54. Adding x_s to the standardisation: colour + x_s + x_p 0.245
(0.019); without ZTF18abuqugw colour + x_p 0.259 and colour + x_s + x_p 0.243.
SALT2 Tripp on the same 110 (catalogue x0, x1, c with covariance; same mu, v_pec
and estimator): 0.212 (0.017), alpha 0.117, beta 3.05; colour only 0.244; robust
0.19. SALT2's residuals correlate with z at -0.29 as ours do, and the two sets of
residuals with each other at 0.61.

Addendum, same day. **Milky Way coefficients from the model itself.** The
reddening applied to each model quantity, measured by reddening the floors'
templates and refitting (F99, R_V = 3.1, x 0.86): colour R_g - R_r = 1.03 (0.02),
m_peak R_g = 3.17, m_g at the kappa zero 3.16 (0.01). With the additional
x 1.0408 Bessell-to-Landolt calibration used above these become about 3.29 and
1.07. Decided the same day: no 1.0408 factor; the SF11 recipe applied to the
ZTF bandpasses themselves, 3.16 and 1.03, now `oos_dispersion.py`'s defaults.
The direct column is the final table and supersedes the 3.267 / 2.204 numbers
above (which differ by under 0.001).
`oos_dispersion.py --R-g-p0 --R-gr`, v_pec = 250 km/s:

| standardised on          | 3.16 / 1.03 (final) | 3.29 / 1.07 |
|--------------------------|-------------|-------------|
| nothing                  | 0.649       | 0.649       |
| colour                   | 0.391       | 0.391       |
| colour, x_p              | 0.296       | 0.295       |
| colour, x_p, x_psi       | 0.294       | 0.294       |
| colour, x_s, x_p         | 0.245       | 0.244       |
| colour, x_s, x_p, x_psi  | 0.245       | 0.244       |

colour, x_s, x_p on the direct scale: stat 0.019, spread over globals 0.008.
DR2's mwebv_err is zero throughout; a correlated SFD error of 16 percent of E
moves sigma_int by about 0.001. Outputs `dispersion` (final, = `dispersion-Rg3.16`), `dispersion-Rg3.29`.

---

## 2026-12-11 — stage4-gr-stable: Stage 4 on 441 objects, `g` and `r`, normal amplitude prior

`runs/stage4-n441/xgq1n-n441` (gitignored), finished 2026-12-11. Tag
`stage4-gr-stable`. The first 400-plus-object fit with no global modes and no
divergences, and the stable reference for the `g`/`r` model. It is **not**
converged to R-hat 1.01, and object 153 sits in its lesser state — see Known gaps.

### Inputs

| | |
|---|---|
| commit | `90ee34d` (code run); this entry and its scripts are the tag's commit |
| program | `stan/rot_xgq1n.stan`: `rot_xgq`, `Kc = 12`, per-chip `z_zp`/`z_off`, 1% outlier mixture, `x_psi_dev ~ normal(0, s_psi)`, `s_psi ~ normal+(0, 10)` |
| sampler | `jax/warm_nuts.py --model xgq1n`, BlackJAX NUTS, jax 0.12.1, blackjax 1.7.1; `jax/check_xgq1n.py` matches Stan `log_prob` to 4e-16 (lp) and 6e-13 (gradient) |
| selection | `training_split()[0]`, 441 objects: the 442 less ZTF18aamlhee, which fails `peak_anchored` (no `g` or `r` before +16.9 d rest frame); validation 110, hash `2ef464e948`, unchanged by the cut |
| `data.json` | sha256 `b351dcad10403702…`, 31933 epochs, `N_grp` 482 |
| `names.json` | sha256 `0c27aa90b8fd336c…` |
| seed | `jax/seeds/kc12-mix-chip-n60.json` (sha256 `2d1a8c809352545d…`), from `runs/xfer/kc12-mix-chip-n60` chains 1, 2, 3, 6 at draw 3000 |
| `inits-1..4.json` | sha256 `44fe2142…`, `3e5118dc…`, `46d2aa5b…`, `d9443618…` |

### Commands

```
python jax/export_seed.py --data runs/xfer/kc12-mix-chip-n60/data.json \
    --chains <c1 c2 c3 c6, each draws.csv + adapt.json> --drop-chip --out jax/seeds/kc12-mix-chip-n60.json
python scripts/xgq_scale.py --train --seed jax/seeds/kc12-mix-chip-n60.json --out runs/stage4-n441/xgq1n-n441
python scripts/chip_pad_run.py runs/stage4-n441/xgq1n-n441
python scripts/xgq1n_spsi_init.py runs/stage4-n441/xgq1n-n441
scripts/stage4_launch_chain.sh runs/stage4-n441/xgq1n-n441 c        # c = 1..4
python scripts/stage4_diag.py runs/stage4-n441/xgq1n-n441 ZTF19aaujzqh
```

`xgq_scale.py`'s gate passed for every chain (carried objects' `ll_sn` to 6e-12).
Warmup 500, then 1000 draws per chain: about 7.3 h of warmup and 6.6 to 7.1 h of
draws per chain (logged 26423 s, then 50125 to 51932 s in all), four chains at once
on an Apple laptop. The run was restarted once from scratch after a reboot.

### Diagnostics (`scripts/stage4_diag.py`, 4 x 1000)

| | |
|---|---|
| divergences | 0, 0, 0, 0; every tree 1023 leapfrogs |
| max R-hat | 1.062; 9 of 3654 above 1.05, all `d_dev`; 179 above 1.01 |
| `w_coef` | max R-hat 1.050, min bulk ESS 102; chain means within 0.54 sd of each other |
| `lp__` | R-hat 1.008 |
| `s_psi` | 0.745, R-hat 1.011, ESS 465 |
| min bulk ESS | 84 (`d_dev`) |

The `d_dev` R-hats are a slow common drift: chain means of the worst thirty
differ by about 0.01 d against an object-to-object sd of 0.33 d; `mu_delta`
R-hat 1.018.

### What led here

- 442 objects, flat `x_psi` box (`rot_xgq`): two global modes, max R-hat 1.75.
- Normal amplitude prior at 60 objects: R-hat at most 1.004, the two-state
  objects 13 and 38 single-moded; out of sample on the 110 validation objects,
  fixed-phase dispersion 0.240 to 0.223 mag.
- Prior at 442 from the old modes' last draws: the global modes merged; one
  chain held object 153 in a state about 20 lp higher.
- Object 153 planted in that state: it held, but a chain moved ZTF18aamlhee 33 d
  early, past the +45 d phase limit (lp +620, 146 divergences), hence the cut.

### Known gaps

- **Object 153 (ZTF19aaujzqh) is in its lesser state in every chain.**
  `scripts/stage4_swap153.py` at each chain's final draw, everything else held:
  the `x_s` 0.13 to 0.15, `m_peak` 16.83 state is a separate local maximum, 3.9
  to 6.4 lp above the visited `x_s` 0.02 to 0.05, `m_peak` 16.89 one. A run with
  153 left out (`runs/stage4-n440`, launched 2026-12-11) measures what it does
  to the globals.
- Not converged to 1.01; extending the chains is the obvious next step.
- `g` and `r` only: the archive's `i` photometry is dropped.
