# Handoff: CMAGIC differential-geometry fit

Shared status file for the assistants working on this repository (Claude, ChatGPT/Codex)
and for Alex, who decides. Last updated 2026-12-17 by Claude.

## How to collaborate

1. **Read first.** Before starting any work, read this file, `CLAUDE.md` and
   `docs/runs-ledger.md`. `docs/tex/model-definition.tex` defines the model and overrides
   everything else.
2. **Own branch, review by PR.** Each assistant works on its own branch and opens a pull
   request; the other can review it. Do not push to another assistant's branch. The active
   fitting branch is `claude/project-thread-jrvhzc` (a Mac session also commits there).
3. **Split by task.** Avoid two assistants editing the same sampler or model code at once.
   For example: one drafts paper sections or the model note, the other runs fits.
4. **Update this file when you finish a piece of work**: status, decisions, open questions.
   Date each entry. Keep it short; detail goes in `docs/runs-ledger.md`.
5. **Decisions come from Alex.** Record a decision here only when Alex made it; otherwise
   list it under Open questions.

## Goal

A paper on a differential-geometry implementation of CMAGIC: SN Ia standardisation at a
fiducial *colour*, not a fixed phase. Getting the fit to converge comes first; paper
writing after.

## Current status (2026-12-16)

**All three models converge on the 73-SN test set** (4 chains x 1000 draws):

| model | run (Mac `runs/conv-out/`) | global max R-hat | per-object max | divergences |
|---|---|---|---|---|
| g/r/i (`rot_mean3`, Bishop frame) | `n73ba/r2` | 1.017 | 1.009 | 20 / 4000 |
| extended g/r (`rot_xgq1n`, per-object rotation) | `n73x/r1` | 1.010 | 1.027 (obj 31 slow) | 0 |
| plain g/r (`rot_mean3`) | `rc73/gr2` (trimmed priors) | 1.003 | 1.006 | 0 |

g/r/i also converges on the 60 i-rich SNe (`n60ba/r2`: 1.016, 6 divergences).

**Common recipe** (Alex's goal: one recipe for all three models):

- Bishop (parallel-transport) tangent frame, so the tangent has no chart poles
  (`jax/bishop.py`; Stan `bishop_table`/`bishop_at` in `stan/dgsn_functions.stan`).
- Soft tangent anchor at s = 0 (`d0_sd` 0.05). It fixes the time of s = 0, which is
  *not* the g peak; the g-peak time is read off the fitted curve. Mean-curve models only;
  `d0` stays free where per-object rotations exist (extended g/r).
- Data-only reference time `t_ref` (no SALT2 t0): rule v4, a peak per band, g if covered,
  else r peak shifted by the median r - g offset (`scripts/tref_rule.py`).
- Data window -15 to +40 rest-frame days from `t_ref`, no taper; linear extension of the
  curve beyond the turning range (`lin_ext`).
- Multi-start: 8 dispersed starts, drop any ending more than 10 nats below the best,
  4 chains from distinct survivors (`jax/multistart.py`), with a per-object start screen
  (`jax/obj_screen.py`; `jax/xgq_screen.py` for extended g/r). g/r/i then needs one
  re-whitening pass from the draws; extended g/r did not.
- The mean curve starts from a converged fit to the same objects; per-object starts are
  dispersed. (Caveat: with a shared curve start, start agreement tests per-object
  dispersion only, not global basins.)

**Prior-relaxation tests on the 73** (`rc73`: time-offset prior `d_sd` 3 -> 10 d,
per-object stretch/colour priors off `dev_sd` 0, i-colour prior kept `ci_sd` 1,
peak-magnitude prior kept `mpk_sd` 1):

- plain g/r: converged (row above).
- g/r/i: global R-hat 1.036 (e_til/d_til slow), 97 divergences; posterior matches
  `n73ba/r2` to 0.06 sd rms, so the priors move nothing. A re-whitened run (`gri-r`) was
  running.
- extended g/r: was sampling (slow, 511-2047 leapfrogs).
- The last two had not reported back when this file was written.

**Sample** (cut `pre10gr` with `t_ref` rule v4, the default since `5627c8c`):
436 training / 105 validation (from 441 / 110). Split lists on the Mac at
`runs/conv-out/split-pre10-v4`.

## Decisions (Alex)

- Sampling in JAX/BlackJAX, and the JAX programs define the density (2026-12-17). The Stan
  programs are kept as a cross-check; the two must agree on `log_prob` (see `CLAUDE.md`).
- Milky Way dust is subtracted after the fit: F99 x 0.86 on the ZTF bands, no Bessell-Landolt
  factor; R_g 3.16, colour coefficient 1.03.
- Per-chip zero-point dispersion goes into all analyses.
- Normal prior on `x_psi`.
- Individual exposures are kept; same-night weighted averaging is retired (2026-12-17; it was the
  plan from 2026-12-05, but all three pilot fits converged without it).
- Sample cuts: at least one g or r epoch within 10 d before `t_ref` (within the band used),
  and the peak must be covered by data.
- Main g/r analysis uses the training/validation split. The i-band comparison uses 5-fold
  CV over the roughly 127 i-rich SNe, all three models on the same folds.
- Object 153 (old 441 numbering) is treated as a known two-state object.
- Time origin is not fixed by SALT2 and need not be the g peak; anything stable will do.

## Constraints (Alex)

- Fixes must scale simply to new objects: no per-object machinery, no hand-planted starts.
- Don't cherry-pick chains as convergence evidence.
- Convergence means global R-hat. Per-object R-hat may lag if mixing is slow but not
  multimodal.
- Prior or clamp changes are fine only if their effect on results is small.
- Ask before pushing, merging or deleting runs. Don't commit test code.
- Keep the Mac plugged in; it sleeps on battery with the lid closed.

## Key files

On branch `claude/project-thread-jrvhzc` (head `5627c8c` at time of writing):

- Stan: `stan/rot_mean3.stan` (plain g/r and g/r/i), `stan/rot_xgq1n.stan` (extended g/r),
  `stan/dgsn_functions.stan` (shared forward map and likelihood).
- JAX: `jax/dgsn_jax_mean3.py`, `jax/dgsn_jax1n.py`, `jax/bishop.py`, `jax/warm_nuts.py`,
  `jax/multistart.py`, `jax/obj_screen.py`, `jax/xgq_screen.py`.
- Data and starts: `scripts/tref_rule.py`, `scripts/tref_guard.py`,
  `scripts/make_tref_seed.py`, `scripts/make_tref_gr.py`, `scripts/make_tref_xgq.py`,
  `scripts/mean3_fit_curve.py`; seeds under `jax/seeds/conv/`.
- Mac drivers: `jax/run_recipe73_mac.py`, `jax/run_recipe73b_mac.py`, `jax/run_n73x_*_mac.py`.
- History: `docs/runs-ledger.md`. Model: `docs/tex/model-definition.tex`.
- Mac runs live under `~/Projects/DifferentialGeometry/runs/`; `/tmp/conv-an` on the Mac is
  current but temporary.

## Next task

1. Collect the 73-SN prior-relaxation results (g/r/i re-whitened, extended g/r).
2. Run all three models at full scale on the 436 training objects, then out-of-sample fits
   of the 105 validation objects.
3. Launch the i-band 5-fold CV.
4. Redo the CMAGIC sigma_int at fixed colour.

## Review of implementation.tex (2026-12-17)

Wording fixes on branch `claude/project-thread-3e0bhw`, approved by Alex point by point: the extended g/r
turning gauge interval [-6, 5] mag runs past the turning interval (+-4.5), so about three quarters of
G* comes from extrapolated basis values (documented, not changed); the gauge term is a carry-over
Jacobian from hier_rot and acts as a prior on mode direction (about 5.3 nats turning, 0.8 traversal);
s = 0 is a near-stationary point of g, not the g maximum. Changing the gauge span or dropping the gauge
term would be model changes, to consider together at the next extended-model revision.

## Open questions

- Whether the Mac runs survived while its session was offline (from about 15:50 UTC
  2026-12-16).
- The g/r/i g peak on the 73 lands about 1.2 d early against the data.
- `model-definition.tex`'s gauge section is stale: it has neither the Bishop frame nor the
  anchor rule.
- The order of the full-scale runs above has not been confirmed by Alex.

Verified against the repository on 2026-12-16: all Mac commits through `5627c8c`, including
the extended g/r setup (`ab9e707`, `74f0b09`), are on `origin/claude/project-thread-jrvhzc`;
the key files above exist there.
