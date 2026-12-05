# Model note backlog

A holding file, not a document. Material raised during the evolution of
[`docs/tex/model-definition.tex`](tex/model-definition.tex) that is worth keeping but
does not belong inline while the note is still moving. Each item records the claim, why
it was raised, and whether it is settled or open.

The note is a working document for the author, whose substance is mathematics and whose
shortness is a constraint — so material moves **here** when it turns out to be argument
rather than model, and moves **back** only when it is both settled and expressible as a
formula. Not everything here is destined to return; some of it exists so the note does
not have to carry it. See the documentation convention in `CLAUDE.md`, of which this
file is a deliberate exception: it is a staging area, not a scientific document.

---

## Dust and the signal are the same logical type

**Settled.** This is the correction that reorganised the whole magnitude-space argument,
and it is worth stating once at length because the wrong version is seductive.

There are two logical types of effect, not one axis:

- **Rigid displacements.** Luminosity distance, absolute luminosity, peculiar velocity,
  per-band calibration error. Each is a fixed property of the object, its distance, or
  the telescope, so it applies the *same* displacement to every point of the curve at
  every phase. Such an effect is a map of the plane the curve is drawn on — the plane
  slides, the drawing on it does not change — and `κ` is blind to it exactly, with no
  approximation and no residual.
- **Deformations.** Host and Galactic dust, *and intrinsic SN diversity, i.e. the signal
  itself.* Both displace different parts of the curve by different amounts, and that
  bends it. No choice of ambient space and no choice of invariant separates them: a
  deformation is a deformation.

**The criterion that must not be used** is "phase-independent versus phase-dependent".
It sorts dust onto the same side as the thing `κ(s;θ)` exists to measure, so it does not
distinguish nuisance from signal at all. Intrinsic diversity *is* a phase-dependent
physical effect.

**The criterion that must also not be used** is chromaticity. A zeropoint error differs
in every band, is strongly chromatic, and still leaves `κ` untouched. This is why the
per-band calibration row is worth keeping in the note's table — it kills the tempting
"κ survives distance because distance is achromatic" story.

Dust fails to be a map of the plane not because it is chromatic but because two
supernovae passing through the same point `(m_g, m_r)` at different phases suffer
*different* displacements: the absorption a broad filter delivers depends on the spectrum
inside that filter, and that spectrum evolves.

**Consequence for the programme.** Whatever separation between dust and shape is achieved
must come from modelling restrictions and population-level assumptions, which are
substantive and falsifiable — never from the choice of ambient space.

---

## What magnitude space actually buys, and what it does not

**Settled.** Not a nuisance-free shape description. Two concrete things:

1. The quantity actually being inferred — distance — is made *exactly* orthogonal to the
   shape description. This is what allows `μ` to be free per supernova and to absorb
   peculiar velocity exactly, and it is the reason the construction can be a distance
   indicator at all.
2. Dust is *reduced* from a transformation that destroys shape outright — in flux space
   an anisotropic dilation, which takes a circle to an ellipse — to a deformation about a
   rigid part, of which the geometry removes the rigid part exactly.

Reduced, not removed. Do not overclaim `κ` as nuisance-free.

**A corollary about what is not delivered.** Since `κ` ignores *all* additive offsets, it
carries no information about absolute magnitude or absolute colour, only about how they
evolve. Both must be supplied separately: absolute magnitude by `μ`, absolute colour by
the globally fixed initial point `γ(0)`, or by `c` in rung L2c. A limitation on what the
geometry can deliver, not a defect in it.

---

## The order counting, and its two caveats

**Settled as an expectation; the numbers are open.** Same *type* is not the same *size*,
and the sizes decide whether `θ` is usable.

Split `c·u(s) = c·ū + c·δu(s)` with `ū = ⟨u⟩` and `⟨δu⟩ = 0`. The first term is a constant
vector, hence a translation, hence invisible to `κ` exactly. Only the second bends the
curve, and it is small twice over: in the reddening amplitude `c`, and in the fractional
phase variation `‖δu‖/‖ū‖`, which is small because a band-integrated extinction responds
only weakly to SED evolution inside the filter — the effective wavelength shifts by a
small fraction of the filter width, and `A_X` shifts by a correspondingly small fraction
of itself.

So there is a **hierarchy**: intrinsic diversity enters `κ` at first order (it *is* the
signal), dust at second. Expect the phase-dependent variance the geometry sees to be
dominated by intrinsic SN dispersion. This is a quantitative claim to be measured, not a
structural one to be asserted.

**Caveat 1 — amplitude dependence.** `c` is not small for the reddest objects, so the
hierarchy degrades where extinction is largest. Every diagnostic must be stratified *as a
function of* fitted `c`, never sample-averaged: an average hides exactly the regime where
the argument fails.

**Caveat 2 — shape channel only.** In the *colour* channel dust and intrinsic colour mix
at **first** order, since both shift `ū`. That degeneracy is not second order, is not
resolved here, and is the same one SALT2 confronts through `β`. Do not let a clean
shape-channel result be reported as though dust were solved.

---

## Why mixing with the signal is tolerable for the distance indicator

**Settled.** `θ₁, θ₂` will carry some dust — a second-order amount by the order counting,
but nonzero. This does *not* threaten the deliverable, and would not even if the order
counting failed.

The deliverable is a distance indicator scored on held-out Hubble residual scatter, and
for that purpose isolating physical causes is not required: if `θ₁` partly encodes
reddening, the fitted Tripp coefficients `α, β` absorb the mixture, and the residual
scatter — which is what is being measured — is unaffected by how the two contributions are
labelled. SALT2 is in exactly this position and always has been: its `c` mixes dust with
intrinsic colour, and `β` is fitted from the data rather than set to the `R_V + 1` of a
pure extinction law.

**The condition required** is only that the mixture be *stable across the sample*, since
a mixture varying systematically with redshift would propagate into cosmology. Here the
`z < 0.05` cut earns its keep for a second, independent reason: the sample spans too
little redshift for such a trend to exist, so there is no route from this contamination to
a cosmological bias. **That protection is specific to this analysis** and must be
revisited before the model is applied over a wide redshift range.

Contamination threatens *interpretation* of `θ`, not the distance indicator. Report the
two conclusions separately. Do not over-escalate this into "the interpretation programme
fails".

---

## The identifying assumption `Corr(c, θ) = 0`

**Substantive and falsifiable; status open until measured.**

Interpreting `θ` as explosion physics is a stronger goal than the deliverable. The
supporting assumption is physical: line-of-sight dust is a property of the intervening
ISM and has no causal connection to the explosion, so the two should be uncorrelated over
the population. Imposing zero sample correlation between fitted `c` and fitted `θ` fixes
the split.

This is an **identifying assumption** — substantive, falsifiable, possibly wrong — and is
of a different kind from the latent zero-mean/unit-covariance normalisation, which is a
costless gauge. It is known to be only approximate: the host-galaxy mass step couples SN
properties to host environment, and dust column is an environmental property, so a
genuine correlation is expected at some level.

**Whether it is load-bearing depends on the order counting.** If the hierarchy holds, the
shape channel is determined by the data at first order and the condition functions as a
*check* — `Corr(c, θ)` should come out small whether or not it is imposed, and finding
that it does is evidence for the whole picture. If the hierarchy fails, the condition
becomes load-bearing and conclusions about `θ` rest on an assumption rather than on the
photometry. Which obtains is measured, not chosen — so **impose it and also report the
unimposed value.**

---

## Why L2c fits an amplitude of `u(s)` rather than a constant vector

**Settled, with an honest downgrade.** A constant translation removes `c·ū` and leaves
`c·δu(s)` free to be absorbed by `θ₁, θ₂` — exactly the contamination L2c exists to
prevent, reached by a remedy that does not extend to it. So L2c is defined with the
phase-dependent displacement: `u` is precomputed once from an extinction law and a
template SED and held fixed, while its amplitude `c` is free per supernova. Same
parameter count.

**But by the order counting this is cheap insurance, not a necessity.** A constant vector
would capture most of the reddening displacement, and the refinement matters only for the
reddest objects, at the level the `Δκ` diagnostic will quantify. It is adopted because it
costs nothing, not because the fit would fail without it.

**What it costs.** The clean statement that `κ` is intrinsic under dust. Reddening becomes
a known deformation fitted in the forward model rather than a symmetry quotiented out by
the geometry.

**A second-order approximation inside the second-order term.** `u` depends on the SED,
which depends on the shape being measured, so the dust deformation and intrinsic colour
evolution are physically *coupled*, not merely similar in direction. Holding `u` fixed is
therefore itself an approximation — of the same second-order size, since it is an error in
an already-second-order term.

---

## SALT2 is structurally better placed on dust

**Settled; an honest cost of the two-band design.** SALT2's colour *law* `CL(λ)` is
phase-independent by construction, but SALT2 carries an SED, so band extinction `A_X(p)`
comes out phase-dependent automatically. This model has no SED and must import `u(s)` from
an external template. The comparison runs against the geometric model here and should be
conceded plainly rather than buried.

The mitigating point: SALT2's `c` mixes dust with intrinsic colour, so the first-order
colour degeneracy is a shared problem rather than a new defect of this model.

---

## The redshift cut does not help with dust

**Settled.** Phase-dependent extinction is a *rest-frame* effect: exactly as large at
`z = 0` as at `z = 0.1`. Phase-dependent extinction and K-corrections are the same
underlying problem — band-integrated magnitudes depend on an SED the model does not have —
but only the K-correction branch is suppressed by low redshift. The dust branch survives
the cut untouched.

The same caveat applies to the Milky Way correction: `mwebv` is known, but converting it
to `A_g(p)` and `A_r(p)` is not possible without an SED, so subtracting a constant offset
is an approximation there too — smaller only because Galactic columns at high latitude are
low.

---

## Parked from the deleted ladder and limitations sections (2026-08-21)

**Housekeeping, not argument.** The note was restructured as a Model section and its
ladder and limitations sections were removed — neither is model definition. Nothing was
lost from the durable record: the L0–L3 table lives in `CLAUDE.md`'s "The deliverable is
a ladder", the cross-validation method in the spec, and every limitations entry in
`CLAUDE.md`'s "Known limitations to keep in view". Two entries below were *new* content
with no other home at the time, and are recorded here as well as in `CLAUDE.md`.

*Superseded 2026-08-23.* `CLAUDE.md` no longer holds either section — it was pruned of
modelling choices, and both moved **here**, to "Moved out of `CLAUDE.md`" at the end of
this file. The cross-references in the paragraph above are stale and are kept only to
show where the material used to sit.

**Resist re-narrating the model in prose here.** Levels 2, 3 and 5 of the hierarchy are
now stated mathematically in the note; restating them argumentatively is the failure mode
that forced the 18→14 page cut.

### `tau` is undefined, not merely ill-conditioned, wherever `kappa_1 = 0`

**Settled.** *Rewritten 2026-08-22*: the built-in segment is gone (see the turn-on rung
entry below), so `kappa = 0` is no longer a set of positive measure by construction and
the claim is once again about **incidental** zeros. The mathematics is unchanged and does
not depend on how the zero arises.

For `n = 2` this costs **nothing**, and the recorded "curvature degenerates at
inflections" limitation does not bite at all: the Frenet system in the plane is a
rotation ODE, nonsingular at `kappa = 0`, because `N` is *defined* as the fixed
90-degree rotation of `T`, globally and independently of `gamma''`. Only the classical
definition `N ∝ gamma''/|gamma''|` fails. Integrating the ODE rather than
differentiating the curve is therefore the definition that survives, not a numerical
convenience.

For `n >= 3` it is a genuine limitation. Where `kappa_1 = 0` the osculating plane does not
exist, so `tau` is not ill-conditioned but **undefined**: whatever `tau(s)` the network
emits there is **unidentifiable** and must be reported as such. This requires a
rotation-minimising (Bishop / parallel-transport) frame, not merely an
"inflection-robust" one. It no longer compounds the `R^3` frame question, which is
**closed** — see the orientation/origin redundancy entry below.

### Incidental near-zero curvature remains a limitation

**Open.** Since 2026-08-22 this is the *only* case, the by-design segment having been
dropped: the `(m_g, m_r)` path may approach
`kappa = 0` *incidentally* near the secondary maximum of redder bands. Only this case
makes the instruction "report where along `s` curvature approaches zero" meaningful, so
the instruction survives — but it now belongs to `CLAUDE.md` and the code, not to the
note. Whether it actually occurs in the fitted window is an empirical question that no
number yet answers.

### Regularity is about speed, and is untouched

**Settled.** Decision 4(d) — coincident band maxima give `||dgamma/dp|| = 0`, hence
`ds/dt = 0`, and unit-speed parameterisation fails — is unaffected by any of the above.
A straight segment is perfectly regular: it has no turning, but it has unit speed. The
note's clause distinguishing the regularity condition from the vanishing-`kappa`
degeneracy became *more* load-bearing under the restructure, not less, and was kept.

---

## Why the latent count is `K = 2`

**Superseded 2026-08-23 — there is one shape latent, not two.** The note carries a single
`x_kappa`, and that is correct. The argument below is kept because its *structure* survives
and was reused: SALT2 parity plus a single increment. What changed is where the second
increment went. It is not a second shape latent but `x_p` in the traversal, so the model
still carries two degrees of freedom beyond SALT2 parity while `kappa` is conditioned by
one parameter alone. Read what follows as the reasoning that led there, not as the count.

*Original entry follows.* **Settled as a working value; the empirical question is what the
ladder answers.** Moved out of the note on 2026-08-21 — it is a justification of a
modelling choice, i.e. argument, not model definition.

The latent count is not fixed by the geometry: `n` fixes the number of curvature functions,
`n-1`, and says nothing about how many parameters condition them. So `K` is a modelling
choice, and ultimately an empirical one.

The working value `K = 2` is set by parity with SALT2 plus a single increment. SALT2
describes a supernova with one time-dependent shape coefficient `x_1` and one
time-independent colour `c`. In the present framework the colour is not a latent at all: it
is a translation, and translations leave `κ` untouched (`eq:transinv`), so it conditions
nothing. That leaves one latent to carry the SALT2 shape freedom and one more — the extra
time-dependent degree of freedom this model exists to test. Hence `θ = (θ₁, θ₂)`, and
whether the second earns its place is answered by the ladder, not asserted.

---

## Use of an external SED template

**Settled.** An external SED template (Hsiao et al. 2007) and a standard extinction law
(Fitzpatrick 1999) are allowed for *quantifying these systematics only* — constructing
`u(s)`, evaluating `Δκ`. Never to fit, initialise, or K-correct the photometry. Used this
way it does not compromise the independence from SALT2.

**Closed 2026-08-21.** `refs.bib` now carries `Hsiao2007` (`2007ApJ...663.1187H`) and
`Fitzpatrick1999` (`1999PASP..111...63F`), both exported from NASA ADS once the token was
renewed, and both cited in the note at the point where `u(s)` is defined. Volume and page
were filled in from the bibcodes, which encode them — ADS's short export omits both, as
the header of `refs.bib` already warns.

---

## The turn-on rung: singular traversal, `t_expl`, pre-explosion nulls, power-law rise

**Open — a candidate later rung.** Added to the model as `CLAUDE.md` decision 8 on
2026-08-21 and **struck in full on 2026-08-22**, one day later. Parked here because the
physics is right and the machinery is coherent; what failed was its place in the *current*
model.

**Why it was struck.** Three things, of which the first is fatal on its own terms.

1. **The defining equation was inconsistent.** `s in (-inf, s_end]` with `kappa_i = 0` for
   `s <= 0` truncates the *late* end, while the unit-speed argument that motivated the
   segment ("both ends escape to infinity") forces `(-inf, +inf)`. The same paragraph both
   called the one-sided statement the two-sided one and claimed the terminal colour was an
   *output* while placing the late asymptote outside the domain.
2. **It did not fix the gauge it was carried for.** Nothing forbade `kappa == 0` on
   `(0, s_1]` as well, so "the end of the segment" was not a well-defined arclength origin,
   and the origin-versus-translation flat direction it existed to remove survived it. The
   replacement — anchoring `s = 0` at the `g`-maximum, an **intrinsic** feature — does fix it.
3. **The dark phase never needed a semi-infinite ray.** By unit speed,
   `f = 0 <=> m = +inf <=> |s| = infinity`, so the dark phase is the **single ideal point**
   `s = -infinity` in the closure of the domain, not an interval. The semi-infinite ray was
   occupied by the *early rise*, which is finite in time and infinite in arclength — a fact
   about the traversal, not about the curve. Checked: on a ray with band indices
   `alpha_g, alpha_r`, `ds/d(Delta t) = (2.5/ln10) sqrt(alpha_g^2 + alpha_r^2)/Delta t`, so
   `s = A ln(Delta t) + const` with exactly the `A` of the log term the segment introduced —
   about `A ln10 ≈ 7` arclength units per decade of `Delta t`. The identification is right;
   it just does not require prescribing `kappa = 0` anywhere.

**What the rung would be.** A semi-infinite arclength domain with `kappa_i = 0` imposed
early; a traversal `s(t) = ... + A ln[(u - u_expl)/(-u_expl)]` singular as `t -> t_expl+`,
so predicted flux is continuous at turn-on rather than gated; `t_expl` either derived as
`t_max + w u_expl (1+z)` (the assumption being that dark-phase duration scales with `w`,
i.e. rise time is a stretch property) or free per SN; pre-explosion epochs in the
likelihood, which carry **zero** Fisher information about the geometry and constrain
`t_expl` only, so they must never count toward the ">=5 good epochs per band" selection;
and the payoff, an early power-law rise `f_X ~ (t - t_expl)^alpha_X` with
`alpha_X = 0.4 ln10 e_X A` — `0.651 A` on the diagonal ray, so fireball `alpha = 2` needs
`A ≈ 3.07`, and the ratio `alpha_g/alpha_r` is the observable form of the ray direction.

**What returning it would cost.** The data-side work is nontrivial and is recorded in
`CLAUDE.md`'s "Pre-explosion (null) epochs" block, still marked **not verified against
`ztfcosmo`**: `flux_offset` subtraction, rank-one `offset_unc`, excluding `in_baseline`
epochs, and a null-specific quality cut (the detection cut `flag & 31 == 0` is the *wrong*
cut for a null, and an `SNR > 5` cut on a null is a one-sided selection on the noise). It
would also define a further subsample, whose size must be **measured**, not asserted.
Scored on held-out residuals like any other rung.

---

## The orientation/origin redundancy, and why `n = 2` has no free orientation

**Settled, 2026-08-22.** This is the result that closed the long-standing "open `R^3` frame
question", and it did so by turning it into a count rather than answering it.

Integrating `kappa(.;theta)` from initial tangent angle `psi` gives the **same curve** as
integrating `kappa(.+a;theta)` from `psi + int_0^a kappa`. So the network's own arclength
origin and the frame orientation are not independent: they carry **one joint redundancy**.
Of the `n(n-1)/2` rotational numbers in the Frenet initial data, one is absorbed by sliding
the network origin, leaving

```
n(n-1)/2 - 1   global orientation parameters
```

— **zero** for `n = 2`, **two** for `n = 3`.

Three consequences. (i) The global orientation `Phi`, introduced earlier the same day as a
sample-wide fit parameter, is not added capacity but a *coordinate* on this redundancy; for
two bands it does not exist, and orientation is **pure gauge**. (ii) The old `R^3` question
("fixing a direction supplies only 2 of 3 — what fixes the third?") is malformed: only two
are ever free. (iii) The arclength origin must therefore be anchored at an **intrinsic**
feature of the curve. The choice is the principal `g`-maximum, `dm_g/ds|_{s=0} = 0` with
`T(0) = (0,-1)` and `kappa(0) > 0`. It costs no generality — every turning planar curve has
a vertical tangent. *Corrected 2026-09-13:* it **does** constrain which band peaks first.
`T(0) = (0,-1)` says `r` is still brightening at `g` maximum, so `r` peaks after `g`; an
object where `r` peaks first can be held only as a loop of near-zero arclength, i.e. as an
outlier. The note states this as physical input, and §4 now requires the sign of the `r`
slope at `g` maximum to be counted across the sample. Sign check, worth
keeping because it is easy to get backwards: `m_g'' = -sin(phi) kappa = kappa(0) > 0`, a
**minimum of magnitude**, i.e. peak brightness. The mirror convention `T(0) = (0,+1)`,
`kappa(0) < 0` is equivalent. A useful side effect: `t_max` maps to `s = 0`, so the
`s_g(theta)` root-find disappears from the model entirely.

---

## Retired from `CLAUDE.md` as standing rules (2026-08-28)

`CLAUDE.md` was pared down because it had accumulated more rules than an exploratory
phase can carry. The three below were removed **as enforced commitments**, not because
they are wrong. Each is recorded here so the reasoning is recoverable and so re-adopting
one is a deliberate act.

### SALT2 strictly downstream

Was: *an independent benchmark on the same objects, never used to preprocess,
K-correct, interpolate, or initialise. Using it upstream would make the independence
claim false.*

This is what backed the project's independence claim, and it is the one whose removal has
teeth: nothing now prevents SALT2 entering upstream by accident. The known breach is
already on file — the epoch-counting window is placed with the archive's SALT2 `t0`,
because the window needs a date of maximum and the date of maximum is what the model
fits. Selection only; no photometry is transformed or initialised by it.

**Consequence of retiring it:** independence is no longer protected by default and has to
be re-established deliberately before any result is claimed. The check that settles the
window breach is a recount against an SED-free anchor, comparing the *symmetric
difference* of the two samples rather than the counts, since equal counts can hide
different membership.

### Evaluation is out-of-sample, always

Was: *with per-SN parameters in the high single digits and a conditioned network, good
in-sample fits are guaranteed and carry no evidential weight.*

The argument is unchanged and still correct; it is retired only as a standing rule, on
the grounds that during exploration in-sample fits are useful diagnostics even though
they are not evidence. Nothing about the reasoning expires — restore it before any
result is reported.

### Code is written for general `R^n`

Was justified entirely by the `R^3` torsion subsample, which was dropped on 2026-08-28
when the analysis was restricted to `g` and `r`. With no `R^3` sample the justification
is gone, so the commitment went with it. The `n = 2` case wants its own code path
regardless: the signed-curvature convention (normal as the rotated tangent) is specific
to the plane and is not a specialisation of the general-`n` Frenet apparatus, where
`kappa >= 0` is forced. See [the orientation/origin
redundancy](#the-orientationorigin-redundancy-and-why-n--2-has-no-free-orientation).

---

## Null epochs — parked, not currently used

Moved out of `CLAUDE.md` on 2026-08-28. No pre-explosion epochs enter the likelihood as
the model stands, and everything below rests on readings of the archive columns that are
**inferred from the column list and NOT YET VERIFIED against `ztfcosmo`**.


No pre-explosion epochs enter the likelihood as the model now stands; this is retained
because the turn-on rung is parked rather than abandoned (see the backlog), and because
the rank-one `offset_unc` item applies to **faint detections late in the window** too,
where it is live. Everything here rests on readings of the archive columns that are
**inferred from the column list and NOT YET VERIFIED against `ztfcosmo`**. Verify before
writing any of them into a document or relying on them in code; "no asserted values"
applies to the data model as much as to results.

- **"Expected flux is exactly zero" is false.** The expected pre-explosion flux is
  `flux_offset`, and zero only after it is subtracted. Subtract it deterministically —
  the same rule as `1+z` and `mwebv`.
- **`offset_unc` is rank-one**, one offset per light curve common to every epoch of a
  band, so **`chi2` is not diagonal**: `C = diag(sigma^2) + offset_unc^2 · 1·1^T`.
  Negligible beside a bright detection, **dominant** across a run of nulls. A diagonal
  treatment makes their joint constraint appear to tighten as `1/sqrt(N)` when the true
  floor is `offset_unc` and does not shrink. Marginalise analytically by
  Sherman–Morrison; adds no parameter.
- **Exclude `in_baseline` epochs.** They are the data the zero level was estimated from,
  so their residuals are shrunk toward zero by construction; using them as constraints on
  `f = 0` double-counts.
- **A null epoch set needs its own cut.** Drop `SNR > 5` — expected SNR is zero, so a
  threshold keeps only upward noise excursions, a one-sided selection on the noise
  realisation of the very quantity being fitted. And `flag & 31 == 0` is the wrong cut
  here, a change in kind rather than a tightening: it protects *detections*, whereas for
  a null *depth* is benign (a shallow epoch has large `sigma` and self-weights down under
  a correct Gaussian flux likelihood) while *bias* is fatal, and bits 32–1024 (seeing,
  field, moon, airmass) are precisely the bits correlated with systematic offsets. Select
  nulls on **provenance and error only, never on measured flux**. Pin down whether
  `sigma` is pre- or post-`err_scale`, which matters far more at zero signal.

The **selection window and its `SNR > 5` criterion are untouched**, so the 599/177
counts and the regression test asserting 599 stand.

---

## The basis and anchoring redundancies, and the conventions that remove them

**Settled, 2026-08-27.** Moved out of the note, where it had been the subsection
`Degeneracies`. The note now carries only the closing paragraph of the parameterisation
section: the counting table and the statement that no exactly flat direction survives.
Everything below is the derivation behind that table — argument rather than model, and by
2026-08-27 a second telling of conventions the model section already adopts inline
(`eq:travgauge`, `eq:curvgauge`). It is kept because the count is the kind of claim that
gets challenged, and because two of its entries record a choice that could have gone the
other way.

**The general count.** Each expansion is linear in global functions with per-supernova
coefficients, and the model sees only the span, never the basis. A change of basis undone
by a compensating change of coefficients leaves every light curve unaltered. An expansion
of rank `n` with `k` coefficients pinned carries

```
n^2 - kn   flat directions
```

— with nothing pinned the whole of `GL(n,R)` is absorbed; pinning a coefficient forbids the
`n` transformations that would move it.

**Two routes, and which is available is forced rather than chosen.** The `n^2 - kn`
conditions come either from *declaring the basis outright*, possible only when its elements
are known a priori, or from *normalising the population of coefficients*, which is the only
route when the basis functions are learned. Placement takes the first and cannot take the
second, because `<mu>` is not free to normalise — it carries the cosmology. Stretch and
curvature deviation have no absolute scale, so normalising them costs nothing.

**Placement.** Since `1` and `e_c` span `R^2`, replacing `e_c` by `alpha*1 + beta*e_c` is
undone exactly by `(mu, c) -> (mu + alpha*c, beta*c)`. Any direction not parallel to `1`
gives the same model, so `e_c = (0,-1)` is declared rather than fitted. Both basis vectors
declared is four conditions, the whole redundancy. See also
[`e_c` is exactly unidentifiable below L2c](#e_c-is-exactly-unidentifiable-below-l2c).

**Curvature.** For any `eta` and `lambda != 0`,

```
(kappa_0, kappa_1, x_kappa) -> (kappa_0 + eta*kappa_1, lambda*kappa_1,
                                (x_kappa - eta)/lambda)
```

leaves `kappa` unchanged for every supernova. Only these two directions arise, not four,
because the coefficient of `kappa_0` is pinned at unity: rescaling `kappa_0`, or adding
`kappa_0` to `kappa_1`, would move it off unity and so is not available. Removed by
`eq:curvgauge` — `<x_kappa> = 0` fixes `eta`, `Var(x_kappa) = 1` fixes `|lambda|`, and the
sign condition `Cov(x, x_kappa) > 0` removes `lambda < 0`, there being no other way to
distinguish `kappa_1` from `-kappa_1`.

**Traversal.** Here the redundancy is the full four, because *both* coefficients of
`p(s) = x*p_0(s) + x_p*p_1(s)` are free per supernova. The four directions act linearly:

```
p_0 -> nu*p_0,          x   -> x/nu
p_1 -> lambda*p_1,      x_p -> x_p/lambda
p_0 -> p_0 + eta*p_1,   x_p -> x_p - eta*x
p_1 -> p_1 + rho*p_0,   x   -> x - rho*x_p
```

`eq:travgauge` fixes exactly one each of `nu, eta, lambda, rho`, the last by
`rho = Cov(x, x_p)/Var(x_p)`. In the singular limit `p_1 ∝ p_0` the family collapses to one
dimension and no convention helps.

**The one live choice: `Cov(x, x_p) = 0` is not Fisher orthogonality.** `Cov(x, x_p) = 0`
decorrelates the fitted coefficients *across the sample*, which is what makes `x_p`
interpretable as timing variation not already carried by stretch. Requiring `p_1` to be
orthogonal to `p_0` under the Fisher weight would instead decorrelate the *estimates* of
`x` and `x_p` within one supernova. The two fix `rho` to different values and cannot both
hold. The population condition is the gauge; the Fisher condition is a matter of
conditioning, to be handled by the basis used for fitting.

**Anchoring — not basis redundancies.** These concern where `s` and `p` are pinned, and are
recorded because a convention mistaken for a measurement is the error these entries exist to
prevent.

- *Arclength origin against frame orientation.* Integrating `kappa(.+a)` from
  `psi_0 + int_0^a kappa` reproduces the same curve, so origin and orientation carry one
  joint redundancy. Fixing `psi_0 = -pi/2` removes it: a shift now requires
  `int_0^a kappa = 0`, so generically `a = 0`. The anchor is self-enforcing, since
  `psi(0) = -pi/2` forces `m_g'(0) = 0`. The count behind this — `n(n-1)/2 - 1` free
  orientation parameters, zero for `n = 2` — is in
  [The orientation/origin redundancy](#the-orientationorigin-redundancy-and-why-n--2-has-no-free-orientation).
- *Phase origin against the traversal.* A per-supernova shift in `p` would be absorbed by
  the traversal were `p(0)` free, leaving any fitted epoch of maximum undetermined.
  `p_0(0) = p_1(0) = 0` removes it. Equivalently, it keeps the constant function out of
  `span{p_0, p_1}`: were the constant admitted, its coefficient would be exactly such a
  shift. This is a statement about the *dimension* of the span, not about a basis within it.

---

## `e_c` is exactly unidentifiable below L2c

**Settled, 2026-08-22.** The reddening direction was made a sample-wide fit parameter
earlier the same day; the same afternoon showed that below L2c there is nothing to fit.

With `mu` free per SN along `(1,1)` and `c` free per SN along `e_c`, the two span `R^2` for
any `e_c` not parallel to `(1,1)`. So changing `e_c` is undone **exactly** by an invertible
relabelling of `(mu, c)`: a flat likelihood direction, not a slow one. At L0–L2, `e_c` is
therefore **gauge** — fix it by fiat and do not fit it; a round-trip that appears
to recover it is a bug.

*Amended 2026-08-23.* Which value it is fixed at is **not** recorded here or in `CLAUDE.md`,
and the former instruction to fix it at `(1,-1)/sqrt2` is withdrawn. The choice is exactly
gauge for the fit but **not** for the meaning of `mu` and `c`: with `gamma(0) = 0` the
predicted peak magnitudes are `m_g(0) = mu + c e_g`, `m_r(0) = mu + c e_r`, so "`mu` is the
peak `g` magnitude" holds only when `e_g = 0` and "`c` is the peak colour" only when
`e_g - e_r = 1`, i.e. both only at `e_c = (0,-1)`; while `(1,-1)/sqrt2` instead makes `mu`
the peak *mean* magnitude and the colour shift `c*sqrt2`. Because the value and the prose
interpreting it must agree, both now live together in the note. Pinning the value in two
files is how the two drifted apart.

*Amended again 2026-08-23.* "Gains content only at L2c" is **too narrow** — it is a
statement about the per-SN light-curve likelihood alone. There are two channels, and only
the first is flat.

- **Per-SN light-curve fit.** Exactly flat in the direction, as above. Nothing to fit, at
  any rung.
- **Population standardisation.** Dust moves every reddened object along a *common* line in
  the `(mu, c)` plane: `(A_g, A_r) = A_g*1 + E(g-r)*e_c`, giving slope
  `dmu/dc = R_g = A_g/E(g-r)`. One supernova cannot determine that slope; the sample can.
  This is the two-band counterpart of SALT2 fitting `beta` rather than adopting `R_V`, and
  it works at **every rung, L0 included**, with no phase dependence required.

So the reddening direction is a fitted quantity throughout — fitted at the Hubble-diagram
stage, not per SN. The `du(s)` route of L2c is the harder channel and is no longer the only
one; what L2c adds is sensitivity to the *phase variation* of the displacement, not the
existence of a determinable direction.

Two things this does not change. The **basis** used to parameterise per-SN placement stays
gauge — `(1,1)` with `(0,-1)` is a naming convention, and the withdrawal of the instruction
to fix `e_c` at `(1,-1)/sqrt2` stands. And what the fitted slope measures is the
**effective** mixture of dust and intrinsic colour, exactly as SALT2's `beta` does, not
`R_g` for dust alone — the first-order dust/intrinsic-colour degeneracy is untouched by any
of this.

It gains content only at **L2c**, through the phase-varying `du(s)`, which is not a
translation and so cannot be absorbed by any relabelling of two amplitudes. There it is a
genuine global parameter, the two-band analogue of SALT2's fitted `beta`, with
`(1,-1)/sqrt2` the nested fixed-`R_V` idealisation.

The general lesson is worth stating once, because it recurs: **a direction is only
identifiable if something in the model varies along it in a way the free amplitudes cannot
mimic.** Two free per-SN amplitudes spanning the plane make every phase-*independent*
direction question vacuous.

---

## Moved out of `CLAUDE.md` (2026-08-23)

**Housekeeping.** `CLAUDE.md` was pruned of modelling choices. It now carries only what is
durable and operational — data handling, sample definitions, stack, layout, documentation
convention, working agreements, and a short list of standing methodological commitments —
because the model itself is a work in progress and the note is where it is being worked
out. Two files asserting the model is how they drift apart; `e_c` above is the worked
example.

**Everything in this section is OPEN, not settled**, and one conflict has since been
resolved against it.

*Resolved 2026-08-23: there is one shape coefficient, not two.* The note carries a single
`x_kappa` in a linear expansion `kappa = kappa_0 + x_kappa*kappa_1`, and that is correct;
the two conditioning latents `theta_1, theta_2` are withdrawn, along with the `K = 2`
derivation recorded earlier in this file. What the model gained instead is a second *new*
per-SN parameter of a different kind — `x_p`, in the traversal
`p(s; x_s, x_p) = x_s(p_0 + x_p p_1)` — so the count of new degrees of freedom beyond
SALT2 parity is unchanged at two, but one of them acts on shape and the other on timing,
where previously both acted on shape.

The ladder below has not been rewritten to match, and **L1/L2 as stated no longer have
referents**. The obvious reading is L0 = `(mu, c, x_s, t_max)`, still SALT2 parity, then
one rung per new parameter, `+x_kappa` and `+x_p`, in whichever order is to be argued.
That reading is *not* adopted here — it is a modelling decision for the note. Treat the
table as history until it is made.

### The ladder

| Rung | Free per SN | # | Question |
|---|---|---|---|
| L0 | `mu, c, w, t_max` | 4 | **same count as SALT2** — does the mechanism alone win? |
| L1 | `+ theta_1` | 5 | does one shape parameter earn its place? |
| L2 | `+ theta_2` | 6 | does a second? |
| L2c | L2, `c` upgraded to full `u(s)` | 6 | does phase-dependent dust matter? |
| L3 | `+ a_1, a_2` | 8 | does nonlinear timing earn its place? |

**L0 is a controlled experiment, not a starting point.** It carries four parameters in
one-to-one correspondence with SALT2's `(x0, x1, c, t0)` and differs in *mechanism* alone:
SALT2 produces stretch-like variation from an additive component, L0 from an exact
reparameterisation. L0 versus SALT2 is a like-for-like test at fixed parameter count,
before any new freedom enters. Everything above L0 asks whether added freedom pays.

Standardisation is `mu_corr = mu - alpha*theta_1 - beta*c - gamma*theta_2 + M`; the first
three terms are SALT2's own, one-to-one, and **`gamma` is the headline number** — the
coefficient of the one DOF SALT2 lacks. Scored on **held-out Hubble residual scatter**
under leave-one-out cross-validation, following SALT2's own validation method. The ladder
is also the **training schedule**: fit L0 to convergence, then introduce latents one at a
time, as SALT2 stages its components.

### The mechanism difference, and the `w` versus `x1` check

SALT2 has *no* way to reparameterise time. A stretch `p -> p/s` leaves the curve pointwise
unchanged and alters only its traversal; SALT2 instead uses the additive `x1*M1(p,lambda)`.
These agree only to first order — `m(p/s) = m(p) - (s-1)*p*m'(p) + O((s-1)^2)`, so
`M1 ∝ -p dM0/dp`. This is not a reconstruction after the fact: **SALT2 initialises `M1` as
exactly that finite difference**, the sequence at `s=1.1` minus that at `s=1`. The published
`x1 -> s` conversion needs a cubic, and that cubic *is* the residual nonlinearity the
linearisation leaves behind.

Two consequences:

- The dominant mode of SN Ia diversity is the one this model represents **exactly** and
  SALT2 **linearises**. That is the strongest structural argument for the approach.
- With stretch removed into `w`, what remains for the first shape latent is only variation
  no reparameterisation can produce, so **it should be small**. Concrete check: fitted `w`
  should track `s = 0.98 + 0.091*x1 + 0.003*x1^2 - 0.00075*x1^3`, and the scatter about that
  relation measures what the linearisation misses. Cheap, and the sharpest early test of
  whether separating shape from timing buys anything — worth running before the full
  pipeline exists.

### Per-SN parameters and timing conventions

Baseline eight: `mu` (normalization) · `c` (colour) · `theta_1, theta_2` (shape, condition
the network) · `w, t_max` (timing) · `a_1, a_2` (timing warp). SALT2 uses four; the excess
is the object of study.

Conventions that should survive whatever the parameter count becomes: `w` is a timing scale
in **rest-frame days**; `t_max` is **observer-frame MJD**, always free per SN and never
taken from the archive's SALT2 `t0`; `sigma` is reserved for flux measurement errors and
must not be used for the timing scale; time dilation is deterministic, `p = (t - t_max)/(1+z)`
divided out up front like `mwebv`, so `w` is a genuine rest-frame stretch and not a
repackaging of `(1+z)`. The traversal is the cubic `s(t) = u[1 + a_1 u + a_2 u^2]` with
`u = (t-t_max)/(w(1+z))`, on a bounded arclength domain held in config.

### Curvature sum rule — qualitative only, never imposed

Flux vanishes before explosion and after, so `m -> +inf` in every band at both ends: the
curve is a **hairpin**, both ends escaping to infinity, the tangent reversing between them
and turning through **approximately `pi`**. Corollaries independent of the escape direction:
`kappa -> 0` at both extremes, and the asymptotic ray separation is the terminal colour —
predicted only *relative* to the early colour, since a free `c` shifts both together.

Both asymptotes lie outside the bounded model domain and neither is ever observed, so
**nothing here is imposed at all**: the hairpin, `kappa -> 0` at the extremes,
`∫ kappa ds ≈ pi` and the terminal colour are qualitative validation statements about a
trained `kappa`'s *extrapolation*. **Never impose any of them as a constraint.** By unit
speed, `f = 0` requires `|s| = infinity` — the dark phase is a single ideal point in the
closure, never a point of the domain. The earlier exact forms — `∫ kappa ds = pi (mod 2pi)`,
exact `(1,1)` asymptote directions, and a branch table splitting the integral at the
`g`-maximum — are deleted, the branch table because peak ordering is not a quantity of
interest.

### No per-SN rotation

No **per-SN** rotation is a physical degree of freedom: distance and zeropoint errors are
**translations**, stretch is a **reparameterisation**, and dust is a **phase-dependent
displacement** — not a translation. None acts as a per-SN rotation, so none is fitted per
SN. This is also why a per-SN reddening *direction* is not fitted: it would be a per-SN
rotation of the colour axis with no physical referent.

The anchor is `g`-maximum, **not** `B`-maximum, since locating `B` max needs an SED. So
`t_max` is not comparable to SALT2's `t0`; measure the offset distribution and assume
neither its centre nor its sign.

### Gauge, assumption, prediction, parameter

The four-way classification, as it stood when it left `CLAUDE.md`. Note that the note's
current `psi_0` paragraph has already moved band ordering out of *gauge* and into stated
physical knowledge, which this list does not yet reflect.

- *Gauge* (costless, not testable): the arclength origin at the principal `g`-maximum; the
  frame orientation for `n = 2`, by the same condition; the metric `diag(1,1)`; latents
  normalised to zero mean and unit variance with the sign fixed so the first correlates
  positively with light-curve width; position fixed by `gamma(0) = 0`; and `e_c` below L2c.
- *Assumption* (substantive, falsifiable): `Corr(c, theta) = 0`.
- *Prediction* (checked, not chosen): colour **evolution**; the hairpin, `∫ kappa ds ≈ pi`
  and the terminal colour, as qualitative statements about extrapolation outside the domain.
  **Not** "which band peaks first" while that is an input rather than an output.
- *Parameter*: `c`, the amplitude along `e_c`, free per SN; `e_c` itself **at L2c only**, one
  global unit vector for the sample, not per-SN; and for `n >= 3` the `n(n-1)/2 - 1` global
  orientation numbers, one fewer than `SO(n)` by the orientation/origin redundancy.

With `c` free, neither early nor terminal colour is predicted absolutely; only their
*difference* is, since `c` displaces the whole curve and cancels. The model predicts colour
evolution and leaves the colour zero point free — structurally the split SALT2 makes between
a fixed colour law and a fitted `c`.

### Degeneracies to report

- **Two bands admit no torsion.** In the primary `g,r` analysis a second shape latent is a
  second direction of variation in `kappa`, *not* torsion. Do not call it torsion in
  writing. Torsion is meaningful only on the 177-SN `g,r,i` subsample.
- **Timing warp versus shape.** Over a finite, noisy window a warp in `s(t)` and a change in
  `kappa` can mimic each other. Report the fitted correlation between `(a_1, a_2)` and the
  shape latents. A large correlation means the shape/timing separation is not being
  realised — a negative result to report, not to absorb.
- **Dust versus shape.** Same structure, expected milder, for the reasons in the order-counting
  entry above. Report stratified by fitted `c`; consequences are asymmetric — harmless for the
  distance indicator, a limitation for interpreting the shape latents.
- **Dust versus intrinsic colour** is the first-order degeneracy and is unresolved; `c`
  conflates the two exactly as SALT2's `c` does. The order counting does not help here.
- **Peculiar velocity** is not in the likelihood: `mu` is free per SN and absorbs it exactly,
  entering only at the Hubble-diagram stage.

## Moved out of the Inference section (2026-09-04)

Arguments for choices `model-definition.tex` §5 states. The choices stay in the note; the
reasoning is here.

### Why the coefficient prior decays with mode index

A common width would make the prior a function of the truncation. The gauge leaves `a`
uniform on the sphere, which is equal expected power in every mode and so a function as
rough as the basis allows, and rougher with each mode added; while `q_0` and `Psi_0`,
normalised by nothing, would carry `<q_0, q_0> ~ K_q`. Raising an order would then coarsen
and inflate the functions as well as freeing them, and the comparison across orders would
be reading that rather than flexibility. A decaying width states instead that the functions
are smooth, with `alpha` setting how smooth and `tau` the overall scale, and leaves the
truncation to do only its own work.

### Why sample jointly rather than profile

The per-supernova parameters are incidental and grow in number with the sample, so a fit
that maximised over them would return `sigma_g, sigma_r` biased low (Neyman & Scott 1948);
marginalising over them does not. This is why nothing is profiled or held at a point
estimate.

### Why the train/validation split is stratified on x1

It is along `x1` that the difficulty of this model is known to vary — the traversal wants
`K_q` near 70 at `x1 = -2` against 16 to 32 elsewhere. A random draw would leave the number
of fast decliners in validation to chance: some nine of the 45 in the sample, but a poor
draw could give three, and the question "does the model fail on fast decliners" would then
be unanswerable for reasons having nothing to do with the model.

### The validation residual is mildly optimistic

A validation object is fit for its own six parameters on the same epochs whose residuals
are then scored — six parameters against a median of 44 good epochs. Fitting them on
alternate epochs and scoring on the rest removes the optimism at no computational cost, and
is worth doing if the validation residuals come out better than the training ones.

### Deprecated when Section 2.3 made the gauge algebraic

The Inference section used to warn that quadrature nodes must carry the gauge measure:
orthonormalising sampled columns imposes `L^2` of the sampling density, so nodes uniform in
`s` give `L^2(ds)`, which is not the gauge. This was written when the gauge inner products
were expected to be quadratured. §2.3 now gives them as exact algebra on the coefficients,
with the Gram matrix of the shifted basis in closed form as a rank-one update, so the gauge
is never evaluated on nodes and the warning has no subject. Restore it only if some
quantity in the gauge stops being available in closed form.

### Review of 2026-09-13: what changed and why

The choices are in the note; the reasoning that would not fit inline is here.

- **Held-out log score, not residual spread.** With `sigma_g, sigma_r` fitted in training
  and held in validation, the normalized residual has unit spread at every truncation
  order, because both samples meet the same truncation error and the scatter has already
  absorbed it. The grid would then pick the coarsest orders and report truncation as
  intrinsic scatter. The log score `sum[r^2 + ln sigma^2]` rewards the smaller scatter a
  better truncation earns.
- **Modelling window wider than the data window.** The taper and clamp at `[-15,+40]` act
  on real, bright epochs whenever the sampled `t_max` differs from the `t0` that placed the
  data window, and the cost falls on `t_max` alone, tying it to SALT2. A five-day margin on
  each side moves both edge effects to draws that are already wrong.
- **Traversal in `v = asinh(p/delta_p)`.** At the anchor `M_g' = 0` by construction, so the
  speed is `|dm_r/dp|` at `g` maximum: a dip in log rate of width equal to the `g`–`r` peak
  separation, deepening without bound as the peaks approach. Same hairpin the `u` map
  resolves for the turning; a basis uniform in phase cannot resolve it, which is the
  `K_q ~ 70` at `x1 = -2`. The orders measured in `p` are stale and are to be remeasured.
- **`t_max = t0 + Delta` with a fitted offset distribution.** `t0` is `B` maximum, `t_max`
  is `g` maximum; a prior centred on `t0` assumed the centre this file said to measure.
- **Proper priors.** The likelihood plateaus as `x_s -> -inf`, `m_peak -> +inf`,
  `c -> -inf`, `alpha -> inf`, so flat priors there are improper and a chain started in a
  tail stays. Weak proper priors cost nothing the data can speak to.
- **Departure means `mu_p, mu_psi`.** The function gauge `<q0,q1> = 0` makes the reference
  supernova orthogonal to the departure mode, not the population mean; a unit normal at zero
  pulled the population toward a point with no meaning.
- **One `(tau, alpha)` per domain.** The traversal and turning need not be equally smooth.
- **SALT2-placed start for the global functions.** Initialization is exempt from the
  downstream rule; a random `x_s` start is stuck, not slow, since half of `[-2, 2]` sends
  every epoch to the arclength clamp where the gradient vanishes.
- **Floors before fitting.** K-correction at `z = 0.05` and extinction drift at
  `E(B-V) = 0.3` through the truncated model, per the "measure the floor first" trap.

### Deprecated: the spectral-versus-trapezoid comparison

Integrating an exact expansion and comparing recovered magnitudes, so that quadrature alone
is measured, gave ~1e-4 mag at a hundred nodes where the trapezoid rule was still at 1e-1
with four times as many. This justified "a spectral rule", which names no rule; the decision
since taken is to start with composite Gauss-Legendre. The measurement stands as evidence
that a low-order composite rule is wasteful here, and should be redone against whatever rule
is adopted.

### The dispersed-start check has not passed (2026-10-12)

Section 5 and `CLAUDE.md`'s third commitment make dispersed-start agreement the evidence
that \salt\ initialization "sets where chains start, not what they converge to". It has
been run once and it failed, and the failure is a defect of the clamp rather than evidence
about the posterior.

Dispersing the global coefficients by half a prior width (`runs/stage3-dense-dispersed/`)
sent the chains to `s(+40 d)` of order 100 to 1000 mag. The arclength clamp's derivative
there is `exp(-(w-1)/eps_arc)` with `w ~ 54` and `eps_arc = 1e-3`, so the gradient in
`x_s`, `x_p` and the coefficients is zero to machine precision: the clamp is a plateau with
no path back. `sigma_g` inflated to 0.31 mag, a fifth of all epochs sat clamped, E-BFMI was
0.00, and R-hat reached 3.3. The chains did not find a second mode --- their log density
sat 2100 below the converged run and the four disagreed among themselves by 1300 --- they
failed to arrive, so the run carries no information about \salt\ dependence either way.

Section 4 argues that the arclength clamp needs no taper because "the residual pushes back
with a gradient". That holds in flux and fails in parameter space once the clamp saturates,
since `d s_hat / d s` vanishes. Two candidate repairs, neither taken yet: a prior penalty on
`s(p_min)` and `s(p_max)` outside the interval, which restores a gradient without ever
evaluating the basis outside its interval and leaves the converged posterior untouched,
which never visits the clamp (`frac_clamped` 3e-6); or a leaky clamp, which does evaluate
the basis slightly outside and is the less clean of the two. A weaker test that can run
today is four starts from \salt\ fits at different `x_1`, every one a plausible track:
it tests independence of which track rather than of \salt\ itself.

Until one of these is done, no result may be claimed to be independent of the
initialization, and Section 5's sentence describes an intention rather than a measurement.

### The arclength interval, measured on the training sample (2026-10-14)

Section 3 declares `[s_min, s_max] = [-12, +6]` and says the fitted traversal is how the
interval is tightened or widened: `s(p_min)` and `s(p_max)` per object must fall inside it.
The capped stage-4 run (`runs/stage4-smoke/`, 442 training objects) gives the first
measurement at full sample, as posterior means per object:

- `s(-15 d)` spans `[-6.99, -3.64]` (median, 1st percentile `-6.17`), against a declared
  floor of `-12`. Five magnitudes of the interval below `-7` hold no supernova at all.
- `s(+40 d)` spans up to `+7.35` (median `+3.49`, 99th percentile `+4.58`), against a
  declared ceiling of `+6`. One object passes the ceiling and three pass the gauge span's
  `+5`; ten pass `-6` below.

So the interval is misplaced rather than too narrow: over-wide by a factor of two below,
and short above. Nothing clamped in this run (`frac_clamped` 0) because `s_pmax` is the
unclamped track at `+40` d and the objects reaching it have no epoch that late, but an
object that did would clamp, and the basis spends resolution across five magnitudes that
nothing reaches --- the same defect that inflated `x_psi` before the gauge span was
introduced.

The numbers suggest `[-7.5, +7.5]` for the interval and a gauge span widened to match what
the fits reach. Both are declarations in Sections 2.3 and 3 and both change the basis, so
neither should be changed on a capped run's evidence alone; the measurement should be
repeated once a stage-4 fit runs without a treedepth cap. Recorded here so that the
declared values are known to be contradicted by the first full-sample fit.

### Preconditioning the hierarchy: what a rotation can and cannot carry (2026-10-19)

The sampler's difficulty is concentrated in the coefficients. Of the 226 coordinates of a
thirty-supernova fit, the seven stiffest directions put 96 to 100 percent of their weight
on the 46 global ones, and of those the 36 coefficients carry all of it: whitening them
takes the standardized condition number from `2.4e5` to `7.0e3`, where whitening the
per-object blocks changes nothing. The block is 36 coordinates whatever the sample size,
which is why a rotation there scales where a dense metric cannot.

The metric to rotate by is the Fisher information `J' Sigma^-1 J` with the prior precision
added, not the Hessian: the Hessian of this posterior is indefinite at the \salt\ start, at
the posterior mean, and at both optimize modes, so it is nowhere locally Gaussian, while
`J' Sigma^-1 J` is positive semi-definite by construction and needs no mode.

Where it is built decides whether it helps at all. Built at the posterior mean of a
finished fit it takes the whole posterior from 485 steps to 88, against 84 for perfect
whitening, and a real fit then ran at 1023 leapfrogs with one transition in a thousand at
the treedepth cap, where the same diagonal metric without it sat at the cap 60 percent of
the time. Built at the \salt\ start, whose log density is ten thousand below the bulk, the
same construction makes the conditioning seven orders of magnitude *worse*.

That sensitivity is what limits reuse. A rotation taking its coefficients from a converged
thirty-object posterior but its per-supernova point from the start of a hundred objects it
had never seen drove every chain to the treedepth cap at step sizes thirty to fifty times
smaller than the fit it came from. This is the start-point failure again rather than
evidence about sample size, since the two were confounded; what it establishes is the
practical rule, that a rotation must be built where the model fits the data, per-supernova
parameters included. A rotation is therefore not a portable artifact: each fit wants a
short pilot of its own, and whether the *shape* of the rotation survives a change of sample
size is still unmeasured, needing a pilot at the larger size to answer.

### The gauge span, and where a rotation's cost actually lies (2026-10-20)

Two fits of thirty supernovae at `K = (12, 8)`, on the re-scaled basis with the gauge span
returned to `[-6, +5]`, differing only in whether the coefficients were rotated: 300 warmup
and 300 sampling iterations each, run concurrently so that they met identical contention.

The span revert did what it was predicted to. The per-supernova posterior width of `x_psi`,
which had risen to 1.42 --- wider than its own unit prior, so the mode was not identified
--- came back to 0.91 unrotated and 0.82 rotated, and the fit was unchanged at 17.14 in
`-2 lp` per epoch. The objects reach `s(-15 d)` in `[-6.89, -2.71]` and `s(+40 d)` in
`[+2.96, +6.13]`, so the span now sits inside the reach at both ends, as the rule requires.
It did not come all the way back to the 0.67 of the fit that first measured 95 percent of
`Psi_1`'s norm where the supernovae are. That fit had the same span but the old `delta`, so
the residual belongs to the other three re-scaling constants and not to the span; which of
them is unmeasured, and the direction says the re-scaled basis resolves `Psi_1` less
sharply than the one it replaced.

The rotation's effect splits in a way the leapfrog count alone conceals:

|                          | unrotated | rotated |
|--------------------------|-----------|---------|
| leapfrogs a draw, median | 2047      | 1023    |
| step size over chains    | 2.92--4.03e-3 | 4.07--5.52e-3 |
| sampling                 | 16154 s   | 8835 s  |
| warmup                   | 24231 s   | 27897 s |
| total                    | 40384 s   | 36732 s |
| divergent                | 1.9%      | 4.0%    |
| `R-hat` max on `d`       | 1.025     | 1.065   |

Sampling is 1.83 times faster, matching the halved leapfrogs, and the *total* is 1.10 times
faster, because warmup is slower rotated and is three quarters of the wall. The reason is
not the rotation's geometry but its start: the \salt\ start sits 5.4 posterior standard
deviations from the posterior in rotated coordinates, rms over the 36, against 2.9
unrotated, with worst coordinates at 11.9 and 7.2. Whitening the posterior moves the start
twice as far away from it in the posterior's own units, and warmup pays for the journey
before it can adapt. A rotation built by `carry` from a previous posterior comes with that
posterior, so the obvious remedy is to start there rather than at \salt\.

Both runs are *under*-converged, which is the result that matters for the debugging cycle.
At 500 warmup iterations the unrotated fit on this basis reached `R-hat` at most 1.007 on
every relabeled function with step sizes within 1.16 across chains; at 300 it reaches 1.025
and 1.065 and the step sizes spread by 1.37. Halving the iterations does not buy a faster
converged fit, it buys a fit that has stopped converging, and the four-hour cycle has to
come from a cheaper warmup rather than a shorter one.

### A heavy-tailed likelihood, declined on measurement (2026-10-21)

Catastrophic outliers slow samplers, and a Cauchy or Student-t in place of the Gaussian of
Eq. (like) is the usual remedy. Measured on the thirty-object fit, the premise does not hold
here and the remedy would buy nothing it is wanted for.

The residuals are heavy-tailed but not catastrophic. Standardized by Eq. (like)'s own
variance at a draw and taken as medians over draws, 88 epochs of 1568 lie beyond `2` where
71 are expected, 16 beyond `3` against 4.2, three beyond `4` against 0.10, and none beyond
`5`. The worst epoch in the sample is `4.87` and carries 1.5 percent of the total `chi2`,
which is 1.036 per epoch.

The tail does not set the step size. The Hessian of the log density at a draw, from central
differences of Stan's gradient over the 219 unbounded coordinates, has `max |lambda|`
`1.894e6`, a step-size limit of `1.45e-3` against the chains' adapted `2.9` to `4.0e-3`, so
it binds; inflating the worst 3, 16 and 50 epochs' errors out of the fit moves it to
`1.889e6`, `1.880e6` and `1.857e6`, a 2 percent change in curvature and 1 percent in the
limit. The reason is that an epoch contributes `(df/dtheta)^2/var` whatever its residual,
and only the `r d2f/dtheta^2 / sigma` term carries the residual; with `chi2` per epoch at
1.036 the second is subdominant to 1568 of the first. Eq. (like) is also already half robust
by construction, since the variance carries `(k sigma_b fhat)^2`: a bright epoch's leverage
is capped, and the unbounded leverage is at faint flux, where the variance reduces to the
archive's own and which is 35 percent of epochs.

What the tail does cost is the intrinsic scatter. `sigma_g` and `sigma_r` are fitted, so the
tail is absorbed by inflating the scatter of every epoch: epochs beyond `3` carry 214 of the
total `chi2` of 1624 where a Gaussian would put 46 there, an excess of about a tenth of
`chi2`, so the pair is inflated by roughly 5 percent --- `0.0357` against about `0.034`.
That is a known bias to carry, not a reason to change the likelihood, and the naive version
of the estimate is wrong: dropping the worst 50 epochs takes `chi2` per epoch to 0.785, but
a true Gaussian falls to 0.824 under the same selection, so most of that drop is the
selection.

The model therefore keeps the Gaussian. A Student-t with `nu` fitted would nest it and let
the data set the tail, where a Cauchy asserts `nu = 1`; but it is not log-concave, each
outlier can open a local mode, and the one thing it was wanted for is measurably absent.

### A diagnostic whose domain moved with the constant it measured (2026-10-21)

Candidate for the traps list in `CLAUDE.md`, being a wrong number that was reported before
it was caught.

`track_error` takes the curve error at the track's own arclengths, but only at those
*inside* `ARC_RANGE`, since outside it the basis is not defined:

    ins = inw & (s > D.ARC_RANGE[0]) & (s < D.ARC_RANGE[1])

The re-scaling narrowed that interval from `(-12, +6)` to `(-8, +8)`. The `x1 = -2` track
reaches `-10.06` in arclength by `-15` d, so the old interval contained the region the track
is not fit in and the new one excludes it. Section 2.3's quoted `0.19` mag duly fell to
`0.056`, and it was reported as the re-scaling having broken a plateau that the note called
"a plateau and not a truncation". It had not. The diagnostic had stopped looking at the part
that fails, and the light-curve error, which is taken over the phase window and not the
arclength interval, still exceeds a magnitude at every pair of orders tried.

The general shape: a figure of merit whose *evaluation domain* is a function of the constant
being changed cannot be compared across that change, and will appear to improve whenever the
constant shrinks the domain around the defect. The comparison is only sound against a
diagnostic whose domain is fixed by the data --- here the phase window, which the light-curve
error uses --- and the two disagreed by a factor of twenty.

Two smaller things from the same table, recorded so they are not re-derived. The turning
error at `x1 = -2` is non-monotone in order, `0.362` at `K_psi = 12`, `0.056` at `24` and
`0.075` at `48`, which is the least-squares fit reaching its own conditioning limit rather
than the basis failing; `scripts/visible_modes.py` puts the Jacobian's condition near `1e10`
at these orders. And the light-curve and traversal halves of the table are not measurements
at all: the refinement in `track_fit.stan` diverges at `K_q >= 32` and at `x1 = -2`, giving
entries of `1e52`, and the two quadrature resolutions disagree by up to sevenfold. The grid
over `K_psi` and `K_q` that Section 5.2 still owes cannot be run until that is fixed.

### The declared orders: what is over-parameterized, and what merely mixes slowly (2026-10-22)

The first hierarchical fit at $K_{\psi} = 24$, $K_q = 16$ on thirty supernovae, 500 warmup
and 500 sampling, unrotated: 64327 s, 2047 leapfrogs a draw, 1.7 percent at the treedepth
cap, 2.25 percent divergent. It fits better than $(12, 8)$ --- `-2 lp` per epoch 16.98
against 17.05, and the intrinsic scatter falls from `0.0357` and `0.0407` to `0.0337` and
`0.0346`, so the scatter this model reports is a function of the order and cannot be quoted
without it --- and it does not converge.

Two separate things, which three earlier drafts of this record ran together.

**It mixes slowly, everywhere.** Every block has every component above `R-hat` 1.01, with
effective sample sizes of 5 to 10: `u_p` worst at 2.415, then `u_psi` 1.849, `x_psi` 1.593,
`x_s` 1.503, `d` 1.440, `c_rel` 1.328. The `u` blocks are symptoms, not causes --- `u_p[i]`
is `x_p[i]` minus `mu_p`, and `mu_p` wanders at sd `1.65` while `mean(u_p)` sits at its
prior width of `0.187`, so the deviations inherit the common location's excursion while the
observable `x_p_rel` mixes three times better. There is no ridge between `mu_p` and
`mean(u_p)`: their correlation is `-0.113`, so the deviation parameterization is working as
intended.

Nor is it multimodality. For `d` and `c_rel` the spread of the chain means is under half the
within-chain width, `B/W` of 0.48 and 0.45, and one of 23 `d` components has chain means
further apart than a chain is wide. An effective sample size of 6 in 2000 draws is an
autocorrelation time near 300: the chains overlap and crawl.

An earlier draft claimed the failure was confined to the turning mode, on the evidence that
the chains agreed on `d`'s direction to a cosine of 0.924 while disagreeing on `c`'s at
0.364. That comparison is void. The gauge normalizes `c` to unit norm, so all of its content
*is* direction, where `d` is unnormalized at norm 5.5 concentrated in a few low modes, whose
direction stays anchored however much the components wander. By `R-hat`, `d` is the worse of
the two.

What the slow mixing is, measurably, is conditioning. At each run's own posterior the
coefficient block has condition `2.67e6` at $(12, 8)$ and `7.01e7` at $(24, 16)$, with 7 of
36 directions within ten times the prior against 27 of 76 --- a factor of 5.3 in the step
count a rotation would remove. So a rotation is the remedy here, and `carry` applies
unchanged, the gauge span and the orders being the same.

**Separately, $\Psi_1$ is over-parameterized, and this does not depend on convergence.**
The Fisher information on the `z_c` block, Schur-complemented against every other
coefficient, has eigenvalues `4283`, `864`, `103`, `40.7`, `8.7`, `6.6`, `3.05` and then
sixteen values between 1.0 and 2.9 against a prior precision of 1: four directions informed,
the rest prior. Its per-mode diagonal falls as $k^{-2.79}$, a factor of 3900 from the first
mode to the twenty-third, which is the integration in $\gamma = \int(\cos\psi, \sin\psi)\dd\arc$
smoothing the high modes away --- a perturbation of `c` moves the curve only along the
Frenet normal, and only through an integral of $\Psi_1$. The posterior agrees: $\hat e$
along `c` concentrates on 4.1 effective dimensions where $K_{\psi} = 12$ gives 1.3, and the
per-supernova $x_{\psi}$ widens from 0.91 to 1.52 against a unit prior while the spread of
object means falls from 0.76 to 0.62.

Not, however, for the reason an earlier draft gave. That draft said $\Psi_1$ is informed by
the thirty across-object values of $x_{\psi}$ alone, however many epochs there are. It is
not: the information on `z_c` has trace `1181` with the across-object spread removed
*entirely*, the gauge conditions preventing $\Psi_0$ from absorbing
$\bar x_{\psi}\Psi_1$, rising to `5332` at the fitted spread and `18700` at double it. The
spread multiplies the information roughly quadratically; it does not supply it.

Scaling the eigenvalues' data part by $442/30$ --- information adds over supernovae and the
prior precision on `z_c` is the identity --- puts 11 of 23 directions above ten times the
prior at the training sample, against 4 at thirty objects. So the full sample should identify
about what $K_{\psi} = 12$ supplies for the mode and not all 23, and a $K_{c}$ near 12 is
indicated at either sample size, with $K_{\psi} = 24$ kept for $\Psi_0$, which the epochs
pin directly. Separating the two orders, which the model currently ties together, is the
change these measurements argue for.

### Where the stiffness is, measured at a mode rather than a draw (2026-10-22)

The mode-free model at the declared orders, new gauge, Hessian from central differences of
Stan's gradient over the 176 unbounded coordinates at the optimum.

**The Hessian is negative definite there**: eigenvalues from `-5.59e8` to `-5.04e-2`, none
positive. The module docstring of `dgsn.stan.precondition` says this posterior's Hessian is
indefinite and that it is "nowhere locally Gaussian", measured at the \salt\ start, the
posterior mean and both optimize modes. At a *mode* of this variant it is definite, so
`laplace` would run and a Hessian preconditioner exists. The two are compatible --- definite
at a maximum, indefinite at draws --- but "nowhere" overstates it.

**The stiffness is in the coefficients.** The stiffest direction puts 100 percent of its
weight on the 53 coefficients and the thirty stiffest average 41.5 percent against an even
share of 30.1. An earlier record here claimed the opposite, that the stiffness had left the
coefficient block, on 27.5 percent against 29.3; that was measured at a *draw* of the
*with-mode* model, two differences at once, and it was over-read.

**And the per-object blocks do not set the global conditioning.** Each object's own block is
positive definite with condition 6039 median, range 1168 to 38027, and one common rotation
takes it to 13.3, worst 173.7, a factor of 21 in the step count --- not the 36 inferred
earlier by deleting a row and column from the with-mode Hessian, which was the right shape
at the wrong point. But nested in the whole problem it buys almost nothing:

| whitened | raw condition | after diagonal adaptation |
|---|---|---|
| nothing | `1.11e10` | `6.45e5` |
| the 53 coefficients | `3.02e9` | `6.11e4` |
| the per-object blocks | `2.14e12` | `6.46e5` |
| both | `5.35e9` | `4.78e4` |

The second column is the one to read: Stan adapts a diagonal metric, so a block whitening
that merely rescales coordinates buys nothing it would not have got anyway, and a raw
condition number credits or blames it for exactly that. Read raw, the per-object whitening
looks 193 times harmful; after adaptation it moves the conditioning by a tenth of a percent.
That is `precondition.py`'s recorded $(12, 8)$ result --- "whitening the per-object blocks
changes nothing at all" --- with a mechanism and a second confirmation. The coefficient
rotation carries the gain, 10.6 times, and the per-object rotation adds 1.28 on top of it.

What survives of the per-object work is one stable fact: the common stiffest direction is
`(-0.671, +0.391, -0.631)` on `(m_peak, colr, x_s)` here against `(-0.670, +0.418, -0.610)`
with the mode, across a change of model, of gauge, and of evaluation point. Brightness,
colour and dilation at the anchor, which is the width-luminosity relation as a curvature.

Also: `optimize`'s `polish` loop cannot terminate in `s_delta`, that direction being flat in
likelihood and rising in prior by Appendix A, so its four restarts walk up the ridge at about
three minutes each and the re-placement discards the distance. `polish=False` took the
optimum from fifteen minutes to 182 seconds with no loss, and is now the right default when
the mode is wanted as a starting point.

### The two departure modes, by what removing them costs (2026-10-23)

Three programs now, nested: `hier.stan` with both departure modes,
`hier_nomode.stan` without $\shapeturn\turnone$, `hier_common.stan` without $x_p q_1$ as
well, so that every supernova walks one curve at one rate profile and differs only in
brightness, colour, overall speed and timing. 267, 213 and 167 sampled values on thirty
objects at $K_{\psi} = 24$, $K_q = 16$; six, five and four parameters an object.

Removing both modes empties the gauge. Eq. (gauge)'s four conditions on the traversal pair
and two on the turning pair all involve a mode, so in `hier_common.stan` $b = \tilde b$ and
$d = \tilde d$ and $G_{\arc}$ is inert. Both sign freedoms go with their modes, so that
program has no discrete symmetry and needs no relabeling --- which removes by construction
the `flip_psi` instability that contaminated `R-hat` on `c_rel`.

At the optimum, the cost of each removal:

| | MLE lp | cost of the removal |
|---|---|---|
| both modes | `-13258.5` | --- |
| no $\turnone$ | `-13271.9` | 13 nats |
| neither | `-13432.0` | a further 160 |

So $q_1$ is worth about twelve times $\turnone$, which inverts what the sampling diagnostics
suggested. That is consistent rather than contradictory: $\turnone$ is the badly determined
one --- four informed directions of 23, falling as $k^{-2.79}$, $\shapeturn$ with posterior
sd 1.52 against a unit prior --- while $q_1$ is well determined, $\lVert\mathbf{a}\rVert$
being exactly 1 with a stable direction. Being well determined is what makes a mode
expensive to remove.

A partial sampling run agrees about $\turnone$ and argues against dropping it. The mode-free
fit reached 124 to 273 sampling draws before being stopped, at `-2 lp` per epoch
`17.10`--`17.11` on all four chains against `16.98` with the mode: 0.13 an epoch, so about
204 in `-2 lp` over 1568 epochs for 54 coordinates saved. Read as a likelihood ratio that is
$\chi^{2} = 204$ on some 54 degrees of freedom, fourteen standard deviations, though the
reading is loose --- the densities carry priors, the counts differ so no proper test applies,
and the run was not converged, with 3.7 to 15.0 percent of transitions divergent against
2.25 with the mode.

One harness note: `s_delta` came back from the optimizer at 25.24 for `hier_common` against
2.959 and 1.555 for the other two, rms $u_{\mathrm{del}}$ at `0.013`. The ridge of
Appendix~A lengthens as the model simplifies, the timing block having more of the fitting to
do and less to trade against, and the re-placement is what makes the optimum usable as a
start. Also: a gradient check at an optimum is weak --- `2.1e-4` here against `1e-8` at the
\salt\ start --- because differencing a small gradient loses digits.

### A relabeling that reached the copies and not the original (2026-10-23)

Candidate for the traps list in `CLAUDE.md`. It produced a wrong number, reported it as a
success, and the success message was one I had written.

Section 2.3 leaves each pair a sign, and `hier.stan` reports the branch per draw. Pooling or
transferring across branches therefore has to relabel first. The relabeling negated the
columns named `z_a.*` and `z_c.*` --- which are *transformed* parameters, copies read out of
the rotation --- and left `w_coef.*`, the vector actually sampled, untouched. Anything built
from `w_coef` beside the relabeled `mu_p` and `u_p` then had $\mathbf{a}$'s sign against
$x_p$'s, so $x_p\mathbf{a}$ inverted and the traversal ran backwards: 38109 nats of
likelihood at a point that should have transferred exactly, reported as "carried 20 blocks".

Two things made it hard to see. Every check I ran compared the transferred point against
`best_draw` of the same run, and both sides had the same defect, so each block agreed to
`0.000e+00` --- three such comparisons in a row, all circular. And the symptom pointed
elsewhere: the arclength clamp started biting, `frac_clamped` going from `1.4e-5` to
`6.4e-3`, which reads as an interval problem rather than a sign problem.

What found it was comparing against something built by a different route, by hand from the
raw CSV row, and what should have found it sooner is the log density. A count of blocks
carried cannot detect this; `lp` at the transferred point cannot miss it. `inits_from_run`
now reports `lp` when given the program and data, and that is the number to read.

The repair is not to relabel `w_coef`: with a rotation in force, $R$ mixes its slots, so
negating one slot is wrong. The gauge-level blocks are reported in their own right, so the
fix is to read `z_a, b_til, z_c, d_til` --- which the relabeling does act on --- and re-pack.
`pieces` now prefers them too, which matters because it builds every rotation: a
preconditioner from a mixed-branch source carried the same inversion.

Also settled here: for a starting point take the best draw, not the mean. The same transfer
from the pooled mean lands at `-34580` against the best draw's `-13247.8`, which matches the
source draw to the digit. A parameter-wise mean of a nonlinear posterior need not be a point
the model fits, and on an unconverged run --- `R-hat` 1.44, effective size 8 --- it is not.
This is the second time the same mistake has cost a measurement; the first put residuals at
`chi2/N` 4.9 when every draw sat at 1.07.

## Which priors the data actually overrules, and the shape of the ones it does not

Open. Raised 2026-10-23, after the placement priors were constrained and the
fitted scatter removed.

The test is one number per parameter: the posterior width against the prior
width at the same point. Below 0.3 the data decide and the prior could be
anything; above 0.7 the prior decides and its shape is a modelling choice
being made silently. Measured so far, at K = (24, 16) on `runs/stage3-k24`
under that run's own mode-one convention for `tau`:

| | crossover, first k with post/prior > 0.5 | prior-dominated (> 0.7) | data-dominated (< 0.3) |
|---|---|---|---|
| `b_til`, q_0 | k = 5 | 7 of 15 | 2 of 15 |
| `d_til`, Psi_0 | k = 3 | 10 of 23 | 2 of 23 |

So roughly half the basis is held up by Eq. (coefprior) rather than by the
data, and the half that is held up is the half that sets smoothness. That is
the opposite of what was found for the placement priors, which shrank by
2.7e-4 to 8.3e-4 and were removed for costing nothing.

Two things follow, neither done.

**The shape is untestable from inside the fit.** One realization per mode
gives nothing to test Gaussianity against, and it is doing real work. The
move that weakens the shape without losing propriety is a heavier tail ---
Student-t with inferred nu, or a horseshoe --- which lets one genuinely large
high-k mode through while still shrinking the rest. Whether q_0 or Psi_0 has
such a mode is itself unmeasured.

**The same measurement has not been made on the three propriety priors.**
`x_s_dev` and `c_dev` at N(0,1) and `delta_t` at N(0,3) are asserted to be
four to forty times wider than the spreads they bound, which is an argument
from the realized spread and not from the width ratio. Run the same table on
them from `runs/stage3-common-gauge` when it finishes. If any comes out
prior-dominated, the claim in Section 5 that it is a propriety condition and
not a population model is wrong as stated.

Related: whether those three need a prior at all. **Measured 2026-10-23, and
they differ.** Walking a ray to infinity inside the hyperplane --- component
i up by t, component j down by t --- with the block's own Gaussian penalty
added back, so what is left is the likelihood:

| t | `c_dev`, lp + penalty | `delta_t`, lp + penalty |
|---|---|---|
| 0 | -8.35e4 | -8.35e4 |
| 3 | -4.67e6 | -1.10e5 |
| 10 | -2.05e12 | -2.19e5 |
| 100 | -2.05e84 | -156709.38 |
| 300 | -2.05e251 | -156709.38 |
| 1000 | -inf | -156709.38 |

`c_dev` is proper under a flat prior and the normal can go. In the hyperplane
some component must run to +infinity, which drives that object's predicted r
flux up, and a Gaussian-in-flux likelihood punishes that doubly
exponentially. Checked on the worst ray available --- the object with 5 r
epochs up, the one with 113 down, the minimum over the sample being 5 --- and
it diverges faster, not slower, since the "up" object is the one being
punished and one epoch suffices.

`delta_t` is not proper and its normal is load-bearing. Past t = 100 every
epoch is outside the phase window, the clamp saturates, the model stops
depending on Delta and the density is flat to the digit: -156709.38 at t =
300 and at t = 1000, change +0.00. The non-monotonicity before that --- the
density *rises* from t = 10 to t = 100 --- is the clamp taking over, a fully
clamped fit being bad but finite where a half-clamped one is worse.

The same test on the `x_s` block, and all of it is load-bearing. Both tails
of `s_bar` are flat, not just the one Section 5 named:

| | plateau | flat from |
|---|---|---|
| `s_bar` down (rate -> 0, track frozen at the anchor) | -4.83e6 | s_bar = -53 |
| `s_bar` up (rate -> inf, every epoch in the arclength clamp) | -2.93e6 | s_bar = +47 |
| `x_s_dev`, inside the hyperplane | -2.47e5 | t = 50 |

Each is flat to four decimals over a further factor of two or more. The
upward tail is the one Section 5 omitted and is the *higher* plateau of the
two, so it is the more dangerous runaway, not the lesser. Both ends produce a
constant light curve --- frozen at the anchor one way, pinned at the clamp
the other --- which is why each is a positive constant rather than zero.

`x_s_dev` does not inherit propriety from the sum-to-zero constraint the way
`c_dev` does, and the reason is structural: colour has no clamp, so the
compensating object's flux runs to infinity and the likelihood dies, whereas
arclength is clamped at both ends and every runaway saturates. That is the
test to apply to any future constrained block --- does the forward map clamp
that direction, or let it diverge.

Not yet applied: dropping `c_dev ~ normal(0, 1)` from the three hierarchies.
It would change no number, the per-object posterior sd of colour being 0.029
mag against a prior width of 1, and the gain is the same as for `m_peak` and
`c_bar` --- nothing asserted about a distribution. It does invalidate
whatever fit is running.

## The phase softening: what each half of it is for (2026-11-01)

Eq. (soft) tapered the predicted flux. That is not a deweighting: with `f_hat`
driven to zero an epoch leaving the phase window contributes its whole measured
flux as a residual, parameter-independent and gradientless, and in the
partial-taper zone the model is instructed to predict a fraction of the true
flux while the placement parameters absorb the difference. Section 4 was candid
that this was a barrier rather than a soft window --- "free if it was consistent
with zero, expensive if it was a detection, which is the pushback wanted" --- so
the construction matched its stated intent. The intent was the thing to change.
The taper is now a weight on the epoch's term in Eq. (like), and the prediction
is the model's own.

**The barrier never fires on the posterior, but it is reachable on the
support, and an earlier version of this entry had that wrong.** `frac_tapered`
is 0.0000 in every chain of every run on disk, and the largest `mu_delta` ever
drawn is 2.43 d with a largest deviation of 1.085 d, so the realized draws stay
well inside. The claim that the softening therefore "could never fire" used
`mu_delta`'s box alone and concluded a reach of [-17.98, +42.99]. But
`delta_t = mu_delta + d_dev` and the deviations are walled at +-3 as well
(`hier_common.stan` says so in as many words: "Together they put Delta in
[-6, 6]"), so the reach on the support is [-20.71, +45.72], and for sixteen of
the thirty objects the window is crossed at a smaller `|Delta|` than the bound
allows -- by 0.75 d at the object that binds first. `scripts/phase_reach.py`
prints it. The same slip reached the comment at `src/dgsn/stan/data.py`,
Section 4 of the note and Section 9.3 of the implementation document, all now
corrected: the softening is what makes those draws representable, not a
statement about draws that cannot occur.

Section 4's claim that the cost of a tapered epoch "falls on `tmax` alone,
which is then held to wherever the archive's `t0` placed the data window" is
still wrong, for the unaffected reason: the mechanism is a weight on epochs the
posterior does not visit, not a prior on `tmax`, and what anchoring there is
sits in `Delta`'s box. Moving the taper to the weight changed `lp__` and all
162 gradient coordinates by `0.000e+00` against the Oct 26 binary.

**The clamp, meanwhile, was biasing epochs that exist.** `clamp01` is symmetric
about the edge, so it is half engaged there, and at the old `eps = 1e-2`
--- 0.65 d of the 65 d window --- it still displaced the evaluation point of an
epoch two days inside by 0.028 d. With `ds/dp` near 1 mag/d a fortnight before
peak that is up to 0.012 mag on the epochs that constrain the rise, against a
per-band residual scatter of 0.036 to 0.059. At `eps = 1e-3`, the value
`eps_arc` already used, the displacement is 2.7e-15 d two days inside the edge
and 1.4e-8 d one day inside -- zero in double precision -- so inside the window
no prediction is modified at all, while outside it the displacement is the
excursion itself and the weight alone decides what the epoch counts for. Measured at the best draw of `runs/stage3-common-split`:
`lp` rose by 5.09e-3 nats and the gradient moved by 0.086% of its norm,
concentrated on `b_0` (4578.63 to 4562.42) and on the `m_peak` and `x_s` of a
handful of objects --- which is the signature of the earliest epochs of a few
supernovae, and is why the change is not cosmetic.

The general shape, and the reason this sat unnoticed: **a softening that is
provably never reached cannot be validated by running the fit**, and one that
is reached can be validated only by looking at the quantity it displaces rather
than at the fit's own diagnostics. `frac_tapered` and `frac_clamped` were both
0.0000 throughout, and both remained 0.0000 while a 0.012 mag bias sat on the
rise: the diagnostics answer "did the clamp saturate", not "did the clamp move
the prediction".

Not settled here: whether the 0.012 mag mattered. The arclength reach is where
to look, since the earliest epochs are where `s` is most negative and the two
`tau_psi` solutions differ in exactly that --- mode A carrying `s(-15 d)` to
-8.5 to -9.7, outside the declared interval, where mode B stays inside at -7.9.

## Holding Eq. (ccoef)'s scales: a negative result, and why (2026-11-01)

Three arms of `stan/hier_common_scale.stan` at (K_psi, K_q) = (24, 16) on the
thirty, against `runs/stage3-common-split` as the shape-0 reference, which the
program reproduces bit-identically (lp and all 162 gradient coordinates to
`0.000e+00`). `prior_shape` 1 holds `sigma` and `alpha` and keeps the normal;
2 holds them and takes a Student-t, `nu = 1` for Cauchy. The per-degree decay
`(k/kbar)^-alpha` is kept under every shape, since the prior scale spans 230x
across the turning block at K_psi = 24 and one constant cannot stand in for it.

Leapfrogs per effective draw of `||d||`, which is machine-independent and so
the figure of merit:

| arm | `||d||` Rhat | ESS | lf/eff.draw |
|---|---|---|---|
| scales sampled (reference) | 1.301 | 10.3 | 357808 |
| held, normal | 1.466 | 7.9 | 750679 |
| held, Cauchy | 2.266 | 5.1 | 1200063 |

2.1x and 3.4x worse, and worse on every other quantity too --- `lp__` Rhat
1.068 against 1.735 and 1.761. The Cauchy arm spent all 1635 of its draws at
the treedepth cap of 12, so even that cost is censored and the true figure is
larger. Zero divergences anywhere, which is what a stepsize three to four
times below the reference's buys.

**What makes this more than slow mixing: the curvature at the anchor changes
sign.** Eq. (peakcond) asks `kappa(0) > 0`, the condition that the anchor is
peak brightness, and Section 2.3 declines to impose it and anticipates the fit
will satisfy it. Measured per chain:

| run | kappa0 by chain | draws with kappa0 < 0 |
|---|---|---|
| reference | 1435, 1715, 1700, 1570 | 0.0% in all four |
| held, normal | -464, -341, -444, -344 | 99.0 to 100.0% |
| held, Cauchy | +5930, +905, -323, -305 | 0.0, 1.1, 98.7, 97.6% |

So holding the scales moved the fit into a region where the light-curve anchor
is not a brightness maximum, in every chain of one arm and half of the other,
and the Cauchy arm's four chains sit in three different places.

**The cause, which was not visible when the ladder was designed.**
`src/dgsn/stan/data.py` took `TAU_PSI = 2.237` and `ALPHA_PSI = 0.633` from the
posterior of `runs/stage3-common-split`, and that run sees only one of two
solutions. `runs/stage3-common-halfnorm`, the same program at the same orders
on byte-identical data and differing only in `R`, straddles both: chains 2 and
4 at `tau_psi` 2.5 with `kappa0` near 1600 and `lp` near -4070, chains 1 and 3
at `tau_psi` 22 with `kappa0` near 9700 and `lp` -3997 and -4017. The upper
solution is 63 nats higher in density and differs by a factor of six in the
model's headline quantity. Holding scales measured in the lower one therefore
pinned every arm into it by construction, which is why no prior shape moved
anything, and the pinning is what broke the peak condition: the fit had been
using the freedom in `tau_psi` to stay self-consistent.

The general shape, worth keeping: **a constant lifted out of a posterior
inherits that posterior's convergence, and a held constant cannot be corrected
by the fit that uses it.** `TAU_Q`, `TAU_PSI`, `ALPHA_Q` and `ALPHA_PSI` are
lower-mode values and are to be re-measured, or marked as such, before any arm
holds them again.

`lp__` is not strictly comparable between the arms and the reference: the
held-scale program samples 158 coordinates rather than 162 and its target
lacks the four `tau` and `alpha` prior terms. Those are worth under a nat at
these values, so the 31 nats between the held-normal arm's -4041.3 and the
reference's -4072.0 is not explained by them, but it is suggestive of a third
region rather than established.

## (12, 16) at sixty objects: stopped at the depth cap, and a second bimodality (2026-11-04)

`runs/stage3-k1216-n60` --- `hier_common` at `Kq = 12`, `Kpsi = 16`, 60
objects and 3682 epochs, `max_treedepth 11`, 500 warmup and 500 sampling,
started from `runs/stage3-k88-free`'s best draw with the 30 shared objects
carried by name and the 30 new ones placed from \salt. Stopped by hand at
iteration ~750 of 1000 after 22 h per chain. It is a negative result twice
over.

**Every trajectory ran to the cap.** Mean `n_leapfrog` is 2047 on all four
chains, which is $2^{11}-1$ exactly; treedepth mean 11.00, 99.6% of
transitions at 11, and zero divergences --- a figure that means nothing when
no trajectory ended on its own U-turn. The K ladder's estimate for (12, 16)
was $\sqrt{\mathrm{cond}} \approx 761$, i.e. about $2^{9.6}$, and that
estimate came from 30 objects; at 60 the requirement is past $2^{11}$ and the
ladder under-predicted it.

**Treedepth cannot be inferred from wall-clock, and the attempt here was
circular.** With `save_warmup` off, nothing reaches the CSV until iteration
501, so for the first 18 h the only evidence was the draw rate. Three
brackets were produced from it (depth 9.8 to 10.8, then "about 9.8 to 10.0")
and all three were wrong, because the inference assumes the trajectory length
is set by the U-turn: once the sampler is capped, the rate reports the cap and
not the need, and no arithmetic on it can recover the depth. The run's one
transferable lesson is procedural --- `scripts/stage3_hier.py` gained
`--save-warmup` the same day, and an order not previously run gets it, so the
stop-or-continue decision is an observation from the first iteration.

**A 2--2 split from byte-identical starting points.** All four
`inits-*.json` hash to `b96ff030e24efe6b`\dots, so the split is produced by
momentum seeds alone:

| | chain 1 | chain 2 | chain 3 | chain 4 |
|---|---|---|---|---|
| `mu_delta` | $-1.2944$ | $-1.2929$ | $-1.0684$ | $-1.0550$ |
| `c_bar` | $+0.0200$ | $+0.0197$ | $+0.0543$ | $+0.0554$ |
| `lp__` | $-24592.4$ | $-24591.4$ | $-24651.0$ | $-24648.5$ |
| step size | 0.00227 | 0.00254 | 0.00023 | 0.00019 |

The two pairs sample the identical program on identical data, so the 58 nats
between them are comparable, and the step size differing by a factor of 10 to
13 is a difference in local curvature rather than in luck. Rank-normalised
split R-hat over the partial sampling draws --- hand-rolled, because
`from_csv` wants complete files --- puts 679 of 689 coordinates above 1.01,
worst 2.03 at `colr[2]`, minimum ESS_bulk 55.

**This is not the `tau_psi` ray.** `tau_psi` agrees across all four chains
(7.59 to 8.07), where the split recorded at (24, 16) was in `tau_psi` itself
and lay along $\|d\| \propto \tau_\psi$. What separates the pairs here is
$\langle\Delta\rangle$ against `c_bar`: the common phase offset traded against
the mean colour, which is the degeneracy a two-band model with no SED is most
exposed to. Worth characterising, but only at an order that mixes.

**Unexplained, and flagged rather than claimed.** $\langle\Delta\rangle$ is
$-1.06$ to $-1.29$ d in both modes, against $-0.395 \pm 0.096$ in
`runs/stage3-k88-free` and $-0.52$ to $-0.63$ across the six earlier
30-object runs. Both modes agree on sign and rough size, so it is not a mode
artifact; but this run changed the sample size and both orders at once, so
nothing here says whether 60 objects or $Kpsi = 16$ moved it. `(12, 12)` at
the same 60 objects is the arm that separates them, and it is running.

## Warmup depth before the first metric update says nothing (2026-11-04)

`runs/stage3-k1212-n60` --- the same 60 objects and 3682 epochs as
`runs/stage3-k1216-n60`, `Kq = Kpsi = 12`, 22 coefficients, `max_treedepth`
raised to 12 and `--save-warmup` on. **Stopped by hand at 70 to 90 warmup
draws of 500, which was too early to measure anything, and the stop was a
mistake.** The entry is kept for the mistake, which is cheap to repeat.

**What was read, and why it was misread.** Two readings were taken:

| reading | elapsed | last-25 depth | fraction at cap 12 | leapfrogs |
|---|---|---|---|---|
| ~50 draws | 13 min | 6.0 to 6.7 | 0.000 to 0.024 | 84 to 230 |
| ~80 draws | 2 h 07 m | 10.4 to 10.8 | 0.244 to 0.329 | 1191 to 1480 |

The rise was read as the sampler climbing to the cap, and the draw rate
between the two readings was extrapolated to 26 h of remaining warmup, or 78
to 90 h if it saturated. Both numbers are void. CmdStan's default warmup for
`num_warmup = 500` is `init_buffer 75 | windows 25, 50, 100, 200 |
term_buffer 50`, so the inverse metric is first estimated at **iteration
100** and re-estimated at 150, 250 and 450. Every draw in both readings came
from the init buffer and the first window --- before any metric existed. Tree
depth there is a property of the unit metric and the initial step size, not of
the posterior, and a rate measured there cannot be extrapolated across a
window boundary.

**What the boundary does, measured on the companion run.**
`runs/stage3-k88-n60` is (8, 8) on the identical 60 objects, and it shows the
same rise followed by the regime change the (12, 12) stop pre-empted. Per
chain, in blocks of 25 draws:

| draws | depth mean | fraction at cap 12 | step size at block end |
|---|---|---|---|
| 0--25 | 2.0 to 2.8 | 0.00 | $\sim 3\times10^{-5}$ |
| 25--50 | 5.0 to 7.6 | 0.00 to 0.16 | $\sim 6\times10^{-5}$ |
| 50--75 | 8.2 to 10.8 | 0.32 to 0.80 | $\sim 3\times10^{-5}$ |
| 75--100 | 10.0 to 11.3 | 0.80 to 0.92 | $\sim 4\times10^{-5}$ |
| 100--125 | 9.2 to 9.8 | 0.20 to 0.28 | $\sim 4\times10^{-3}$ |

The step size jumps by two orders of magnitude at draws 101--104 and again at
151--153 --- the ends of the first two windows --- and the depth falls from
11.2 to 9.4 with it. A run stopped at draw 85 looks like a run heading for the
cap and is in fact a run that has not started.

**The rule.** Do not read tree depth, step size or draw rate from warmup
before the second metric update, i.e. before iteration 150 at
`num_warmup = 500`; prefer iteration 250, after the third. `--save-warmup`
makes these readable within minutes, which is its value, but early
readability is not early meaning. `runs/stage3-k1216-n60` is a genuine
saturation --- 99.6% at the cap over 250 *post*-warmup draws with the metric
fully adapted --- and remains a real negative result; (12, 12) is not, and is
unresolved rather than refuted.

**Still true of the ladder, on the evidence that does bear on it.** The
planning note's table was computed by Cauchy interlacing on
`runs/ref-k2416-eps3`'s **30**-object posterior. Interlacing bounds what
truncating K does to the conditioning and models no other change, so the
table is a statement about order at fixed sample size. The sample-size cost
has now been measured once at fixed order: (8, 8) realised depth 8.02 with
max 9 and nothing at the cap at 30 objects in `runs/stage3-k88-free`, against
depth 9.2 to 9.8 with 20 to 28% at cap 12 at 60 objects and warmup not yet
finished. Doubling the objects costs roughly 1.5 doublings of trajectory at
fixed order, which the ladder does not predict and was never built to.

**Also learned about the cap.** Raising `max_treedepth` from 11 to 12 was
argued as costless on the grounds that NUTS stops at the U-turn when it can.
That is true and incomplete: the cap also sets the worst case when the
sampler cannot, so a cap of 12 doubles the wall-clock of a run that
saturates. Both halves belong in the decision.

## Eq. (chip): what was left out, and what to check (2026-12-05)

- **Additive group offset.** `scripts/chip_variance.py` also fits a shared
  flux offset per group, `sigma_a`. Given `sigma_c` it adds `2 dlnL` = 56 in
  `g` and 74 in `r`, with `sigma_a` ~ 600 and ~1450 flux units, and in `r` it
  takes `sigma_c` from 0.026 to 0.019. Eq. (chip) carries only the scale. The
  additive term would be a second rank-one update per group, `sigma_a^2 1 1'`,
  so rank two and still O(n), if a fit shows residual group offsets at faint
  flux.
- **Common mode.** Pairs see only differences between groups, so `s_b` is
  the spread of groups about an object's common level. Eq. (chip) treats each
  group as independent and so also widens the object's mean level by
  `s_b / sqrt(n_groups)`. That goes into `m_peak`'s error, which is honest
  for a calibration term but is not what the pairs measured.
- **The test.** Fit `rot_xgq_chip` against `rot_xgq` on the stage-3 sixty,
  using the same starts. Read `sigma_c` against the pair values above, and
  `sigma_b` falling, by roughly the quadrature removal of the coherent part,
  and `chip_hat` (each group's conditional offset) against the
  `offsets.csv` of `scripts/multifield_pairs.py`.
- **Not in the JAX path.** `DG-speed`'s `jax/warm_nuts.py` (stage 4, run
  separately) has its own likelihood and does not see this.

