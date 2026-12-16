// rot_mean3: every supernova on one mean curve, in (g, r) or (g, r, i).
//
// Written 2026-12-12 for the comparison Alex asked for: the extended g/r
// model (rot_xgq1n: colour, stretch, x_p, x_psi) against a g/r/i model whose
// intrinsic terms are the g - r colour, the r - i colour and stretch.  This
// program is the second, and with n_band = 2 also the not-extended g/r
// reference (colour and stretch).
//
// The curve.  Unit tangent (cos th cos psi, cos th sin psi, sin th) in
// (g, r, i) with the Euclidean metric, so arclength is ds^2 = dg^2 + dr^2 +
// di^2.  psi = -pi/2 + d0 + Psi_0(u) and th = e0 + Theta_0(u) on the turning
// basis of Eq. (basispsi); psi_0 = -pi/2 still makes s = 0 a stationary point
// of g whatever th is.  With n_band = 2 there is no th (e_til has length 0)
// and the curve is the g/r curve of Eq. (quadrature).
//
// The traversal.  Eq. (travlog) with x_p = 0: ln ds/dp = x_s + q_0(p), the
// anchor as rot_xgq (qbar_on).  No departure mode, so the gauge is only
// sum x_s = 0 (with b_0 carrying the mean); the constants of psi and th are
// fitted, as d_0 is in rot_xgq.
//
// Placement.  g = gamma_g + m_peak, r = gamma_r + m_peak - colr,
// i = gamma_i + m_peak - colr - cri.  cri exists only for the N_i objects with
// i epochs (i_index > 0); for the rest it would be unconstrained.
//
// Likelihood, per-chip terms, priors on the shared parameters and their
// bounds: rot_xgq's, band-indexed over n_band.  b_til, d_til and e_til are
// flat, as b_til and d_til are in rot_xgq.
//
// Coordinates (2026-12-12).  The shared parameters are sampled as w with
// (b_til, d_til, e_til, c_bar, ci_bar, b_0, mu_delta) = w0 + L w, w0 and L data
// (L constant, so the posterior is unchanged; their bounds become a hard box).
// Sampled raw, combinations of the turning coefficients that bend the curve
// only within ~0.05 mag of g max are 1500x wider than their conditional
// widths, and a diagonal metric collapsed the step size from 0.2 to 4e-4 at
// the first window (gr and gri, 60 i-rich objects); rot_xgq's R is the same
// fix.  L is the Cholesky factor of the inverse Hessian of that block at the
// L-BFGS mode (scripts/mean3_whiten.py).  Ke <= Kpsi terms of th: th's top
// coefficients were flat directions (negative curvature at 16).
//
// Window escapes (2026-12-13).  Without departure modes some objects shift
// delta_t by weeks (-53 d, -21 d, +25 d at 60 i-rich SNe) so the phase taper
// drops their awkward epochs, which outweighs the N(0, d_sd) prior; through
// sum-to-zero d_dev this also pinned mu_delta on its box.  delta_t is boxed at
// |delta_t| <= dt_cap (10 d, ~3 d_sd), as the out-of-sample fits reject
// |d| > 3 d_sd.  Alex's choice.
#include dgsn_functions.stan
data {
#include dgsn_grid_data.stan
  int<lower=2, upper=3> n_band;
  int<lower=1> N_sn;
  int<lower=0> N;
  vector[N] dt;
  vector[N] f;
  vector<lower=0>[N] sig_f;
  array[N] int<lower=1, upper=n_band> band;
  array[N_sn] int<lower=1> start;
  array[N_sn] int<lower=1> stop;
  vector[N_sn] z;
  int<lower=1> grainsize;
  real<lower=0> d_sd;
  int<lower=0, upper=1> qbar_on;
  int<lower=1> qbar_npan;
  real<lower=0, upper=1> mix_eps;
  real<lower=1> mix_k;
  int<lower=0> N_grp;
  array[N] int<lower=0, upper=N_grp> grp;
  vector<lower=0>[n_band] zp_sd;
  vector<lower=0>[n_band] off_sd;
  int<lower=0, upper=N_sn> N_i;
  array[N_sn] int<lower=0, upper=N_i> i_index;
  int<lower=1, upper=Kpsi> Ke;
  int<lower=1> n_w;
  vector[n_w] w0;
  matrix[n_w, n_w] L;
  real<lower=0> dt_cap;   // |delta_t| <= dt_cap (days), hard box: no window escapes (2026-12-13)
  int<lower=0, upper=1> lin_ext;   // 1: straight continuation past [smin, smax] (2026-12-14)
  int<lower=0, upper=1> chart_rot; // 1: tangent (cos th cos psi, cos th sin psi, sin th) is in the chart frame Rchart' (g, r, i)
  matrix[3, 3] Rchart;             // orthonormal; its third column is the chart's pole in (g, r, i)
  real<lower=0> mpk_sd;            // > 0: m_peak ~ normal(m_bright, mpk_sd) (2026-12-14)
  vector[N_sn] m_bright;           // brightest good g epoch, S/N > 5 (NaN replaced by the median upstream)
  int<lower=0, upper=1> bishop;    // 1: pole-free tangent, rotation-minimising frame (2026-12-14); g/r/i only
  int<lower=1> bish_n;             // Bishop grid: 2 bish_n steps over [ulo, uhi]
  real<lower=0> d0_sd;             // > 0: d0 ~ normal(0, d0_sd), the anchor held at g maximum (2026-12-15)
  int<lower=0, upper=1> tvec;      // 1: tangent v/|v|, v = (s/sqrt(s^2+a^2), P, Q): g max at s = 0, no pole (2026-12-15)
  real<lower=0> tvec_a;            // a in the g component of v
  real<lower=0> dev_sd;            // sd of the weak priors on x_s, c_dev (and ci_dev unless ci_sd >= 0); 0 = off (2026-12-16)
  real ci_sd;                      // sd of the ci_dev prior; < 0: dev_sd's value, 0 = off (2026-12-16, common recipe)
  int<lower=0, upper=1> mu0;       // 1: mean delta_t = 0, time origin at the sample-mean catalogue t0 (2026-12-15)
}
transformed data {
#include dgsn_grid_tdata.stan
  vector[N] v_ep0;
  row_vector[Kq - 1] Qbar;
  row_vector[Kq - 1] anchor_v;
  array[N_sn] int sn_index;
  int n_e = n_band == 3 ? Ke : 0;
  int n_ci = N_i > 0 ? 1 : 0;
  real b0_hi = 10 * sqrt(vhi - vlo);
  real b0_lo = -20 * sqrt(vhi - vlo);
  if (n_w != Kq - 1 + Kpsi + n_e + n_ci + 3) reject("n_w must be Kq - 1 + Kpsi + n_e + n_ci + 3");
  real MAG2FRAC = 0.4 * log(10);
  for (n in 1:N_sn) sn_index[n] = n;
  for (n in 1:N_sn)
    for (i in start[n]:stop[n]) {
      real wph = (dt[i] / (1 + z[n]) - pmin) / (pmax - pmin);
      v_ep0[i] = v_of_p(pmin + (pmax - pmin) * clamp01(wph, eps), delta_p);
    }
  Qbar = qbar_on == 1
         ? traversal_qbar(v_ep0, Kq, vlo, vhi, qbar_npan, xg, wg, P0v)
         : rep_row_vector(0, Kq - 1);
  anchor_v = P0v + Qbar;
}
parameters {
  vector[n_w] w;
  vector<lower=5, upper=30>[N_sn] m_peak;
  sum_to_zero_vector[N_sn] c_dev;
  sum_to_zero_vector[N_i > 0 ? N_i : 1] ci_dev;   // one unused zero when N_i = 0: Stan has no empty sum_to_zero_vector
  sum_to_zero_vector[N_sn] x_s;
  sum_to_zero_vector[N_sn] d_dev;
  vector<lower=0>[n_band] sigma_b;
  vector[N_grp] z_zp;
  vector[N_grp] z_off;
}
transformed parameters {
  vector[n_w] gw = w0 + L * w;
  vector[Kq - 1] b_til = gw[1:(Kq - 1)];
  vector[Kpsi] d_til = gw[Kq:(Kq + Kpsi - 1)];
  vector[n_e] e_til = gw[(Kq + Kpsi):(Kq + Kpsi + n_e - 1)];
  real c_bar = gw[Kq + Kpsi + n_e];
  vector[n_ci] ci_bar = gw[(Kq + Kpsi + n_e + 1):(Kq + Kpsi + n_e + n_ci)];
  real b_0 = gw[Kq + Kpsi + n_e + n_ci + 1];
  real mu_delta = gw[Kq + Kpsi + n_e + n_ci + 2];
  vector[N_sn] delta_t = (mu0 == 1 ? 0 : mu_delta) + d_dev;
  vector[N_sn] x_s_tot = x_s + b_0 * inv_sqrt(vhi - vlo);
  vector[N_sn] colr = c_bar + c_dev;
  vector[N_sn] cri = rep_vector(0, N_sn);
  for (n in 1:N_sn)
    if (i_index[n] > 0) cri[n] = ci_bar[1] + ci_dev[i_index[n]];
}
model {
  if (abs(c_bar) > 5 || b_0 < b0_lo || b_0 > b0_hi
      || (n_ci > 0 && abs(ci_bar[1]) > 5) || max(abs(delta_t)) > dt_cap)
    target += negative_infinity();
  sigma_b ~ normal(0, 0.1);
  // Weak priors on the per-object deviations (2026-12-13, Alex): 4-7x their
  // measured spread (colour sd 0.24, stretch 0.15-0.2), so they shape nothing,
  // but an object that gives up on a band (colour -16, ln stretch -17, its epochs
  // absorbed by the outlier component) sits on a flat plateau with no gradient
  // back; the prior supplies it.
  // mu_delta: normal(0, d_sd) instead of the +-3 d box (2026-12-14, Alex): with
  // no taper the box protected nothing, and g/r/i's mean offset settles near
  // -2.7 d, where the box (a wall after whitening) made the divergences.
  mu_delta ~ normal(0, d_sd);
  // m_peak near the brightest good g epoch (2026-12-14): weak (1 mag), but it
  // closes the plateau where an object 'gives up' (m_peak -> 27, model flux ~ 0,
  // every epoch an outlier), which trapped a 73-SN chain.
  if (mpk_sd > 0) m_peak ~ normal(m_bright, mpk_sd);
  if (d0_sd > 0) d_til[1] ~ normal(0, d0_sd);
  if (dev_sd > 0) {
    x_s ~ normal(0, dev_sd);
    c_dev ~ normal(0, dev_sd);
  }
  if (N_i > 1 && (ci_sd < 0 ? dev_sd : ci_sd) > 0) ci_dev ~ normal(0, ci_sd < 0 ? dev_sd : ci_sd);
  d_dev ~ normal(0, d_sd);
  z_zp ~ std_normal();
  z_off ~ std_normal();
  {
    vector[Kpsi - 1] d = d_til[2:Kpsi];
    real d0 = d_til[1];
    vector[Kpsi - 1] e = rep_vector(0, Kpsi - 1);
    real e0 = n_e > 0 ? e_til[1] : 0;
    if (n_e > 1) e[1:(n_e - 1)] = e_til[2:n_e];
    vector[2 * m + 1] Cv = prefix_from_zero(exp(Xv_nodes * b_til) .* jacw_v, m, J);
    int use_b = (bishop == 1 && n_band == 3 && tvec == 0) ? 1 : 0;
    matrix[2 * m + 1, 3] C3 = use_b == 1 ? rep_matrix(0, 2 * m + 1, 3)
                            : (tvec == 1 ? curve3v_prefix(d, d0, e, e0, Xu_nodes, u_nodes, jacw_u, m, J, delta, tvec_a)
                                         : curve3_prefix(d, d0, e, e0, Xu_nodes, jacw_u, m, J));
    matrix[use_b == 1 ? 2 * bish_n + 1 : 1, 6] BT;
    if (use_b == 1) BT = bishop_table(T * d, T * e, d0, e0, ulo, uhi, delta, bish_n);
    else BT = rep_matrix(0, 1, 6);
    vector[N_sn] x_s_a = x_s_tot - anchor_v * b_til;
    vector[N] g_scale = rep_vector(1, N);
    vector[N] g_add = rep_vector(0, N);
    for (i in 1:N) {
      if (grp[i] > 0) {
        g_scale[i] += zp_sd[band[i]] * z_zp[grp[i]];
        g_add[i] = off_sd[band[i]] * z_off[grp[i]];
      }
    }
    target += reduce_sum(partial_sum_mean3, sn_index, grainsize,
                         dt, f, sig_f, MAG2FRAC * sigma_b[band], g_scale, g_add, band,
                         start, stop, z, m_peak, colr, cri, x_s_a, delta_t,
                         Cv, b_til, C3, d, d0, e, e0,
                         pmin, pmax, smin, smax, eps, eps_t, eps_s, zp,
                         vlo, vhi, delta_p, edges_v, ulo, uhi, delta, edges_u,
                         xg, wg, P0, T, mix_eps, mix_k, lin_ext, chart_rot, Rchart,
                         use_b, bish_n, BT, tvec, tvec_a);
  }
}
