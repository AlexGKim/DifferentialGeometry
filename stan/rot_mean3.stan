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
}
transformed data {
#include dgsn_grid_tdata.stan
  vector[N] v_ep0;
  row_vector[Kq - 1] Qbar;
  row_vector[Kq - 1] anchor_v;
  array[N_sn] int sn_index;
  int n_e = n_band == 3 ? Kpsi : 0;
  int n_ci = N_i > 0 ? 1 : 0;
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
  vector[Kq - 1] b_til;
  vector[Kpsi] d_til;
  vector[n_e] e_til;
  vector<lower=5, upper=30>[N_sn] m_peak;
  real<lower=-5, upper=5> c_bar;
  sum_to_zero_vector[N_sn] c_dev;
  vector<lower=-5, upper=5>[n_ci] ci_bar;
  sum_to_zero_vector[N_i > 0 ? N_i : 1] ci_dev;   // one unused zero when N_i = 0: Stan has no empty sum_to_zero_vector
  real<lower = -20 * sqrt(vhi - vlo), upper = 10 * sqrt(vhi - vlo)> b_0;
  sum_to_zero_vector[N_sn] x_s;
  real<lower=-3, upper=3> mu_delta;
  sum_to_zero_vector[N_sn] d_dev;
  vector<lower=0>[n_band] sigma_b;
  vector[N_grp] z_zp;
  vector[N_grp] z_off;
}
transformed parameters {
  vector[N_sn] delta_t = mu_delta + d_dev;
  vector[N_sn] x_s_tot = x_s + b_0 * inv_sqrt(vhi - vlo);
  vector[N_sn] colr = c_bar + c_dev;
  vector[N_sn] cri = rep_vector(0, N_sn);
  for (n in 1:N_sn)
    if (i_index[n] > 0) cri[n] = ci_bar[1] + ci_dev[i_index[n]];
}
model {
  sigma_b ~ normal(0, 0.1);
  x_s ~ uniform(-20, 20);
  d_dev ~ normal(0, d_sd);
  z_zp ~ std_normal();
  z_off ~ std_normal();
  {
    vector[Kpsi - 1] d = d_til[2:Kpsi];
    real d0 = d_til[1];
    vector[Kpsi - 1] e = n_e > 0 ? e_til[2:Kpsi] : rep_vector(0, Kpsi - 1);
    real e0 = n_e > 0 ? e_til[1] : 0;
    vector[2 * m + 1] Cv = prefix_from_zero(exp(Xv_nodes * b_til) .* jacw_v, m, J);
    matrix[2 * m + 1, 3] C3 = curve3_prefix(d, d0, e, e0, Xu_nodes, jacw_u, m, J);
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
                         xg, wg, P0, T, mix_eps, mix_k);
  }
}
