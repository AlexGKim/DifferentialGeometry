// Out-of-sample fit of one supernova under rot_xgq, with the global functions
// held at stored draws of a training run.
//
// What it samples.  For each of G training draws g (passed as data), the six
// local parameters of one object that was not in the training sample, from
//   p(theta | data of this object, globals_g)
// under rot_xgq's own likelihood and per-object prior.  The G copies are
// independent given the data, so one chain samples all of them at once, and
// pooling the copies over g is the cut posterior
//   int p(theta | object, g) p(g | training) dg :
// the training posterior of the globals carried through, the object's data
// never acting back on the globals.  That is what makes the fit out of sample.
//
// The per-object part of rot_xgq, unchanged:
//   m_peak in (5, 30);  x_s, x_p, x_psi uniform on (-20, 20), with
//   x_s_tot = x_s + b_0 / sqrt(vhi - vlo);  delta_t = mu_delta + d, d ~ N(0, d_sd);
//   alpha = d_0 + x_psi c_0;  floor sigma_b in the likelihood.
// colr is c_bar + c_dev there, with c_dev flat and unbounded; a new object has
// no sum-to-zero partner, so colr is given the box (-5, 5) here, wider than any
// colour a supernova in this sample reaches.  The sum-to-zero constraints of
// the centred gauge bind the training objects only: they fix what Psi_0 and q_0
// mean, and a new object is measured in those coordinates.
//
// 2026-12-05: rot_xgq's outlier mixture (mix_eps, mix_k), its x_psi box and
// its per-chip calibration.  This object's non-reference groups (field/rcid
// within a band; grp 0 is the reference) each get a flux scale
// 1 + zp_sd[b] z_zp and offset off_sd[b] z_off, z ~ N(0, 1), with the widths
// rot_xgq was given: they are locals of this object, sampled per copy.  The
// coordinate vector grows to D = 6 + 2 N_grp, (z_zp, z_off) carried as is.
// mix_eps = 0, xpsi_box = 20, N_grp = 0 is the program before that date.
// 2026-12-08: optional x_psi ~ N(0, s_xpsi^2) at each copy's s_xpsi (rot_xgq1n);
// xpsi_normal = 0 is the program before that date.
//
// The traversal anchor P0v + Qbar is the training run's: Qbar averages over the
// training epochs, so those epochs are passed (anc_*) and the anchor is rebuilt
// exactly as rot_xgq.stan's transformed data builds it.  Using this object's
// own epochs would move the origin of x_s under it.
//
// Coordinates.  Box parameters are carried on the logit scale and d as is,
// u = (logit m_peak, logit colr, logit x_s, logit x_p, logit x_psi, d), and
// u = u_mu + u_L w with w the sampled coordinate, so a pilot run's mean and
// Cholesky factor (data) make the copies near-isotropic.  u_mu = 0, u_L = I is
// the plain parameterisation.  The Jacobian of the logit maps is added; the
// affine map is constant.
#include dgsn_functions.stan
data {
#include dgsn_grid_data.stan
  // the training epochs, for the traversal anchor only
  int<lower=1> anc_N_sn;
  int<lower=0> anc_N;
  vector[anc_N] anc_dt;
  vector[anc_N_sn] anc_z;
  array[anc_N_sn] int<lower=1> anc_start;
  array[anc_N_sn] int<lower=1> anc_stop;
  int<lower=0, upper=1> qbar_on;
  int<lower=1> qbar_npan;
  // the object
  int<lower=1> N;
  vector[N] dt;
  vector[N] f;
  vector<lower=0>[N] sig_f;
  array[N] int<lower=1, upper=2> band;
  real<lower=0> z_obj;
  real<lower=0> d_sd;
  real<lower=0, upper=1> mix_eps;
  real<lower=1> mix_k;
  real<lower=0> xpsi_box;
  int<lower=0> N_grp;
  array[N] int<lower=0, upper=N_grp> grp;
  vector<lower=0>[2] zp_sd;
  vector<lower=0>[2] off_sd;
  // the globals, one row per training draw
  int<lower=1> G;
  array[G] vector[Kq - 1] a_g;
  array[G] vector[Kq - 1] b_g;
  array[G] vector[Kpsi - 1] c_g;
  array[G] vector[Kpsi - 1] d_g;
  vector[G] c0_g;
  vector[G] d0_g;
  vector[G] b0_g;
  vector[G] mu_delta_g;
  array[G] vector<lower=0>[2] sigma_b_g;
  array[G] int<lower=0, upper=1> flip_q_g;
  array[G] int<lower=0, upper=1> flip_psi_g;
  // the x_psi population prior x_psi ~ N(0, s_xpsi^2) of rot_xgq1n, one scale
  // per copy; xpsi_normal = 0 leaves x_psi flat on its box as before
  int<lower=0, upper=1> xpsi_normal;
  vector<lower=0>[G] s_xpsi_g;
  // the pilot's whitening
  vector[6 + 2 * N_grp] u_mu;
  cholesky_factor_cov[6 + 2 * N_grp] u_L;
}
transformed data {
#include dgsn_grid_tdata.stan
  vector[anc_N] v_ep0;
  row_vector[Kq - 1] anchor_v;
  real MAG2FRAC = 0.4 * log(10);
  real sq_v = sqrt(vhi - vlo);
  vector[5] lb = [5, -5, -20, -20, -xpsi_box]';
  vector[5] ub = [30, 5, 20, 20, xpsi_box]';
  int D = 6 + 2 * N_grp;
  vector[N] gon = rep_vector(0, N);
  vector[N] zpw = rep_vector(0, N);
  vector[N] offw = rep_vector(0, N);
  for (i in 1:N)
    if (grp[i] > 0) {
      gon[i] = 1;
      zpw[i] = zp_sd[band[i]];
      offw[i] = off_sd[band[i]];
    }
  for (n in 1:anc_N_sn)
    for (i in anc_start[n]:anc_stop[n]) {
      real wph = (anc_dt[i] / (1 + anc_z[n]) - pmin) / (pmax - pmin);
      v_ep0[i] = v_of_p(pmin + (pmax - pmin) * clamp01(wph, eps), delta_p);
    }
  anchor_v = P0v + (qbar_on == 1
                    ? traversal_qbar(v_ep0, Kq, vlo, vhi, qbar_npan, xg, wg, P0v)
                    : rep_row_vector(0, Kq - 1));
}
parameters {
  array[G] vector[6 + 2 * N_grp] w;
}
transformed parameters {
  array[G] vector[6 + 2 * N_grp] u;
  array[G] vector[N_grp] z_zp;
  array[G] vector[N_grp] z_off;
  array[G] vector[N] g_scale;
  array[G] vector[N] g_add;
  vector[G] m_peak;
  vector[G] colr;
  vector[G] x_s_tot;
  vector[G] x_p;
  vector[G] x_psi;
  vector[G] delta_t;
  vector[G] alpha;
  for (g in 1:G) {
    vector[5] th;
    u[g] = u_mu + u_L * w[g];
    th = lb + (ub - lb) .* inv_logit(u[g][1:5]);
    m_peak[g] = th[1];
    colr[g] = th[2];
    x_s_tot[g] = th[3] + b0_g[g] / sq_v;
    x_p[g] = th[4];
    x_psi[g] = th[5];
    delta_t[g] = mu_delta_g[g] + u[g][6];
    alpha[g] = d0_g[g] + x_psi[g] * c0_g[g];
    z_zp[g] = u[g][7:(6 + N_grp)];
    z_off[g] = u[g][(7 + N_grp):D];
    g_scale[g] = rep_vector(1, N);
    g_add[g] = rep_vector(0, N);
    for (i in 1:N)
      if (grp[i] > 0) {
        g_scale[g][i] += zpw[i] * z_zp[g][grp[i]];
        g_add[g][i] = offw[i] * z_off[g][grp[i]];
      }
  }
}
model {
  for (g in 1:G) {
    vector[5] h = u[g][1:5];
    matrix[N, 4] lf;
    // flat on each box: the Jacobian of the logit map
    target += sum(log_inv_logit(h) + log1m_inv_logit(h));
    u[g][6] ~ normal(0, d_sd);
    if (xpsi_normal) x_psi[g] ~ normal(0, s_xpsi_g[g]);
    z_zp[g] ~ std_normal();
    z_off[g] ~ std_normal();
    // the vectorised forward map: same arithmetic as log_flux_rot, which
    // generated quantities keep (dgsn_functions.stan)
    lf = log_flux_rot_fast(dt, band, z_obj, m_peak[g], colr[g], x_s_tot[g], x_p[g], x_psi[g],
                      delta_t[g], alpha[g], a_g[g], b_g[g], c_g[g], d_g[g],
                      pmin, pmax, smin, smax, eps, eps_t, eps_s, zp,
                      Kq, vlo, vhi, delta_p, Kpsi, ulo, uhi, delta, m, J,
                      edges_v, Xv_nodes, jacw_v, edges_u, Xu_nodes, jacw_u, xg, wg, P0, T,
                      anchor_v);
    target += -0.5 * neg2_loglike_mix(f, sig_f, g_scale[g] .* exp(lf[:, 1]) + g_add[g],
                                      exp(lf[:, 2]), MAG2FRAC * sigma_b_g[g][band],
                                      mix_eps, mix_k);
  }
}
generated quantities {
  // rot_xgq's names, one entry per copy
  vector[G] x_p_rel;
  vector[G] x_psi_rel;
  vector[G] lp_sn;
  vector[G] ll_sn;
  vector[G] chi2_sn;
  vector[G] s_pmin;
  vector[G] s_pmax;
  array[G] vector[N] resid_z;
  array[G] vector[N] s_epoch;
  real frac_tapered = 0;
  real frac_clamped = 0;
  row_vector[Kq - 1] anchor = anchor_v;
  for (g in 1:G) {
    matrix[N, 4] lf = log_flux_rot(dt, band, z_obj, m_peak[g], colr[g], x_s_tot[g], x_p[g],
                                   x_psi[g], delta_t[g], alpha[g],
                                   a_g[g], b_g[g], c_g[g], d_g[g],
                                   pmin, pmax, smin, smax, eps, eps_t, eps_s, zp,
                                   Kq, vlo, vhi, delta_p, Kpsi, ulo, uhi, delta, m, J,
                                   edges_v, Xv_nodes, jacw_v, edges_u, Xu_nodes, jacw_u,
                                   xg, wg, P0, T, anchor_v);
    vector[N] sfr = MAG2FRAC * sigma_b_g[g][band];
    vector[N] V = square(sig_f) + square(sfr .* f);
    vector[N] fh = g_scale[g] .* exp(lf[:, 1]) + g_add[g];
    x_p_rel[g] = flip_q_g[g] ? -x_p[g] : x_p[g];
    x_psi_rel[g] = flip_psi_g[g] ? -x_psi[g] : x_psi[g];
    lp_sn[g] = -0.5 * neg2_loglike(f, sig_f, fh, exp(lf[:, 2]));
    ll_sn[g] = -0.5 * neg2_loglike_mix(f, sig_f, fh, exp(lf[:, 2]), sfr, mix_eps, mix_k);
    chi2_sn[g] = sum(exp(lf[:, 2]) .* square(f - fh) ./ V);
    resid_z[g] = (f - fh) ./ sqrt(V);
    s_epoch[g] = lf[:, 3];
    for (i in 1:N) {
      frac_tapered += (lf[i, 2] < log(0.99));
      frac_clamped += (abs(lf[i, 4] - lf[i, 3]) > eps_s * (smax - smin));
    }
    {
      vector[2] ends = arclength([pmin + 5, pmax - 5]', x_s_tot[g], b_g[g] + x_p[g] * a_g[g],
                                 Kq, vlo, vhi, delta_p, m, J, edges_v, Xv_nodes, jacw_v,
                                 xg, wg);
      s_pmin[g] = ends[1];
      s_pmax[g] = ends[2];
    }
  }
  frac_tapered /= N * G;
  frac_clamped /= N * G;
}
