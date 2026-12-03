// The forward map of the rotated programs (rot_xgq and its relatives) at a
// batch of stored draws, run with fixed_param.  It exists so that figures of
// a fit are drawn from the model's own functions: Python passes the
// transformed parameters a sampler wrote, this evaluates the curves on dense
// grids, and Python only draws the axes.
//
// One "evaluation" is one set of forward-map inputs: one draw's globals with
// one object's locals, or with chosen amplitudes for a population curve.  The
// grids are shared by every evaluation.
//
// Outputs, per evaluation e:
//   mag_g, mag_r   magnitudes at rest-frame phase p_eval, through log_flux_rot
//                  at dt = p (1 + z) + delta_t, so clamps and the rotation act
//                  exactly as in the likelihood;
//   s_of_p         arclength reached at p_eval (before the arclength clamp);
//   ln_rate        ln ds/dp at p_eval: x_s - anchor.qc + P(v).qc;
//   gam_x, gam_y   gamma(s) at s_eval, rotated by alpha about the anchor;
//   psi, kappa     the tangent angle (alpha included) and its s-derivative.
//
// The traversal anchor is rebuilt from the run's own data dict exactly as
// rot_xgq.stan's transformed data builds it, so pass that data.json whole
// (CmdStan ignores the keys this program does not declare).
#include dgsn_functions.stan
data {
#include dgsn_grid_data.stan
  int<lower=1> N_sn;
  int<lower=0> N;
  vector[N] dt;
  vector[N_sn] z;
  array[N_sn] int<lower=1> start;
  array[N_sn] int<lower=1> stop;
  int<lower=0, upper=1> qbar_on;
  int<lower=1> qbar_npan;
  // evaluations
  int<lower=0> E;
  array[E] vector[Kq - 1] a_e;
  array[E] vector[Kq - 1] b_e;
  array[E] vector[Kpsi - 1] c_e;
  array[E] vector[Kpsi - 1] d_e;
  vector[E] alpha_e;
  vector[E] m_peak_e;
  vector[E] colr_e;
  vector[E] x_s_e;
  vector[E] x_p_e;
  vector[E] x_psi_e;
  vector[E] delta_t_e;
  vector[E] z_e;
  int<lower=0> Np;
  vector[Np] p_eval;
  int<lower=0> Ns;
  vector[Ns] s_eval;
}
transformed data {
#include dgsn_grid_tdata.stan
  vector[N] v_ep0;
  row_vector[Kq - 1] anchor_v;
  for (n in 1:N_sn)
    for (i in start[n]:stop[n]) {
      real wph = (dt[i] / (1 + z[n]) - pmin) / (pmax - pmin);
      v_ep0[i] = v_of_p(pmin + (pmax - pmin) * clamp01(wph, eps), delta_p);
    }
  anchor_v = P0v + (qbar_on == 1
                    ? traversal_qbar(v_ep0, Kq, vlo, vhi, qbar_npan, xg, wg, P0v)
                    : rep_row_vector(0, Kq - 1));
  array[2 * Np] int band_p;
  for (i in 1:Np) {
    band_p[i] = 1;
    band_p[Np + i] = 2;
  }
}
generated quantities {
  array[E] vector[Np] mag_g;
  array[E] vector[Np] mag_r;
  array[E] vector[Np] s_of_p;
  array[E] vector[Np] ln_rate;
  array[E] vector[Ns] gam_x;
  array[E] vector[Ns] gam_y;
  array[E] vector[Ns] psi;
  array[E] vector[Ns] kappa;
  for (e in 1:E) {
    vector[Kq - 1] qc = b_e[e] + x_p_e[e] * a_e[e];
    vector[Kpsi - 1] pc = d_e[e] + x_psi_e[e] * c_e[e];
    if (Np > 0) {
      vector[2 * Np] dtp = append_row(p_eval, p_eval) * (1 + z_e[e]) + delta_t_e[e];
      matrix[2 * Np, 4] lf = log_flux_rot(dtp, band_p, z_e[e],
          m_peak_e[e], colr_e[e], x_s_e[e], x_p_e[e], x_psi_e[e], delta_t_e[e],
          alpha_e[e], a_e[e], b_e[e], c_e[e], d_e[e],
          pmin, pmax, smin, smax, eps, eps_t, eps_s, zp,
          Kq, vlo, vhi, delta_p, Kpsi, ulo, uhi, delta, m, J,
          edges_v, Xv_nodes, jacw_v, edges_u, Xu_nodes, jacw_u, xg, wg, P0, T,
          anchor_v);
      real inv = 1 / (0.4 * log(10));
      mag_g[e] = zp - inv * lf[1:Np, 1];
      mag_r[e] = zp - inv * lf[(Np + 1):(2 * Np), 1];
      s_of_p[e] = lf[1:Np, 3];
      for (i in 1:Np)
        ln_rate[e][i] = x_s_e[e] - anchor_v * qc
                        + traversal_row(v_of_p(p_eval[i], delta_p), Kq, vlo, vhi) * qc;
    }
    if (Ns > 0) {
      matrix[Ns, 2] g = curve(s_eval, pc, Kpsi, ulo, uhi, delta, m, J,
                              edges_u, Xu_nodes, jacw_u, xg, wg, P0, T);
      real ca = cos(alpha_e[e]);
      real sa = sin(alpha_e[e]);
      gam_x[e] = ca * g[:, 1] - sa * g[:, 2];
      gam_y[e] = sa * g[:, 1] + ca * g[:, 2];
      for (i in 1:Ns) {
        real u = u_of_s(s_eval[i], delta);
        psi[e][i] = alpha_e[e] + psi_at(u, pc, Kpsi, ulo, uhi, P0, T);
        kappa[e][i] = turning_deriv_row(u, Kpsi, ulo, uhi, T) * pc / (delta * cosh(u));
      }
    }
  }
}
