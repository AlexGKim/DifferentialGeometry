// rot_xgq's traversal anchor and gauge metric for one data dict, so that a
// start can be carried between samples without Python evaluating a basis.
//
// Why this exists.  With qbar_on = 1 the anchor is P0v + Qbar, and Qbar is
// the mean of the traversal row under the measure the sample's epochs impose
// (traversal_qbar).  Changing the sample therefore moves the anchor and, with
// it, Gvq, under which a is normalised.  A carried object keeps its light
// curve exactly when its x_s absorbs (A_new - A_old) . (b + x_p a) and its
// x_p absorbs the change in ||a||; both need A and Gvq at the two samples,
// and both are basis integrals.  So Stan computes them, with the lines below
// copied from rot_xgq.stan's transformed data, and hands them over.
//
// fixed_param only.  Takes rot_xgq's data dict; CmdStan ignores the names it
// does not declare.
#include dgsn_functions.stan
data {
#include dgsn_grid_data.stan
  int<lower=1> N_sn;
  int<lower=0> N;
  vector[N] dt;
  array[N_sn] int<lower=1> start;
  array[N_sn] int<lower=1> stop;
  vector[N_sn] z;
  int<lower=0, upper=1> qbar_on;
  int<lower=1> qbar_npan;
}
transformed data {
#include dgsn_grid_tdata.stan
  vector[N] v_ep0;
  row_vector[Kq - 1] Qbar;
  row_vector[Kq - 1] anchor_v;
  matrix[Kq - 1, Kq - 1] Gvq;
  for (n in 1:N_sn)
    for (i in start[n]:stop[n]) {
      real wph = (dt[i] / (1 + z[n]) - pmin) / (pmax - pmin);
      v_ep0[i] = v_of_p(pmin + (pmax - pmin) * clamp01(wph, eps), delta_p);
    }
  Qbar = qbar_on == 1
         ? traversal_qbar(v_ep0, Kq, vlo, vhi, qbar_npan, xg, wg, P0v)
         : rep_row_vector(0, Kq - 1);
  anchor_v = P0v + Qbar;
  Gvq = traversal_gram_shift(Kq, vlo, vhi, anchor_v, 4, xg, wg);
}
generated quantities {
  row_vector[Kq - 1] anchor = anchor_v;
  matrix[Kq - 1, Kq - 1] gram_vq = Gvq;
  real v_span = vhi - vlo;
}
