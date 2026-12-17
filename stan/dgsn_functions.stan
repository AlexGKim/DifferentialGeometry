// The model of docs/tex/model-definition.tex, once.  #included by every program
// under stan/.  Nothing per-supernova is hard-coded here: every constant of
// Sections 2.3, 4 and 5.1 arrives as data.
//
// Conventions.  A "grid" is the two-sided composite Gauss-Legendre rule of
// Section 5.1: m equal panels on [lo, 0] and m on [0, hi], J nodes each, so
// that zero is edge m+1 of 2m+1 and the prefix table gives an exact zero
// there.  Indices are 1-based as in Stan: panel q spans edges[q]..edges[q+1].
functions {

  // ---- Legendre --------------------------------------------------------
  // Degrees 0..n-1 on [lo, hi], each scaled by sqrt((2k+1)/(hi-lo)) so that
  // the set is orthonormal under int f g dx over [lo, hi].
  row_vector legendre_row(real x, int n, real lo, real hi) {
    row_vector[n] P;
    real t = 2 * (x - lo) / (hi - lo) - 1;
    P[1] = 1;
    if (n > 1) P[2] = t;
    for (k in 2:(n - 1))
      P[k + 1] = ((2 * k - 1) * t * P[k] - (k - 1) * P[k - 1]) / k;
    for (k in 1:n)
      P[k] *= sqrt((2 * k - 1) / (hi - lo));
    return P;
  }

  // d/dx of legendre_row, by P'_{k+1} = P'_{k-1} + (2k+1) P_k in t.
  row_vector legendre_deriv_row(real x, int n, real lo, real hi) {
    row_vector[n] P;
    row_vector[n] D;
    real t = 2 * (x - lo) / (hi - lo) - 1;
    P[1] = 1;
    D[1] = 0;
    if (n > 1) {
      P[2] = t;
      D[2] = 1;
    }
    for (k in 2:(n - 1)) {
      P[k + 1] = ((2 * k - 1) * t * P[k] - (k - 1) * P[k - 1]) / k;
      D[k + 1] = D[k - 1] + (2 * k - 1) * P[k];
    }
    for (k in 1:n)
      D[k] *= sqrt((2 * k - 1) / (hi - lo)) * 2 / (hi - lo);
    return D;
  }

  // ---- The two bases of Section 2.3 -----------------------------------
  // Traversal: Legendre in v, degrees 1..Kq-1 (no constant).
  row_vector traversal_row(real v, int Kq, real vlo, real vhi) {
    return legendre_row(v, Kq, vlo, vhi)[2:Kq];
  }

  // Turning: Legendre in u, degrees 1..Kpsi-1, each shifted by its value at
  // s = 0 (u = 0) and re-orthonormalized by T, the transpose-inverse of the
  // Cholesky factor of the shifted Gram matrix.  T is upper triangular, so
  // mode k is a combination of degrees at most k: Gram-Schmidt in ascending
  // degree.
  row_vector turning_row(real u, int Kpsi, real ulo, real uhi,
                         row_vector P0, matrix T) {
    return (legendre_row(u, Kpsi, ulo, uhi)[2:Kpsi] - P0) * T;
  }

  row_vector turning_deriv_row(real u, int Kpsi, real ulo, real uhi, matrix T) {
    return legendre_deriv_row(u, Kpsi, ulo, uhi)[2:Kpsi] * T;
  }

  // The values P_k(0) the turning basis is shifted by.
  row_vector turning_shift(int Kpsi, real ulo, real uhi) {
    return legendre_row(0, Kpsi, ulo, uhi)[2:Kpsi];
  }

  // T for turning_row: Gram = I + (uhi - ulo) P0' P0, Gram = R R', T = inv(R)'.
  matrix turning_transform(int Kpsi, real ulo, real uhi, row_vector P0) {
    int n = Kpsi - 1;
    matrix[n, n] G = add_diag((uhi - ulo) * (P0' * P0), 1.0);
    matrix[n, n] R = cholesky_decompose(G);
    return mdivide_left_tri_low(R, identity_matrix(n))';
  }

  // The Gram matrix of the turning basis under ds, the measure the light
  // curve sees: G_s[j,k] = int Ptilde_j Ptilde_k delta cosh u du over the
  // gauge span [glo, ghi] in u, which lies inside the basis interval
  // [ulo, uhi], by a two-sided composite rule fine enough (m panels a side,
  // J points) that products of the highest modes are integrated to rounding.
  // The gauge of Section 2.3 is c' G_s c = 1, d' G_s c = 0.
  matrix turning_gram_s(int Kpsi, real ulo, real uhi, real glo, real ghi, real delta,
                        row_vector P0, matrix T, int m, vector xg, vector wg) {
    int n = Kpsi - 1;
    matrix[n, n] G = rep_matrix(0, n, n);
    vector[2 * m + 1] edges;
    for (i in 0:m) edges[i + 1] = glo * (m - i) / m;
    for (i in 0:m) edges[m + 1 + i] = ghi * i / m;
    for (q in 1:(2 * m)) {
      real half = 0.5 * (edges[q + 1] - edges[q]);
      real mid = 0.5 * (edges[q + 1] + edges[q]);
      for (j in 1:rows(xg)) {
        real u = mid + half * xg[j];
        row_vector[n] r = (legendre_row(u, Kpsi, ulo, uhi)[2:Kpsi] - P0) * T;
        G += (half * wg[j] * delta * cosh(u)) * (r' * r);
      }
    }
    return G;
  }

  // ---- Coordinates -------------------------------------------------------
  real u_of_s(real s, real delta) { return asinh(s / delta); }
  real s_of_u(real u, real delta) { return delta * sinh(u); }
  real v_of_p(real p, real delta_p) { return asinh(p / delta_p); }
  real p_of_v(real v, real delta_p) { return delta_p * sinh(v); }

  // ---- The two-sided composite Gauss-Legendre grid ----------------------
  // edges[1] = lo, edges[m+1] = 0, edges[2m+1] = hi.
  vector grid_edges(real lo, real hi, int m) {
    vector[2 * m + 1] e;
    for (i in 0:m) e[i + 1] = lo * (m - i) / m;
    for (i in 0:m) e[m + 1 + i] = hi * i / m;
    return e;
  }

  // Nodes and weights of the whole grid, panel-major: node (q-1)*J + j.
  vector grid_nodes(vector edges, vector xg) {
    int Q = rows(edges) - 1;
    int J = rows(xg);
    vector[Q * J] x;
    for (q in 1:Q) {
      real half = 0.5 * (edges[q + 1] - edges[q]);
      real mid = 0.5 * (edges[q + 1] + edges[q]);
      x[((q - 1) * J + 1):(q * J)] = mid + half * xg;
    }
    return x;
  }

  vector grid_weights(vector edges, vector wg) {
    int Q = rows(edges) - 1;
    int J = rows(wg);
    vector[Q * J] w;
    for (q in 1:Q)
      w[((q - 1) * J + 1):(q * J)] = 0.5 * (edges[q + 1] - edges[q]) * wg;
    return w;
  }

  // Which panel x lies in, for x in [lo, hi]: the last edge not above x.
  // A comparison loop rather than floor(), which Stan will not cast to an
  // integer when its argument depends on parameters.
  int panel_of(real x, vector edges) {
    int Q = rows(edges) - 1;
    int q = 1;
    for (i in 2:Q)
      if (x >= edges[i]) q = i;
    return q;
  }

  // Integral from zero to every edge, from the weighted node values fw.
  // C[m+1] is exactly zero; C[q] is the integral from 0 to edges[q].
  vector prefix_from_zero(vector fw, int m, int J) {
    int Q = 2 * m;
    vector[Q + 1] C;
    C[m + 1] = 0;
    for (q in (m + 1):Q)
      C[q + 1] = C[q] + sum(fw[((q - 1) * J + 1):(q * J)]);
    for (i in 1:m) {              // Stan ranges only ascend: walk q = m..1
      int q = m + 1 - i;
      C[q] = C[q + 1] - sum(fw[((q - 1) * J + 1):(q * J)]);
    }
    return C;
  }

  // The fresh J-point rule on [e0, x] for the remainder past the last edge.
  vector fresh_abscissae(real x, real e0, vector xg) {
    return 0.5 * (x + e0) + 0.5 * (x - e0) * xg;
  }
  vector fresh_weights(real x, real e0, vector wg) {
    return 0.5 * (x - e0) * wg;
  }

  // ---- Softening, Section 4 --------------------------------------------
  // eps * log(1 + exp(x/eps)) written so that neither branch overflows.
  real softplus(real x, real eps) {
    real z = x / eps;
    return eps * (fmax(z, 0) + log1p_exp(-abs(z)));
  }

  // Eq. (soft): the C-infinity clamp of w onto [0, 1].
  real clamp01(real w, real eps) {
    return softplus(w, eps) - softplus(w - 1, eps);
  }

  // log of the flux taper of Eq. (soft): softplus at eps_t/10, turn-off eps_t.
  // eps_t = 0 turns the taper off (weight 1 for every epoch): the data window
  // is then fixed by the catalogue t0 alone and a shift of delta_t cannot drop
  // epochs from the likelihood (2026-12-13).
  real log_taper(real w, real eps_t) {
    if (eps_t == 0) return 0;
    real e = softplus(-w, eps_t / 10) + softplus(w - 1, eps_t / 10);
    return -square(e / eps_t);
  }

  // ---- The traversal, Eq. (travlog) -------------------------------------
  // s(p) for phases p inside the modelling window.  qc = b + x_p a.
  // Xv_nodes holds the traversal basis at the fixed v nodes; jacw_v the
  // weights times delta_p cosh v there.
  vector arclength(vector p, real x_s, vector qc,
                   int Kq, real vlo, real vhi, real delta_p, int m, int J,
                   vector edges_v, matrix Xv_nodes, vector jacw_v,
                   vector xg, vector wg) {
    int N = rows(p);
    vector[N] s;
    // Eq. (gauge) anchors the traversal pair at the origin, q_0(0) = q_1(0) = 0.
    // The anchored functions are b.P(v) - b.P(0) and a.P(v) - a.P(0), so both
    // constants ride with qc and ONE subtraction of qc.P(0) from the log rate
    // anchors the pair at once.  Taken out here rather than inside the
    // integrand so that it scales the prefix table and the fresh panel
    // identically; x_s is then ln(ds/dp) at p = 0 exactly.
    real x_s_a = x_s - legendre_row(0, Kq, vlo, vhi)[2:Kq] * qc;
    vector[2 * m + 1] C = prefix_from_zero(exp(Xv_nodes * qc) .* jacw_v, m, J);
    for (i in 1:N) {
      real v = v_of_p(p[i], delta_p);
      int q = panel_of(v, edges_v);
      real e0 = edges_v[q];
      vector[J] vj = fresh_abscissae(v, e0, xg);
      vector[J] wj = fresh_weights(v, e0, wg);
      real part = 0;
      for (j in 1:J)
        part += wj[j] * exp(traversal_row(vj[j], Kq, vlo, vhi) * qc)
                * delta_p * cosh(vj[j]);
      s[i] = exp(x_s_a) * (C[q] + part);
    }
    return s;
  }

  // ---- The curve, Eq. (quadrature) --------------------------------------
  // psi at u.  pc = d + x_psi c.
  real psi_at(real u, vector pc, int Kpsi, real ulo, real uhi,
              row_vector P0, matrix T) {
    return -pi() / 2 + turning_row(u, Kpsi, ulo, uhi, P0, T) * pc;
  }

  // gamma(s) as an N x 2 matrix, for arclengths s inside the interval.
  // Xu_nodes holds the turning basis at the fixed u nodes; jacw_u the
  // weights times delta cosh u there.
  matrix curve(vector s, vector pc,
               int Kpsi, real ulo, real uhi, real delta, int m, int J,
               vector edges_u, matrix Xu_nodes, vector jacw_u,
               vector xg, vector wg, row_vector P0, matrix T) {
    int N = rows(s);
    matrix[N, 2] g;
    vector[rows(Xu_nodes)] psi = -pi() / 2 + Xu_nodes * pc;
    vector[2 * m + 1] Cx = prefix_from_zero(cos(psi) .* jacw_u, m, J);
    vector[2 * m + 1] Cy = prefix_from_zero(sin(psi) .* jacw_u, m, J);
    for (i in 1:N) {
      real u = u_of_s(s[i], delta);
      int q = panel_of(u, edges_u);
      real e0 = edges_u[q];
      vector[J] uj = fresh_abscissae(u, e0, xg);
      vector[J] wj = fresh_weights(u, e0, wg);
      real px = 0;
      real py = 0;
      for (j in 1:J) {
        real ps = psi_at(uj[j], pc, Kpsi, ulo, uhi, P0, T);
        real wjac = wj[j] * delta * cosh(uj[j]);
        px += wjac * cos(ps);
        py += wjac * sin(ps);
      }
      g[i, 1] = Cx[q] + px;
      g[i, 2] = Cy[q] + py;
    }
    return g;
  }

  // ---- Observables, Section 4 ------------------------------------------
  // log of the predicted flux of Eq. (predflux) for N epochs.
  // band: 1 = g, 2 = r.  Returns the clamped phase and arclength too, so
  // that the diagnostics of Section 5.2 can be read without recomputation:
  // column 1 log flux, 2 the log likelihood weight, 3 s before the
  // arclength clamp, 4 after.
  //
  // Column 1 is the model's prediction and nothing else.  The taper used to
  // multiply it, which is not a deweighting: with f_hat driven to zero an
  // epoch leaving the window contributes its whole measured flux as a
  // residual, parameter-independent and gradientless, so the construction
  // was a barrier rather than the soft window it was wanted for, and in the
  // partial-taper zone it instructed the model to predict a fraction of the
  // true flux.  Column 2 is now a weight on that epoch's term in Eq. (like)
  // and the prediction is left alone.  Only the weight changes outside the
  // window, never the expected value.
  matrix log_flux(vector dt, array[] int band, real z,
                  real m_peak, real colr, real x_s, real x_p, real x_psi,
                  real delta_t,
                  vector a, vector b, vector c, vector d,
                  real pmin, real pmax, real smin, real smax,
                  real eps, real eps_t, real eps_s, real zp,
                  int Kq, real vlo, real vhi, real delta_p,
                  int Kpsi, real ulo, real uhi, real delta,
                  int m, int J, vector edges_v, matrix Xv_nodes, vector jacw_v,
                  vector edges_u, matrix Xu_nodes, vector jacw_u,
                  vector xg, vector wg, row_vector P0, matrix T) {
    int N = rows(dt);
    matrix[N, 4] out;
    vector[N] p_hat;
    vector[N] s_hat;
    for (i in 1:N) {
      real w = ((dt[i] - delta_t) / (1 + z) - pmin) / (pmax - pmin);
      p_hat[i] = pmin + (pmax - pmin) * clamp01(w, eps);
      out[i, 2] = log_taper(w, eps_t);
    }
    {
      vector[N] s = arclength(p_hat, x_s, b + x_p * a, Kq, vlo, vhi, delta_p,
                              m, J, edges_v, Xv_nodes, jacw_v, xg, wg);
      for (i in 1:N) {
        real vs = (s[i] - smin) / (smax - smin);
        s_hat[i] = smin + (smax - smin) * clamp01(vs, eps_s);
        out[i, 3] = s[i];
        out[i, 4] = s_hat[i];
      }
    }
    {
      matrix[N, 2] g = curve(s_hat, d + x_psi * c, Kpsi, ulo, uhi, delta, m, J,
                             edges_u, Xu_nodes, jacw_u, xg, wg, P0, T);
      for (i in 1:N) {
        real mag = (band[i] == 1) ? g[i, 1] + m_peak : g[i, 2] + m_peak - colr;
        out[i, 1] = -0.4 * log(10) * (mag - zp);
      }
    }
    return out;
  }

  // Eq. (like): -2 ln L in native flux, on the archive's errors alone.
  //
  // The variance used to carry a second term, (0.4 ln10 sigma_b f_hat)^2,
  // a fractional scatter with one fitted scalar per band.  It is gone, and
  // sigma_g and sigma_r with it: ZTF's flux_err already carries both the
  // sky and the source contribution, and the published errors are
  // calibrated -- over the baseline epochs the flux scatters at 0.977 times
  // flux_err, so DR2's own e_scale is already folded in.
  //
  // The log-determinant is gone for the same reason.  It was not optional
  // while the variance depended on the parameters: without it the density
  // falls monotonically in the variance and the fit drives sigma_b to
  // infinity.  With sig_f alone the variance is data, so sum log sig_f^2 is
  // an additive constant, and what this returns is -2 ln L up to that fixed
  // number.  Anything comparing an lp_sn here with one from a program that
  // kept the term has to restore it.
  //
  // w is the per-epoch weight of Eq. (soft), column 2 of log_flux
  // exponentiated: one inside the modelling window, falling smoothly to zero
  // outside it, so that an epoch the model does not claim to describe stops
  // contributing instead of being asked to predict no light.  The same
  // caveat as above applies to it -- an lp_sn from a program that tapered the
  // flux instead is not comparable with one from here.  On the selected
  // epochs every weight is one: the window exceeds the data window by five
  // days at each end and mu_delta is boxed at three, so no draw can carry a
  // phase within two days of the edge.
  real neg2_loglike(vector f, vector sig_f, vector f_hat, vector w) {
    return sum(w .* square((f - f_hat) ./ sig_f));
  }

  // Eq. (like) again, with Eq. (modelerr)'s fractional model error folded in.
  //
  //   V = sig_f^2 + (0.4 ln10 * sigma_b * f)^2
  //
  // sig_f already carries the sky and the source noise, so this second term
  // is not measurement error and would double-count it if it were.  It is
  // *model* error: the gap between the model curve and this supernova's own
  // curve, whose natural size is fractional because a curve good to a few
  // percent is good to a few percent bright or faint.  Without it the fit is
  // driven by whichever objects happen to be best observed -- over the sixty
  // of runs/stage3-k88-n60, Spearman corr(chi2 per epoch, peak S/N) is
  // +0.862 and corr with median sig_f/f is -0.797.
  //
  // The floor rides on the OBSERVED f, not on f_hat.  Where it dominates,
  // the flux is known to one or two percent, so (a f)^2 and (a f_hat)^2
  // agree to a few percent -- negligible in a term whose own size is being
  // estimated.  And at every epoch where the two could differ materially,
  // sig_f/f > 0.1, 426 of 3681, the floor does not dominate at all.  What
  // this buys is that V is data but for one scalar per band, so log V
  // couples to no geometric coordinate and the conditioning of the
  // coefficient block is untouched.
  //
  // log V is NOT optional once sigma_b is fitted.  Without it the density
  // rises monotonically in V and the fit drives sigma_b to infinity.  This
  // is required whichever flux the floor rides on, because sigma_b is a
  // parameter either way; riding on f only makes the term cheap, not
  // unnecessary.
  //
  // sfrac is per-epoch 0.4 ln10 sigma_b[band], so that one call covers both
  // bands.  What this returns is -2 ln L with no constant dropped: unlike
  // neg2_loglike above it is NOT comparable with an lp_sn from a program
  // that omits the log-determinant.
  real neg2_loglike_floor(vector f, vector sig_f, vector f_hat, vector w,
                          vector sfrac) {
    vector[num_elements(f)] V = square(sig_f) + square(sfrac .* f);
    return sum(w .* (square(f - f_hat) ./ V + log(V)));
  }

  // neg2_loglike_floor with each epoch's Gaussian replaced by a two-component
  // mixture: weight 1 - mix_eps on N(0, V), mix_eps on N(0, mix_k^2 V).
  // mix_eps = 0 returns neg2_loglike_floor exactly.  Same convention: -2 ln L,
  // no constant dropped beyond the Gaussian's 2 pi.  Runs-ledger 2026-12-03
  // sections 13 to 15: at Kc = 12 the Gaussian makes a few early-rise epochs
  // at 3 to 5 sigma decide which of two solutions an object takes, and the
  // barriers between them stall every chain; one percent at ten sigma removes
  // the barriers and keeps the quoted errors for the rest.
  real neg2_loglike_mix(vector f, vector sig_f, vector f_hat, vector w,
                        vector sfrac, real mix_eps, real mix_k) {
    if (mix_eps == 0) return neg2_loglike_floor(f, sig_f, f_hat, w, sfrac);
    int n = num_elements(f);
    vector[n] V = square(sig_f) + square(sfrac .* f);
    vector[n] r2 = square(f - f_hat) ./ V;
    vector[n] ll;
    for (i in 1:n)
      ll[i] = log_sum_exp(log1m(mix_eps) - 0.5 * r2[i],
                          log(mix_eps) - log(mix_k) - 0.5 * r2[i] / square(mix_k));
    return sum(w .* (-2 * ll + log(V)));
  }

  // ---- The hierarchy, Section 5: a slice of supernovae for reduce_sum ---
  // -1/2 of Eq. (like) summed over a slice of supernovae.
  real partial_sum(array[] int sn, int first, int last,
                   vector dt, vector f, vector sig_f, array[] int band,
                   array[] int start, array[] int stop, vector z,
                   vector m_peak, vector colr, vector x_s, vector x_p, vector x_psi,
                   vector delta_t,
                   vector a, vector b, vector c, vector d,
                   real pmin, real pmax, real smin, real smax,
                   real eps, real eps_t, real eps_s, real zp,
                   int Kq, real vlo, real vhi, real delta_p,
                   int Kpsi, real ulo, real uhi, real delta,
                   int m, int J, vector edges_v, matrix Xv_nodes, vector jacw_v,
                   vector edges_u, matrix Xu_nodes, vector jacw_u,
                   vector xg, vector wg, row_vector P0, matrix T) {
    real total = 0;
    for (n in sn) {
      int lo = start[n];
      int hi = stop[n];
      matrix[hi - lo + 1, 4] lf = log_flux(dt[lo:hi], band[lo:hi], z[n],
          m_peak[n], colr[n], x_s[n], x_p[n], x_psi[n], delta_t[n],
          a, b, c, d, pmin, pmax, smin, smax, eps, eps_t, eps_s, zp,
          Kq, vlo, vhi, delta_p, Kpsi, ulo, uhi, delta, m, J,
          edges_v, Xv_nodes, jacw_v, edges_u, Xu_nodes, jacw_u, xg, wg, P0, T);
      total += neg2_loglike(f[lo:hi], sig_f[lo:hi], exp(lf[:, 1]), exp(lf[:, 2]));
    }
    return -0.5 * total;
  }

  // The same slice with Eq. (modelerr)'s floor, for the programs that fit
  // sigma_b.  It is a second function rather than an argument to the first
  // because reduce_sum pins the signature, and because passing sfrac = 0
  // here would not reproduce partial_sum: the log-determinant would survive
  // as sum log sig_f^2, shifting lp__ by a constant and breaking every
  // comparison with a run made before this existed.
  real partial_sum_floor(array[] int sn, int first, int last,
                   vector dt, vector f, vector sig_f, vector sfrac,
                   array[] int band,
                   array[] int start, array[] int stop, vector z,
                   vector m_peak, vector colr, vector x_s, vector x_p, vector x_psi,
                   vector delta_t,
                   vector a, vector b, vector c, vector d,
                   real pmin, real pmax, real smin, real smax,
                   real eps, real eps_t, real eps_s, real zp,
                   int Kq, real vlo, real vhi, real delta_p,
                   int Kpsi, real ulo, real uhi, real delta,
                   int m, int J, vector edges_v, matrix Xv_nodes, vector jacw_v,
                   vector edges_u, matrix Xu_nodes, vector jacw_u,
                   vector xg, vector wg, row_vector P0, matrix T) {
    real total = 0;
    for (n in sn) {
      int lo = start[n];
      int hi = stop[n];
      matrix[hi - lo + 1, 4] lf = log_flux(dt[lo:hi], band[lo:hi], z[n],
          m_peak[n], colr[n], x_s[n], x_p[n], x_psi[n], delta_t[n],
          a, b, c, d, pmin, pmax, smin, smax, eps, eps_t, eps_s, zp,
          Kq, vlo, vhi, delta_p, Kpsi, ulo, uhi, delta, m, J,
          edges_v, Xv_nodes, jacw_v, edges_u, Xu_nodes, jacw_u, xg, wg, P0, T);
      total += neg2_loglike_floor(f[lo:hi], sig_f[lo:hi], exp(lf[:, 1]),
                                  exp(lf[:, 2]), sfrac[lo:hi]);
    }
    return -0.5 * total;
  }

  // ---- Eq. (basispsi)'s constant modes ---------------------------------
  // Added 2026-11-23.  Nothing above this line changes, so every program on
  // record generates the same code and reproduces its runs; these names are
  // used only by hier_rot.stan.

  // The turning Gram EXTENDED by the constant mode: index 1 is Ptilde_0 = 1
  // and 2..Kpsi are the Ptilde_k of turning_row.  Eq. (gauge) is imposed on
  // the extended vectors once Psi_0 and Psi_1 carry d_0 and c_0;
  // turning_gram_s is this matrix's lower-right block.
  matrix turning_gram_ext(int Kpsi, real ulo, real uhi, real glo, real ghi,
                          real delta, row_vector P0, matrix T,
                          int m, vector xg, vector wg) {
    matrix[Kpsi, Kpsi] G = rep_matrix(0, Kpsi, Kpsi);
    vector[2 * m + 1] edges;
    for (i in 0:m) edges[i + 1] = glo * (m - i) / m;
    for (i in 0:m) edges[m + 1 + i] = ghi * i / m;
    for (q in 1:(2 * m)) {
      real half = 0.5 * (edges[q + 1] - edges[q]);
      real mid = 0.5 * (edges[q + 1] + edges[q]);
      for (j in 1:rows(xg)) {
        real u = mid + half * xg[j];
        row_vector[Kpsi] re
          = append_col(1.0, (legendre_row(u, Kpsi, ulo, uhi)[2:Kpsi] - P0) * T);
        G += (half * wg[j] * delta * cosh(u)) * (re' * re);
      }
    }
    return G;
  }

  // log_flux with the per-supernova anchor rotation of Eq. (basispsi).  A
  // constant alpha added to psi rotates gamma about the anchor exactly --
  // gamma(s) = int_0^s (cos psi, sin psi) ds' and gamma(0) = 0, so the
  // rotation comes outside the integral with no translation remainder --
  // and that is cheaper and more exact than re-running the quadrature.
  // alpha = 0 reproduces log_flux to the bit.
  matrix log_flux_rot(vector dt, array[] int band, real z,
                      real m_peak, real colr, real x_s, real x_p, real x_psi,
                      real delta_t, real alpha,
                      vector a, vector b, vector c, vector d,
                      real pmin, real pmax, real smin, real smax,
                      real eps, real eps_t, real eps_s, real zp,
                      int Kq, real vlo, real vhi, real delta_p,
                      int Kpsi, real ulo, real uhi, real delta,
                      int m, int J, vector edges_v, matrix Xv_nodes, vector jacw_v,
                      vector edges_u, matrix Xu_nodes, vector jacw_u,
                      vector xg, vector wg, row_vector P0, matrix T,
                      row_vector anchor) {
    int N = rows(dt);
    matrix[N, 4] out;
    vector[N] p_hat;
    vector[N] s_hat;
    for (i in 1:N) {
      real w = ((dt[i] - delta_t) / (1 + z) - pmin) / (pmax - pmin);
      p_hat[i] = pmin + (pmax - pmin) * clamp01(w, eps);
      out[i, 2] = log_taper(w, eps_t);
    }
    {
      vector[N] s = arclength_a(p_hat, x_s, b + x_p * a, anchor,
                                Kq, vlo, vhi, delta_p,
                                m, J, edges_v, Xv_nodes, jacw_v, xg, wg);
      for (i in 1:N) {
        real vs = (s[i] - smin) / (smax - smin);
        s_hat[i] = smin + (smax - smin) * clamp01(vs, eps_s);
        out[i, 3] = s[i];
        out[i, 4] = s_hat[i];
      }
    }
    {
      matrix[N, 2] g = curve(s_hat, d + x_psi * c, Kpsi, ulo, uhi, delta, m, J,
                             edges_u, Xu_nodes, jacw_u, xg, wg, P0, T);
      real ca = cos(alpha);
      real sa = sin(alpha);
      for (i in 1:N) {
        real g0 = ca * g[i, 1] - sa * g[i, 2];
        real g1 = sa * g[i, 1] + ca * g[i, 2];
        real mag = (band[i] == 1) ? g0 + m_peak : g1 + m_peak - colr;
        out[i, 1] = -0.4 * log(10) * (mag - zp);
      }
    }
    return out;
  }

  // partial_sum_floor with the rotation carried per supernova.
  real partial_sum_floor_rot(array[] int sn, int first, int last,
                   vector dt, vector f, vector sig_f, vector sfrac,
                   array[] int band,
                   array[] int start, array[] int stop, vector z,
                   vector m_peak, vector colr, vector x_s, vector x_p, vector x_psi,
                   vector delta_t, vector alpha,
                   vector a, vector b, vector c, vector d,
                   real pmin, real pmax, real smin, real smax,
                   real eps, real eps_t, real eps_s, real zp,
                   int Kq, real vlo, real vhi, real delta_p,
                   int Kpsi, real ulo, real uhi, real delta,
                   int m, int J, vector edges_v, matrix Xv_nodes, vector jacw_v,
                   vector edges_u, matrix Xu_nodes, vector jacw_u,
                   vector xg, vector wg, row_vector P0, matrix T,
                   row_vector anchor) {
    real total = 0;
    for (n in sn) {
      int lo = start[n];
      int hi = stop[n];
      matrix[hi - lo + 1, 4] lf = log_flux_rot(dt[lo:hi], band[lo:hi], z[n],
          m_peak[n], colr[n], x_s[n], x_p[n], x_psi[n], delta_t[n], alpha[n],
          a, b, c, d, pmin, pmax, smin, smax, eps, eps_t, eps_s, zp,
          Kq, vlo, vhi, delta_p, Kpsi, ulo, uhi, delta, m, J,
          edges_v, Xv_nodes, jacw_v, edges_u, Xu_nodes, jacw_u, xg, wg, P0, T,
          anchor);
      total += neg2_loglike_floor(f[lo:hi], sig_f[lo:hi], exp(lf[:, 1]),
                                  exp(lf[:, 2]), sfrac[lo:hi]);
    }
    return -0.5 * total;
  }

  // ---- Eq. (gauge) on the traversal pair under the data's measure --------
  // Added 2026-11-24.  The anchor q_0(0) = q_1(0) = 0 fixes the additive
  // constant of q at a point; this fixes it as a mean instead.  Why: shift
  // the common log rate by epsilon and the coefficients by dq and
  //
  //   dlog s_n(p_i) = epsilon + <dq.(P - P(0))>_i ,
  //
  // the average against that epoch's traversal integrand over [0, v_i].  So
  // the shift in x_s is invisible to the extent the constant lies in the
  // anchored basis's span under the pooled measure of those averages, and
  // measured on runs/rot-k812-n60's epochs it lies 95.6 percent inside it
  // (runs/trav-degen).  Subtracting the mean puts the constant exactly
  // orthogonal to the span, so the residual is one rather than 0.0438.
  //
  // The subtracted row is data, not a parameter: the integrand average is
  // taken at the flat-rate reference qtilde = 0 and the phases at
  // delta_t = 0.  An error Delta in it leaves R^2 = Delta' M^-1 Delta,
  // quadratic, so the reference costs little.
  //
  // This is a gauge change and not a change of family.  exp(x_s) already
  // spans the constant direction, so the representable traversals are the
  // same set before and after; what moves is the meaning of x_s, from the
  // log rate at the anchor to the log rate at the measure's centre, and with
  // it what the hierarchy on x_s is a prior over.  One consequence worth
  // naming: qc = b + x_p a, so the shift qbar.qc is per supernova, equal to
  // qbar.b + x_p (qbar.a).  The fix therefore also sets the x_s--x_p
  // coupling that hier_kappa.stan fits, at kappa = -qbar.a, from the basis.
  row_vector traversal_qbar(vector v_ep, int Kq, real vlo, real vhi,
                            int npan, vector xg, vector wg,
                            row_vector P0v) {
    int n = Kq - 1;
    int N = rows(v_ep);
    int J = rows(xg);
    row_vector[n] acc = rep_row_vector(0, n);
    for (i in 1:N) {
      row_vector[n] num = rep_row_vector(0, n);
      real den = 0;
      for (q in 1:npan) {
        real a0 = v_ep[i] * (q - 1.0) / npan;
        real a1 = v_ep[i] * (q * 1.0) / npan;
        vector[J] vj = fresh_abscissae(a1, a0, xg);
        vector[J] wj = fresh_weights(a1, a0, wg);
        for (j in 1:J) {
          real cw = cosh(vj[j]);
          num += (wj[j] * cw) * (traversal_row(vj[j], Kq, vlo, vhi) - P0v);
          den += wj[j] * cw;
        }
      }
      // v_i = 0 gives 0/0 and the limit is the anchored row at zero, which
      // is zero by construction.
      acc += abs(den) < 1e-12 ? rep_row_vector(0, n) : num / den;
    }
    return acc / N;
  }

  // The traversal Gram of Eq. (gauge) for the basis P_k(v) - shift_k, under
  // int f g dv over the modelling window.  shift = P0v reproduces Gv of
  // dgsn_grid_tdata.stan, which is the test that this is the same object.
  // r' r is degree 2(Kq - 1), so a J-point rule is exact for J >= Kq - 1/2
  // and npan is a margin rather than a necessity.
  matrix traversal_gram_shift(int Kq, real vlo, real vhi, row_vector shift,
                              int npan, vector xg, vector wg) {
    int n = Kq - 1;
    int J = rows(xg);
    matrix[n, n] G = rep_matrix(0, n, n);
    for (q in 1:npan) {
      real a0 = vlo + (vhi - vlo) * (q - 1.0) / npan;
      real a1 = vlo + (vhi - vlo) * (q * 1.0) / npan;
      vector[J] vj = fresh_abscissae(a1, a0, xg);
      vector[J] wj = fresh_weights(a1, a0, wg);
      for (j in 1:J) {
        row_vector[n] r = traversal_row(vj[j], Kq, vlo, vhi) - shift;
        G += wj[j] * (r' * r);
      }
    }
    return G;
  }

  // arclength with the subtracted row passed in rather than taken as P(0).
  // anchor = P0v is arclength() exactly; anchor = P0v + qbar is the gauge
  // above.  The constant rides out of the integrand into the prefactor
  // either way, so this costs nothing beyond the row it is handed.
  vector arclength_a(vector p, real x_s, vector qc, row_vector anchor,
                     int Kq, real vlo, real vhi, real delta_p, int m, int J,
                     vector edges_v, matrix Xv_nodes, vector jacw_v,
                     vector xg, vector wg) {
    int N = rows(p);
    vector[N] s;
    real x_s_a = x_s - anchor * qc;
    vector[2 * m + 1] C = prefix_from_zero(exp(Xv_nodes * qc) .* jacw_v, m, J);
    for (i in 1:N) {
      real v = v_of_p(p[i], delta_p);
      int q = panel_of(v, edges_v);
      real e0 = edges_v[q];
      vector[J] vj = fresh_abscissae(v, e0, xg);
      vector[J] wj = fresh_weights(v, e0, wg);
      real part = 0;
      for (j in 1:J)
        part += wj[j] * exp(traversal_row(vj[j], Kq, vlo, vhi) * qc)
                * delta_p * cosh(vj[j]);
      s[i] = exp(x_s_a) * (C[q] + part);
    }
    return s;
  }

  // ---- Eq. (gauge) as a comoving frame -----------------------------------
  // Added 2026-11-25.  Eq. (gauge) asks <q_0,q_1> = 0 and <Psi_0,Psi_1> = 0.
  // Through 2026-11-24 both were imposed by projection: sample b_til (d_til)
  // in the ambient space and subtract its component along the normalised
  // partner.  That leaves the sampled coordinates attached to the ambient
  // axes while the admissible space is the partner's complement, so rotating
  // a (or c) drags the whole space the other vector lives in.  Measured on
  // runs/qbar-gfix-k812-n60 draws 251+, |corr(c_k, d_k)| runs 0.69 to 0.90 at
  // every matched order k = 1..11, uniformly positive, which is that drag and
  // not a covariance accident of one draw.  It is also curvature that varies
  // with position -- the constraint surface is curved -- which is why the
  // four constant-metric and constant-linear-map fixes of 2026-11-23 could
  // not encode it.
  //
  // Here the frame moves instead.  With G = L L' and e normalised so that
  // e' G e = 1, ehat = L' e is Euclidean-unit, and the Householder
  // reflection H = I - 2 v v'/(v'v) with v = ehat + sign(ehat_1) e_1 is
  // symmetric, involutive and takes ehat to -sign(ehat_1) e_1.  So for any y
  // of length n - 1,
  //
  //     de = L^-T H [0; y]
  //
  // satisfies de' G e = [0;y]' H (L' e) = [0;y]' (-s e_1) = 0 exactly, and
  // de' G de = y' y, so y are the components of the free part in a
  // G-orthonormal frame carried by e.  The gauge holds by construction, with
  // no component to discard and no prior owed on one: the dimension drops by
  // one per pair and the four-dimensional null space of the flux Jacobian
  // loses its two projection directions.
  //
  // The likelihood is unchanged: at three matched draws all 362 gradient
  // components the two programs share are bit-identical.  The prior is not
  // quite unchanged, and the earlier wording here ("a constant") was wrong.
  // lp(rot_frame) - lp(hier_rot) is predicted to full double precision as
  //
  //     1.837877 + (t_b^2 + t_d^2)/2 - log(||Gvq a|| ||Gse ce||),
  //
  // t being the discarded component.  The t part is an independent standard
  // normal on a coordinate reaching neither the forward map nor the
  // likelihood, so it integrates out exactly and nothing is owed for it.
  // The remainder, log(||Gvq a|| ||Gse ce||), is the projection Jacobian and
  // does depend on where a and ce point, so the two priors on the admissible
  // space differ.  Measured by stan/frame_map at the three probe draws of
  // runs/frame-probe it is 0.3776, 0.3976, 0.3834 nats: a reweighting of the
  // posterior spanning 1.020 across the sampled region, against lp ~ -31400
  // and globals with posterior sd of 10 to 20 per cent.  Too small to move a
  // reported number, and not zero.
  //
  // sign(ehat_1) is taken on the stable branch, so v never cancels; ehat_1 is
  // c_0 and b's first coefficient after whitening and is not pinned near
  // zero by anything, but the branch costs nothing either way.  The sign flip
  // the branch introduces is absorbed into y, which is free.
  // ---- Eq. (gauge) as a point on a Grassmannian --------------------------
  // Added 2026-11-26.  The gauge-invariant content of a pair is the affine
  // line {f_0 + x f_1}: a 2-plane in the K-dimensional coefficient space,
  // plus the direction of f_1 within it and the perpendicular extent of f_0.
  // So sample the plane, an angle and a length, and both conditions of
  // Eq. (gauge) hold identically -- no normalisation of a sampled vector, no
  // projection, and no frame carried by a moving partner.
  //
  // Everything is done in the whitened coordinates xhat = L' x, where
  // G = L L' so that <x,y>_G = xhat . yhat: the plane's chart, its
  // orthonormalisation and the orientation are all Euclidean there, and the
  // pair is returned by L^-T at the end.  With Qhat the whitened plane's
  // Euclidean-orthonormal 2-frame and u the unit 2-vector fixing the
  // orientation, R(theta) u and R(theta + pi/2) u are orthonormal in the
  // plane, so <f_1,f_1>_G = 1 and <f_0,f_1>_G = 0 by construction and the
  // length h is the free, physical norm of f_0.
  //
  // mgs2 is modified Gram-Schmidt on two columns: smooth wherever the two
  // are independent, which the chart guarantees near its reference plane.
  // Measured on runs/qbar-gfix-k812-n60 chain 2, sixteen sampling draws, the
  // chart centred on one of them has ||X|| at most 0.162 for the turning
  // pair and 0.519 for the traversal, so the posterior sits well inside it.
  matrix mgs2(matrix M) {
    int n = rows(M);
    vector[n] q1 = M[, 1] / sqrt(dot_self(M[, 1]));
    vector[n] v2 = M[, 2] - dot_product(M[, 2], q1) * q1;
    return append_col(q1, v2 / sqrt(dot_self(v2)));
  }

  // log det(I_2 + X' X), the chart's Jacobian up to the power -n/2 that makes
  // the measure the O(n)-invariant one on the Grassmannian.  Flat in X is a
  // different and chart-dependent prior; this term is what makes "flat" mean
  // flat on the space of planes.
  real log_det_ipxtx(matrix X) {
    matrix[2, 2] S = crossprod(X);
    return log((1 + S[1, 1]) * (1 + S[2, 2]) - S[1, 2] * S[2, 1]);
  }

  vector frame_lift(matrix Lt, matrix Ltinv, vector e, vector y) {
    int n = rows(e);
    vector[n] ehat = Lt * e;
    vector[n] v = ehat;
    vector[n] full = append_row(0, y);
    v[1] += ehat[1] >= 0 ? 1 : -1;
    return Ltinv * (full - (2 * dot_product(v, full) / dot_self(v)) * v);
  }

  // The inverse, for mapping stored draws into the frame coordinates:
  // [0; y] = H (L' de), so y is that product's tail.  Exact to rounding, and
  // the test that frame_lift is the map it claims to be.
  vector frame_drop(matrix Lt, vector e, vector de) {
    int n = rows(e);
    vector[n] ehat = Lt * e;
    vector[n] v = ehat;
    vector[n] z = Lt * de;
    v[1] += ehat[1] >= 0 ? 1 : -1;
    return (z - (2 * dot_product(v, z) / dot_self(v)) * v)[2:n];
  }

  // ---- Vectorised forward map, 2026-12-03 ------------------------------
  // The same arithmetic as arclength_a, curve and log_flux_rot, rearranged
  // so that autodiff records far fewer nodes.  Two changes, neither of which
  // touches the model:
  //   * a Legendre series sum_k coef_k Pn_k(x) is summed by Clenshaw's
  //     recurrence on a whole vector of abscissae at once, instead of
  //     building one legendre_row per abscissa and dotting it;
  //   * the turning basis is (P - P0) T, so (P - P0) T pc = P (T pc) - P0 (T pc):
  //     T pc is formed once per supernova instead of an 11 x 11 product at
  //     every quadrature node.
  // Every epoch's J fresh nodes are laid out as one J x N matrix, column i
  // being epoch i, so the J-point sums are the weight row times that matrix.
  //
  // Checked at sixteen stored draws of runs/xgq-kc8-k812-n60: lp agrees with
  // partial_sum_floor_rot to 2e-11 and every gradient component to a relative
  // 8e-10, and a gradient costs 9 ms against 20.5 (STAN_THREADS build, one
  // thread).  scripts/check_fast_forward.py repeats the check.  Most of the
  // saving is in autodiff: the old path recorded an 11 x 11 product and a
  // twelve-term row at each of J nodes per epoch.

  // sum_{k=1}^{n} coef[k] * Pn_k(x), Pn_k the degree-k Legendre polynomial
  // on [lo, hi] scaled as in legendre_row.  Degree 0 is excluded, matching
  // the [2:K] slice of traversal_row and turning_row.
  vector legendre_series(vector x, vector coef, real lo, real hi) {
    // Clenshaw: P_{k+1} = A_k t P_k - B_k P_{k-1}, A_k = (2k+1)/(k+1),
    // B_k = k/(k+1); the scaled coefficient of degree k is
    // coef[k] sqrt((2k+1)/(hi-lo)), and degree 0 carries zero.
    int n = rows(coef);
    int M = rows(x);
    vector[M] t = (2 / (hi - lo)) * (x - lo) - 1;
    vector[M] b1 = rep_vector(coef[n] * sqrt((2 * n + 1) / (hi - lo)), M);
    vector[M] b2 = rep_vector(0, M);
    for (i in 1:(n - 1)) {
      int k = n - i;              // k = n-1 .. 1
      vector[M] bk = ((2 * k + 1.0) / (k + 1)) * (t .* b1)
                     - ((k + 1.0) / (k + 2)) * b2
                     + coef[k] * sqrt((2 * k + 1) / (hi - lo));
      b2 = b1;
      b1 = bk;
    }
    // f = c_0 P_0 + b_1 P_1 - B_1 b_2 P_0 with c_0 = 0, P_1 = t, B_1 = 1/2
    return t .* b1 - 0.5 * b2;
  }

  vector arclength_fast(vector p, real x_s, vector qc, row_vector anchor,
                        int Kq, real vlo, real vhi, real delta_p, int m, int J,
                        vector edges_v, matrix Xv_nodes, vector jacw_v,
                        vector xg, vector wg) {
    int N = rows(p);
    real x_s_a = x_s - anchor * qc;
    vector[2 * m + 1] C = prefix_from_zero(exp(Xv_nodes * qc) .* jacw_v, m, J);
    vector[N] v;
    vector[N] e0;
    vector[N] Cq;
    for (i in 1:N) {
      v[i] = v_of_p(p[i], delta_p);
      int q = panel_of(v[i], edges_v);
      e0[i] = edges_v[q];
      Cq[i] = C[q];
    }
    {
      row_vector[N] hw = 0.5 * (v - e0)';
      matrix[J, N] Vn = rep_matrix(0.5 * (v + e0)', J) + xg * hw;
      vector[J * N] vf = to_vector(Vn);
      vector[J * N] g = exp(legendre_series(vf, qc, vlo, vhi)) .* cosh(vf);
      row_vector[N] part = (delta_p * wg') * to_matrix(g, J, N);
      return exp(x_s_a) * (Cq + (part .* hw)');
    }
  }

  matrix curve_fast(vector s, vector pc,
                    int Kpsi, real ulo, real uhi, real delta, int m, int J,
                    vector edges_u, matrix Xu_nodes, vector jacw_u,
                    vector xg, vector wg, row_vector P0, matrix T) {
    int N = rows(s);
    matrix[N, 2] g;
    vector[rows(Xu_nodes)] psi = -pi() / 2 + Xu_nodes * pc;
    vector[2 * m + 1] Cx = prefix_from_zero(cos(psi) .* jacw_u, m, J);
    vector[2 * m + 1] Cy = prefix_from_zero(sin(psi) .* jacw_u, m, J);
    vector[Kpsi - 1] Tpc = T * pc;
    real off = -pi() / 2 - P0 * Tpc;
    vector[N] u;
    vector[N] e0;
    vector[N] Cxq;
    vector[N] Cyq;
    for (i in 1:N) {
      u[i] = u_of_s(s[i], delta);
      int q = panel_of(u[i], edges_u);
      e0[i] = edges_u[q];
      Cxq[i] = Cx[q];
      Cyq[i] = Cy[q];
    }
    {
      row_vector[N] hw = 0.5 * (u - e0)';
      matrix[J, N] Un = rep_matrix(0.5 * (u + e0)', J) + xg * hw;
      vector[J * N] uf = to_vector(Un);
      vector[J * N] ps = off + legendre_series(uf, Tpc, ulo, uhi);
      vector[J * N] jc = cosh(uf);
      row_vector[N] sw = hw * delta;
      matrix[J, N] X = to_matrix(jc .* cos(ps), J, N);
      matrix[J, N] Y = to_matrix(jc .* sin(ps), J, N);
      g[:, 1] = Cxq + ((wg' * X) .* sw)';
      g[:, 2] = Cyq + ((wg' * Y) .* sw)';
    }
    return g;
  }

  matrix log_flux_rot_fast(vector dt, array[] int band, real z,
                      real m_peak, real colr, real x_s, real x_p, real x_psi,
                      real delta_t, real alpha,
                      vector a, vector b, vector c, vector d,
                      real pmin, real pmax, real smin, real smax,
                      real eps, real eps_t, real eps_s, real zp,
                      int Kq, real vlo, real vhi, real delta_p,
                      int Kpsi, real ulo, real uhi, real delta,
                      int m, int J, vector edges_v, matrix Xv_nodes, vector jacw_v,
                      vector edges_u, matrix Xu_nodes, vector jacw_u,
                      vector xg, vector wg, row_vector P0, matrix T,
                      row_vector anchor) {
    int N = rows(dt);
    matrix[N, 4] out;
    vector[N] p_hat;
    vector[N] s_hat;
    for (i in 1:N) {
      real w = ((dt[i] - delta_t) / (1 + z) - pmin) / (pmax - pmin);
      p_hat[i] = pmin + (pmax - pmin) * clamp01(w, eps);
      out[i, 2] = log_taper(w, eps_t);
    }
    {
      vector[N] s = arclength_fast(p_hat, x_s, b + x_p * a, anchor,
                                   Kq, vlo, vhi, delta_p,
                                   m, J, edges_v, Xv_nodes, jacw_v, xg, wg);
      for (i in 1:N) {
        real vs = (s[i] - smin) / (smax - smin);
        s_hat[i] = smin + (smax - smin) * clamp01(vs, eps_s);
        out[i, 3] = s[i];
        out[i, 4] = s_hat[i];
      }
    }
    {
      matrix[N, 2] g = curve_fast(s_hat, d + x_psi * c, Kpsi, ulo, uhi, delta, m, J,
                                  edges_u, Xu_nodes, jacw_u, xg, wg, P0, T);
      real ca = cos(alpha);
      real sa = sin(alpha);
      for (i in 1:N) {
        real g0 = ca * g[i, 1] - sa * g[i, 2];
        real g1 = sa * g[i, 1] + ca * g[i, 2];
        real mag = (band[i] == 1) ? g0 + m_peak : g1 + m_peak - colr;
        out[i, 1] = -0.4 * log(10) * (mag - zp);
      }
    }
    return out;
  }

  real partial_sum_floor_rot_fast(array[] int sn, int first, int last,
                   vector dt, vector f, vector sig_f, vector sfrac,
                   array[] int band,
                   array[] int start, array[] int stop, vector z,
                   vector m_peak, vector colr, vector x_s, vector x_p, vector x_psi,
                   vector delta_t, vector alpha,
                   vector a, vector b, vector c, vector d,
                   real pmin, real pmax, real smin, real smax,
                   real eps, real eps_t, real eps_s, real zp,
                   int Kq, real vlo, real vhi, real delta_p,
                   int Kpsi, real ulo, real uhi, real delta,
                   int m, int J, vector edges_v, matrix Xv_nodes, vector jacw_v,
                   vector edges_u, matrix Xu_nodes, vector jacw_u,
                   vector xg, vector wg, row_vector P0, matrix T,
                   row_vector anchor) {
    real total = 0;
    for (n in sn) {
      int lo = start[n];
      int hi = stop[n];
      matrix[hi - lo + 1, 4] lf = log_flux_rot_fast(dt[lo:hi], band[lo:hi], z[n],
          m_peak[n], colr[n], x_s[n], x_p[n], x_psi[n], delta_t[n], alpha[n],
          a, b, c, d, pmin, pmax, smin, smax, eps, eps_t, eps_s, zp,
          Kq, vlo, vhi, delta_p, Kpsi, ulo, uhi, delta, m, J,
          edges_v, Xv_nodes, jacw_v, edges_u, Xu_nodes, jacw_u, xg, wg, P0, T,
          anchor);
      total += neg2_loglike_floor(f[lo:hi], sig_f[lo:hi], exp(lf[:, 1]),
                                  exp(lf[:, 2]), sfrac[lo:hi]);
    }
    return -0.5 * total;
  }

  // partial_sum_floor_rot_fast with the mixture likelihood (neg2_loglike_mix),
  // and the per-chip calibration of rot_xgq: the model flux is taken to
  // g_scale .* f_hat + g_add, per epoch (1 and 0 reproduce the old slice).
  real partial_sum_floor_rot_mix(array[] int sn, int first, int last,
                   vector dt, vector f, vector sig_f, vector sfrac,
                   vector g_scale, vector g_add,
                   array[] int band,
                   array[] int start, array[] int stop, vector z,
                   vector m_peak, vector colr, vector x_s, vector x_p, vector x_psi,
                   vector delta_t, vector alpha,
                   vector a, vector b, vector c, vector d,
                   real pmin, real pmax, real smin, real smax,
                   real eps, real eps_t, real eps_s, real zp,
                   int Kq, real vlo, real vhi, real delta_p,
                   int Kpsi, real ulo, real uhi, real delta,
                   int m, int J, vector edges_v, matrix Xv_nodes, vector jacw_v,
                   vector edges_u, matrix Xu_nodes, vector jacw_u,
                   vector xg, vector wg, row_vector P0, matrix T,
                   row_vector anchor, real mix_eps, real mix_k, int lin_ext) {
    real total = 0;
    for (n in sn) {
      int lo = start[n];
      int hi = stop[n];
      matrix[hi - lo + 1, 4] lf = log_flux_rot_fast(dt[lo:hi], band[lo:hi], z[n],
          m_peak[n], colr[n], x_s[n], x_p[n], x_psi[n], delta_t[n], alpha[n],
          a, b, c, d, pmin, pmax, smin, smax, eps, eps_t, eps_s, zp,
          Kq, vlo, vhi, delta_p, Kpsi, ulo, uhi, delta, m, J,
          edges_v, Xv_nodes, jacw_v, edges_u, Xu_nodes, jacw_u, xg, wg, P0, T,
          anchor);
      if (lin_ext == 1) {   // straight continuation past [smin, smax] (2026-12-16), as rot_mean3:
        // epochs at s outside the turning range sit on the end tangent, C(s_hat) + (s - s_hat) T(s_hat)
        int Nn = hi - lo + 1;
        vector[Kpsi - 1] Tpc = T * (d + x_psi[n] * c);
        real off = -pi() / 2 - P0 * Tpc;
        real ca = cos(alpha[n]);
        real sa = sin(alpha[n]);
        for (k in 1:Nn) {
          real r = lf[k, 3] - lf[k, 4];
          if (r != 0) {
            real pe = off + legendre_series(rep_vector(u_of_s(lf[k, 4], delta), 1), Tpc, ulo, uhi)[1];
            real tx = cos(pe);
            real ty = sin(pe);
            real dm = band[lo + k - 1] == 1 ? r * (ca * tx - sa * ty) : r * (sa * tx + ca * ty);
            lf[k, 1] += -0.4 * log(10) * dm;
          }
        }
      }
      total += neg2_loglike_mix(f[lo:hi], sig_f[lo:hi],
                                g_scale[lo:hi] .* exp(lf[:, 1]) + g_add[lo:hi],
                                exp(lf[:, 2]), sfrac[lo:hi], mix_eps, mix_k);
    }
    return -0.5 * total;
  }

  // ---- g/r/i on one mean curve (2026-12-12) ------------------------------
  // stan/rot_mean3.stan: the curve in (g, r, i) magnitude space, its unit
  // tangent (cos th cos psi, cos th sin psi, sin th) with psi the in-plane
  // angle of Eq. (tangangle) and th the elevation toward the i axis.  Both
  // are expanded on the turning basis, constants carried beside it:
  // psi = -pi/2 + d0 + Xu d, th = e0 + Xu e.  th = 0 is the g/r curve.  No
  // departure modes, so the tables below are global and built once per
  // density evaluation rather than once per supernova.

  // Integral of the three tangent components from 0 to every edge: (2m+1) x 3.
  matrix curve3_prefix(vector d, real d0, vector e, real e0,
                       matrix Xu_nodes, vector jacw_u, int m, int J) {
    vector[rows(Xu_nodes)] psi = -pi() / 2 + d0 + Xu_nodes * d;
    vector[rows(Xu_nodes)] th = e0 + Xu_nodes * e;
    matrix[2 * m + 1, 3] C;
    C[:, 1] = prefix_from_zero(cos(th) .* cos(psi) .* jacw_u, m, J);
    C[:, 2] = prefix_from_zero(cos(th) .* sin(psi) .* jacw_u, m, J);
    C[:, 3] = prefix_from_zero(sin(th) .* jacw_u, m, J);
    return C;
  }

  // gamma(s) for arclengths s: the prefix to the panel edge plus a fresh
  // J-point rule over the remainder, as curve_fast.  N x 3.
  matrix curve3_at(vector s, matrix C3, vector d, real d0, vector e, real e0,
                   real ulo, real uhi, real delta, vector edges_u,
                   vector xg, vector wg, row_vector P0, matrix T) {
    int N = rows(s);
    int J = rows(xg);
    matrix[N, 3] g;
    vector[rows(d)] Td = T * d;
    vector[rows(e)] Te = T * e;
    real offp = -pi() / 2 + d0 - P0 * Td;
    real offt = e0 - P0 * Te;
    vector[N] u;
    vector[N] e0u;
    array[N] int q;
    for (i in 1:N) {
      u[i] = u_of_s(s[i], delta);
      q[i] = panel_of(u[i], edges_u);
      e0u[i] = edges_u[q[i]];
    }
    {
      row_vector[N] hw = 0.5 * (u - e0u)';
      matrix[J, N] Un = rep_matrix(0.5 * (u + e0u)', J) + xg * hw;
      vector[J * N] uf = to_vector(Un);
      vector[J * N] ps = offp + legendre_series(uf, Td, ulo, uhi);
      vector[J * N] ts = offt + legendre_series(uf, Te, ulo, uhi);
      vector[J * N] jc = cosh(uf);
      row_vector[N] sw = hw * delta;
      matrix[J, N] X = to_matrix(jc .* cos(ts) .* cos(ps), J, N);
      matrix[J, N] Y = to_matrix(jc .* cos(ts) .* sin(ps), J, N);
      matrix[J, N] Z = to_matrix(jc .* sin(ts), J, N);
      g[:, 1] = C3[q, 1] + ((wg' * X) .* sw)';
      g[:, 2] = C3[q, 2] + ((wg' * Y) .* sw)';
      g[:, 3] = C3[q, 3] + ((wg' * Z) .* sw)';
    }
    return g;
  }

  // Straight continuation past the turning range (2026-12-14): an epoch whose
  // arclength s lies outside [smin, smax] sits at C(s_hat) + (s - s_hat) T(s_hat),
  // on the end tangent, rather than on the end point.  g is curve3_at(s_hat, ...).
  matrix curve3_ext(vector s, vector s_hat, matrix g, vector d, real d0, vector e, real e0,
                    real ulo, real uhi, real delta, row_vector P0, matrix T) {
    int N = rows(s);
    matrix[N, 3] out = g;
    vector[rows(d)] Td = T * d;
    vector[rows(e)] Te = T * e;
    real offp = -pi() / 2 + d0 - P0 * Td;
    real offt = e0 - P0 * Te;
    vector[N] u;
    for (i in 1:N) u[i] = u_of_s(s_hat[i], delta);
    {
      vector[N] pe = offp + legendre_series(u, Td, ulo, uhi);
      vector[N] te = offt + legendre_series(u, Te, ulo, uhi);
      vector[N] r = s - s_hat;
      out[:, 1] += r .* cos(te) .* cos(pe);
      out[:, 2] += r .* cos(te) .* sin(pe);
      out[:, 3] += r .* sin(te);
    }
    return out;
  }

  // ---- Pole-free tangent with g maximum at s = 0 by construction (2026-12-15) ----
  // T = v / |v|, v = (s / sqrt(s^2 + a^2), P(u), Q(u)), s = delta sinh u,
  // P = d0 + anchored series in d, Q = e0 + anchored series in e.  The g
  // component has the sign of s, so the g magnitude has exactly one turning
  // point, a maximum, at s = 0.  No angles, so no pole; singular only at v = 0
  // (s = 0 and P(0) = Q(0) = 0).  jax/dgsn_jax_mean3.py tvec_T is the mirror.
  matrix tvec_T(vector u, vector P, vector Q, real delta, real a) {
    int N = rows(u);
    matrix[N, 3] T;
    vector[N] s = delta * sinh(u);
    vector[N] vg = s ./ sqrt(square(s) + square(a));
    vector[N] nr = sqrt(square(vg) + square(P) + square(Q));
    T[:, 1] = vg ./ nr;
    T[:, 2] = P ./ nr;
    T[:, 3] = Q ./ nr;
    return T;
  }

  matrix curve3v_prefix(vector d, real d0, vector e, real e0, matrix Xu_nodes,
                        vector u_nodes, vector jacw_u, int m, int J, real delta, real a) {
    matrix[rows(Xu_nodes), 3] Tn = tvec_T(u_nodes, d0 + Xu_nodes * d, e0 + Xu_nodes * e, delta, a);
    matrix[2 * m + 1, 3] C;
    for (k in 1:3) C[:, k] = prefix_from_zero(Tn[:, k] .* jacw_u, m, J);
    return C;
  }

  matrix curve3v_at(vector s, vector s_hat, matrix C3, vector d, real d0, vector e, real e0,
                    real ulo, real uhi, real delta, vector edges_u, vector xg, vector wg,
                    row_vector P0, matrix T, int lin_ext, real a) {
    int N = rows(s_hat);
    int J = rows(xg);
    matrix[N, 3] g;
    vector[rows(d)] Td = T * d;
    vector[rows(e)] Te = T * e;
    real offp = d0 - P0 * Td;
    real offt = e0 - P0 * Te;
    vector[N] u;
    vector[N] e0u;
    array[N] int q;
    for (i in 1:N) {
      u[i] = u_of_s(s_hat[i], delta);
      q[i] = panel_of(u[i], edges_u);
      e0u[i] = edges_u[q[i]];
    }
    {
      row_vector[N] hw = 0.5 * (u - e0u)';
      matrix[J, N] Un = rep_matrix(0.5 * (u + e0u)', J) + xg * hw;
      vector[J * N] uf = to_vector(Un);
      matrix[J * N, 3] Tq = tvec_T(uf, offp + legendre_series(uf, Td, ulo, uhi),
                                   offt + legendre_series(uf, Te, ulo, uhi), delta, a);
      vector[J * N] jc = cosh(uf);
      row_vector[N] sw = hw * delta;
      for (k in 1:3) {
        matrix[J, N] X = to_matrix(jc .* Tq[:, k], J, N);
        g[:, k] = C3[q, k] + ((wg' * X) .* sw)';
      }
    }
    if (lin_ext == 1) {
      matrix[N, 3] Te3 = tvec_T(u, offp + legendre_series(u, Td, ulo, uhi),
                                offt + legendre_series(u, Te, ulo, uhi), delta, a);
      g += diag_pre_multiply(s - s_hat, Te3);
    }
    return g;
  }

  // ---- Pole-free tangent: rotation-minimising (Bishop) frame (2026-12-14) ----
  // jax/bishop.py is the mirror.  Frame F = [T, N1, N2] from g maximum (u = 0),
  // T0 at the anchor angles (psi0 = -pi/2 + d0, th0 = e0), N1 = unit(e_i x T0),
  // N2 = T0 x N1; F' = F A(u) with T' = k1 N1 + k2 N2, N1' = -k1 T, N2' = -k2 T,
  // k1 = d/du (Td . P(u)), k2 = d/du (Te . P(u)) on the anchored series.
  // Uniform grid of 2 nb steps on [ulo, uhi] = [-uhi, uhi], fourth-order Magnus,
  // corrected trapezoid for C, cubic Hermite at the epochs.

  vector cross3(vector a, vector b) {
    return [a[2] * b[3] - a[3] * b[2], a[3] * b[1] - a[1] * b[3], a[1] * b[2] - a[2] * b[1]]';
  }

  matrix skew_exp(vector w) {
    real t2 = dot_self(w);
    real a;
    real b;
    matrix[3, 3] K = [[0, -w[3], w[2]], [w[3], 0, -w[1]], [-w[2], w[1], 0]];
    if (t2 < 1e-12) {
      a = 1 - t2 / 6;
      b = 0.5 - t2 / 24;
    } else {
      real t = sqrt(t2);
      a = sin(t) / t;
      b = (1 - cos(t)) / t2;
    }
    return diag_matrix(rep_vector(1, 3)) + a * K + b * (K * K);
  }

  // (k1, k2) at u: derivative rows of degrees 1..n
  vector bishop_kappa(real u, vector Td, vector Te, real ulo, real uhi) {
    int n = rows(Td);
    row_vector[n + 1] D = legendre_deriv_row(u, n + 1, ulo, uhi);
    return [D[2:(n + 1)] * Td, D[2:(n + 1)] * Te]';
  }

  // Node table, (2 nb + 1) x 6: C (columns 1-3) and f = dC/du (4-6) at u_j = h (j - nb - 1).
  matrix bishop_table(vector Td, vector Te, real d0, real e0, real ulo, real uhi,
                      real delta, int nb) {
    real h = uhi / nb;
    real G1 = 0.5 - sqrt(3) / 6;
    real G2 = 0.5 + sqrt(3) / 6;
    int NN = 2 * nb + 1;
    array[NN] matrix[3, 3] F;
    matrix[NN, 6] out;
    real ps0 = -pi() / 2 + d0;
    vector[3] T0 = [cos(e0) * cos(ps0), cos(e0) * sin(ps0), sin(e0)]';
    vector[3] N1 = [-T0[2], T0[1], 0]';
    N1 = N1 / sqrt(dot_self(N1));
    {
      vector[3] N2 = cross3(T0, N1);
      F[nb + 1] = append_col(append_col(T0, N1), N2);
    }
    for (side in 1:2) {
      real sg = side == 1 ? 1.0 : -1.0;
      real hh = sg * h;
      for (j in 0:(nb - 1)) {
        vector[2] ka = bishop_kappa(sg * h * (j + G1), Td, Te, ulo, uhi);
        vector[2] kb = bishop_kappa(sg * h * (j + G2), Td, Te, ulo, uhi);
        vector[3] a1 = [0, -ka[2], ka[1]]';
        vector[3] a2 = [0, -kb[2], kb[1]]';
        vector[3] Om = hh / 2 * (a1 + a2) + (sqrt(3) / 12) * square(hh) * cross3(a1, a2);
        if (side == 1)
          F[nb + 2 + j] = F[nb + 1 + j] * skew_exp(Om);
        else
          F[nb - j] = F[nb + 1 - j] * skew_exp(Om);
      }
    }
    {
      matrix[NN, 3] fv;
      matrix[NN, 3] fp;
      for (j in 1:NN) {
        real u = h * (j - nb - 1);
        vector[2] k = bishop_kappa(u, Td, Te, ulo, uhi);
        vector[3] Tj = F[j][:, 1];
        vector[3] Tp = k[1] * F[j][:, 2] + k[2] * F[j][:, 3];
        fv[j] = (Tj * delta * cosh(u))';
        fp[j] = (Tp * delta * cosh(u) + Tj * delta * sinh(u))';
      }
      out[nb + 1, 1:3] = rep_row_vector(0, 3);
      for (j in (nb + 1):(NN - 1))
        out[j + 1, 1:3] = out[j, 1:3] + h / 2 * (fv[j] + fv[j + 1]) + square(h) / 12 * (fp[j] - fp[j + 1]);
      for (i in 1:nb) {
        int j = nb + 1 - i;
        out[j, 1:3] = out[j + 1, 1:3] - (h / 2 * (fv[j] + fv[j + 1]) + square(h) / 12 * (fp[j] - fp[j + 1]));
      }
      out[:, 4:6] = fv;
    }
    return out;
  }

  // C at arclengths s (inside [smin, smax]), N x 3; and with deriv = 1 the unit tangent.
  matrix bishop_at(vector s, matrix BT, real ulo, real uhi, real delta, int nb, int deriv) {
    int N = rows(s);
    real h = uhi / nb;
    matrix[N, 3] g;
    for (n in 1:N) {
      real ue = u_of_s(s[n], delta);
      // step i: node u_i = h (i - nb - 1) <= ue < u_{i+1}, by bisection (ue is a parameter)
      int lo = 1;
      int hi = 2 * nb;
      while (lo < hi) {
        int mid = (lo + hi + 1) %/% 2;
        if (h * (mid - nb - 1) <= ue) lo = mid; else hi = mid - 1;
      }
      int i = lo;
      {
        real t = (ue - h * (i - nb - 1)) / h;
        if (deriv == 0) {
          g[n] = (2 * t ^ 3 - 3 * t ^ 2 + 1) * BT[i, 1:3] + (t ^ 3 - 2 * t ^ 2 + t) * h * BT[i, 4:6]
                 + (-2 * t ^ 3 + 3 * t ^ 2) * BT[i + 1, 1:3] + (t ^ 3 - t ^ 2) * h * BT[i + 1, 4:6];
        } else {
          real d00 = 6 * t ^ 2 - 6 * t;
          row_vector[3] v = d00 * BT[i, 1:3] / h + (3 * t ^ 2 - 4 * t + 1) * BT[i, 4:6]
                            - d00 * BT[i + 1, 1:3] / h + (3 * t ^ 2 - 2 * t) * BT[i + 1, 4:6];
          g[n] = v / sqrt(dot_self(v));
        }
      }
    }
    return g;
  }

  // arclength_fast with the prefix table Cv passed in (the mean traversal is
  // global) and x_s already carrying the anchor, x_s_a = x_s - anchor . b.
  vector arclength_mean(vector p, real x_s_a, vector Cv, vector b,
                        real vlo, real vhi, real delta_p, vector edges_v,
                        vector xg, vector wg) {
    int N = rows(p);
    int J = rows(xg);
    vector[N] v;
    vector[N] e0;
    vector[N] Cq;
    for (i in 1:N) {
      v[i] = v_of_p(p[i], delta_p);
      int q = panel_of(v[i], edges_v);
      e0[i] = edges_v[q];
      Cq[i] = Cv[q];
    }
    {
      row_vector[N] hw = 0.5 * (v - e0)';
      matrix[J, N] Vn = rep_matrix(0.5 * (v + e0)', J) + xg * hw;
      vector[J * N] vf = to_vector(Vn);
      vector[J * N] gq = exp(legendre_series(vf, b, vlo, vhi)) .* cosh(vf);
      row_vector[N] part = (delta_p * wg') * to_matrix(gq, J, N);
      return exp(x_s_a) * (Cq + (part .* hw)');
    }
  }

  // -1/2 (-2 ln L) over a slice of supernovae, mixture likelihood and per-chip
  // calibration as partial_sum_floor_rot_mix.  Placement: g = gamma_g + m_peak,
  // r = gamma_r + m_peak - colr, i = gamma_i + m_peak - colr - cri, so colr is
  // g - r and cri is r - i at the anchor.
  real partial_sum_mean3(array[] int sn, int first, int last,
                   vector dt, vector f, vector sig_f, vector sfrac,
                   vector g_scale, vector g_add, array[] int band,
                   array[] int start, array[] int stop, vector z,
                   vector m_peak, vector colr, vector cri, vector x_s_a, vector delta_t,
                   vector Cv, vector b, matrix C3, vector d, real d0, vector e, real e0,
                   real pmin, real pmax, real smin, real smax,
                   real eps, real eps_t, real eps_s, real zp,
                   real vlo, real vhi, real delta_p, vector edges_v,
                   real ulo, real uhi, real delta, vector edges_u,
                   vector xg, vector wg, row_vector P0, matrix T,
                   real mix_eps, real mix_k, int lin_ext, int chart_rot, matrix Rchart,
                   int bishop, int bish_n, matrix BT, int tvec, real tvec_a) {
    real total = 0;
    for (n in sn) {
      int lo = start[n];
      int hi = stop[n];
      int Nn = hi - lo + 1;
      vector[Nn] p_hat;
      vector[Nn] lw;
      vector[Nn] s_hat;
      vector[Nn] lf;
      for (i in 1:Nn) {
        real w = ((dt[lo + i - 1] - delta_t[n]) / (1 + z[n]) - pmin) / (pmax - pmin);
        p_hat[i] = pmin + (pmax - pmin) * clamp01(w, eps);
        lw[i] = log_taper(w, eps_t);
      }
      vector[Nn] s = arclength_mean(p_hat, x_s_a[n], Cv, b, vlo, vhi, delta_p,
                                    edges_v, xg, wg);
      for (i in 1:Nn)
        s_hat[i] = smin + (smax - smin) * clamp01((s[i] - smin) / (smax - smin), eps_s);
      {
        matrix[Nn, 3] g;
        if (tvec == 1) {     // pole-free tangent, g max at s = 0 (2026-12-15)
          g = curve3v_at(s, s_hat, C3, d, d0, e, e0, ulo, uhi, delta, edges_u, xg, wg, P0, T, lin_ext, tvec_a);
        } else if (bishop == 1) {   // pole-free frame (2026-12-14)
          g = bishop_at(s_hat, BT, ulo, uhi, delta, bish_n, 0);
          if (lin_ext == 1)
            g += diag_pre_multiply(s - s_hat, bishop_at(s_hat, BT, ulo, uhi, delta, bish_n, 1));
        } else {
          g = curve3_at(s_hat, C3, d, d0, e, e0, ulo, uhi, delta, edges_u, xg, wg, P0, T);
          if (lin_ext == 1)
            g = curve3_ext(s, s_hat, g, d, d0, e, e0, ulo, uhi, delta, P0, T);
        }
        if (chart_rot == 1 && bishop == 0 && tvec == 0)   // chart frame -> (g, r, i): the (psi, th) pole off the curve (2026-12-14)
          g = g * Rchart';
        for (i in 1:Nn) {
          int bd = band[lo + i - 1];
          real mag = bd == 1 ? g[i, 1] + m_peak[n]
                   : (bd == 2 ? g[i, 2] + m_peak[n] - colr[n]
                              : g[i, 3] + m_peak[n] - colr[n] - cri[n]);
          lf[i] = -0.4 * log(10) * (mag - zp);
        }
      }
      total += neg2_loglike_mix(f[lo:hi], sig_f[lo:hi],
                                g_scale[lo:hi] .* exp(lf) + g_add[lo:hi],
                                exp(lw), sfrac[lo:hi], mix_eps, mix_k);
    }
    return -0.5 * total;
  }
}
