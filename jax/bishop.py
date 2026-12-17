"""Pole-free tangent for rot_mean3 g/r/i: a rotation-minimising (Bishop) frame (2026-12-14).

The spherical chart T = (cos th cos psi, cos th sin psi, sin th) has a pole at
th = +-90 deg where psi is undefined, and the 60-SN g/r/i posterior used it to
wind the curve almost for free.  Here the tangent is never written in angles.
A frame F = [T, N1, N2] starts at g maximum (u = 0) from the anchor angles
(psi0 = -pi/2 + d0, th0 = e0, far from any pole there) and turns along u as

    T' = k1 N1 + k2 N2,   N1' = -k1 T,   N2' = -k2 T        (' = d/du)

with k1 = d/du Psi(u), k2 = d/du Theta(u), where Psi and Theta are the same
anchored Legendre series in u as the chart model (so the coefficient meaning
carries over).  In the plane (k2 = 0, e0 = 0) this is exactly the g/r model:
T turns about i by psi(u).  The initial normals are N1 = unit(e_i x T0),
N2 = T0 x N1.

Numerics.  A uniform grid in u from ulo to uhi with 2n steps and a node at
u = 0 (smin = -smax).  Frame steps by fourth-order Magnus with the two Gauss
points of each step, exponentials by Rodrigues; the curve C(u) = int_0^u T
delta cosh u' du' by the corrected trapezoid h/2 (f0 + f1) + h^2/12 (f0' - f1'),
which is the integral of f's cubic Hermite interpolant, and C at an epoch by
cubic Hermite interpolation with C' = f.  Both errors are O(h^4); measure the
floor at two n.
"""
import numpy as np
import jax
import jax.numpy as jnp
from dgsn_jax import leg_series

G1, G2 = 0.5 - np.sqrt(3) / 6, 0.5 + np.sqrt(3) / 6


def grid(TD):
    n = TD['bish_n']; ulo, uhi = TD['ulo'], TD['uhi']
    assert abs(ulo + uhi) < 1e-12, 'Bishop grid needs smin = -smax'
    h = uhi / n
    return h, n


def _skew_exp(w):
    """exp([w]x) by Rodrigues, safe at w = 0."""
    t2 = w @ w
    small = t2 < 1e-12
    t2s = jnp.where(small, 1.0, t2); t = jnp.sqrt(t2s)
    a = jnp.where(small, 1 - t2 / 6, jnp.sin(t) / t)
    b = jnp.where(small, 0.5 - t2 / 24, (1 - jnp.cos(t)) / t2s)
    K = jnp.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])
    return jnp.eye(3) + a * K + b * (K @ K)


def _kappa(u, Td, Te, lo, hi):
    """(k1, k2) = d/du of the anchored series at u."""
    k1 = jax.jvp(lambda x: leg_series(x, Td, lo, hi), (u,), (jnp.ones_like(u),))[1]
    k2 = jax.jvp(lambda x: leg_series(x, Te, lo, hi), (u,), (jnp.ones_like(u),))[1]
    return k1, k2


def frames(TD, Td, Te, d0, e0):
    """Frames F (2n+1, 3, 3) at the grid nodes, columns T, N1, N2; and k1, k2 at the nodes."""
    h, n = grid(TD); lo, hi = TD['ulo'], TD['uhi']
    ps0 = -jnp.pi / 2 + d0; th0 = e0
    T0 = jnp.array([jnp.cos(th0) * jnp.cos(ps0), jnp.cos(th0) * jnp.sin(ps0), jnp.sin(th0)])
    N1 = jnp.array([-T0[1], T0[0], 0.0]); N1 = N1 / jnp.sqrt(N1 @ N1)     # e_i x T0
    N2 = jnp.cross(T0, N1)
    F0 = jnp.stack([T0, N1, N2], 1)

    def sweep(sign):
        j = jnp.arange(n)
        ua = sign * h * (j + G1); ub = sign * h * (j + G2)
        k1a, k2a = _kappa(ua, Td, Te, lo, hi); k1b, k2b = _kappa(ub, Td, Te, lo, hi)
        hh = sign * h
        a1 = jnp.stack([0 * k1a, -k2a, k1a], 1); a2 = jnp.stack([0 * k1b, -k2b, k1b], 1)
        # F' = F A (right action): the commutator term enters with the opposite sign to Y' = A Y
        Om = hh / 2 * (a1 + a2) + (np.sqrt(3) / 12) * hh ** 2 * jnp.cross(a1, a2)

        def step(F, w):
            Fn = F @ _skew_exp(w); return Fn, Fn
        _, Fs = jax.lax.scan(step, F0, Om)
        return Fs
    Fp = sweep(1.0); Fm = sweep(-1.0)
    F = jnp.concatenate([Fm[::-1], F0[None], Fp], 0)
    u = h * jnp.arange(-n, n + 1)
    k1, k2 = _kappa(u, Td, Te, lo, hi)
    return u, F, k1, k2


def curve(TD, Td, Te, d0, e0):
    """Node table: u, C (2n+1, 3), f = dC/du, T at the ends."""
    h, n = grid(TD); dl = TD['delta']
    u, F, k1, k2 = frames(TD, Td, Te, d0, e0)
    T = F[:, :, 0]; Tp = k1[:, None] * F[:, :, 1] + k2[:, None] * F[:, :, 2]
    ch, sh = jnp.cosh(u)[:, None], jnp.sinh(u)[:, None]
    f = T * dl * ch; fp = Tp * dl * ch + T * dl * sh
    I = h / 2 * (f[:-1] + f[1:]) + h ** 2 / 12 * (fp[:-1] - fp[1:])     # step integrals, left to right
    Cr = jnp.cumsum(I[n:], 0); Cl = -jnp.cumsum(I[:n][::-1], 0)[::-1]
    C = jnp.concatenate([Cl, jnp.zeros((1, 3)), Cr], 0)
    return u, C, f, T


def at(TD, tab, s_hat):
    """Curve at arclengths s_hat (inside [smin, smax]) by cubic Hermite."""
    u, C, f, T = tab
    h, n = grid(TD)
    ue = jnp.arcsinh(s_hat / TD['delta'])
    i = jnp.clip(jnp.floor((ue - u[0]) / h).astype(int), 0, 2 * n - 1)
    t = ((ue - u[i]) / h)[:, None]
    h00 = 2 * t ** 3 - 3 * t ** 2 + 1; h10 = t ** 3 - 2 * t ** 2 + t
    h01 = -2 * t ** 3 + 3 * t ** 2; h11 = t ** 3 - t ** 2
    return h00 * C[i] + h10 * h * f[i] + h01 * C[i + 1] + h11 * h * f[i + 1]


def tangent_at(TD, tab, s_hat):
    """Unit tangent at s_hat: the Hermite interpolant's derivative, normalised."""
    u, C, f, T = tab
    h, n = grid(TD)
    ue = jnp.arcsinh(s_hat / TD['delta'])
    i = jnp.clip(jnp.floor((ue - u[0]) / h).astype(int), 0, 2 * n - 1)
    t = ((ue - u[i]) / h)[:, None]
    d00 = 6 * t ** 2 - 6 * t; d10 = 3 * t ** 2 - 4 * t + 1; d01 = -d00; d11 = 3 * t ** 2 - 2 * t
    v = d00 * C[i] / h + d10 * f[i] + d01 * C[i + 1] / h + d11 * f[i + 1]
    return v / jnp.sqrt(jnp.sum(v * v, 1, keepdims=True))
