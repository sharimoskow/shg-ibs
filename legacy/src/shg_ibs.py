"""Discrete forward and inverse Born series for a 1-D SHG slab.

The implementation deliberately mirrors the formal power-series algebra.  If
eta(t)=sum eta_m t^m, field coefficients are obtained by Cauchy products.  At
inverse order m, eta_m is chosen so that the coefficient of t^m in the data
vanishes; the t coefficient is the measured data.  Thus this is the inverse
Born series, not a residual iteration carrying that name informally.
"""

from dataclasses import dataclass
import numpy as np


def _helmholtz_neumann(n, length, wave_number):
    """Return grid, second-order Neumann Helmholtz matrix and quadrature width."""
    if n < 5:
        raise ValueError("n must be at least 5")
    x = np.linspace(0.0, length, n)
    h = x[1] - x[0]
    a = np.zeros((n, n), dtype=complex)
    for j in range(1, n - 1):
        a[j, j - 1:j + 2] = (1.0, -2.0, 1.0)
    # Ghost-point elimination: u''(0)=2(u_1-u_0)/h^2-2g_0/h and
    # u''(L)=2(u_{N-2}-u_{N-1})/h^2+2g_L/h.
    a[0, 0:2] = (-2.0, 2.0)
    a[-1, -2:] = (2.0, -2.0)
    a /= h * h
    a += wave_number * wave_number * np.eye(n)
    return x, a, h


@dataclass
class SlabSHG:
    n: int = 18
    length: float = 1.0
    k: float = 2.3

    def __post_init__(self):
        self.x, self.a1, self.h = _helmholtz_neumann(self.n, self.length, self.k)
        _, self.a2, _ = _helmholtz_neumann(self.n, self.length, 2.0 * self.k)
        self.c1 = -8.0 * np.pi * self.k**2
        self.c2 = -16.0 * np.pi * self.k**2
        self.interior = slice(1, -1)
        self.n_unknown = self.n - 2

    def embed(self, eta):
        eta = np.asarray(eta, dtype=complex)
        if eta.shape != (self.n_unknown,):
            raise ValueError(f"eta must have shape ({self.n_unknown},)")
        full = np.empty(self.n, dtype=complex)
        full[1:-1] = eta
        full[0], full[-1] = eta[0], eta[-1]
        return full

    def background(self, flux):
        """Background fields for endpoint outward fluxes (g_left, g_right)."""
        g0, g1 = flux
        rhs = np.zeros(self.n, dtype=complex)
        rhs[0] = 2.0 * g0 / self.h
        rhs[-1] = -2.0 * g1 / self.h
        return np.linalg.solve(self.a1, rhs), np.zeros(self.n, dtype=complex)

    @staticmethod
    def observe(u1, u2):
        return np.array([u1[0], u1[-1], u2[0], u2[-1]], dtype=complex)

    def solve(self, eta, flux, tol=1e-12, max_iter=200, relaxation=0.65):
        """Solve the nonlinear integral equations by relaxed Picard iteration."""
        e = self.embed(eta)
        u10, u20 = self.background(flux)
        u1, u2 = u10.copy(), u20.copy()
        for _ in range(max_iter):
            v1 = u10 + np.linalg.solve(self.a1, self.c1 * e * u1 * u2)
            v2 = u20 + np.linalg.solve(self.a2, self.c2 * e * u1 * u1)
            new1 = relaxation * v1 + (1.0 - relaxation) * u1
            new2 = relaxation * v2 + (1.0 - relaxation) * u2
            scale = 1.0 + np.linalg.norm(new1) + np.linalg.norm(new2)
            err = (np.linalg.norm(new1 - u1) + np.linalg.norm(new2 - u2)) / scale
            u1, u2 = new1, new2
            if err < tol:
                return u1, u2
        raise RuntimeError("forward Picard iteration did not converge")

    def data(self, eta, illuminations, **kwargs):
        blocks = []
        for flux in illuminations:
            u1, u2 = self.solve(eta, flux, **kwargs)
            u10, u20 = self.background(flux)
            blocks.append(self.observe(u1 - u10, u2 - u20))
        return np.concatenate(blocks)

    def field_series(self, eta_coeffs, flux, order):
        """Fields through `order` for eta(t)=sum_{m>=1} eta_m t^m."""
        u10, u20 = self.background(flux)
        u1 = [u10] + [np.zeros(self.n, complex) for _ in range(order)]
        u2 = [u20] + [np.zeros(self.n, complex) for _ in range(order)]
        efull = {m: self.embed(v) for m, v in eta_coeffs.items() if m <= order}
        for m in range(1, order + 1):
            s1 = np.zeros(self.n, complex)
            s2 = np.zeros(self.n, complex)
            for p, ep in efull.items():
                if p > m:
                    continue
                remainder = m - p
                for a in range(remainder + 1):
                    b = remainder - a
                    s1 += ep * u1[a] * u2[b]
                    s2 += ep * u1[a] * u1[b]
            u1[m] = np.linalg.solve(self.a1, self.c1 * s1)
            u2[m] = np.linalg.solve(self.a2, self.c2 * s2)
        return u1, u2

    def data_series(self, eta_coeffs, illuminations, order):
        coeffs = [np.zeros(4 * len(illuminations), complex) for _ in range(order + 1)]
        for ell, flux in enumerate(illuminations):
            u1, u2 = self.field_series(eta_coeffs, flux, order)
            for m in range(1, order + 1):
                coeffs[m][4 * ell:4 * ell + 4] = self.observe(u1[m], u2[m])
        return coeffs

    def first_born_matrix(self, illuminations):
        a = np.zeros((4 * len(illuminations), self.n_unknown), dtype=complex)
        for j in range(self.n_unknown):
            basis = np.zeros(self.n_unknown)
            basis[j] = 1.0
            a[:, j] = self.data_series({1: basis}, illuminations, 1)[1]
        return a


class MultiFrequencySHG:
    """Stack measurements from slab models with different wavenumbers."""

    def __init__(self, acquisitions):
        """`acquisitions` is a sequence of (SlabSHG, endpoint_flux) pairs."""
        if not acquisitions:
            raise ValueError("at least one acquisition is required")
        self.acquisitions = list(acquisitions)
        self.n_unknown = self.acquisitions[0][0].n_unknown
        if any(m.n_unknown != self.n_unknown for m, _ in self.acquisitions):
            raise ValueError("all models must have the same unknown grid size")
        self.x = self.acquisitions[0][0].x

    def data(self, eta, _unused=None, **kwargs):
        return np.concatenate([m.data(eta, [flux], **kwargs)
                               for m, flux in self.acquisitions])

    def data_series(self, eta_coeffs, _unused, order):
        result = [np.zeros(4 * len(self.acquisitions), complex)
                  for _ in range(order + 1)]
        for ell, (model, flux) in enumerate(self.acquisitions):
            local = model.data_series(eta_coeffs, [flux], order)
            for j in range(1, order + 1):
                result[j][4*ell:4*ell+4] = local[j]
        return result

    def first_born_matrix(self, _unused=None):
        return np.vstack([m.first_born_matrix([flux])
                          for m, flux in self.acquisitions])


def filtered_pseudoinverse(a, relative_cutoff=1e-8, alpha=0.0):
    """SVD pseudoinverse with truncation and optional Tikhonov filtering."""
    u, s, vh = np.linalg.svd(a, full_matrices=False)
    keep = s > relative_cutoff * s[0]
    filt = np.zeros_like(s)
    if alpha:
        filt[keep] = s[keep] / (s[keep] ** 2 + alpha**2)
    else:
        filt[keep] = 1.0 / s[keep]
    return (vh.conj().T * filt) @ u.conj().T, s


def inverse_born(model, measured_data, illuminations, order=3,
                 relative_cutoff=1e-8, alpha=0.0):
    """Return cumulative IBS reconstructions and singular values."""
    a = model.first_born_matrix(illuminations)
    aplus, singular_values = filtered_pseudoinverse(a, relative_cutoff, alpha)
    terms = {1: aplus @ measured_data}
    cumulative = [terms[1].copy()]
    for m in range(2, order + 1):
        # With eta_m=0, this is the known nonlinear coefficient at t^m.
        known = model.data_series(terms, illuminations, m)[m]
        terms[m] = -aplus @ known
        cumulative.append(cumulative[-1] + terms[m])
    return cumulative, singular_values, terms
