"""Full scalar SHG model with unknown linear and quadratic susceptibilities.

    (Delta + k^2)  u1 = -4 pi k^2  ( eta1 u1 + 2 eta2 u2 conj(u1) )
    (Delta + 4k^2) u2 = -16 pi k^2 ( eta1 u2 + eta2 u1^2 )

with impedance boundary conditions (source g at the fundamental frequency).
Both susceptibilities are real.  Because of the complex conjugate, the data
are real-analytic (not holomorphic) in (eta1, eta2), so the inverse Born
series is formed with real-linear operators: unknowns are real vectors, data
are treated as real vectors (real and imaginary parts), and the regularized
inverse uses the real Gram matrix Re(K^H K).

Substituting eta -> t eta with t real, the fields are power series in t, and
conj(u1(t)) = sum_n t^n conj(u1_n).  This gives a Cauchy-product recursion for
the Born coefficients, exactly as in the reduced model.

The first order operator is block diagonal: eta1 only enters the fundamental
data (linear Born approximation at k), and eta2 only the second harmonic
data.  We therefore use a separate truncated SVD for each block.
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .shg_ibs_2d_sparse import SparseSquareSHG


class FullSquareSHG(SparseSquareSHG):

    def __post_init__(self):
        super().__post_init__()
        self.d1 = -4*np.pi*self.k**2      # fundamental, linear and SHG terms
        # self.c2 = -16 pi k^2 is inherited (second harmonic)
        self._w1 = None

    # -- nonlinear forward problem ------------------------------------------
    def factor_linear(self, eta1):
        """LU factors of the operators with the linear susceptibility."""
        e1 = self.embed(eta1)
        L1 = spla.splu((self.a1 - sp.diags(self.d1*e1)).tocsc())
        L2 = spla.splu((self.a2 - sp.diags(self.c2*e1)).tocsc())
        return L1, L2

    def solve_full(self, eta1, eta2, flux, tol=1e-12, max_iter=500,
                   factors=None):
        """Fixed-point iteration on the quadratic coupling only.

        The linear susceptibility is treated implicitly, by factoring
        A1 - d1 diag(eta1) and A2 - c2 diag(eta1) once (pass ``factors``
        to reuse them for several sources at the same frequency).
        """
        e2 = self.embed(eta2)
        b = self.flux_rhs(flux)
        L1, L2 = factors if factors is not None else self.factor_linear(eta1)
        u1 = L1.solve(b)
        u2 = np.zeros_like(u1)
        for _ in range(max_iter):
            v2 = L2.solve(self.c2*e2*u1*u1)
            v1 = L1.solve(b + 2*self.d1*e2*v2*np.conj(u1))
            change = np.linalg.norm(v1-u1) + np.linalg.norm(v2-u2)
            u1, u2 = v1, v2
            if not np.isfinite(change):
                break
            if change <= tol*(np.linalg.norm(u1) + np.linalg.norm(u2)):
                return u1, u2
        raise RuntimeError("full SHG fixed-point iteration did not converge")

    # -- Born series -----------------------------------------------------------
    def field_series_full(self, a_coeffs, s_coeffs, flux, order):
        """Coefficients of t^m of the fields for eta1(t) = sum t^p a_p and
        eta2(t) = sum t^p s_p (real coefficients, real t)."""
        N = self.n**2
        u10, _ = self.background(flux)
        u1 = [u10] + [np.zeros(N, complex) for _ in range(order)]
        u2 = [np.zeros(N, complex) for _ in range(order+1)]
        A = {p: self.embed(v) for p, v in a_coeffs.items() if p <= order}
        S = {p: self.embed(v) for p, v in s_coeffs.items() if p <= order}
        for m in range(1, order+1):
            r1 = np.zeros(N, complex)
            r2 = np.zeros(N, complex)
            for p, ap in A.items():
                if p <= m:
                    r1 += ap*u1[m-p]
                    r2 += ap*u2[m-p]
            for p, sp_ in S.items():
                if p > m:
                    continue
                q = m - p
                for i in range(q+1):
                    r1 += 2*sp_*u2[i]*np.conj(u1[q-i])
                    r2 += sp_*u1[i]*u1[q-i]
            u1[m] = self.lu1.solve(self.d1*r1)
            u2[m] = self.lu2.solve(self.c2*r2)
        return u1, u2

    # -- first order operator --------------------------------------------------
    def adjoint_boundary_1(self):
        if self._w1 is None:
            rhs = np.zeros((self.n**2, len(self.boundary)), complex)
            rhs[self.boundary, np.arange(len(self.boundary))] = 1
            self._w1 = self.lu1.solve(rhs, trans="T")
        return self._w1

    def k1_blocks(self, flux):
        """(fundamental rows for eta1, second harmonic rows for eta2)."""
        u10, _ = self.background(flux)
        w1 = self.adjoint_boundary_1()
        w2 = self.adjoint_boundary()
        ka = self.d1*((w1*u10[:, None]).T @ self.ext)
        kb = self.c2*((w2*(u10*u10)[:, None]).T @ self.ext)
        return ka, kb


class RealTSVD:
    """Truncated SVD for a complex matrix acting on real vectors.

    The matrix is given implicitly by row blocks; the real Gram matrix
    Re(K^H K) is accumulated and diagonalized."""

    def __init__(self, gram_real, relative_cutoff):
        lam, V = np.linalg.eigh((gram_real + gram_real.T)/2)
        idx = np.argsort(lam)[::-1]
        lam, V = lam[idx], V[:, idx]
        s = np.sqrt(np.maximum(lam, 0))
        keep = s > relative_cutoff*s[0]
        self.singular_values = s
        self.retained = int(keep.sum())
        self.V = V[:, keep]
        self.inv = 1/lam[keep]

    def apply(self, z):
        """K^+ y given z = Re(K^H y)."""
        return self.V @ (self.inv*(self.V.T @ z))

    def project(self, eta):
        return self.V @ (self.V.T @ eta)


class FullExperiment:
    def __init__(self, acquisitions):
        self.acquisitions = acquisitions
        m0 = acquisitions[0][0]
        self.n = m0.n
        self.n_unknown = m0.n_unknown
        self.nb = len(m0.boundary)

    def grams(self, chunk=40):
        Ga = np.zeros((self.n_unknown, self.n_unknown))
        Gb = np.zeros((self.n_unknown, self.n_unknown))
        ba, bb = [], []
        for q, (m, f) in enumerate(self.acquisitions):
            ka, kb = m.k1_blocks(f)
            ba.append(ka)
            bb.append(kb)
            if len(ba) == chunk or q == len(self.acquisitions)-1:
                A = np.vstack(ba)
                B = np.vstack(bb)
                Ga += (A.conj().T @ A).real
                Gb += (B.conj().T @ B).real
                ba, bb = [], []
        return Ga, Gb

    def adjoints(self, d1, d2):
        """Re(K1a^H d1), Re(K1b^H d2) for data blocks (n_acq x nb)."""
        za = np.zeros(self.n_unknown)
        zb = np.zeros(self.n_unknown)
        for q, (m, f) in enumerate(self.acquisitions):
            u10, _ = m.background(f)
            w1 = m.adjoint_boundary_1()
            w2 = m.adjoint_boundary()
            za += (m.ext.T @ (np.conj(m.d1*u10)*(w1.conj() @ d1[q]))).real
            zb += (m.ext.T @ (np.conj(m.c2*u10*u10)*(w2.conj() @ d2[q]))).real
        return za, zb

    def series_coefficient(self, a_terms, s_terms, order):
        d1, d2 = [], []
        for m, f in self.acquisitions:
            u1, u2 = m.field_series_full(a_terms, s_terms, f, order)
            d1.append(u1[order][m.boundary])
            d2.append(u2[order][m.boundary])
        return np.array(d1), np.array(d2)


def inverse_born_full(ex, tsa, tsb, d1, d2, order):
    """Partial sums of the IBS for (eta1, eta2) through the given order."""
    za, zb = ex.adjoints(d1, d2)
    a = {1: tsa.apply(za)}
    s = {1: tsb.apply(zb)}
    sums = {1: (a[1].copy(), s[1].copy())}
    for m in range(2, order+1):
        p1, p2 = ex.series_coefficient(a, s, m)
        za, zb = ex.adjoints(p1, p2)
        a[m] = -tsa.apply(za)
        s[m] = -tsb.apply(zb)
        sums[m] = (sums[m-1][0] + a[m], sums[m-1][1] + s[m])
    return sums
