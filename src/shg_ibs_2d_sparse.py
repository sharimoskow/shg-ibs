"""Sparse two-dimensional SHG solver and inverse Born series.

This module has the same discretization as ``shg_ibs_2d`` (five-point
Laplacian on the unit square, Neumann data by ghost-point elimination,
coefficient at interior nodes, edge-extended to the boundary), but uses sparse
LU factorizations, so that much finer grids can be used.

Two further changes make larger problems practical.

* The nonlinear forward problem is solved by Newton's method.  The reduced
  SHG nonlinearity is holomorphic, so the complex Jacobian is exact.
* The first Born operator K1 is never stored.  Its second-harmonic rows for
  a source with background field u10 are  c2 * P_b A2^{-1} diag(u10^2) E,
  where P_b restricts to the boundary and E is the edge-extension map.  By
  transposition,  P_b A2^{-1} = W^T  with  W = A2^{-T} P_b^T,  which costs one
  solve per boundary node and frequency and is shared by all sources.  We
  accumulate the Gram matrix K1^H K1 and apply the truncated SVD
  pseudoinverse as  K1^+ y = V_J diag(1/s_J^2) V_J^H K1^H y.

The fundamental-frequency rows of K1 vanish identically (U_{1,1} = 0), so
K1^+ only acts on the second-harmonic data; see the manuscript.
"""

from dataclasses import dataclass, field
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def boundary_indices(n):
    """Boundary nodes in counterclockwise order, starting at (0, 0)."""
    ids = list(range(n))
    ids.extend(j*n + n - 1 for j in range(1, n))
    ids.extend((n-1)*n + i for i in range(n-2, -1, -1))
    ids.extend(j*n for j in range(n-2, 0, -1))
    return np.asarray(ids, int)


def _d2_neumann(n, h):
    main = -2*np.ones(n)
    upper = np.ones(n-1)
    lower = np.ones(n-1)
    upper[0] = 2
    lower[-1] = 2
    return sp.diags([lower, main, upper], [-1, 0, 1], format="csr")/(h*h)


def edge_extension(n):
    """Sparse matrix taking interior values to the grid, edge-extended."""
    m = n - 2
    idx = np.arange(m*m).reshape(m, m)
    full = np.pad(idx, 1, mode="edge").reshape(-1)
    return sp.csr_matrix((np.ones(n*n), (np.arange(n*n), full)),
                         shape=(n*n, m*m))


@dataclass
class SparseSquareSHG:
    """Reduced SHG on the unit square.

    ``bc="impedance"`` imposes  d_nu u1 - i k u1 = g  and  d_nu u2 - 2 i k u2 = 0
    (absorbing boundary; well posed for every k > 0).  ``bc="neumann"`` imposes
    d_nu u1 = g, d_nu u2 = 0, as in ``shg_ibs_2d``.
    """
    n: int
    k: float
    bc: str = "impedance"
    _w: np.ndarray = field(default=None, init=False, repr=False)

    def __post_init__(self):
        n = self.n
        self.h = 1/(n-1)
        self.x = np.linspace(0, 1, n)
        d = _d2_neumann(n, self.h)
        eye = sp.identity(n, format="csr")
        self.lap = (sp.kron(eye, d) + sp.kron(d, eye)).tocsc().astype(complex)
        big = sp.identity(n*n, format="csc", dtype=complex)
        self.a1 = (self.lap + self.k**2*big).tocsc()
        self.a2 = (self.lap + 4*self.k**2*big).tocsc()
        if self.bc == "impedance":
            # ghost-point elimination of  d_nu u - i kappa u = g  adds
            # 2 i kappa / h on the diagonal for each boundary side of a node
            sides = np.zeros((n, n))
            sides[:, 0] += 1
            sides[:, -1] += 1
            sides[0, :] += 1
            sides[-1, :] += 1
            sides = sides.reshape(-1)
            self.a1 = (self.a1 + sp.diags(2j*self.k/self.h*sides)).tocsc()
            self.a2 = (self.a2 + sp.diags(4j*self.k/self.h*sides)).tocsc()
        elif self.bc != "neumann":
            raise ValueError("bc must be 'impedance' or 'neumann'")
        self.lu1 = spla.splu(self.a1)
        self.lu2 = spla.splu(self.a2)
        self.c1 = -8*np.pi*self.k**2
        self.c2 = -16*np.pi*self.k**2
        self.boundary = boundary_indices(n)
        self.ext = edge_extension(n)
        self.n_unknown = (n-2)**2

    # -- basic operations -------------------------------------------------
    def embed(self, eta):
        return self.ext @ np.asarray(eta, complex).reshape(-1)

    def flux_rhs(self, flux):
        left, right, bottom, top = [np.asarray(v, complex) for v in flux]
        r = np.zeros((self.n, self.n), complex)
        r[:, 0] -= 2*left/self.h
        r[:, -1] -= 2*right/self.h
        r[0, :] -= 2*bottom/self.h
        r[-1, :] -= 2*top/self.h
        return r.reshape(-1)

    def background(self, flux):
        return self.lu1.solve(self.flux_rhs(flux)), np.zeros(self.n**2, complex)

    def observe(self, u1, u2):
        return np.concatenate((u1[self.boundary], u2[self.boundary]))

    # -- nonlinear forward problem -----------------------------------------
    def solve(self, eta, flux, tol=1e-12, max_iter=30, picard_iter=200):
        """Solve the discrete reduced SHG system.

        We first try the fixed-point iteration for the integral equations
        (two solves with the stored factorizations per step).  If it does not
        converge, we use Newton's method, which is more expensive but robust.
        """
        e = self.embed(eta)
        b = self.flux_rhs(flux)
        u10 = self.lu1.solve(b)
        u1, u2 = u10.copy(), np.zeros(self.n**2, complex)
        for _ in range(picard_iter):
            v2 = self.lu2.solve(self.c2*e*u1*u1)
            v1 = u10 + self.lu1.solve(self.c1*e*u1*v2)
            change = np.linalg.norm(v1-u1) + np.linalg.norm(v2-u2)
            u1, u2 = v1, v2
            if not np.isfinite(change):
                break
            if change <= tol*(np.linalg.norm(u1)+np.linalg.norm(u2)):
                return u1, u2
        return self.newton(e, b, tol, max_iter)

    def newton(self, e, b, tol=1e-12, max_iter=30):
        """Newton's method for the discrete reduced SHG system."""
        u1, u2 = self.lu1.solve(b), np.zeros(self.n**2, complex)
        N = self.n**2
        for _ in range(max_iter):
            f1 = self.a1 @ u1 - self.c1*e*u1*u2 - b
            f2 = self.a2 @ u2 - self.c2*e*u1*u1
            jac = sp.bmat([
                [self.a1 - sp.diags(self.c1*e*u2), -sp.diags(self.c1*e*u1)],
                [-sp.diags(2*self.c2*e*u1), self.a2]], format="csc")
            step = spla.spsolve(jac, -np.r_[f1, f2])
            u1 = u1 + step[:N]
            u2 = u2 + step[N:]
            if np.linalg.norm(step) <= tol*(np.linalg.norm(u1)+np.linalg.norm(u2)):
                return u1, u2
        raise RuntimeError("Newton iteration did not converge")

    # -- Born series ---------------------------------------------------------
    def field_series(self, eta_coeffs, flux, order):
        """Coefficients of t^m in the fields for eta(t) = sum_p t^p eta_p."""
        N = self.n**2
        u10, u20 = self.background(flux)
        u1 = [u10] + [np.zeros(N, complex) for _ in range(order)]
        u2 = [u20] + [np.zeros(N, complex) for _ in range(order)]
        ef = {p: self.embed(v) for p, v in eta_coeffs.items() if p <= order}
        for m in range(1, order+1):
            s1 = np.zeros(N, complex)
            s2 = np.zeros(N, complex)
            for p, ep in ef.items():
                if p > m:
                    continue
                for a in range(m-p+1):
                    bb = m-p-a
                    s1 += ep*u1[a]*u2[bb]
                    s2 += ep*u1[a]*u1[bb]
            u1[m] = self.lu1.solve(self.c1*s1)
            u2[m] = self.lu2.solve(self.c2*s2)
        return u1, u2

    def adjoint_boundary(self):
        """W = A2^{-T} P_b^T, one column per boundary node (cached)."""
        if self._w is None:
            rhs = np.zeros((self.n**2, len(self.boundary)), complex)
            rhs[self.boundary, np.arange(len(self.boundary))] = 1
            self._w = self.lu2.solve(rhs, trans="T")
        return self._w

    def k1_sh_block(self, flux):
        """Second-harmonic rows of K1 for one source (dense, nb x n_unknown)."""
        u10, _ = self.background(flux)
        w = self.adjoint_boundary()
        return self.c2*((w*(u10*u10)[:, None]).T @ self.ext)


class SparseExperiment:
    """A list of (model, flux) acquisitions sharing one reconstruction grid."""

    def __init__(self, acquisitions):
        self.acquisitions = acquisitions
        m0 = acquisitions[0][0]
        self.n = m0.n
        self.n_unknown = m0.n_unknown
        self.nb = len(m0.boundary)
        self.block = 2*self.nb

    def sh_rows(self, data):
        """Extract the second-harmonic part of stacked data."""
        d = np.asarray(data).reshape(len(self.acquisitions), self.block)
        return d[:, self.nb:]

    def gram_and_adjoint(self, chunk=40):
        """Return the real Gram matrix G = Re(K1^H K1).

        The susceptibility is real, so K1 is treated as a real-linear map
        from real vectors to the data (viewed as a real vector of real and
        imaginary parts).  Its Gram matrix is then Re(K1^H K1), and the
        truncated SVD, the reconstructions and the projection are all real.
        """
        G = np.zeros((self.n_unknown, self.n_unknown))
        blocks = []
        batch = []
        for q, (m, f) in enumerate(self.acquisitions):
            batch.append(m.k1_sh_block(f))
            if len(batch) == chunk or q == len(self.acquisitions)-1:
                a = np.vstack(batch)
                G += (a.conj().T @ a).real
                batch = []
        return G

    def apply_adjoint(self, sh):
        """Re(K1^H sh) for second-harmonic data sh (n_acq x nb)."""
        out = np.zeros(self.n_unknown)
        for q, (m, f) in enumerate(self.acquisitions):
            u10, _ = m.background(f)
            w = m.adjoint_boundary()
            out += (m.ext.T @ (np.conj(m.c2*u10*u10) * (w.conj() @ sh[q]))).real
        return out

    def apply_k1(self, eta):
        """Second-harmonic first Born data K1 eta (n_acq x nb)."""
        out = []
        for m, f in self.acquisitions:
            u10, _ = m.background(f)
            u21 = m.lu2.solve(m.c2*u10*u10*m.embed(eta))
            out.append(u21[m.boundary])
        return np.array(out)

    def data(self, eta):
        out = []
        for m, f in self.acquisitions:
            u1, u2 = m.solve(eta, f)
            u10, u20 = m.background(f)
            out.append(m.observe(u1-u10, u2-u20))
        return np.concatenate(out)

    def sh_data_series_coefficient(self, terms, order):
        """Second-harmonic part of [t^order] of the Born series data."""
        out = []
        for m, f in self.acquisitions:
            u1, u2 = m.field_series(terms, f, order)
            out.append(u2[order][m.boundary])
        return np.array(out)


class TSVDInverse:
    """Truncated SVD pseudoinverse of K1 (as a real-linear map), built from
    its real Gram matrix Re(K1^H K1)."""

    def __init__(self, experiment, relative_cutoff, eig=None):
        """``eig=(lam, V)`` reuses a stored eigendecomposition of K1^H K1."""
        self.ex = experiment
        if eig is None:
            G = experiment.gram_and_adjoint()
            lam, V = np.linalg.eigh((G + G.T)/2)
            order = np.argsort(lam)[::-1]
            lam, V = lam[order], V[:, order]
        else:
            lam, V = eig
        self.eig = (lam, V)
        s = np.sqrt(np.maximum(lam, 0))
        keep = s > relative_cutoff*s[0]
        self.singular_values = s
        self.retained = int(keep.sum())
        self.V = V[:, keep]
        self.inv_s2 = 1/lam[keep]

    def apply(self, sh):
        z = self.ex.apply_adjoint(sh)
        return self.V @ (self.inv_s2*(self.V.T @ z))

    def project(self, eta):
        return self.V @ (self.V.T @ eta)


def inverse_born_sparse(experiment, tsvd, data, order):
    """Partial sums of the inverse Born series through the given order.

    Even-order terms vanish identically (they only involve fundamental data,
    which K1^+ annihilates), so only odd orders are computed.
    """
    sh = experiment.sh_rows(data)
    terms = {1: tsvd.apply(sh)}
    sums = {1: terms[1].copy()}
    for m in range(3, order+1, 2):
        psi = experiment.sh_data_series_coefficient(terms, m)
        terms[m] = -tsvd.apply(psi)
        sums[m] = sums[m-2] + terms[m]
    return sums, terms


class _StoredFields:
    """Field coefficients of one acquisition, kept between terms of the IBS.

    For eta(t) = sum_p t^p eta_p, the fields are u_j(t) = sum_n t^n u_{j,n}.
    ``u1[n]``, ``u2[n]`` are the completed coefficients, ``qa[k]`` and
    ``qb[k]`` the coefficients of t^k in u1*u2 and u1*u1, and ``t1``, ``t2``
    the provisional coefficients of the highest order (computed without the
    newest term of the series).  Coefficients that vanish identically are
    stored as ``None``.
    """

    def __init__(self, model, flux):
        self.m = model
        u10, _ = model.background(flux)
        self.u1 = [u10]
        self.u2 = [None]
        self.qa = [None]             # u10 * u20 = 0
        self.qb = [u10*u10]
        self.t1 = None               # provisional fields of order 1 vanish
        self.t2 = None
        self.solves = 0

    @staticmethod
    def _add(a, b):
        if a is None:
            return b
        if b is None:
            return a
        return a + b

    def _solve(self, lu, c, s):
        if s is None:
            return None
        self.solves += 1
        return lu.solve(c*s)

    def _product_coefficient(self, a, b, k):
        """Coefficient of t^k in the product of two stored series."""
        out = None
        for i in range(k+1):
            if a[i] is not None and b[k-i] is not None:
                out = self._add(out, a[i]*b[k-i])
        return out

    def _weighted(self, terms, q, m):
        """sum_{p=1}^{m-1} eta_p q_{m-p}."""
        out = None
        for p in range(1, m):
            if terms.get(p) is not None and q[m-p] is not None:
                out = self._add(out, terms[p]*q[m-p])
        return out

    def step(self, terms, m):
        """Provisional second-harmonic field of order m, at the boundary.

        ``terms`` holds the embedded eta_1, ..., eta_{m-1} (None if zero).
        """
        mod = self.m
        new = terms.get(m-1)
        # (a) complete order m-1 with the first order response to eta_{m-1}
        r1 = None if new is None or self.qa[0] is None else new*self.qa[0]
        r2 = None if new is None or self.qb[0] is None else new*self.qb[0]
        self.u1.append(self._add(self.t1, self._solve(mod.lu1, mod.c1, r1)))
        self.u2.append(self._add(self.t2, self._solve(mod.lu2, mod.c2, r2)))
        # (b) coefficients of t^{m-1} in the products of the fields
        self.qa.append(self._product_coefficient(self.u1, self.u2, m-1))
        self.qb.append(self._product_coefficient(self.u1, self.u1, m-1))
        # (c) provisional fields of order m
        self.t1 = self._solve(mod.lu1, mod.c1, self._weighted(terms, self.qa, m))
        self.t2 = self._solve(mod.lu2, mod.c2, self._weighted(terms, self.qb, m))
        if self.t2 is None:
            return np.zeros(len(mod.boundary), complex)
        return self.t2[mod.boundary]


def inverse_born_sparse_stored(experiment, tsvd, data, order,
                               return_solves=False):
    """Inverse Born series with the field coefficients stored between terms.

    This computes the same terms as ``inverse_born_sparse``.  The field
    coefficient of order n only depends on eta_1, ..., eta_n, so each new
    term needs two applications of the background solution operator per
    acquisition: one to complete the previous order and one for the
    provisional field of the new order.  All orders m = 2, ..., ``order`` are
    visited; the even terms come out as zero.
    """
    sh = experiment.sh_rows(data)
    terms = {1: tsvd.apply(sh)}
    sums = {1: terms[1].copy()}
    stores = [_StoredFields(m, f) for m, f in experiment.acquisitions]
    embedded = {1: experiment.acquisitions[0][0].embed(terms[1])}
    for m in range(2, order+1):
        psi = np.array([s.step(embedded, m) for s in stores])
        if np.any(psi):
            terms[m] = -tsvd.apply(psi)
            embedded[m] = experiment.acquisitions[0][0].embed(terms[m])
            sums[m] = sums[max(k for k in sums)] + terms[m]
        else:
            embedded[m] = None
    if return_solves:
        return sums, terms, sum(s.solves for s in stores)
    return sums, terms
