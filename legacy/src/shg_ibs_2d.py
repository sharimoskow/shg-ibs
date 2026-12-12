"""Two-dimensional finite-difference SHG and inverse Born series.

The domain is the unit square.  The unknown is represented at interior grid
nodes, Neumann conditions are imposed by ghost-point elimination, and all
boundary nodal values of both harmonics are observed.
"""

from dataclasses import dataclass
import numpy as np
from scipy.linalg import lu_factor, lu_solve
from .shg_ibs import filtered_pseudoinverse


def _d2_neumann(n, h):
    d = np.zeros((n, n), complex)
    for i in range(1, n-1):
        d[i, i-1:i+2] = (1, -2, 1)
    d[0, 0:2] = (-2, 2)
    d[-1, -2:] = (2, -2)
    return d/(h*h)


def boundary_indices(n):
    ids = []
    ids.extend(range(n))
    ids.extend(j*n+n-1 for j in range(1, n))
    ids.extend((n-1)*n+i for i in range(n-2, -1, -1))
    ids.extend(j*n for j in range(n-2, 0, -1))
    return np.asarray(ids, int)


@dataclass
class SquareSHG:
    n: int = 9
    k: float = 2.2

    def __post_init__(self):
        if self.n < 5:
            raise ValueError("n must be at least 5")
        self.h = 1/(self.n-1)
        self.x = np.linspace(0, 1, self.n)
        d = _d2_neumann(self.n, self.h)
        lap = np.kron(np.eye(self.n), d) + np.kron(d, np.eye(self.n))
        eye = np.eye(self.n*self.n)
        self.a1 = lap + self.k**2*eye
        self.a2 = lap + (2*self.k)**2*eye
        self._lu1 = lu_factor(self.a1)
        self._lu2 = lu_factor(self.a2)
        self.c1 = -8*np.pi*self.k**2
        self.c2 = -16*np.pi*self.k**2
        self.boundary = boundary_indices(self.n)
        self.n_unknown = (self.n-2)**2

    def embed(self, eta):
        eta = np.asarray(eta, complex).reshape(self.n-2, self.n-2)
        return np.pad(eta, 1, mode="edge").reshape(-1)

    def embedding_matrix(self):
        """Matrix taking interior coefficient vectors to edge-extended grids."""
        e=np.zeros((self.n**2,self.n_unknown),complex)
        for j in range(self.n_unknown):
            v=np.zeros(self.n_unknown); v[j]=1
            e[:,j]=self.embed(v)
        return e

    def flux_rhs(self, flux):
        """Convert four outward-flux edge arrays to the ghost-point RHS."""
        left, right, bottom, top = [np.asarray(v, complex) for v in flux]
        if any(v.shape != (self.n,) for v in (left, right, bottom, top)):
            raise ValueError("each edge flux must have n entries")
        r = np.zeros((self.n, self.n), complex)
        r[:, 0] -= 2*left/self.h
        r[:, -1] -= 2*right/self.h
        r[0, :] -= 2*bottom/self.h
        r[-1, :] -= 2*top/self.h
        return r.reshape(-1)

    def background(self, flux):
        return lu_solve(self._lu1, self.flux_rhs(flux)), np.zeros(self.n**2, complex)

    def observe(self, u1, u2):
        return np.concatenate((u1[self.boundary], u2[self.boundary]))

    def solve(self, eta, flux, tol=1e-11, max_iter=300, relaxation=.6):
        e = self.embed(eta)
        u10, u20 = self.background(flux)
        u1, u2 = u10.copy(), u20.copy()
        for _ in range(max_iter):
            v1 = u10 + lu_solve(self._lu1, self.c1*e*u1*u2)
            v2 = lu_solve(self._lu2, self.c2*e*u1*u1)
            v1 = relaxation*v1 + (1-relaxation)*u1
            v2 = relaxation*v2 + (1-relaxation)*u2
            err = (np.linalg.norm(v1-u1)+np.linalg.norm(v2-u2))/(1+np.linalg.norm(v1)+np.linalg.norm(v2))
            u1, u2 = v1, v2
            if err < tol:
                return u1, u2
        raise RuntimeError("2-D forward iteration did not converge")

    def field_series(self, eta_coeffs, flux, order):
        u10, u20 = self.background(flux)
        u1 = [u10] + [np.zeros(self.n**2, complex) for _ in range(order)]
        u2 = [u20] + [np.zeros(self.n**2, complex) for _ in range(order)]
        ef = {p:self.embed(v) for p,v in eta_coeffs.items() if p <= order}
        for m in range(1, order+1):
            s1 = np.zeros(self.n**2, complex); s2 = s1.copy()
            for p, ep in ef.items():
                if p > m: continue
                for a in range(m-p+1):
                    b = m-p-a
                    s1 += ep*u1[a]*u2[b]
                    s2 += ep*u1[a]*u1[b]
            u1[m] = lu_solve(self._lu1, self.c1*s1)
            u2[m] = lu_solve(self._lu2, self.c2*s2)
        return u1, u2


class SquareExperiment:
    def __init__(self, acquisitions):
        self.acquisitions = acquisitions
        self.n_unknown = acquisitions[0][0].n_unknown
        self.n = acquisitions[0][0].n
        self.x = acquisitions[0][0].x
        self.block = 2*len(acquisitions[0][0].boundary)

    def data(self, eta):
        out=[]
        for m,f in self.acquisitions:
            u1,u2=m.solve(eta,f); u10,u20=m.background(f)
            out.append(m.observe(u1-u10,u2-u20))
        return np.concatenate(out)

    def data_series(self, terms, order):
        out=[np.zeros(self.block*len(self.acquisitions),complex) for _ in range(order+1)]
        for q,(m,f) in enumerate(self.acquisitions):
            u1,u2=m.field_series(terms,f,order)
            for j in range(1,order+1): out[j][q*self.block:(q+1)*self.block]=m.observe(u1[j],u2[j])
        return out

    def first_born_matrix(self):
        """Assemble K1 with one multi-RHS solve for each acquisition."""
        a=np.zeros((self.block*len(self.acquisitions),self.n_unknown),complex)
        for q,(m,f) in enumerate(self.acquisitions):
            u10,_=m.background(f)
            rhs=m.c2*(u10*u10)[:,None]*m.embedding_matrix()
            u21=lu_solve(m._lu2,rhs)
            rows=slice(q*self.block,(q+1)*self.block)
            local=np.zeros((self.block,self.n_unknown),complex)
            local[len(m.boundary):,:]=u21[m.boundary,:]
            a[rows,:]=local
        return a


def inverse_born_2d(experiment, data, order=3, cutoff=1e-4, alpha=0,
                    first_born_matrix=None, pseudoinverse=None,
                    singular_values=None):
    """Compute the IBS, optionally reusing a previously assembled K1 and SVD."""
    a=(experiment.first_born_matrix() if first_born_matrix is None
       else first_born_matrix)
    if pseudoinverse is None:
        ap,s=filtered_pseudoinverse(a,cutoff,alpha)
    else:
        ap=pseudoinverse
        s=(np.asarray(singular_values) if singular_values is not None
           else np.linalg.svd(a,compute_uv=False))
    terms={1:ap@data}; sums=[terms[1].copy()]
    for m in range(2,order+1):
        q=experiment.data_series(terms,m)[m]
        terms[m]=-ap@q
        sums.append(sums[-1]+terms[m])
    return sums,s,terms


def fourier_flux(n, mode, phase=0):
    """Smooth, compatible boundary illumination on the four square edges."""
    s=np.linspace(0,1,n)
    z=np.exp(1j*phase)
    left=np.cos(mode*np.pi*s)
    right=-z*np.cos(mode*np.pi*s)
    bottom=.7j*np.sin((mode+1)*np.pi*s)
    top=-.7j*z*np.sin((mode+1)*np.pi*s)
    return left,right,bottom,top
