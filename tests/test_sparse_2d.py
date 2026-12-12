import numpy as np
from src.shg_ibs_2d_sparse import (
    SparseSquareSHG, SparseExperiment, TSVDInverse, inverse_born_sparse,
    inverse_born_sparse_stored)


def _flux(n, side, c, g):
    s = np.linspace(0, 1, n)
    b = np.exp(-.5*((s-c)/.1)**2)
    b /= np.trapezoid(b, s)
    e = [np.zeros(n, complex) for _ in range(4)]
    e[side] = g*b
    return tuple(e)


def test_born_series_matches_newton():
    m = SparseSquareSHG(20, 6.0)
    f = _flux(20, 0, .4, .5)
    eta = np.full(m.n_unknown, 0.02)
    u1, u2 = m.solve(eta, f)
    w1, w2 = m.newton(m.embed(eta), m.flux_rhs(f))
    assert np.linalg.norm(u2-w2) < 1e-9*np.linalg.norm(w2)
    u10, _ = m.background(f)
    s1, s2 = m.field_series({1: eta}, f, 9)
    approx = m.observe(sum(s1[1:]), sum(s2[1:]))
    exact = m.observe(u1-u10, u2)
    assert np.linalg.norm(approx-exact) < 1e-10*np.linalg.norm(exact)
    # parity: u1 has only even orders, u2 only odd orders
    assert max(np.abs(s1[j]).max() for j in (1, 3, 5)) == 0
    assert max(np.abs(s2[j]).max() for j in (2, 4)) == 0


def test_gram_adjoint_and_linear_inverse():
    n = 10
    ms = {k: SparseSquareSHG(n, k) for k in (1.0, 3.0, 5.0)}
    ex = SparseExperiment([(ms[k], _flux(n, s, c, 1.0)) for k in ms
                           for s in range(4) for c in (.3, .7)])
    rng = np.random.default_rng(1)
    eta = rng.normal(size=ex.n_unknown)
    tsvd = TSVDInverse(ex, 1e-12)
    data = np.zeros((len(ex.acquisitions), ex.block), complex)
    data[:, ex.nb:] = ex.apply_k1(eta)
    sums, _ = inverse_born_sparse(ex, tsvd, data.reshape(-1), 1)
    proj = tsvd.project(eta)
    assert np.linalg.norm(sums[1]-proj) < 1e-6*np.linalg.norm(proj)


def test_stored_fields_give_the_same_terms():
    """The two implementations of the inverse Born series agree."""
    n = 16
    ms = {k: SparseSquareSHG(n, k) for k in (2.0, 4.0)}
    ex = SparseExperiment([(ms[k], _flux(n, s, c, 3.0)) for k in ms
                           for s in range(4) for c in (.3, .7)])
    tsvd = TSVDInverse(ex, 0.05)
    xs = np.linspace(0, 1, n)[1:-1]
    xx, yy = np.meshgrid(xs, xs)
    eta = (0.1*np.exp(-((xx-.4)**2 + (yy-.45)**2)/(2*.1**2))).reshape(-1)
    data = np.zeros((len(ex.acquisitions), ex.block), complex)
    data[:, ex.nb:] = [m.solve(eta, f)[1][m.boundary]
                       for m, f in ex.acquisitions]
    _, a = inverse_born_sparse(ex, tsvd, data.reshape(-1), 7)
    _, b, solves = inverse_born_sparse_stored(ex, tsvd, data.reshape(-1), 7,
                                              return_solves=True)
    assert sorted(a) == sorted(b) == [1, 3, 5, 7]
    for m in a:
        assert np.linalg.norm(a[m]-b[m]) < 1e-10*np.linalg.norm(a[m])
    # three solves per nonzero term and acquisition
    assert solves == 3*3*len(ex.acquisitions)
