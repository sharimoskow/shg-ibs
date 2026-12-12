import unittest
import numpy as np
from shg_ibs import (
    SquareExperiment,
    SquareSHG,
    fourier_flux,
    inverse_born_2d,
    validate_nonaligned_grids,
)

class TestSHG2D(unittest.TestCase):
    def test_nonaligned_grid_guard(self):
        validate_nonaligned_grids(32,35)
        with self.assertRaises(ValueError):
            validate_nonaligned_grids(33,35)

    def test_forward_series(self):
        m=SquareSHG(6,2.2); f=fourier_flux(6,1); e=np.full(m.n_unknown,1e-6)
        u1,u2=m.solve(e,f); u10,u20=m.background(f)
        series=m.field_series({1:e},f,3)
        approx=m.observe(sum(series[0][j] for j in range(1,4)),sum(series[1][j] for j in range(1,4)))
        exact=m.observe(u1-u10,u2-u20)
        self.assertLess(np.linalg.norm(exact-approx)/np.linalg.norm(exact),1e-5)

    def test_inverse_linear_range(self):
        acq=[(SquareSHG(6,float(k)),fourier_flux(6,j%3,j*.2)) for j,k in enumerate(np.linspace(1.1,7.4,10))]
        ex=SquareExperiment(acq); a=ex.first_born_matrix(); rng=np.random.default_rng(3); e=rng.normal(size=ex.n_unknown)
        rec,_,_=inverse_born_2d(ex,a@e,1,1e-10)
        self.assertLess(np.linalg.norm(rec[0]-e)/np.linalg.norm(e),1e-6)

if __name__=='__main__': unittest.main()
