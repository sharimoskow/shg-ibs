import unittest
import numpy as np
from shg_ibs import MultiFrequencySHG, SlabSHG, inverse_born


class TestSHG(unittest.TestCase):
    def setUp(self):
        self.m = SlabSHG(n=10, k=2.3)
        self.illum = [(1, 0.5), (1, 1j), (0.5j, 1), (1, -1)]
        x = self.m.x[1:-1]
        self.eta = 2e-4*np.exp(-((x-.4)/.2)**2)

    def test_born_series_matches_forward(self):
        data = self.m.data(self.eta, self.illum)
        coeff = self.m.data_series({1:self.eta}, self.illum, 3)
        approx = coeff[1]+coeff[2]+coeff[3]
        self.assertLess(np.linalg.norm(data-approx)/np.linalg.norm(data), 2e-5)

    def test_inverse_first_coefficient(self):
        acquisitions = [(SlabSHG(n=10, k=float(k)), (1, np.exp(1j*k)))
                        for k in np.linspace(.8, 8.5, 18)]
        mf = MultiFrequencySHG(acquisitions)
        a = mf.first_born_matrix()
        recs, _, _ = inverse_born(mf, a@self.eta, None, order=1,
                                  relative_cutoff=1e-10)
        self.assertLess(np.linalg.norm(recs[0]-self.eta)/np.linalg.norm(self.eta), 1e-7)


if __name__ == '__main__':
    unittest.main()
