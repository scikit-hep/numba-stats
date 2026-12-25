import numba as nb
import numpy as np
import pytest
import scipy.stats as sc

from numba_stats import binom

# NC and KC are all combinations of n and k from 0 to 10
N = np.arange(10)
NC = []
KC = []
for n in N:
    for k in range(n + 1):
        NC.append(n)
        KC.append(k)
NC = np.array(NC, np.float64)
KC = np.array(KC, np.float64)


@pytest.mark.parametrize("p", np.linspace(0, 1, 5))
def test_pmf(p):
    got = binom.pmf(KC, NC, p)
    expected = sc.binom.pmf(KC, NC, p)
    np.testing.assert_allclose(got, expected)


@pytest.mark.parametrize("p", np.linspace(0, 1, 5))
def test_cdf(p):
    got = binom.cdf(KC, NC, p)
    expected = sc.binom.cdf(KC, NC, p)
    np.testing.assert_allclose(got, expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_cdf_lower_tail(dtype):
    k = np.array([0, 1, 2], dtype=dtype)
    n = np.full_like(k, 100)
    got = binom.cdf(k, n, dtype(0.5))
    expected = sc.binom.cdf(k, n, 0.5)
    np.testing.assert_allclose(got, expected, atol=0)


def test_cdf_small_p():
    k = np.array([0.0])
    n = np.array([1e12])
    p = 1e-12
    np.testing.assert_allclose(binom.cdf(k, n, p), sc.binom.cdf(k, n, p))


@pytest.mark.parametrize("n", np.arange(0, 10, 2))
@pytest.mark.parametrize("p", np.linspace(0, 1, 5))
def test_rvs(n, p):
    got = binom.rvs(n, p, size=1000, random_state=1)

    @nb.njit
    def expected():
        np.random.seed(1)
        return np.random.binomial(n, p, 1000)

    np.testing.assert_equal(got, expected())
