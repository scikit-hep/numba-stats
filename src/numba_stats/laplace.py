"""
Laplace distribution.

See Also
--------
scipy.stats.laplace: Scipy equivalent.
"""

import numpy as np

from ._util import (
    _generate_wrappers,
    _jit,
    _jit_pointwise,
    _prange,
    _rvs_jit,
    _seed,
    _trans,
)

_doc_par = """
loc : float
    Location of the mode.
scale : float
    Scale parameter. The standard deviation is sqrt(2) * scale.
"""


@_jit_pointwise(1)
def _cdf1(z: float) -> float:
    return 1.0 - 0.5 * np.exp(-z) if z > 0 else 0.5 * np.exp(z)  # type:ignore[no-any-return]


@_jit_pointwise(1)
def _ppf1(p: float) -> float:
    return -np.log(2 * (1 - p)) if p > 0.5 else np.log(2 * p)  # type:ignore[no-any-return]


@_jit(2)
def _logpdf(x: np.ndarray, loc: float, scale: float) -> np.ndarray:
    z = _trans(x, loc, scale)
    r = np.empty_like(z)
    c = np.log(2 * scale)
    for i in _prange(len(r)):
        r[i] = -c - np.abs(z[i])
    return r


@_jit(2)
def _pdf(x: np.ndarray, loc: float, scale: float) -> np.ndarray:
    return np.exp(_logpdf(x, loc, scale))


@_jit(2)
def _cdf(x: np.ndarray, loc: float, scale: float) -> np.ndarray:
    z = _trans(x, loc, scale)
    for i in _prange(len(z)):
        z[i] = _cdf1(z[i])
    return z


@_jit(2)
def _ppf(p: np.ndarray, loc: float, scale: float) -> np.ndarray:
    z = np.empty_like(p)
    for i in _prange(len(z)):
        z[i] = _ppf1(p[i])
    return scale * z + loc


@_rvs_jit(2)
def _rvs(loc: float, scale: float, size: int, random_state: int | None) -> np.ndarray:
    _seed(random_state)
    return np.random.laplace(loc, scale, size)


_generate_wrappers(globals())
