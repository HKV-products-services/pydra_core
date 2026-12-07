import numpy as np

from pydra_core.common.interpolate import Interpolate


def log_probability(p):
    with np.errstate(divide="ignore"):
        return np.log(np.asarray(p, dtype=float))


def test_inextrp1d_grid_point_next_to_zero_probability():
    xp = np.array([0.0, 1.0, 2.0])
    fp = log_probability([0.0, 1e-3, 1e-4])

    f = Interpolate.inextrp1d(np.array([1.0, 0.0, 0.5, 1.5]), xp, fp)

    # At the grid point next to the probability of 0 (NaN when 0 * -inf contributes)
    assert f[0] == np.log(1e-3)
    # On and next to the probability of 0
    assert np.isneginf(f[1])
    assert np.isneginf(f[2])
    # Between two non-zero probabilities
    assert np.isclose(f[3], 0.5 * (np.log(1e-3) + np.log(1e-4)))


def test_inextrp1d_two_zero_neighbours():
    xp = np.array([0.0, 1.0])
    fp = log_probability([0.0, 0.0])

    # Extrapolation on both sides and interpolation (NaN when +inf - inf)
    f = Interpolate.inextrp1d(np.array([-1.0, 0.5, 2.0]), xp, fp)
    assert np.isneginf(f).all()


def test_inextrp1d_finite_unchanged():
    rng = np.random.default_rng(1)
    xp = np.sort(rng.uniform(0.0, 10.0, 20))
    fp = rng.normal(size=20)
    x = np.concatenate([rng.uniform(-2.0, 12.0, 200), xp])

    f = Interpolate.inextrp1d(x, xp, fp)

    # Same as the linear formula without the treatment of -inf
    intidx = np.minimum(np.maximum(0, np.searchsorted(xp, x) - 1), len(xp) - 2)
    fracs = (x - xp[intidx]) / (xp[intidx + 1] - xp[intidx])
    np.testing.assert_allclose(
        f, (1 - fracs) * fp[intidx] + fp[intidx + 1] * fracs, rtol=0.0, atol=1e-12
    )

    # Same as np.interp within the range of xp
    inside = (x >= xp[0]) & (x <= xp[-1])
    np.testing.assert_allclose(
        f[inside], np.interp(x[inside], xp, fp), rtol=0.0, atol=1e-12
    )


if __name__ == "__main__":
    test_inextrp1d_grid_point_next_to_zero_probability()
    test_inextrp1d_two_zero_neighbours()
    test_inextrp1d_finite_unchanged()
