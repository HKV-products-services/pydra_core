from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scipy.stats import norm

from pydra_core import HBN, HRDatabase, Profile
from pydra_core.location.model.statistics.stochastics import model_uncertainty
from pydra_core.location.model.statistics.stochastics.model_uncertainty import (
    DistributionUncertainty,
    ModelUncertainty,
)

DATA = (
    Path(__file__).parent / "data" / "08_MARKER_LAKE" / "model_uncertainty_correlation"
)

# Multiplicative model uncertainty with a bias above 1 (Markermeer, wave period Tm-1,0)
MU, SIGMA = 1.16, 0.11


def test_class_probabilities_multiplicative():
    """The factor is mu * (1 + sigma * eps), so the probability that level * factor falls below a boundary b is
    Phi((b / level / mu - 1) / sigma)."""
    levels = np.arange(0.5, 10.01, 0.25)
    probabilities = ModelUncertainty.__new__(
        ModelUncertainty
    ).bepaal_klassekansen_multiplicatief(levels, MU, SIGMA)

    boundaries = np.concatenate([[-np.inf], (levels[1:] + levels[:-1]) / 2.0, [np.inf]])
    below = norm.cdf((boundaries[None, :] / levels[:, None] / MU - 1.0) / SIGMA)
    expected = np.diff(below, axis=1)

    np.testing.assert_allclose(probabilities, expected, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, rtol=0.0, atol=1e-12)


def test_discretise_multiplicative():
    """The discretised factors are mu * (1 + sigma * z), with z the standardised centres of the classes."""
    factors, edges = DistributionUncertainty([1, "tspec", MU, SIGMA]).discretise(7)
    z = (factors / MU - 1.0) / SIGMA
    assert np.all((z > edges[:-1]) & (z < edges[1:]))
    np.testing.assert_allclose(z, -z[::-1], atol=1e-12)


def test_discretise_unknown_result_variable():
    """A result variable that is neither additive nor multiplicative is not silently treated as additive."""
    with pytest.raises(KeyError):
        DistributionUncertainty([1, "qov", 1.0, 0.1]).discretise(7)


def _model_uncertainty(monkeypatch, sigma_tspec, rho):
    """Model uncertainty of Hs and Tm-1,0 with a correlation, as in DEMO_Markermeer (MM_2_13-8_dk_01411)."""
    mu = pd.DataFrame(
        [[1, "hs", 1.01, 0.19], [1, "tspec", 1.04, sigma_tspec]],
        columns=["k", "rvid", "mean", "stdev"],
    )
    cu = pd.DataFrame([[1, "hs", "tspec", rho]], columns=["k", "rvid", "rvid2", "rho"])
    database = SimpleNamespace(
        get_model_uncertainties=lambda settings: mu,
        get_correlation_uncertainties=lambda settings: cu,
    )
    monkeypatch.setattr(
        model_uncertainty.HRDReader,
        "from_settings",
        lambda settings: nullcontext(database),
    )
    settings = SimpleNamespace(
        model_uncertainty_water_level_steps=7,
        model_uncertainty_wave_height_steps=5,
        model_uncertainty_wave_period_steps=5,
    )
    return ModelUncertainty(settings)


def _centres_and_probabilities(mu, sigma, n):
    """Centres of n classes of a normal distribution (residual probability 0.05 / n^1.5) and their probabilities."""
    distance = -norm.ppf(0.5 * 0.05 / n**1.5) * sigma
    centres = mu - distance + (np.arange(n) + 0.5) * 2.0 * distance / n
    below = norm.cdf(((centres[1:] + centres[:-1]) / 2.0 - mu) / sigma)
    return centres, np.diff(np.concatenate([[0.0], below, [1.0]]))


def test_wave_period_given_wave_height(monkeypatch):
    """With a correlation rho, the wave period is discretised per wave height factor f_hs = mu_hs * x_hs: a normal
    distribution with mean 1 + rho * sigma_t / sigma_hs * (x_hs - 1) and standard deviation sigma_t * sqrt(1 - rho^2),
    multiplied by the bias mu_t. The probability is that of the wave height times that of the wave period class."""
    rho, sigma_hs, sigma_t = 0.5, 0.19, 0.11
    monz = _model_uncertainty(monkeypatch, sigma_t, rho)
    result = np.array(
        list(monz.iterate_model_uncertainty_wave_conditions(wave_period="tspec"))
    )

    x_hs, p_hs = _centres_and_probabilities(1.0, sigma_hs, 5)
    expected = []
    for x, p in zip(x_hs, p_hs):
        mean = 1.0 + rho * sigma_t / sigma_hs * (x - 1.0)
        x_t, p_t = _centres_and_probabilities(mean, sigma_t * np.sqrt(1.0 - rho**2), 5)
        expected += [[1.01 * x, 1.04 * xt, p * pt] for xt, pt in zip(x_t, p_t)]

    np.testing.assert_allclose(result, np.array(expected), rtol=0.0, atol=1e-10)
    assert result[:, 2].sum() == pytest.approx(1.0, abs=1e-12)


def test_wave_period_factors_not_negative(monkeypatch):
    """Negative factors are set to 0."""
    monz = _model_uncertainty(monkeypatch, 0.5, 0.5)
    result = np.array(
        list(monz.iterate_model_uncertainty_wave_conditions(wave_period="tspec"))
    )
    assert result[:, :2].min() == 0.0
    assert result[:, 2].sum() == pytest.approx(1.0, abs=1e-12)


def test_hbn_wave_period_given_wave_height_against_hydranl():
    """HBN with model uncertainty and a correlation of 0.5 between the wave height and the wave period, compared with
    Hydra-NL 2.9 (input files in the data folder). The database has 16 wind directions, so the 16 sector wind
    statistics of Schiphol are used. At T = 10 and 100 a deviation of 2 to 5 cm remains, also without a correlation
    (outside this test)."""
    reference = pd.read_csv(DATA / "hydranl_hbn.csv")
    reference = reference[reference["ReturnPeriod"] >= 1000]

    hrd = HRDatabase(DATA / "DEMO_Markermeer_MM_2_13-8.sqlite", scenario="WBI2017")
    settings = hrd.get_settings(reference["Location"].iloc[0])
    settings.wind_speed_probability = "WBI2017/Windsnelheid/Schiphol/Ovkanswind_Schiphol_16sectoren_2017_metWindDrag_metOnzHeid.txt"
    settings.wind_direction_probability = (
        "WBI2017/Windrichting/Schiphol/Richtingskansen_Schiphol_2017.txt"
    )
    location = hrd.create_location(settings)
    location.set_profile(
        Profile("Profile", crest_level=2, orientation=70, cota_slope=3)
    )

    hbn = HBN(q_overtopping=0.01, model_uncertainty=True)
    hbn.set_verbose(False)
    values = hbn.calculate(location).interpolate_exceedance_probability(
        1 / reference["ReturnPeriod"].to_numpy()
    )
    assert values.tolist() == pytest.approx(reference["Value"].to_list(), abs=0.01)
