import numpy as np
import pytest

pytest.importorskip("scipy")

from game_of_inference import PreyCue
from game_of_inference.ode import Rates, Study, compare, fit_rates


def synthetic():
    rates = Rates(r=0.14, a=0.0008, b=0.002, c=0.0005, m=0.035)
    ticks = np.arange(0, 160, 2)
    return rates, ticks, rates.trajectory(ticks, [44, 9])


def test_recovers_known_dynamics_in_population_units():
    known, ticks, counts = synthetic()
    fit = fit_rates(ticks, np.stack([counts, counts]))
    for key in ("r", "a", "b", "c", "m"):
        assert getattr(fit, key) == pytest.approx(getattr(known, key), rel=2e-5)
    point = fit.coexistence()
    assert point["prey"] == pytest.approx(70, abs=0.001)
    assert point["predators"] == pytest.approx(42, abs=0.001)
    assert point["stability"] == "stable spiral"
    np.testing.assert_allclose(fit.flow(point["prey"], point["predators"]), 0, atol=1e-12)
    assert Rates(0.1, 0.002, 0.01, 0.001, 0.06).coexistence() is None


def test_changing_held_out_counts_only_changes_validation_metrics():
    _, ticks, counts = synthetic()
    runs = {PreyCue.MOTION: {3: counts, 4: counts.copy()}}
    study = Study(ticks, runs)
    first, train, held_out = compare(study)
    assert (train, held_out) == ([3], 4)
    runs[PreyCue.MOTION][4][1:, 0] += 20
    changed, _, _ = compare(study)
    assert changed[0].rates == first[0].rates
    np.testing.assert_array_equal(changed[0].prediction, first[0].prediction)
    assert changed[0].summary()["holdout_rmse"]["prey"] == pytest.approx(20, abs=1e-4)


def test_rejects_underidentified_training_data():
    with pytest.raises(ValueError, match="lack enough variation"):
        fit_rates(np.arange(12), np.ones((2, 12, 2)))
