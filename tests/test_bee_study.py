import csv
import gzip
import json

import numpy as np

from game_of_inference.__main__ import main
from game_of_inference.bees import (NOISE, PRIOR_VAR, QUALITY, fresh_reports,
                                   quorum_outcome, sample_value, simulate)


def test_zero_weight_matches_every_bayesian_observation_and_decision():
    bayes = simulate(15, "bayesian")
    active = simulate(15, "active", strength=0)
    for name in vars(bayes):
        np.testing.assert_array_equal(getattr(bayes, name), getattr(active, name))
    assert np.all(bayes.commitment.sum(axis=1) <= 1 + 1e-12)
    assert np.all(bayes.roles.sum(axis=1) == 90)


def test_paired_private_budget_and_change_timing():
    stable = simulate(19, "active", bees=32, steps=40)
    changed = simulate(19, "active", bees=32, steps=40, change_tick=21)
    np.testing.assert_array_equal(stable.commitment[:21], changed.commitment[:21])
    np.testing.assert_array_equal(stable.belief_error[:21], changed.belief_error[:21])
    assert stable.belief_error[21] != changed.belief_error[21]
    solo = simulate(19, "active", 32, 40, change_tick=21, trip_budget=changed.trips)
    np.testing.assert_array_equal(solo.trips, changed.trips)
    np.testing.assert_array_equal(solo.visits.sum(axis=1), changed.visits.sum(axis=1))
    assert solo.reports.sum() == 0 < changed.reports.sum()
    assert solo.actions[:, 5].sum() == 0
    assert np.all(changed.discoveries.sum(axis=0) <= 32)


def test_prior_update_and_report_provenance():
    trial = simulate(15, "active", bees=50, steps=3)
    posterior = 1 / (1 / PRIOR_VAR + 1 / NOISE)
    expected = PRIOR_VAR - (PRIOR_VAR - posterior) * trial.visits[0] / 50
    np.testing.assert_allclose(trial.uncertainty[1], expected)
    assert not trial.reports[0].any()
    np.testing.assert_array_equal(fresh_reports(np.array([1, 1, 1, -1]), np.array([4, 3, 5, 5]), 4),
                                  [False, False, True, False])
    assert sample_value(.5, .09, .5, 25) > sample_value(.5, .09, .9, 25) >= 0


def test_first_crossing_includes_failures_and_undecided():
    trace = np.array([[.4, .1, .1], [.6, .1, .1], [0., .1, .9]])
    assert quorum_outcome(trace, QUALITY) == (2, "A", .5, False)
    assert quorum_outcome(trace[:1], QUALITY) == (None,) * 4


def test_cli_exports_matched_sweep_and_separate_fit_seeds(tmp_path):
    main(["bee-study", "--seed", "9", "--steps", "18", "--replicates", "2", "--bees", "24",
          "--strengths", "0", ".45", "--change-tick", "10", "--output-dir", str(tmp_path)])
    with (tmp_path / "per_seed.csv").open() as f:
        outcomes = list(csv.DictReader(f))
    assert len(outcomes) == 5 * 2 * 2 * 2
    for social, solo in zip(outcomes[::4], outcomes[2::4]):
        assert social["energy"] == solo["energy"]
        assert social["observations"] == solo["observations"]
    with gzip.open(tmp_path / "per_tick.csv.gz", "rt") as f:
        assert sum(1 for _ in csv.DictReader(f)) == 5 * 2 * 2 * 18
    report = json.loads((tmp_path / "fits.json").read_text(encoding="utf8"))
    assert report["training_seeds"] == [9]
    assert report["held_out_seeds"] == [10]
    assert np.isfinite(report["fits"]["bayesian"]["before"]["extended"]["held_out_commitment_rmse"])
    assert (tmp_path / "nest_selection.png").is_file()
