import csv
import json

import numpy as np
import pytest

from game_of_inference.__main__ import main
from game_of_inference.bees import SITES, simulate
from game_of_inference.bee_sweep import aggregate, flight_schedule


def test_connectivity_preserves_pairing_and_partitions_new_awareness():
    for p in (0, .5, 1):
        trial = simulate(71, "active", 36, 40, 0, connectivity=p)
        bayes = simulate(71, "bayesian", 36, 40, connectivity=p)
        for key in vars(trial):
            np.testing.assert_array_equal(getattr(trial, key), getattr(bayes, key))
        new = np.rint(36 * np.diff(trial.awareness, axis=0)).astype(int)
        taught = new - trial.discoveries
        assert np.all((0 <= taught) & (taught <= trial.reports))
        assert np.all(trial.commitment <= trial.awareness)
        assert np.all(trial.disagreement >= 0)
        squared_error = trial.disagreement.mean(axis=1) + trial.pooled_error**2
        np.testing.assert_allclose(squared_error, trial.belief_error**2)
        if p == 0:
            assert not (trial.reports.any() or taught.any())
        else:
            assert taught.any()


def test_fixed_energy_schedule_allows_communication_and_equal_prefix_costs():
    schedule = flight_schedule(82, 20, 32, .25)
    assert np.all(schedule.sum(axis=1) == 8)
    for p, w in ((0., 0.), (1., 1.5)):
        r = simulate(82, "active", 32, 20, w, connectivity=p, flight_schedule=schedule)
        np.testing.assert_array_equal(r.trips, schedule)
        assert bool(r.reports.any()) == bool(p)
    with pytest.raises(ValueError):
        simulate(82, "local", connectivity=1.1)


def test_early_only_sampling_has_a_matched_prefix_and_zero_cutoff_matches_bayes():
    active = simulate(82, "active", 32, 30, 1.5)
    early = simulate(82, "active", 32, 30, 1.5, epistemic_until=10)
    np.testing.assert_array_equal(early.actions[:10], active.actions[:10])
    np.testing.assert_array_equal(early.mean_quality[:11], active.mean_quality[:11])
    bayes = simulate(82, "bayesian", 32, 30)
    zero = simulate(82, "active", 32, 30, 1.5, epistemic_until=0)
    np.testing.assert_array_equal(zero.actions, bayes.actions)


def test_interaction_resamples_matched_seeds_and_counts_nondecisions():
    rows = []
    for w, p in ((0, 0), (1, 1), (1, 0), (0, 1)):
        for s in ([2, 1, 0] if w else [0, 1, 2]):
            success = int(s == 1 or (s == 2 and p == w == 1))
            rows.append(dict(seed=s, policy="active", strength=w, connectivity=p, budget="free", deadline=10,
                             best=success, quorum_tick=3 if success else None, energy=10., belief_rmse=.1))
    summary, interaction = aggregate(rows, [0, 1], [0, 1])
    assert interaction[0]["accuracy_interaction"] == pytest.approx(1 / 3)
    assert interaction[0]["ci_low"] == 0
    assert all(r["no_quorum"] + r["best"] == 3 for r in summary)


def test_cli_joint_fit_and_saved_grid(tmp_path):
    main(["bee-sweep", "--replicates", "4", "--steps", "12", "--bees", "16", "--strengths", "0", ".5", "1.5",
          "--connectivity", "0", ".5", "1", "--deadlines", "6", "12", "--output-dir", str(tmp_path)])
    with np.load(tmp_path / "trajectories.npz") as f:
        assert list(f["sites"]) == list(SITES)
        assert f["trajectories"].shape == (2, 15, 4, 13, 5, 3)
    with (tmp_path / "per_seed.csv").open() as f:
        rows = list(csv.DictReader(f))
        assert len(rows) == 2 * 15 * 4 * 2
        for r in rows:
            if r["budget"] == "fixed":
                assert int(r["trips"]) == 4 * int(r["deadline"])
            if float(r["connectivity"]) == 0:
                assert int(r["learned_best_from_dance"]) == 0
    fits = json.loads((tmp_path / "fits.json").read_text())
    assert fits["training_seeds"] == [2501, 2502, 2503]
    assert fits["held_out_seeds"] == [2504]
    assert fits["held_out_cells"] == [[.5, .5]]
    assert [.5, .5] not in fits["training_cells"]
    for model in fits["models"].values():
        assert np.isfinite(model["rmse"]["new_seeds_and_cells"]["x"])
    eq, rate = fits["reduction"]["boundary"].split(".")
    assert fits["reduction"]["rates"][eq][rate] == 0.
