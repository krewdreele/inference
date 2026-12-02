import numpy as np
import pytest

from game_of_inference import Config, PreyCue, Simulation
from game_of_inference.controllers import Grid, choose_moves, condition_ray, danger_in_reach


def test_prey_rules_separate_immediate_cues_expected_utility_and_information():
    grid = Grid(9)
    args = grid, np.array([0]), np.array([False]), np.array([0]), 0, np.ones(81, bool)
    prior = np.full((1, 81), .02)
    prior[0, 11] = .2
    fixed, unused = choose_moves(*args, prior, .02, "fixed")
    bayesian, prediction = choose_moves(*args, prior, .02, "bayesian")
    active, same_prediction = choose_moves(*args, prior, .02, "active")
    np.testing.assert_equal(prediction, same_prediction)
    np.testing.assert_equal(unused, prior)
    assert fixed[0] == 72 and bayesian[0] == 0 and active[0] == 1


def test_matched_initial_worlds_and_replay():
    copy = Simulation(Config(seed=19), PreyCue.COPY)
    interpret = Simulation(Config(seed=19), PreyCue.MOTION)
    for name in ("positions", "predator", "energy", "grass_ready"):
        np.testing.assert_array_equal(getattr(copy, name), getattr(interpret, name))
    replay = Simulation(Config(seed=19), PreyCue.MOTION)
    assert [interpret.step() for _ in range(24)] == [replay.step() for _ in range(24)]
    np.testing.assert_array_equal(interpret.positions, replay.positions)


def test_local_bearing_update():
    prior = np.array([[0.2, 0.6], [0.2, 0.6]])
    result = condition_ray(prior, np.array([True, False]))
    np.testing.assert_allclose(result[0], prior[0] / (1 - 0.8 * 0.4))
    np.testing.assert_array_equal(result[1], [0, 0])


def test_five_tile_danger_matches_wrapped_hunting_reach():
    grid = Grid(9)
    probabilities = np.zeros(81)
    probabilities[72] = 0.5  # North neighbor of site 0.
    probabilities[8] = 0.4   # West neighbor of site 0.
    probabilities[10] = 1.0  # Diagonal, outside reach.
    assert danger_in_reach(probabilities[grid.near[0]]) == pytest.approx(0.7)
    probabilities[0] = 1
    assert danger_in_reach(probabilities[grid.near[0]]) == 1


@pytest.mark.parametrize("model", list(PreyCue))
def test_population_accounting_and_newborn_state(model):
    world = Simulation(Config(), model)
    births = kills = 0
    for _ in range(80):
        before = world.sample
        after = world.step()
        assert after.prey == before.prey + after.prey_births - after.captures - after.prey_starved
        assert after.predators == before.predators + after.predator_births - after.predators_starved
        assert after.prey + after.predators == len(np.unique(world.identities)) == len(world.positions)
        assert (world.energy > 0).all()
        assert world.beliefs.shape == (after.prey, world.config.size ** 2)
        assert ((0 <= world.beliefs) & (world.beliefs <= 1)).all()
        births += after.prey_births + after.predator_births
        kills += after.captures
    assert births > 0 and kills > 0


@pytest.mark.parametrize("model", list(PreyCue))
def test_extinction_is_absorbing(model):
    world = Simulation(Config(size=7, prey=0, predators=1), model)
    for _ in range(30):
        world.step()
    assert (world.sample.prey, world.sample.predators) == (0, 0)
    assert world.step().tick == 31
