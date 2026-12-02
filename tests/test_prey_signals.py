import csv
import gzip
import json
from types import SimpleNamespace

import numpy as np
import pytest

from game_of_inference import Config
from game_of_inference.controllers import Grid
from game_of_inference.prey_signals import LastMoves, PreyCue, PreySignals, movement_posterior, witnessed_moves


def test_motion_evidence_and_visibility():
    post = movement_posterior(0.1, np.array([-1, 0, 1]))
    assert post[0] > post[1] > post[2] > 0.1
    grid = Grid(9)
    ids = np.array([1, 2, 9])
    last = LastMoves(ids[:2], np.array([0, 7]), np.array([0, 3]), np.ones(81, bool),
                     np.zeros(2, bool), np.array([-1, 7]))
    sites = np.array([0, 8, 0])
    direct = np.zeros(3, bool)
    def witnesses():
        rows, senders = witnessed_moves(grid, last, np.searchsorted(last.ids, ids), sites, direct)
        return list(zip(rows, senders))
    assert witnesses() == [(0, 1)]  # A wrapped step. The newborn has no history.
    direct[0] = True
    assert witnesses() == []
    direct[0] = False
    last.starts[1] = 4
    assert witnesses() == []  # The receiver could not have seen the start.


def test_early_escape_and_guaranteed_meal_cost_use_separate_opportunities():
    grid = Grid(9)
    world = SimpleNamespace(grid=grid, tick=2, predator=np.array([False, False, True]),
                            positions=np.array([38, 11, 40]))
    signals = PreySignals(PreyCue.MOTION)
    signals.last = LastMoves(np.array([1, 2]), np.array([39, 10]), np.array([4, 3]),
                             np.ones(81, bool), np.zeros(2, bool), np.full(2, -1))
    signals.direct = np.zeros(2, bool)
    signals.private = np.array([39, 10])
    signals.settle(world, world.predator, np.zeros(3, bool), np.array([True, False, False]))
    c = signals.counts
    assert (c.before_cue_threats, c.before_cue_escapes, c.escapes_gained, c.missed_safe_meals) == (1, 1, 1, 1)
    signals.last.seen[:] = True
    signals.direct[:] = True
    world.tick += 3
    signals.settle(world, world.predator, np.zeros(3, bool), np.zeros(3, bool))
    assert (c.later_sightings, c.lead_ticks, c.first_escapers) == (1, 3, 1)


def test_prey_study_outputs_match_tick_records(tmp_path):
    from game_of_inference.__main__ import main
    main(["prey-study", "--steps", "16", "--replicates", "2", "--output-dir", str(tmp_path)])
    with gzip.open(tmp_path / "per_tick.csv.gz", "rt") as stream:
        ticks = list(csv.DictReader(stream))
    with (tmp_path / "per_seed.csv").open() as stream:
        runs = list(csv.DictReader(stream))
    assert len(runs) == 6
    assert {r["cue"] for r in runs} == {"fixed", "bayesian", "active"}
    fits = json.loads((tmp_path / "fits.json").read_text())
    rates = {(r["seed"], r["cue"]): 1000 * int(r["missed_safe_meals"]) / int(r["prey_ticks"]) for r in runs}
    for control in ("fixed", "bayesian"):
        assert fits["paired_effects"][control]["missed_safe_meals"]["mean"] == pytest.approx(
            np.mean([rates[s, "active"] - rates[s, control] for s in ("501", "502")]))
    assert fits["feeding"]["active"]["changed_moves"] == sum(int(r["changed_moves"]) for r in runs if r["cue"] == "active")
    for row in runs:
        run = [r for r in ticks if (r["cue"], r["seed"]) == (row["cue"], row["seed"])]
        assert len(run) == 16
        for key in ("prey_ticks", "captures", "changed_moves", "missed_safe_meals", "escapes_gained"):
            assert sum(int(t[key]) for t in run) == int(row[key])


def test_prey_phase_portraits_use_heldout_seed(tmp_path):
    pytest.importorskip("matplotlib")
    pytest.importorskip("scipy")
    from game_of_inference.prey_study import run_study
    run_study(Config(seed=401), 2, 40, tmp_path)
    report = json.loads((tmp_path / "fits.json").read_text())
    assert report["training_seeds"] == [401] and report["holdout_seed"] == 402
    assert set(report["models"]) == {"fixed", "bayesian", "active"}
    assert (tmp_path / "phase_portraits.png").stat().st_size > 0


def test_default_command_opens_focused_viewer(monkeypatch):
    pytest.importorskip("pygame")
    from game_of_inference import viewer
    from game_of_inference.__main__ import main
    from game_of_inference.prey_signals import CUE_RESULTS
    from pathlib import Path

    calls = []
    monkeypatch.setattr(viewer, "launch", lambda config, **options: calls.append((config, options)))
    main([])
    config, options = calls.pop()
    assert config.seed == 501
    assert options == dict(comparison_directory=Path(CUE_RESULTS))


def test_live_signals_comparison_draws_reactions_and_resets(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pygame = pytest.importorskip("pygame")
    from game_of_inference.viewer import Viewer
    pygame.display.init()
    pygame.font.init()
    try:
        viewer = Viewer(Config())
        viewer.draw()
        for _ in range(8):
            viewer.step()
        assert [w.signals.cue.value for w in viewer.worlds] == ["fixed", "bayesian", "active"]
        assert viewer.worlds[0].signals.counts.changed_moves > 0
        viewer.draw()
        viewer.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_r))
        assert all(not w.signals.trails and w.tick == 0 for w in viewer.worlds)
    finally:
        pygame.quit()
