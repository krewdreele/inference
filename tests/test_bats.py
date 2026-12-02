import csv
import gzip

import numpy as np

from game_of_inference.bats import ACCURACY, FLIP, Trial, call_values, entropy, simulate
from game_of_inference.bat_fit import AGE_CAP, acoustic_counts, ages_before, forecast, shifted_masking
from game_of_inference.bat_study import run_study


def test_value_of_echo_matches_enumerating_observations_and_future_target():
    for p in (.15, .5, .81, .99):
        w = ACCURACY*p + (1-ACCURACY)*(1-p)
        post = [ACCURACY*p/w, (1-ACCURACY)*p/(1-w)]
        probs = [w, 1-w]
        def aim_accuracy(belief):
            return .5 + abs(belief-.5)*(1-2*FLIP)**9
        gain, info = call_values(p, 9, False)
        np.testing.assert_allclose(gain, sum(q*aim_accuracy(b) for q,b in zip(probs,post))-aim_accuracy(p),
                                   atol=1e-14)
        np.testing.assert_allclose(info, entropy(p)-sum(q*entropy(b) for q,b in zip(probs,post)))
        assert call_values(p, 9, True) == (0., info)


def test_probes_and_acoustic_interference():
    trial = Trial.make(19, 900)
    bayes = simulate(trial, "bayesian")
    active = simulate(trial, "active")
    assert not bayes.calls[trial.pending].any()
    assert active.calls[trial.pending].any()
    muted = simulate(trial, "active", suppress_focal_probe=True)
    assert not muted.calls[:, 0][trial.pending[:, 0]].any()
    assert not (active.caught & (trial.to_pass != 0)).any()
    np.testing.assert_equal(active.belief[trial.reveal], trial.side[trial.reveal])
    trial.phase[:] = [2, 3]
    fixed = simulate(trial, "fixed")
    assert fixed.masked[3,1] and not fixed.masked[2,0]
    trial.phase[:] = 2
    fixed = simulate(trial, "fixed")
    np.testing.assert_equal(fixed.calls, fixed.masked)
    independent = simulate(trial, "fixed", shared_channel=False)
    np.testing.assert_equal(independent.calls, fixed.calls)
    assert not independent.masked.any()


def test_fixed_bats_aim_by_the_latest_observed_side():
    trial = Trial.make(120, 250)
    session = simulate(trial, "fixed")
    for b in (0, 1):
        last = None
        for t in range(len(trial.side)):
            if trial.reveal[t, b]:
                last = trial.side[t, b]
            elif session.calls[t, b] and not session.masked[t, b]:
                last = trial.echo[t, b]
            assert session.belief[t, b] == (.5 if last is None else last)
            if trial.to_pass[t, b] == 0:
                assert session.caught[t, b] == ((b if last is None else last) == trial.side[t, b])


def test_elapsed_call_history_and_shift_control_use_past_calls_only():
    rng = np.random.default_rng(3)
    calls = rng.random((83, 2)) < .18
    counts = acoustic_counts(calls)
    quiet = sum((~w.any(axis=0)).any() for w in (calls[j:j+20] for j in range(len(calls)-19)))
    assert counts["quiet_windows"] == quiet
    before = ages_before(calls)
    for t in range(1, len(calls)):
        np.testing.assert_equal(before[t], np.where(calls[t-1], 1, np.minimum(before[t-1]+1, AGE_CAP)))
    def circle(offset):
        shifted = np.column_stack((calls[:,0], np.roll(calls[:,1], offset)))
        busy = shifted | np.roll(shifted, 1, axis=0)
        return (shifted & busy[:, ::-1]).sum() / shifted.sum()
    np.testing.assert_allclose(shifted_masking(calls), (circle(0), np.mean([circle(i) for i in range(1,83)])))


def test_free_forecast_of_independent_callers():
    p = .12
    out = forecast(600, np.full(AGE_CAP+1, p), None, 33)
    np.testing.assert_allclose(out["overlaps_per_tick"], p*p, atol=.0015)
    np.testing.assert_allclose(out["masked_fraction"], 1-(1-p)**2, atol=.012)


def test_session_split_and_saved_timestamps(tmp_path):
    report = run_study(100, 3, 120, tmp_path)
    assert report['train_seeds'] == [100, 101] and report['test_seeds'] == [102]
    calls = np.zeros((120,2), bool)
    with gzip.open(tmp_path/'calls.csv.gz','rt') as f:
        for r in csv.DictReader(f):
            if r['seed'] == '102' and r['policy'] == 'active':
                calls[int(r['tick']),int(r['bat'])] = True
    trial = Trial.make(102, 120)
    session = simulate(trial, 'active')
    np.testing.assert_equal(calls, session.calls)
    with (tmp_path / 'per_seed.csv').open() as f:
        active = next(r for r in csv.DictReader(f) if r['seed'] == '102' and r['policy'] == 'active')
    np.testing.assert_allclose(float(active['tracking_brier']), np.mean((session.belief - trial.side)**2))
    counts = acoustic_counts(calls)
    assert report['fits']['active']['held_out']['masked_fraction'] == counts['masked']/counts['calls']
