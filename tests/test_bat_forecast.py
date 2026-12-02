import csv
import gzip
import json

import numpy as np

from game_of_inference.bat_fit import AGE_CAP, ages_before
from game_of_inference.bat_forecast import (HORIZON, fit_transitions, observed_windows,
                                             risk_table, run_forecast)
from game_of_inference.bats import POLICIES


def test_joint_lookahead_matches_enumerating_call_sequences():
    rng = np.random.default_rng(88)
    transitions = rng.dirichlet([4, 1, 2, 1], size=(AGE_CAP+1, AGE_CAP+1))
    def event_probability(a, b, ticks):
        if not ticks:
            return 0.
        result = 0.
        for outcome, p in enumerate(transitions[a, b]):
            a_calls, b_calls = bool(outcome & 1), bool(outcome & 2)
            if (a_calls and (b_calls or b == 1)) or (b_calls and a == 1):
                result += p
            else:
                new_a = 1 if a_calls else min(a+1, AGE_CAP)
                new_b = 1 if b_calls else min(b+1, AGE_CAP)
                result += p * event_probability(new_a, new_b, ticks-1)
        return result

    for steps in (1, 3, 5):
        table = risk_table(transitions, steps)
        for a, b in ((1, 1), (1, 5), (3, 1), (3, 4), (AGE_CAP, AGE_CAP)):
            np.testing.assert_allclose(table[a, b], event_probability(a, b, steps))


def test_window_boundary_preceding_call_and_no_future_information():
    calls = np.zeros((3*HORIZON + 3, 2), bool)
    calls[HORIZON-1, 0] = True
    changed = calls.copy()
    changed[HORIZON, 1] = True
    starts, original = observed_windows(calls)
    _, intervened = observed_windows(changed)
    np.testing.assert_equal(starts, [HORIZON, 2*HORIZON])
    np.testing.assert_equal(original, [False, False])
    np.testing.assert_equal(intervened, [True, False])
    np.testing.assert_equal(ages_before(calls)[starts[0]], ages_before(changed)[starts[0]])


def test_refit_uses_saved_training_timestamps_and_is_invariant_to_bat_identity(tmp_path):
    n = 85
    meta = dict(train_seeds=[0, 1], test_seeds=[2], steps=n, tick_ms=10)
    (tmp_path / 'fits.json').write_text(json.dumps(meta))
    rng = np.random.default_rng(72)
    calls = rng.random((3, n, 2)) < .15

    def save_recordings():
        with gzip.open(tmp_path/'calls.csv.gz', 'wt', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(['seed','policy','tick','bat'])
            for policy in POLICIES:
                for seed, session in enumerate(calls):
                    writer.writerows((seed, policy, t, b) for t, b in zip(*np.nonzero(session)))

    joint, _ = fit_transitions(calls[:2])
    np.testing.assert_allclose(joint, fit_transitions(calls[:2, :, ::-1])[0])
    np.testing.assert_allclose(joint.sum(axis=-1), 1.)
    save_recordings()
    first = run_forecast(tmp_path)
    assert first['policies']['active']['windows'] == 7
    # Change every held-out label to zero. The fitted model and base rate must be identical.
    calls[2] = False
    save_recordings()
    second = run_forecast(tmp_path)
    assert second['policies']['active']['observed_rate'] == 0.
    assert second['policies']['active']['training_rate'] == first['policies']['active']['training_rate']
    with np.load(tmp_path/'interference_model.npz') as model:
        for policy in POLICIES:
            np.testing.assert_allclose(model[policy], joint)
    with gzip.open(tmp_path/'interference_windows.csv.gz', 'rt') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 21 and all(r['seed'] == '2' for r in rows)
