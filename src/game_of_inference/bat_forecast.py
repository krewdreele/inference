"""Conditional forecasts of acoustic interference from paired call timestamps."""

import csv
import gzip
import json
from pathlib import Path

import numpy as np

from .bat_fit import AGE_CAP, AGE_EDGES, ages_before, fit_hazard, masked_calls
from .bat_study import interval, write_rows
from .bats import DT_MS, LABELS, POLICIES


HORIZON = 10  # 100 ms


def independent_outcomes(p_a, p_b):
    """Transition probabilities ordered as neither, A only, B only, both."""
    return np.stack(((1-p_a)*(1-p_b), p_a*(1-p_b), (1-p_a)*p_b, p_a*p_b), axis=-1)


def fit_transitions(sessions):
    own, coupled = fit_hazard(sessions)
    ages = np.arange(AGE_CAP + 1)
    own_a, own_b = np.meshgrid(own, own, indexing="ij")
    independent = independent_outcomes(own_a, own_b)
    paired_rates = coupled[:, np.searchsorted(AGE_EDGES, ages)]
    prior = independent_outcomes(paired_rates, paired_rates.T)

    counts = np.zeros_like(prior)
    for calls in sessions:
        a, b = ages_before(calls).T
        outcome = calls[:, 0] + 2 * calls[:, 1]
        np.add.at(counts, (a, b, outcome), 1)
    # Exchanging bat identities also exchanges the two single-caller outcomes.
    # Average rather than double-count a recording when pooling the two orderings.
    counts = (counts + counts.transpose(1, 0, 2)[:, :, [0, 2, 1, 3]]) / 2
    joint = (counts + 8 * prior) / (counts.sum(axis=2, keepdims=True) + 8)
    return joint, independent


def risk_table(transitions, horizon=HORIZON):
    """Exact probability of any masking in the next horizon ticks, by current ages."""
    ages = np.arange(AGE_CAP + 1)
    later = np.minimum(ages + 1, AGE_CAP)
    quiet, a_only, b_only, _ = transitions.transpose(2, 0, 1)
    safe = np.ones_like(quiet)
    for _ in range(horizon):
        # Both calling masks immediately. A solo call is safe only when the
        # other bat did not call on the tick immediately before this one.
        safe = (quiet * safe[np.ix_(later, later)]
                + a_only * (ages[None, :] != 1) * safe[1, later][None, :]
                + b_only * (ages[:, None] != 1) * safe[later, 1][:, None])
    return np.clip(1 - safe, 0, 1)


def observed_windows(calls):
    # Allow 100 ms of observed history, then evaluate disjoint, complete windows.
    starts = np.arange(HORIZON, len(calls) - HORIZON + 1, HORIZON)
    mask = masked_calls(calls).any(axis=1)
    events = mask[starts[:, None] + np.arange(HORIZON)].any(axis=1)
    return starts, events


def read_recordings(directory):
    with (directory / "fits.json").open(encoding="utf-8") as handle:
        meta = json.load(handle)
    train, test = meta["train_seeds"], meta["test_seeds"]
    if not train or not test or set(train) & set(test):
        raise ValueError("training and held-out session lists must be nonempty and disjoint")
    if meta["tick_ms"] != DT_MS or meta["steps"] < 2 * HORIZON:
        raise ValueError("interference forecasts require 10 ms ticks and at least 200 ms of recording")
    sessions = {p: {s: np.zeros((meta["steps"], 2), bool) for s in train + test} for p in POLICIES}
    with gzip.open(directory / "calls.csv.gz", "rt", newline="") as handle:
        for row in csv.DictReader(handle):
            p, s = row["policy"], int(row["seed"])
            t, b = int(row["tick"]), int(row["bat"])
            if p not in sessions or s not in sessions[p] or not 0 <= t < meta["steps"] or b not in (0, 1):
                raise ValueError(f"call outside the recording manifest: {row}")
            if sessions[p][s][t, b]:
                raise ValueError(f"duplicate call timestamp: {row}")
            sessions[p][s][t, b] = True
    return sessions, train, test


def run_forecast(directory):
    from matplotlib.figure import Figure

    directory = Path(directory)
    sessions, train, test = read_recordings(directory)
    results = dict(train_seeds=train, test_seeds=test, tick_ms=DT_MS, horizon_ticks=HORIZON, policies={})
    fig = Figure(figsize=(9, 6.6), layout="constrained")
    example, calibration = fig.subplots(2, 1)
    calibration.plot([0, 1], [0, 1], "--", color="0.7", linewidth=1)
    rows, models = [], {}
    for policy in POLICIES:
        training = [sessions[policy][seed] for seed in train]
        joint, independent = fit_transitions(training)
        models[policy] = joint
        pair_risk, own_risk = risk_table(joint), risk_table(independent)
        base = float(np.concatenate([observed_windows(calls)[1] for calls in training]).mean())
        errors, all_probs, all_events = [], [], []
        for seed in test:
            calls = sessions[policy][seed]
            starts, events = observed_windows(calls)
            a, b = ages_before(calls)[starts].T
            paired, separate = pair_risk[a, b], own_risk[a, b]
            errors.append([np.mean((prob - events) ** 2) for prob in (base, separate, paired)])
            all_probs.extend(paired)
            all_events.extend(events)
            for tick, event, own, pair in zip(starts, events, separate, paired):
                rows.append(dict(seed=seed, policy=policy, start_ms=int(tick)*DT_MS,
                                 masked_within_100ms=int(event), training_rate=base,
                                 own_history=own, joint_history=pair))
            if policy == "active" and seed == test[0]:
                limit = min(30, len(starts))
                times = starts[:limit] * DT_MS / 1000
                edges = np.append(times, times[-1] + HORIZON * DT_MS / 1000)
                example.stairs(paired[:limit], edges, baseline=None, color="#147b75",
                               label="Forecast probability")
                example.axhline(base, color="0.5", linestyle=":", label="Training event rate")
                example.plot(times[events[:limit]], np.full(events[:limit].sum(), 1.03), "|",
                             color="#ad541d", markersize=10, label="Masking observed")
        scores = np.asarray(errors)
        rate, own, pair = scores.mean(axis=0)
        probs, events = np.asarray(all_probs), np.asarray(all_events)
        # Equal-width bins, with exact probability 1 included in the highest bin.
        bins = np.minimum((probs * 10).astype(int), 9)
        calibration_rows = []
        for bucket in np.unique(bins):
            chosen = bins == bucket
            calibration_rows.append(dict(windows=int(chosen.sum()), predicted=float(probs[chosen].mean()),
                                         observed=float(events[chosen].mean())))
        calibration.scatter([r["predicted"] for r in calibration_rows],
                            [r["observed"] for r in calibration_rows],
                            s=[10 + 150 * np.sqrt(r["windows"]/len(events)) for r in calibration_rows],
                            alpha=.78, label=LABELS[policy])
        results["policies"][policy] = dict(windows=len(events), observed_rate=float(events.mean()),
                                            mean_prediction=float(probs.mean()), training_rate=base,
                                            rate_brier=rate, own_brier=own, joint_brier=pair,
                                            gain_over_rate=interval(scores[:, 0] - scores[:, 2]),
                                            gain_over_own=interval(scores[:, 1] - scores[:, 2]),
                                            calibration=calibration_rows)
    example.set(title=f"Active-inference pair, held-out session {test[0]}", xlabel="Forecast start (s)",
                ylabel="Probability in next 100 ms", ylim=(-.02, 1.1))
    example.legend(frameon=False, fontsize=8, ncol=3, loc="lower right")
    calibration.set(title="Held-out calibration (larger points represent more windows)", xlabel="Mean forecast probability",
                    ylabel="Fraction of windows with masking", xlim=(-.02, 1.02), ylim=(-.02, 1.02))
    calibration.legend(frameon=False)
    with gzip.open(directory / "interference_windows.csv.gz", "wt", newline="") as handle:
        write_rows(handle, rows)
    np.savez_compressed(directory / "interference_model.npz", **models)
    (directory / "interference_scores.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    fig.savefig(directory / "interference_forecast.png", dpi=150)
    return results
