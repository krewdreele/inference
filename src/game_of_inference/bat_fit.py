"""A discrete-time call hazard fitted from paired timestamp trains alone."""

import numpy as np


AGE_CAP = 24
AGE_EDGES = (1, 4, 8)
QUIET_TICKS = 20


def ages_before(calls):
    time = np.arange(len(calls))[:, None]
    last = np.maximum.accumulate(np.where(calls, time, -AGE_CAP), axis=0)
    return np.minimum(time - np.vstack((np.full((1, 2), -AGE_CAP), last[:-1])), AGE_CAP)


def fit_hazard(sessions):
    count = np.zeros((AGE_CAP + 1, 4))
    hits = np.zeros_like(count)
    for calls in sessions:
        own = ages_before(calls)
        other = np.searchsorted(AGE_EDGES, own[:, ::-1])
        np.add.at(count, (own, other), 1)
        np.add.at(hits, (own, other), calls)
    # Sparse history cells shrink toward the rate for the bat's own call age.
    own_only = (hits.sum(axis=1) + .5) / (count.sum(axis=1) + 1.)
    coupled = (hits + 8 * own_only[:, None]) / (count + 8)
    return own_only, coupled


def log_loss(calls, own_only, coupled):
    age = ages_before(calls)
    probabilities = (own_only[age], coupled[age, np.searchsorted(AGE_EDGES, age[:, ::-1])])
    return [float(-np.where(calls, np.log(p), np.log1p(-p)).mean()) for p in probabilities]


def masked_calls(calls):
    prior = np.vstack((np.zeros((1, 2), bool), calls[:-1]))
    return calls & (calls | prior)[:, ::-1]


def acoustic_counts(calls):
    masked = masked_calls(calls)
    after = np.where(calls, 0, ages_before(calls))
    # Exclude partial windows at the start of the recording.
    silence = (after[QUIET_TICKS-1:].max(axis=1) >= QUIET_TICKS).sum()
    return dict(calls=int(calls.sum()), masked=int(masked.sum()), overlaps=int(calls.all(axis=1).sum()),
                quiet_windows=int(silence), windows=len(calls)-QUIET_TICKS+1)


def shifted_masking(calls):
    """Mean fraction masked across every nonzero rotation of bat B's circular train."""
    calls_per_bat = calls.sum(axis=0)
    if not calls_per_bat.sum():
        return 0., 0.
    occupied = calls | np.roll(calls, 1, axis=0)
    aligned = (calls & occupied[:, ::-1]).sum()
    # Summing correlations over rotations equals the product of the train totals.
    all_offsets = calls_per_bat @ occupied.sum(axis=0)[::-1]
    null = (all_offsets - aligned) / (len(calls) - 1)
    return float(aligned / calls_per_bat.sum()), float(null / calls_per_bat.sum())


def forecast(steps, own_only, coupled, seed, replicates=128):
    """Free-running paired call histories, with fresh random draws for each repeat."""
    rng = np.random.default_rng(seed)
    age = np.full((replicates, 2), AGE_CAP)
    total = masked = overlaps = quiet = 0
    for t in range(steps):
        p = (own_only[age] if coupled is None else
             coupled[age, np.searchsorted(AGE_EDGES, age[:, ::-1])])
        calls = rng.random(age.shape) < p
        masked += (calls & (calls | (age == 1))[:, ::-1]).sum()
        overlaps += calls.all(axis=1).sum()
        total += calls.sum()
        if t >= QUIET_TICKS - 1:
            quiet += ((~calls) & (age >= QUIET_TICKS)).any(axis=1).sum()
        age = np.where(calls, 1, np.minimum(age + 1, AGE_CAP))
    return dict(masked_fraction=float(masked / max(1, total)),
                overlaps_per_tick=float(overlaps / (replicates * steps)),
                quiet_fraction=float(quiet / (replicates * (steps-QUIET_TICKS+1))))
