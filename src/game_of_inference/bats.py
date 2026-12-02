"""Two perched bats sampling separate moving targets through a shared acoustic channel."""

from dataclasses import dataclass
from math import log, log1p

import numpy as np


DT_MS = 10
STEPS = 1200
POLICIES = ("fixed", "bayesian", "active")
LABELS = {"fixed": "Deterministic rule", "bayesian": "Bayesian planner", "active": "Active inference"}
FLIP = .035
ACCURACY = .9
EPISTEMIC_WEIGHT = .35
REFRACTORY = 4
PERIOD = 8


def entropy(p):
    if p <= 0 or p >= 1:
        return 0.
    return -p * log(p) - (1 - p) * log1p(-p)


def call_values(p, ticks_to_pass, reveal_pending):
    """Extra expected catch probability and information (nats) for one clear echo."""
    observation = (1 - ACCURACY) + (2 * ACCURACY - 1) * p
    information = entropy(observation) - entropy(ACCURACY)
    # For a symmetric binary sensor, MAP accuracy after sampling is max(prior accuracy, sensor accuracy).
    extra_accuracy = max(0., ACCURACY - max(p, 1 - p))
    gain = 0. if reveal_pending else extra_accuracy * (1 - 2 * FLIP) ** ticks_to_pass
    return gain, information


@dataclass
class Trial:
    side: np.ndarray
    echo: np.ndarray
    to_pass: np.ndarray
    pending: np.ndarray
    reveal: np.ndarray
    cost: np.ndarray
    phase: np.ndarray
    tie: np.ndarray
    recovery: np.ndarray

    @classmethod
    def make(cls, seed, steps):
        if steps < 1:
            raise ValueError("steps must be positive")
        rng = np.random.default_rng(seed)
        shape = (steps, 2)
        flips = rng.random(shape) < FLIP
        side = (rng.integers(2, size=2) + flips.cumsum(axis=0)) % 2
        echo = side ^ (rng.random(shape) >= ACCURACY)
        to_pass = np.empty(shape, int)
        pending = np.zeros(shape, bool)
        reveal = np.zeros(shape, bool)
        for bat in range(2):
            start = 0
            while start < steps:
                duration = int(rng.integers(20, 47))
                # Independent initial phases remove a shared start cue.
                if start == 0:
                    duration = int(rng.integers(5, duration + 1))
                end = min(steps, start + duration)
                remaining = duration - 1 - np.arange(end-start)
                to_pass[start:end, bat] = remaining
                if rng.random() < .5:
                    pending[start:end, bat] = remaining > 3
                    reveal[start:end, bat] = remaining == 3
                start = end
        return cls(side, echo, to_pass, pending, reveal, rng.uniform(.045, .085, shape),
                   rng.integers(PERIOD, size=2), rng.integers(2, size=shape),
                   rng.integers(REFRACTORY, REFRACTORY + 3, size=shape))


@dataclass
class Session:
    calls: np.ndarray
    masked: np.ndarray
    belief: np.ndarray
    caught: np.ndarray


def simulate(trial, policy, suppress_focal_probe=False, shared_channel=True):
    """Score call and wait before either bat hears the current tick's call."""
    if policy not in POLICIES:
        raise ValueError("unknown bat policy")
    shape = trial.side.shape
    calls = np.zeros(shape, bool)
    masked = np.zeros(shape, bool)
    caught = np.zeros(shape, bool)
    belief = np.empty(shape)
    p = [.5, .5]
    last = [-PERIOD, -PERIOD]
    ready = trial.phase.copy()
    rate = [1 / PERIOD, 1 / PERIOD]
    for t in range(shape[0]):
        for b in (0, 1):
            if policy != "fixed":
                p[b] = FLIP + (1 - 2 * FLIP) * p[b]
            if trial.reveal[t, b]:
                p[b] = float(trial.side[t, b])
            if policy == "fixed":
                calls[t, b] = t % PERIOD == trial.phase[b]
            elif t >= ready[b]:
                clear = 1.
                if shared_channel:
                    clear = 0. if t - last[1-b] == 1 else 1 - rate[1-b]
                gain, info = call_values(p[b], int(trial.to_pass[t, b]), trial.pending[t, b])
                epistemic = policy == "active" and not (suppress_focal_probe and b == 0 and trial.pending[t, b])
                value = gain + (EPISTEMIC_WEIGHT * info if epistemic else 0.)
                calls[t, b] = clear * value > trial.cost[t, b]
        for b in (0, 1):
            masked[t, b] = shared_channel and calls[t, b] and (calls[t, 1-b] or (t > 0 and calls[t-1, 1-b]))
            if calls[t, b] and not masked[t, b]:
                if policy == "fixed":
                    # Remember the last cue, with a perfect same-tick reveal taking precedence.
                    if not trial.reveal[t, b]:
                        p[b] = float(trial.echo[t, b])
                else:
                    likelihood = ACCURACY if trial.echo[t, b] else 1 - ACCURACY
                    p[b] = p[b] * likelihood / (p[b] * likelihood + (1 - p[b]) * (1 - likelihood))
            belief[t, b] = p[b]
            if trial.to_pass[t, b] == 0:
                tie_side = b if policy == "fixed" else trial.tie[t, b]
                aim = tie_side if p[b] == .5 else int(p[b] > .5)
                caught[t, b] = aim == trial.side[t, b]
            if calls[t, b]:
                last[b] = t
                ready[b] = t + trial.recovery[t, b]
            rate[b] = .95 * rate[b] + .05 * calls[t, b]
    return Session(calls, masked, belief, caught)
