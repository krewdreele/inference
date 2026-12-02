"""Decentralized nest selection. One tick is one scouting trip or hive action."""
from dataclasses import dataclass

import numpy as np


SITES = ("A", "B", "C")
QUALITY = np.array([.50, .70, .95])
ACCESS = np.array([.86, .12, .02])
PRIOR, PRIOR_VAR, NOISE = .55, .09, .04
RETENTION = .98
QUORUM = .55
POLICIES = ("local", "bayesian", "active", "voi")
SEARCH, INSPECT, LISTEN, DANCE, COMMIT, ABANDON, REST = 0, 1, 4, 5, 6, 9, 10
ACTIONS = ("explore", "inspect_A", "inspect_B", "inspect_C", "listen", "dance",
           "commit_A", "commit_B", "commit_C", "abandon", "rest")


@dataclass
class Trial:
    # Site arrays include the prior state at tick zero.
    commitment: np.ndarray
    uncertainty: np.ndarray
    belief_error: np.ndarray
    pooled_error: np.ndarray
    visits: np.ndarray
    discoveries: np.ndarray
    reports: np.ndarray
    actions: np.ndarray
    trips: np.ndarray
    roles: np.ndarray
    awareness: np.ndarray
    mean_quality: np.ndarray
    disagreement: np.ndarray


def quorum_outcome(commitment, quality):
    """First crossing in the supplied segment, numbered from one."""
    times, sites = np.nonzero(commitment >= QUORUM)
    if times.size:
        site = sites[0]
        return int(times[0] + 1), SITES[site], float(quality[site]), site == quality.argmax()
    return None, None, None, None


def sample_value(mean, variance, alternative, precision):
    """One-reading expected increase in the best posterior-mean payoff."""
    from scipy.special import ndtr

    spread = variance / np.sqrt(variance + 1 / precision)
    gap = np.abs(mean - alternative)
    z = gap / spread
    return np.maximum(0., spread * np.exp(-.5 * z**2) / np.sqrt(2 * np.pi) - gap * ndtr(-z))


def fresh_reports(sites, timestamps, previous):
    """A source broadcasts only its latest firsthand reading for each site."""
    return (sites >= 0) & (timestamps > previous)


def validate(seed, policy, bees, steps, strength, change_tick):
    if policy not in POLICIES or bees < 2 or steps < 1 or seed < 0:
        raise ValueError("choose a known policy, nonnegative seed, at least two bees and one tick")
    if not np.isfinite(strength) or strength < 0:
        raise ValueError("epistemic strength must be finite and nonnegative")
    if change_tick is not None and not 2 <= change_tick <= steps:
        raise ValueError("change tick must be between 2 and the last tick")


def simulate(seed, policy, bees=120, steps=90, strength=.45, change_tick=None, trip_budget=None,
             *, connectivity=1., flight_schedule=None, epistemic_until=None):
    """With a trip budget, solitary bees choose privately where to take the matched samples."""
    validate(seed, policy, bees, steps, strength, change_tick)
    if not 0 <= connectivity <= 1:
        raise ValueError("connectivity must be a probability")
    if epistemic_until is not None and not 0 <= epistemic_until <= steps:
        raise ValueError("epistemic cutoff must lie within the trial")
    if flight_schedule is not None and trip_budget is not None:
        raise ValueError("choose either the solitary trip budget or a shared flight schedule")
    schedule = trip_budget if flight_schedule is None else flight_schedule
    if schedule is not None and (schedule.shape != (steps, bees) or schedule.dtype != bool):
        raise ValueError("expected a boolean trip budget for each tick and bee")

    rng = np.random.default_rng(seed)
    links = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1,)))
    ids = np.arange(bees)
    precision = np.full((bees, 3), 1 / PRIOR_VAR)
    weighted = PRIOR * precision
    mean = np.full((bees, 3), PRIOR)
    known = np.zeros_like(mean, dtype=bool)
    own_tick = np.zeros_like(mean, dtype=int)
    own_value = mean.copy()
    heard = np.zeros((bees, bees, 3), dtype=int)
    pledged = np.full(bees, -1)
    dancing = np.full(bees, -1)
    trip_log = np.zeros((steps, bees), dtype=bool)
    roles = np.zeros((bees, len(ACTIONS)), dtype=int)
    commitment = np.zeros((steps + 1, 3))
    uncertainty = np.full_like(commitment, PRIOR_VAR)
    awareness = np.zeros_like(commitment)
    mean_quality = np.full_like(commitment, PRIOR)
    disagreement = np.zeros_like(commitment)
    error = np.empty(steps + 1)
    pooled = np.empty_like(error)
    error[0] = pooled[0] = np.sqrt(np.mean((PRIOR - QUALITY)**2))
    visits, discoveries, reports = np.zeros((3, steps, 3), dtype=int)
    actions = np.zeros((steps, len(ACTIONS)), dtype=int)

    for t in range(steps):
        tick = t + 1
        quality = QUALITY[::-1] if change_tick is not None and tick >= change_tick else QUALITY
        # Draw the same search outcomes, potential readings, contacts and choice noise
        # for a given bee and tick, regardless of the actions in previous ticks.
        found = rng.choice(3, size=bees, p=ACCESS)
        noise = rng.normal(0., np.sqrt(NOISE), (bees, 3))
        peers = (ids[:, None] + rng.integers(1, bees, (bees, 6))) % bees
        gumbel = rng.gumbel(size=roles.shape)
        precision = 1 / PRIOR_VAR + RETENTION * (precision - 1 / PRIOR_VAR)
        weighted = PRIOR / PRIOR_VAR + RETENTION * (weighted - PRIOR / PRIOR_VAR)
        if policy != "local":
            mean = weighted / precision
        variance = 1 / precision
        # A dance advertises a location. Listening buys the reading itself.
        visible = dancing[peers] >= 0
        if connectivity < 1:
            visible &= links.random(peers.shape) < connectivity
        source = peers[ids, np.argmax(visible, axis=1)]
        offer = np.where(visible.any(axis=1), dancing[source], -1)
        offer_tick = own_tick[source, offer]
        fresh = fresh_reports(offer, offer_tick, heard[ids, source, offer])
        offer_precision = RETENTION ** (tick - offer_tick) / NOISE
        travel_bonus = np.zeros_like(mean)
        listen_bonus = np.zeros(bees)
        if policy == "active" and (epistemic_until is None or tick <= epistemic_until):
            travel_bonus = strength * .5 * np.log1p(variance / NOISE)
            listen_bonus = strength * .5 * np.log1p(variance[ids, offer] * offer_precision)
        elif policy == "voi":
            # Undiscovered alternatives are unavailable when choosing a nest.
            available = np.where(known, mean, PRIOR)
            other = np.maximum(PRIOR, np.maximum(np.roll(available, 1, 1), np.roll(available, 2, 1)))
            travel_bonus = sample_value(mean, variance, other, 1 / NOISE)
            listen_bonus = sample_value(mean[ids, offer], variance[ids, offer], other[ids, offer], offer_precision)

        # Scores are practical payoff minus cost, plus the policy's sampling bonus.
        scores = np.full(roles.shape, -np.inf)
        scores[:, REST] = 0.
        scores[:, SEARCH] = ((mean - PRIOR + travel_bonus) @ ACCESS) - .12
        scores[:, INSPECT:LISTEN] = np.where(known, mean - PRIOR - .12 + travel_bonus, -np.inf)
        scores[:, LISTEN] = np.where(fresh, mean[ids, offer] - PRIOR + .08 + listen_bonus, -np.inf)
        own_support = mean[ids, pledged] - PRIOR
        scores[:, DANCE] = np.where((pledged >= 0) & (own_tick[ids, pledged] > 0), own_support + .16, -np.inf)
        scores[:, COMMIT:ABANDON] = np.where(known & (pledged[:, None] < 0), mean - PRIOR + .12, -np.inf)
        alternatives = np.where(known & (np.arange(3) != pledged[:, None]), mean, PRIOR)
        scores[:, ABANDON] = np.where(pledged >= 0, alternatives.max(axis=1) - mean[ids, pledged] - .13, -np.inf)
        if policy == "local":
            # Random scouting, quality-dependent commitment and recruitment from the latest cue.
            scores[:, SEARCH] = .02
            scores[:, INSPECT:LISTEN] = np.where(known, -.12, -np.inf)
            scores[:, LISTEN] = np.where(fresh, .28, -np.inf)
        if trip_budget is not None:
            scores[:, [LISTEN, DANCE]] = -np.inf
        if schedule is not None:
            scores[schedule[t], LISTEN:] = -np.inf
            scores[~schedule[t], :LISTEN] = -np.inf
        choice = np.argmax(8 * scores + gumbel, axis=1)
        roles[ids, choice] += 1
        actions[t] = np.bincount(choice, minlength=len(ACTIONS))

        flying = choice < LISTEN
        trip_log[t] = flying
        readers = ids[flying]
        site = np.where(choice == SEARCH, found, choice - INSPECT)[flying]
        values = quality[site] + noise[readers, site]
        first = (choice[flying] == SEARCH) & ~known[readers, site]
        discoveries[t] = np.bincount(site[first], minlength=3)
        visits[t] = np.bincount(site, minlength=3)
        # Listeners read the previous tick's report before anyone replaces it.
        listeners = ids[choice == LISTEN]
        advertised = offer[listeners]
        senders = source[listeners]
        report = own_value[senders, advertised]
        weight = offer_precision[listeners]
        heard[listeners, senders, advertised] = offer_tick[listeners]
        reports[t] = np.bincount(advertised, minlength=3)
        for recipients, sites, readings, weights in ((readers, site, values, 1 / NOISE),
                                                    (listeners, advertised, report, weight)):
            known[recipients, sites] = True
            weighted[recipients, sites] += readings * weights
            precision[recipients, sites] += weights
            mean[recipients, sites] = readings if policy == "local" else (
                weighted[recipients, sites] / precision[recipients, sites])
        own_tick[readers, site] = tick
        own_value[readers, site] = values
        dancing = np.where(choice == DANCE, pledged, -1)
        joining = (choice >= COMMIT) & (choice < ABANDON)
        pledged[joining] = choice[joining] - COMMIT
        pledged[choice == ABANDON] = -1
        commitment[tick] = np.bincount(pledged + 1, minlength=4)[1:] / bees
        uncertainty[tick] = (1 / precision).mean(axis=0)
        error[tick] = np.sqrt(np.mean((mean - quality)**2))
        awareness[tick] = known.mean(axis=0)
        mean_quality[tick] = mean.mean(axis=0)
        disagreement[tick] = mean.var(axis=0)
        pooled[tick] = np.sqrt(np.mean((mean_quality[tick] - quality)**2))
    return Trial(commitment, uncertainty, error, pooled, visits, discoveries, reports, actions, trip_log, roles,
                 awareness, mean_quality, disagreement)
