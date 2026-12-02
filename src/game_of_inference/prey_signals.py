"""Prey observing a neighbor's last step in the predator–prey ecology."""

from collections import deque
from dataclasses import dataclass, fields
from enum import Enum

import numpy as np

from .controllers import choose_moves


class PreyCue(str, Enum):
    COPY = "fixed"
    BAYESIAN = "bayesian"
    ACTIVE = "active"
    MOTION = ACTIVE

    @classmethod
    def _missing_(cls, value):
        return {"copy": cls.COPY, "motion": cls.ACTIVE}.get(value)


MOVEMENT_CUES = tuple(PreyCue)
CUE_RESULTS = "results/prey-study"
CUE_LABELS = {PreyCue.COPY: "Deterministic reflex", PreyCue.BAYESIAN: "Bayesian planner",
              PreyCue.ACTIVE: "Active inference"}
OPPOSITE = np.array([0, 2, 1, 4, 3])  # stay, north, south, east, west


def separation(a, b, size):
    row = abs(a // size - b // size)
    col = abs(a % size - b % size)
    return np.minimum(row, size - row) + np.minimum(col, size - col)


def movement_posterior(prior, grass_gain):
    """Bayes update for a predator behind the mover, given one named direction."""
    odds = np.exp(1.5 * grass_gain) / 3
    ordinary = odds / (1 + odds)
    escape_odds = odds * np.exp(2.5)
    escape = escape_odds / (1 + escape_odds)
    return prior * escape / (prior * escape + (1 - prior) * ordinary)


@dataclass
class LastMoves:
    ids: np.ndarray
    starts: np.ndarray
    actions: np.ndarray
    ripe: np.ndarray
    seen: np.ndarray
    roots: np.ndarray   # Site of the direct witness at the beginning of a response chain.

    def interpret(self, grid, prior, observers, movers):
        """Update each observer's belief at the tile directly behind its chosen mover."""
        starts = self.starts[movers]
        headings = self.actions[movers]
        behind = grid.near[starts, OPPOSITE[headings]]
        ends = grid.near[starts, headings]
        gain = self.ripe[ends].astype(int) - self.ripe[starts]
        updated = prior.copy()
        updated[observers, behind] = movement_posterior(prior[observers, behind], gain)
        return updated


def witnessed_moves(grid, last, slots, sites, direct):
    """Observe both endpoints of a living peer's step, using a three-tile local view."""
    observer = np.empty(0, dtype=int)
    sender = np.empty(0, dtype=int)
    # Surviving IDs stay sorted; all newborn IDs exceed every previous ID.
    original = np.flatnonzero(slots < len(last.ids))
    if len(original) > 1:
        old = last.starts[slots[original]]
        now = sites[original]
        proximity = separation(now[:, None], now, grid.size)
        # The observer could see the old grass at both endpoints before the move
        # and can still identify the mover at the new endpoint on this tick.
        visible = ((separation(old[:, None], old, grid.size) <= 3)
                   & (separation(old[:, None], now, grid.size) <= 3) & (proximity <= 3))
        visible &= (last.actions[slots[original]] != 0)[None, :]
        np.fill_diagonal(visible, False)
        rows = np.flatnonzero(visible.any(axis=1) & ~direct[original])
        observer = original[rows]
        # Equal distances favor the lower identity across all treatments.
        sender = original[np.argmin(np.where(visible[rows], proximity[rows], 4), axis=1)]
    return observer, sender


@dataclass
class Counts:
    prey_ticks: int = 0
    captures: int = 0
    meals: int = 0
    changed_moves: int = 0
    before_cue_threats: int = 0
    before_cue_escapes: int = 0
    escapes_gained: int = 0
    escapes_lost: int = 0
    missed_safe_meals: int = 0
    first_escapers: int = 0
    later_sightings: int = 0
    lead_ticks: int = 0

    def add(self, other):
        for field in fields(self):
            setattr(self, field.name, getattr(self, field.name) + getattr(other, field.name))


class PreySignals:
    def __init__(self, cue):
        self.cue = PreyCue(cue)
        self.last = None
        self.counts = Counts()
        self.pending = {}
        self.trails = deque(maxlen=3)

    def choose(self, world, ripe):
        grid = world.grid
        prey = ~world.predator
        sites, ids = world.positions[prey], world.identities[prey]
        near = grid.near[sites]
        occupied = np.zeros(grid.size ** 2, bool)
        occupied[world.positions[world.predator]] = True
        direct = occupied[near].any(axis=1) | occupied[grid.rays[sites]].any(axis=(1, 2))

        def plan(prior):
            return choose_moves(grid, world.positions, world.predator, world.identities, world.tick,
                                ripe, prior, world.predator_density, self.cue.value)

        destination, forecast = plan(world.beliefs)
        self.private = destination[prey].copy()  # Withhold only this tick's social evidence.
        roots = np.where(direct, sites, -1)
        seen = direct.copy()
        edges = []
        if self.last is not None:
            slots = np.searchsorted(self.last.ids, ids)
            old = slots < len(self.last.ids)
            seen[old] |= self.last.seen[slots[old]]
            rows, senders = witnessed_moves(grid, self.last, slots, sites, direct)
            previous = slots[senders]
            action = self.last.actions[previous]
            if self.cue == PreyCue.COPY:
                destination[np.flatnonzero(prey)[rows]] = near[rows, action]
            elif rows.size:
                prior = self.last.interpret(grid, world.beliefs, rows, previous)
                destination, forecast = plan(prior)
            reacted = destination[prey][rows] != self.private[rows]
            rows, senders = rows[reacted], senders[reacted]
            roots[rows] = self.last.roots[slots[senders]]
            edges = list(zip(roots[rows], sites[senders], sites[rows], destination[prey][rows]))
        actions = (near == destination[prey, None]).argmax(axis=1)
        self.last = LastMoves(ids, sites, actions, ripe, seen, roots)
        self.direct = direct
        self.trails.append(edges)
        return destination, forecast

    def settle(self, world, ready, captured, grazed):
        """Score realized actions against the same other animals' moves and hunt readiness."""
        prey = ~world.predator
        dest = world.positions[prey]
        last = self.last
        reach = np.zeros(world.grid.size ** 2, bool)
        reach[world.grid.near[world.positions[ready]]] = True
        threatened = ~last.seen & reach[last.starts]
        escaped = threatened & ~reach[dest]
        changed = dest != self.private
        # Unclaimed ripe grass guarantees a meal under the private action even with grazing competition.
        claimed = np.zeros_like(reach)
        claimed[world.positions[grazed]] = True
        safe = ~(reach[last.starts] | reach[self.private] | reach[dest])
        missed = changed & ~self.direct & safe & last.ripe[self.private] & ~claimed[self.private] & ~grazed[prey]
        starts = 0
        for identity in last.ids[escaped]:
            if identity not in self.pending:
                self.pending[identity] = world.tick
                starts += 1
        leads = [world.tick - self.pending.pop(i) for i in last.ids[self.direct] if i in self.pending]
        self.tick_counts = Counts(
            prey_ticks=len(dest), captures=int(captured.sum()), meals=int(grazed.sum()),
            changed_moves=int(changed.sum()), missed_safe_meals=int(missed.sum()),
            before_cue_threats=int(threatened.sum()), before_cue_escapes=int(escaped.sum()),
            escapes_gained=int((escaped & reach[self.private]).sum()),
            escapes_lost=int((threatened & reach[dest] & ~reach[self.private]).sum()),
            first_escapers=starts, later_sightings=len(leads), lead_ticks=sum(leads),
        )
        self.counts.add(self.tick_counts)

    def remove_dead(self, identities):
        for identity in identities:
            self.pending.pop(identity, None)
