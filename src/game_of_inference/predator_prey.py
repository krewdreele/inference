"""Shared spatial ecology. One tick is one simultaneous movement decision."""

from dataclasses import dataclass

import numpy as np

from .controllers import Grid
from .prey_signals import PreyCue, PreySignals


@dataclass(frozen=True)
class Config:
    seed: int = 42
    size: int = 16
    prey: int = 48
    predators: int = 8

    def __post_init__(self):
        if type(self.size) is not int or self.size < 7:
            raise ValueError("size must be an integer of at least 7 for distinct sightlines")
        for name in ("seed", "prey", "predators"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.prey + self.predators > self.size ** 2:
            raise ValueError("starting populations exceed the number of sites")


REGROWTH = 9
PLANT_MEAL = 6
PREY_MEAL = 9
DIGESTION = 6


@dataclass(frozen=True)
class Sample:
    tick: int
    prey: int
    predators: int
    captures: int = 0
    prey_births: int = 0
    predator_births: int = 0
    prey_starved: int = 0
    predators_starved: int = 0


class Simulation:
    def __init__(self, config=Config(), cue=PreyCue.ACTIVE):
        self.config = config
        self.signals = PreySignals(cue)
        self.grid = Grid(config.size)
        self.tick = 0
        rng = np.random.default_rng(config.seed)
        area = config.size ** 2
        count = config.prey + config.predators
        self.positions = rng.choice(area, count, replace=False)
        self.predator = np.arange(count) >= config.prey
        self.identities = np.arange(count)
        self.next_identity = count
        self.energy = rng.integers(8, 16, count) + 6 * self.predator
        self.hunt_ready = np.zeros(count, dtype=int)
        self.grass_ready = rng.integers(-REGROWTH, REGROWTH, area)
        self.predator_density = (config.predators + 1) / (area + 2)
        self.beliefs = np.full((config.prey, area), self.predator_density)
        self.sample = Sample(0, config.prey, config.predators)

    def step(self):
        """Sense and choose together, then settle hunts, grazing, starvation and births."""
        ripe = self.grass_ready <= self.tick
        self.positions, self.beliefs = self.signals.choose(self, ripe)
        ready = self.predator & (self.hunt_ready <= self.tick + 1)
        grazed = np.zeros(len(self.positions), bool)
        self.tick += 1
        self.energy -= 1
        captured = np.zeros(len(self.positions), dtype=bool)
        prey_by_site = {}
        # Rotate priority for collisions, which can otherwise privilege founders.
        priority = np.roll(np.arange(len(self.positions)), -self.tick)
        for index in priority[~self.predator[priority]]:
            prey_by_site.setdefault(self.positions[index], []).append(index)
        for hunter in priority[self.predator[priority]]:
            if self.hunt_ready[hunter] <= self.tick:
                for site in self.grid.near[self.positions[hunter]]:
                    prey = prey_by_site.get(site)
                    if prey:
                        captured[prey.pop()] = True
                        self.energy[hunter] += PREY_MEAL
                        self.hunt_ready[hunter] = self.tick + DIGESTION
                        break
        for site, survivors in prey_by_site.items():
            if survivors and ripe[site]:
                grazed[survivors[0]] = True
                self.energy[survivors[0]] += PLANT_MEAL
                self.grass_ready[site] = self.tick + REGROWTH - 1

        starved = (self.energy <= 0) & ~captured
        survive = ~(captured | starved)
        self.signals.settle(self, ready, captured, grazed)
        self.signals.remove_dead(self.identities[~survive])
        breed = survive & (self.energy >= np.where(self.predator, 36, 24))
        prey_births = int(np.count_nonzero(breed & ~self.predator))
        predator_births = int(np.count_nonzero(breed & self.predator))
        self.sample = Sample(
            self.tick, int(np.count_nonzero(survive & ~self.predator)) + prey_births,
            int(np.count_nonzero(survive & self.predator)) + predator_births,
            int(captured.sum()), prey_births, predator_births,
            int(np.count_nonzero(starved & ~self.predator)),
            int(np.count_nonzero(starved & self.predator)),
        )
        child_energy = self.energy[breed] // 2
        self.energy[breed] -= child_energy
        self.energy = np.concatenate((self.energy[survive], child_energy))
        self.positions = np.concatenate((self.positions[survive], self.positions[breed]))
        newborn_beliefs = np.full((prey_births, self.grid.size ** 2), self.predator_density)
        self.beliefs = np.vstack((self.beliefs[survive[~self.predator]], newborn_beliefs))
        self.predator = np.concatenate((self.predator[survive], self.predator[breed]))
        births = len(child_energy)
        newborns = np.arange(self.next_identity, self.next_identity + births)
        self.next_identity += births
        self.identities = np.concatenate((self.identities[survive], newborns))
        self.hunt_ready = np.concatenate((self.hunt_ready[survive], self.hunt_ready[breed]))
        return self.sample
