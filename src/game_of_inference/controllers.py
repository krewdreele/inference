"""Local sensing and movement for active-inference prey and reactive predators."""

import numpy as np

from .topology import CARDINAL


class Grid:
    def __init__(self, size):
        self.size = size
        row, col = np.indices((size, size)).reshape(2, -1)

        def offset(dr, dc):
            return ((row + dr) % size) * size + (col + dc) % size

        self.near = np.column_stack([offset(0, 0), *(offset(*d) for d in CARDINAL)])
        self.rays = np.stack([
            np.column_stack([offset(2 * dr, 2 * dc), offset(3 * dr, 3 * dc)])
            for dr, dc in CARDINAL
        ], axis=1)


def condition_ray(priors, detected):
    """Marginals after observing whether either of two independent sites is occupied."""
    either = priors[..., 0] + (1 - priors[..., 0]) * priors[..., 1]
    positive = np.divide(priors, either[..., None], out=np.zeros_like(priors),
                         where=either[..., None] > 0)
    return np.where(detected[..., None], positive, 0.0)


def binary_entropy(p):
    # Clipping the argument of the logarithm preserves H(0) = H(1) = 0.
    tiny = np.finfo(float).tiny
    return -p * np.log(np.maximum(p, tiny)) - (1 - p) * np.log(np.maximum(1 - p, tiny))


def danger_in_reach(probabilities):
    """P(at least one predator in hunting reach), under the filter's site independence."""
    return 1 - np.prod(1 - probabilities, axis=-1)


def choose_moves(grid, positions, predator, identities, tick, ripe, prior, predator_density, policy="active"):
    count = len(positions)
    near, rays = grid.near[positions], grid.rays[positions]
    occupied = np.zeros((2, grid.size ** 2), dtype=bool)
    occupied[predator.astype(int), positions] = True
    opponents = (~predator).astype(int)[:, None]
    sightings = occupied[opponents, near]
    bearings = occupied[opponents[..., None], rays].any(axis=-1)
    encounter = sightings.astype(float)
    encounter[:, 1:] = np.maximum(encounter[:, 1:], 0.35 * bearings)
    prey = ~predator
    agents = np.arange(np.count_nonzero(prey))[:, None]
    local = near[prey]
    if policy == "fixed":
        # Staying is dangerous if a hunter is adjacent. A co-located hunter
        # threatens all five destinations. Other bearings warn against that direction.
        encounter[prey, 0] = sightings[prey].any(axis=1)
        encounter[prey] = np.maximum(encounter[prey], sightings[prey, :1])
        forecast = prior
    else:
        posterior = prior.copy()
        posterior[agents, local] = sightings[prey]
        ray_index = (agents[..., None], rays[prey])
        posterior[ray_index] = condition_ray(posterior[ray_index], bearings[prey])
        forecast = 0.50 * posterior
        for neighbor in grid.near[:, 1:].T:
            forecast += 0.125 * posterior[:, neighbor]
        forecast = 0.95 * forecast + 0.05 * predator_density
        future_sight = forecast[agents[..., None], grid.near[local]]
        encounter[prey] = danger_in_reach(future_sight)
    # Log preference differences for food, safety and catching prey (in nats).
    value = np.where(predator[:, None], 4.0 * encounter,
                     1.1 * ripe[near] - 4.0 * encounter)
    if policy == "active":
        # These five tiles are directly observed after moving. In the
        # independent-site model their summed entropy is the expected information gain.
        value[prey] += binary_entropy(future_sight).sum(axis=-1)

    # Rotate the preferred compass heading across individuals and over time.
    # A tie favours movement, so a creature without a cue patrols the board.
    heading = (identities + tick // 5) % 4
    order = np.column_stack((1 + (heading[:, None] + np.arange(4)) % 4, np.zeros(count, int)))
    best = np.argmax(np.take_along_axis(value, order, axis=1), axis=1)
    actions = order[np.arange(count), best]
    destination = near[np.arange(count), actions]
    return destination, forecast
