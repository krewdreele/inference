"""Fit a two-population predator-prey ODE to matched simulator runs."""

from dataclasses import asdict, dataclass

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares, nnls

from .prey_signals import PreyCue


@dataclass(frozen=True)
class Study:
    ticks: np.ndarray
    runs: dict


@dataclass(frozen=True)
class Rates:
    r: float  # intrinsic prey growth per tick
    a: float  # prey crowding
    b: float  # predator effect on prey
    c: float  # prey effect on predators
    m: float  # predator mortality per tick

    def flow(self, x, y):
        return x * (self.r - self.a * x - self.b * y), y * (self.c * x - self.m)

    def trajectory(self, ticks, start):
        solution = solve_ivp(lambda _, state: self.flow(*state), (ticks[0], ticks[-1]),
                             start, t_eval=ticks, rtol=3e-7, atol=1e-9)
        if not solution.success:
            raise ValueError(f"ODE integration failed: {solution.message}")
        return solution.y.T

    def coexistence(self):
        if self.b == 0 or self.c == 0:
            return None
        x = self.m / self.c
        y = (self.r - self.a * x) / self.b
        if min(x, y) <= 0:
            return None
        jacobian = [[-self.a * x, -self.b * x], [self.c * y, 0.0]]
        eig = np.linalg.eigvals(jacobian)
        if self.a == 0:
            kind = "center"
        elif np.max(np.abs(eig.imag)) > 1e-10 * np.max(np.abs(eig)):
            kind = "stable spiral"
        else:
            kind = "stable node"
        return dict(prey=x, predators=y, stability=kind,
                    eigenvalues=[dict(real=z.real, imag=z.imag) for z in eig])


def fit_rates(ticks, training):
    """Minimize squared trajectory errors, scaling both species by their training means."""
    scale = training.mean(axis=(0, 1))
    if np.any(scale <= 0):
        raise ValueError("both species must be observed in the training data to estimate interactions")
    z = training / scale
    x, y = z.transpose(2, 0, 1)
    changes = np.diff(z, axis=1).reshape(-1, 2)

    def initial_rates(terms, change):
        # Integral matching gives a starting point for the trajectory optimizer.
        basis = np.stack(terms, axis=-1)
        design = 0.5 * (basis[:, 1:] + basis[:, :-1]) * np.diff(ticks)[None, :, None]
        design = design.reshape(-1, len(terms))
        if np.linalg.matrix_rank(design) < len(terms):
            raise ValueError("training trajectories lack enough variation to identify all ODE terms")
        return nnls(design, change)[0]

    initial = np.r_[initial_rates((x, -x*x, -x*y), changes[:, 0]),
                    initial_rates((x*y, -y), changes[:, 1])]
    target = z.mean(axis=0)

    def residual(params):
        # Shared starting counts give every replicate the same ODE prediction.
        # Fitting their mean has the same minimizer as pooling all residuals.
        return (Rates(*params).trajectory(ticks, target[0]) - target)[1:].ravel()

    optimum = least_squares(residual, initial, bounds=(0, np.inf), x_scale="jac")
    if not optimum.success:
        raise ValueError(f"ODE fit did not converge: {optimum.message}")
    r, a, b, c, m = np.where(optimum.active_mask == -1, 0, optimum.x)
    return Rates(r, a / scale[0], b / scale[1], c / scale[0], m)


def rmse(estimate, observed):
    # Tick zero is supplied to the solver and carries no predictive information.
    squared = ((observed - estimate)[..., 1:, :]) ** 2
    prey, predators = np.sqrt(squared.reshape(-1, 2).mean(axis=0))
    return dict(prey=prey, predators=predators)


@dataclass
class Comparison:
    model: PreyCue
    rates: Rates
    prediction: np.ndarray
    training: np.ndarray
    held_out: np.ndarray | None

    def summary(self):
        result = dict(coefficients=asdict(self.rates), coexistence=self.rates.coexistence(),
                      training_rmse=rmse(self.prediction, self.training))
        if self.held_out is not None:
            result["holdout_rmse"] = rmse(self.prediction, self.held_out)
            result["training_mean_holdout_rmse"] = rmse(self.training.mean(axis=0), self.held_out)
        return result


def compare(study, holdout=None):
    seeds = sorted(next(iter(study.runs.values())))
    if holdout is None and len(seeds) > 1:
        holdout = seeds[-1]
    if holdout is not None and (holdout not in seeds or len(seeds) == 1):
        raise ValueError("the holdout seed must be present and leave at least one training seed")
    train_seeds = [s for s in seeds if s != holdout]
    fits = []
    for model, by_seed in study.runs.items():
        training = np.stack([by_seed[s] for s in train_seeds])
        try:
            rates = fit_rates(study.ticks, training)
            prediction = rates.trajectory(study.ticks, training[0, 0])
        except ValueError as exc:
            raise ValueError(f"{model.value}: {exc}") from exc
        fits.append(Comparison(model, rates, prediction, training, by_seed.get(holdout)))
    return fits, train_seeds, holdout
