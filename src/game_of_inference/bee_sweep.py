"""Paired factorial experiment on information seeking and dance reception."""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from .bee_study import summarize
from .bees import PRIOR_VAR, QUALITY, SITES, simulate, validate


BUDGETS = ("free", "fixed")
STATES = ("commitment", "awareness", "mean_quality", "uncertainty", "disagreement")
STRENGTHS = (0., .45, .9, 1.2, 1.5)
CONNECTIVITY = (0., .25, .5, .75, 1.)


def flight_schedule(seed, steps, bees, fraction):
    """Exactly the same number of trips every tick, allocated without reference to beliefs."""
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(2,)))
    order = rng.random((steps, bees)).argsort(axis=1)
    schedule = np.zeros((steps, bees), dtype=bool)
    np.put_along_axis(schedule, order[:, :round(fraction * bees)], True, axis=1)
    return schedule


def save_table(path, rows):
    with path.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def simulate_grid(seeds, steps, bees, strengths, probabilities, fraction, deadlines, directory):
    conditions = [(policy, weight, p) for policy in ("active", "local", "voi")
                  for weight in (strengths if policy == "active" else [0.]) for p in probabilities]
    shape = (len(BUDGETS), len(conditions), len(seeds), steps + 1, len(STATES), len(SITES))
    states = np.empty(shape, dtype=np.float32)
    outcomes = []
    continuation = []
    cutoff = min(10, steps)
    for i, seed in enumerate(seeds):
        schedule = flight_schedule(seed, steps, bees, fraction)
        for j, (policy, weight, p) in enumerate(conditions):
            for b, budget in enumerate(BUDGETS):
                trial = simulate(seed, policy, bees, steps, weight, connectivity=p,
                                 flight_schedule=schedule if budget == "fixed" else None)
                states[b, j, i] = np.stack([getattr(trial, name) for name in STATES], axis=1)
                if policy == "active" and weight == max(strengths) and p == max(probabilities):
                    early = simulate(seed, policy, bees, steps, weight, connectivity=p, epistemic_until=cutoff,
                                     flight_schedule=schedule if budget == "fixed" else None)
                    for name, arm in (("continuous", trial), ("early_only", early)):
                        stats = summarize(arm, 0, steps, QUALITY, False)
                        continuation.append(dict(seed=seed, budget=budget, policy=name, cutoff=cutoff,
                                                 strength=weight, connectivity=p, deadline=steps,
                                                 selected_site=stats["selected_site"], best=int(stats["correct"] or 0),
                                                 quorum_tick=stats["quorum_tick"], energy=stats["energy"],
                                                 belief_rmse=stats["belief_rmse"]))
                for deadline in deadlines:
                    stats = summarize(trial, 0, deadline, QUALITY, False)
                    best = int(QUALITY.argmax())
                    aware = trial.awareness[deadline, best]
                    discovered = int(trial.discoveries[:deadline, best].sum())
                    crossing = stats["quorum_tick"]
                    outcomes.append(dict(seed=seed, policy=policy, strength=weight, connectivity=p,
                                         budget=budget, deadline=deadline, selected_site=stats["selected_site"],
                                         best=int(stats["correct"] or 0), quorum_tick=stats["quorum_tick"],
                                         energy=stats["energy"], energy_to_quorum=stats["energy_to_quorum"],
                                         trips=stats["observations"], reports=stats["reports"],
                                         belief_rmse=stats["belief_rmse"], aware_best=aware,
                                         aware_best_at_quorum=trial.awareness[crossing, best] if crossing else None,
                                         discovered_best=discovered, learned_best_from_dance=round(aware * bees) - discovered))
    policies, weights, ps = zip(*conditions)
    np.savez_compressed(directory / "trajectories.npz", trajectories=states, budgets=BUDGETS, policies=policies,
                        strengths=weights, connectivity=ps, seeds=seeds, states=STATES, sites=SITES,
                        ticks=np.arange(steps + 1))
    save_table(directory / "per_seed.csv", outcomes)
    save_table(directory / "continued_exploration.csv", continuation)
    return states, conditions, outcomes


def aggregate(outcomes, strengths, probabilities):
    groups = {}
    for row in outcomes:
        key = tuple(row[k] for k in ("policy", "strength", "connectivity", "budget", "deadline"))
        groups.setdefault(key, []).append(row)
    summary, interactions = [], []
    for (policy, w, p, budget, deadline), rows in groups.items():
        successes = sum(r["best"] for r in rows)
        times = [r["quorum_tick"] for r in rows if r["quorum_tick"] is not None]
        interval = binomtest(successes, len(rows)).proportion_ci(method="wilson")
        summary.append(dict(policy=policy, strength=w, connectivity=p, budget=budget, deadline=deadline,
                            trials=len(rows), best=successes, wrong=len(times) - successes,
                            no_quorum=len(rows) - len(times), accuracy=successes / len(rows),
                            ci_low=interval.low, ci_high=interval.high,
                            mean_decision_ticks=np.mean(times) if times else None,
                            mean_energy=np.mean([r["energy"] for r in rows]),
                            mean_belief_rmse=np.mean([r["belief_rmse"] for r in rows])))
        if policy == "active" and w == max(strengths) and p == max(probabilities):
            # Align all four outcomes by seed and resample whole seeds.
            def endpoint(weight, prob):
                cell = groups["active", weight, prob, budget, deadline]
                return np.array([r["best"] for r in sorted(cell, key=lambda r: r["seed"])])

            low = min(probabilities)
            diff = (endpoint(w, p) - endpoint(0., p)) - (endpoint(w, low) - endpoint(0., low))
            draws = np.random.default_rng(1081).choice(diff, (10000, len(diff)))
            lo, hi = np.quantile(draws.mean(axis=1), [.025, .975])
            interactions.append(dict(budget=budget, deadline=deadline, strength_low=0., strength_high=w,
                                     connectivity_low=low, connectivity_high=p, seeds=len(diff),
                                     accuracy_interaction=diff.mean(), ci_low=lo, ci_high=hi))
    return summary, interactions


def plot_accuracy(rows, strengths, probabilities, deadlines, path):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(10, 3.8 * len(deadlines)), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(len(deadlines), 2, squeeze=False)
    cells = {(r["strength"], r["connectivity"], r["budget"], r["deadline"]): r["accuracy"]
             for r in rows if r["policy"] == "active"}
    for i, deadline in enumerate(deadlines):
        for ax, budget in zip(axes[i], BUDGETS):
            grid = np.array([[cells[w, p, budget, deadline] for p in probabilities] for w in strengths])
            ax.imshow(grid, vmin=0, vmax=1, origin="lower", cmap="viridis", aspect="auto")
            for (y, x), rate in np.ndenumerate(grid):
                ax.text(x, y, f"{rate:.0%}", ha="center", va="center", color="white" if rate < .55 else "black")
            ax.set(xticks=range(len(probabilities)), xticklabels=probabilities, xlabel="Contact probability p",
                   yticks=range(len(strengths)), yticklabels=strengths, ylabel="Information weight λ",
                   title=f"{budget.capitalize()} flights · deadline {deadline}")
    fig.suptitle("Fraction of colonies reaching their first quorum at the best site")
    fig.savefig(path, dpi=150)


def run(seed, replicates, steps, bees, strengths, probabilities, fraction, deadlines, directory):
    from .bee_knowledge_fit import fit_grid

    strengths, probabilities = sorted(set(strengths)), sorted(set(probabilities))
    deadlines = sorted(set(deadlines if deadlines is not None else (min(30, steps), steps)))
    validate(seed, "active", bees, steps, 0., None)
    if len(strengths) < 2 or strengths[0] != 0 or not np.isfinite(strengths).all():
        raise ValueError("the sweep needs zero and at least one positive, finite information weight")
    if len(probabilities) < 2 or not all(0 <= p <= 1 for p in probabilities):
        raise ValueError("the sweep needs at least two distinct connectivity probabilities")
    if replicates < 2 or not 0 <= fraction <= 1 or not deadlines or not 1 <= deadlines[0] <= deadlines[-1] <= steps:
        raise ValueError("use at least two seeds, a flight fraction in [0, 1], and deadlines within the trial")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    seeds = list(range(seed, seed + replicates))
    states, cells, outcomes = simulate_grid(seeds, steps, bees, strengths, probabilities, fraction, deadlines, directory)
    summary, interactions = aggregate(outcomes, strengths, probabilities)
    save_table(directory / "summary.csv", summary)
    save_table(directory / "interactions.csv", interactions)
    plot_accuracy(summary, strengths, probabilities, deadlines, directory / "accuracy.png")
    fits = fit_grid(states[0], cells, seeds, strengths, probabilities)
    fits["experiment"] = dict(bees=bees, steps=steps, deadlines=deadlines, fixed_trips_per_tick=round(bees * fraction),
                              states=list(STATES), prior_variance=PRIOR_VAR)
    (directory / "fits.json").write_text(json.dumps(fits, indent=2, allow_nan=False), encoding="utf8")
    for r in interactions:
        print(f"{r['budget']:5} flights, deadline {r['deadline']}: interaction {r['accuracy_interaction']:+.1%} "
              f"(paired 95% interval {r['ci_low']:+.1%} to {r['ci_high']:+.1%})")
