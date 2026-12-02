"""Matched prey-information comparison in the original ecology."""

import csv
import gzip
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

from .predator_prey import Simulation
from .prey_signals import CUE_LABELS, MOVEMENT_CUES, PreyCue


def run_study(config, replicates, steps, output_dir):
    if min(replicates, steps) < 1:
        raise ValueError("replicates and steps must be positive")
    trajectories = {cue: {} for cue in MOVEMENT_CUES}
    feeding = {cue: [] for cue in MOVEMENT_CUES}
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as scratch:
        stage = Path(scratch)
        with gzip.open(stage / "per_tick.csv.gz", "wt", newline="", encoding="utf-8") as trace, (
                stage / "per_seed.csv").open("w", newline="", encoding="utf-8") as summary:
            ticks, seeds = None, None
            for seed in range(config.seed, config.seed + replicates):
                for cue in MOVEMENT_CUES:
                    world = Simulation(replace(config, seed=seed), cue)
                    path = [(world.sample.prey, world.sample.predators)]
                    trajectories[cue][seed] = path
                    settings = dict(seed=seed, cue=cue.value, size=config.size, initial_prey=config.prey,
                                    initial_predators=config.predators, danger_tiles=5)
                    for _ in range(steps):
                        sample = world.step()
                        path.append((sample.prey, sample.predators))
                        row = dict(**settings, tick=sample.tick, prey=sample.prey, predators=sample.predators,
                                   **asdict(world.signals.tick_counts))
                        if ticks is None:
                            ticks = csv.DictWriter(trace, fieldnames=row.keys())
                            ticks.writeheader()
                        ticks.writerow(row)
                    row.update(asdict(world.signals.counts))
                    feeding[cue].append(world.signals.counts)
                    if seeds is None:
                        seeds = csv.DictWriter(summary, fieldnames=row.keys())
                        seeds.writeheader()
                    seeds.writerow(row)
        report = save_phase_comparison(stage, config, steps, trajectories, feeding)
        for path in stage.iterdir():
            path.replace(output_dir / path.name)
    return report


def save_phase_comparison(stage, config, steps, trajectories, feeding):
    import json
    import numpy as np
    from .ode import Study, compare
    from .ode_figures import OBSERVED, line, panels, phase_portraits

    runs = {cue: {seed: np.asarray(path) for seed, path in group.items()} for cue, group in trajectories.items()}
    study = Study(np.arange(steps + 1), runs)
    seeds = sorted(next(iter(runs.values())))
    title = f"Three prey policies   /   Deterministic predators   /   Ticks 0 to {steps}"
    try:
        fits, training, held_out = compare(study)
    except ValueError as exc:
        # Short trials or extinct founder populations can lack identifiable ODE rates.
        figure, axes = panels(len(runs), "Observed predator-prey trajectories", title,
                              [line(OBSERVED, f"Observed seed {seeds[-1]}")])
        for ax, (cue, group) in zip(axes, runs.items()):
            ax.plot(*group[seeds[-1]].T, color=OBSERVED)
            ax.set(title=CUE_LABELS[cue], xlabel="Prey (animals)", ylabel="Predators (animals)")
        report = dict(fit_error=str(exc), observed_seed=seeds[-1])
    else:
        observation = f"held-out seed {held_out}" if held_out is not None else f"training seed {training[0]}"
        subtitle = f"{title}\nFit on seeds {training[0]} to {training[-1]}   /   Observations from {observation}"
        figure = phase_portraits(fits, subtitle, observation, study.ticks, labels=CUE_LABELS)
        report = dict(training_seeds=training, holdout_seed=held_out,
                      models={f.model.value: f.summary() for f in fits})
    figure.savefig(stage / "phase_portraits.png", dpi=160)

    report["feeding"] = {
        cue.value: {name: sum(getattr(c, name) for c in counts)
                    for name in ("prey_ticks", "changed_moves", "missed_safe_meals", "meals")}
        for cue, counts in feeding.items()
    }
    report["paired_effects"] = {}
    for control in (PreyCue.COPY, PreyCue.BAYESIAN):
        effects = {}
        for metric in ("meals", "missed_safe_meals"):
            differences = [1000 * (getattr(a, metric)/a.prey_ticks - getattr(b, metric)/b.prey_ticks)
                           for a, b in zip(feeding[PreyCue.ACTIVE], feeding[control]) if a.prey_ticks and b.prey_ticks]
            if differences:
                paired = dict(mean=float(np.mean(differences)), seeds=len(differences),
                              units=f"{metric} per 1000 prey-ticks, active minus {control.value}")
                if len(differences) > 1:
                    draws = np.random.default_rng(19).choice(differences, (10000, len(differences))).mean(axis=1)
                    paired["seed_bootstrap_95"] = np.percentile(draws, [2.5, 97.5]).tolist()
                effects[metric] = paired
        report["paired_effects"][control.value] = effects
    (stage / "fits.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report
