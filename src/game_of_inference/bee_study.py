"""Matched honeybee colonies, trajectory exports, replay and population fits."""
import csv
import gzip
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from .bees import ACTIONS, POLICIES, PRIOR_VAR, QUALITY, QUORUM, SITES, quorum_outcome, simulate, validate


def phases(steps, change_tick):
    if change_tick is None:
        return [("stable", 0, steps, QUALITY)]
    return [("before", 0, change_tick - 1, QUALITY), ("after", change_tick - 1, steps, QUALITY[::-1])]


def summarize(trial, start, end, quality, recovered_from):
    selected = trial.commitment[start + 1:end + 1]
    delay, site, score, correct = quorum_outcome(selected, quality)
    trips = trial.trips[start:end]
    new_best = np.flatnonzero(selected[:, quality.argmax()] >= QUORUM)
    until_quorum = trips[:delay]
    energy_to_quorum = .1 * until_quorum.size + .9 * until_quorum.sum()
    return dict(quorum_tick=start + delay if delay else None, time_to_quorum=delay,
                selected_site=site, selected_quality=score, correct=int(correct) if site else None,
                recovery_ticks=int(new_best[0] + 1) if recovered_from and new_best.size else None,
                recovery_eligible=int(recovered_from), observations=int(trips.sum()),
                energy=float(trips.sum() + .1 * (trips.size - trips.sum())),
                energy_to_quorum=float(energy_to_quorum) if site else None,
                independent_discoveries=int(trial.discoveries[start:end].sum()),
                reports=int(trial.reports[start:end].sum()), belief_rmse=trial.belief_error[end],
                colony_mean_rmse=trial.pooled_error[end])


def watch(seed, steps, bees, strength, change_tick):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    trials = [simulate(seed, p, bees, steps, strength, change_tick) for p in POLICIES]
    fig, axes = plt.subplots(2, 2, sharex=True, sharey=True, figsize=(9, 6), layout="constrained")
    groups = []
    for ax, p in zip(axes.flat, POLICIES):
        groups.append([ax.plot([], [], label=s)[0] for s in SITES])
        ax.axhline(QUORUM, color="gray", linestyle=":")
        if change_tick is not None:
            ax.axvline(change_tick, color="gray", linestyle="--")
        ax.set(title=p, xlim=(0, steps), ylim=(0, 1))
    axes[0, 0].legend()
    fig.supxlabel("Tick")
    fig.supylabel("Fraction committed")

    def draw(t):
        for lines, trial in zip(groups, trials):
            for j, line in enumerate(lines):
                line.set_data(np.arange(t + 1), trial.commitment[:t + 1, j])
        fig.suptitle(f"Nest selection | seed {seed} | tick {t}")

    animation = FuncAnimation(fig, draw, frames=steps + 1, interval=100)
    plt.show()
    return animation


def run(seed, replicates, steps, bees, strengths, change_tick, directory):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from .bee_fit import fit_phase

    if replicates < 1 or not strengths or any(not np.isfinite(v) or v < 0 for v in strengths):
        raise ValueError("provide positive replicates and finite, nonnegative strengths")
    validate(seed, "active", bees, steps, strengths[0], change_tick)
    conditions = [(p, v) for p in POLICIES for v in (dict.fromkeys(strengths) if p == "active" else [0.])]
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    segments = phases(steps, change_tick)
    aggregate = []
    fits = {}
    fig = Figure(figsize=(10, 2.6 * len(conditions)), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(len(conditions), 2, sharex=True)

    with ExitStack() as files:
        def table(name, fields):
            path = directory / name
            stream = gzip.open(path, "wt", newline="") if name.endswith(".gz") else path.open("w", newline="")
            writer = csv.DictWriter(files.enter_context(stream), fieldnames=fields)
            writer.writeheader()
            return writer

        keys = ["seed", "policy", "strength", "communication"]
        outcomes = None
        metrics = ["commitment", "variance", "observations", "discoveries", "reports"]
        time_fields = [f"{m}_{s}" for m in metrics for s in SITES]
        ticks = table("per_tick.csv.gz", keys + ["tick", "belief_rmse", "colony_mean_rmse"] + time_fields + list(ACTIONS))
        roles = table("per_bee.csv.gz", keys + ["bee"] + list(ACTIONS))
        for row, (policy, strength) in enumerate(conditions):
            trajectories = []
            groups = {(mode, phase): [] for mode in ("social", "solitary") for phase, *_ in segments}
            for s in range(seed, seed + replicates):
                social = simulate(s, policy, bees, steps, strength, change_tick)
                solo = simulate(s, policy, bees, steps, strength, change_tick, social.trips)
                trajectories.append(np.column_stack((social.commitment, social.uncertainty / PRIOR_VAR)))
                for mode, trial in (("social", social), ("solitary", solo)):
                    key = dict(seed=s, policy=policy, strength=strength, communication=mode)
                    for i, counts in enumerate(trial.roles):
                        roles.writerow({**key, "bee": i, **dict(zip(ACTIONS, counts))})
                    for t in range(steps):
                        values = np.concatenate((trial.commitment[t + 1], trial.uncertainty[t + 1],
                                                 trial.visits[t], trial.discoveries[t], trial.reports[t]))
                        ticks.writerow({**key, "tick": t + 1, "belief_rmse": trial.belief_error[t + 1],
                                        "colony_mean_rmse": trial.pooled_error[t + 1],
                                        **dict(zip(time_fields, values)), **dict(zip(ACTIONS, trial.actions[t]))})
                    recovered_from = False
                    for phase, start, end, quality in segments:
                        stats = summarize(trial, start, end, quality, recovered_from)
                        if outcomes is None:
                            outcomes = table("per_seed.csv", keys + ["phase"] + list(stats))
                        outcomes.writerow({**key, "phase": phase, **stats})
                        groups[mode, phase].append(stats)
                        recovered_from = trial.commitment[end, quality.argmax()] >= QUORUM
            for (mode, phase), stats in groups.items():
                reached = [v for v in stats if v["quorum_tick"] is not None]
                wrong = sum(1 - v["correct"] for v in reached)
                aggregate.append(dict(policy=policy, strength=strength, communication=mode, phase=phase,
                                      trials=len(stats), best=len(reached) - wrong, wrong=wrong,
                                      no_quorum=len(stats) - len(reached), wrong_fraction=wrong / len(stats),
                                      mean_decision_ticks=np.mean([v["time_to_quorum"] for v in reached]) if reached else None))
            label = f"{policy} (λ={strength:g})" if policy == "active" else policy
            mean = np.mean(trajectories, axis=0)
            for ax, series, ylabel in zip(axes[row], (mean[:, :3], PRIOR_VAR * mean[:, 3:]),
                                          ("Fraction committed", "Mean variance")):
                for j, site in enumerate(SITES):
                    ax.plot(series[:, j], label=site)
                ax.set(title=label, ylabel=ylabel, xlabel="Tick")
                if change_tick is not None:
                    ax.axvline(change_tick, color="gray", linestyle="--")
            axes[row, 0].axhline(QUORUM, color="gray", linestyle=":")
            axes[row, 0].set_ylim(0, 1)
            if policy in ("active", "bayesian"):
                split = max(1, 3 * replicates // 4)
                fits[label] = {}
                for phase, start, end, _ in segments:
                    if end - start < 8:
                        fits[label][phase] = {"skipped": "fewer than eight rate observations per site"}
                        continue
                    data = np.asarray(trajectories)[:, start:end + 1]
                    fits[label][phase] = fit_phase(data[:split], data[split:])
        summary = table("summary.csv", list(aggregate[0]))
        summary.writerows(aggregate)
    axes[0, 0].legend(title="Site", ncols=3)
    fig.savefig(directory / "nest_selection.png", dpi=130)
    split = max(1, 3 * replicates // 4)
    metadata = dict(training_seeds=list(range(seed, seed + split)), held_out_seeds=list(range(seed + split, seed + replicates)),
                    bees=bees, steps=steps, change_tick=change_tick, quorum=QUORUM, fits=fits)
    (directory / "fits.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")
    for entry in aggregate:
        if entry["communication"] == "social":
            print(f"{entry['policy']:8} weight={entry['strength']:g} {entry['phase']:6} | "
                  f"best {entry['best']} | wrong {entry['wrong']} | no quorum {entry['no_quorum']}")
