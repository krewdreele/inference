"""Matched echolocation experiments and out-of-sample acoustic forecasts."""

import csv
import gzip
import json
from pathlib import Path

import numpy as np

from .bat_fit import acoustic_counts, fit_hazard, forecast, log_loss, shifted_masking
from .bats import DT_MS, LABELS, POLICIES, Trial, simulate


def write_rows(handle, rows):
    writer = csv.DictWriter(handle, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)


def interval(differences):
    values = np.asarray(differences)
    rng = np.random.default_rng(1872)
    lo, hi = np.quantile(rng.choice(values, (3000, len(values))).mean(axis=1), [.025, .975])
    return dict(mean=float(values.mean()), low=float(lo), high=float(hi))


def fractions(rows, steps):
    total_calls = sum(r["calls"] for r in rows)
    return dict(masked_fraction=sum(r["masked"] for r in rows) / max(1, total_calls),
                overlaps_per_tick=sum(r["overlaps"] for r in rows) / (steps * len(rows)),
                quiet_fraction=sum(r["quiet_windows"] for r in rows) / sum(r["windows"] for r in rows))


def run_study(seed, replicates, steps, directory):
    from matplotlib.figure import Figure

    if replicates < 2 or steps < 80:
        raise ValueError("bat study needs at least two seeds and 80 ticks")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    seeds = list(range(seed, seed + replicates))
    split = min(replicates - 1, max(1, 3 * replicates // 4))
    rows, partners, held_out, channel_control = [], [], [], []
    trains = {policy: [] for policy in POLICIES}
    with gzip.open(directory / "calls.csv.gz", "wt", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("seed", "policy", "tick", "bat"))
        for s in seeds:
            trial = Trial.make(s, steps)
            passes = trial.to_pass == 0
            for policy in POLICIES:
                session = simulate(trial, policy)
                trains[policy].append(session.calls)
                writer.writerows((s, policy, t, b) for t, b in zip(*np.nonzero(session.calls)))
                circular, shifted = shifted_masking(session.calls)
                overlaps = int(session.calls.all(axis=1).sum())
                shifted_overlaps = (session.calls[:, 0].sum() * session.calls[:, 1].sum() - overlaps) / (steps - 1)
                private = simulate(trial, policy, shared_channel=False)
                private_aligned, private_shifted = shifted_masking(private.calls)
                channel_control.append(dict(seed=s, policy=policy, calls=int(private.calls.sum()),
                                            catches=int(private.caught.sum()), passes=int(passes.sum()),
                                            potential_masked_fraction=private_aligned,
                                            shifted_potential_fraction=private_shifted,
                                            shared_minus_private_shift_effect=(circular-shifted)
                                            - (private_aligned-private_shifted)))
                rows.append(dict(seed=s, policy=policy, **acoustic_counts(session.calls),
                                 circular_masking=circular, shifted_masking=shifted,
                                 shifted_overlaps=shifted_overlaps,
                                 probe_ticks=int(trial.pending.sum()),
                                 probe_calls=int(session.calls[trial.pending].sum()),
                                 tracking_brier=float(np.mean((session.belief - trial.side)**2)),
                                 passes=int(passes.sum()), catches=int(session.caught.sum())))
                if policy == "active":
                    muted = simulate(trial, policy, suppress_focal_probe=True)
                    partners.append(dict(seed=s, partner_passes=int(passes[:, 1].sum()),
                                         catches_with=int(session.caught[:, 1].sum()),
                                         catches_without=int(muted.caught[:, 1].sum()),
                                         clean_with=int((session.calls & ~session.masked)[:, 1].sum()),
                                         clean_without=int((muted.calls & ~muted.masked)[:, 1].sum())))

    fig = Figure(figsize=(10, 7.2), layout="constrained")
    axes = fig.subplots(3, 2, gridspec_kw={"width_ratios": [1.35, 1]})
    fig.suptitle("Two bats sharing an acoustic channel")
    report = dict(steps=steps, tick_ms=DT_MS, train_seeds=seeds[:split], test_seeds=seeds[split:], fits={})
    for i, policy in enumerate(POLICIES):
        sessions = trains[policy]
        own, coupled = fit_hazard(sessions[:split])
        own_forecast = forecast(steps, own, None, 7021)
        coupled_forecast = forecast(steps, own, coupled, 7021)
        group = [r for r in rows if r["policy"] == policy]
        actual = fractions(group[split:], steps)
        for j, calls in enumerate(sessions[split:], start=split):
            own_loss, pair_loss = log_loss(calls, own, coupled)
            held_out.append(dict(seed=seeds[j], policy=policy, own_log_loss=own_loss,
                                 pair_log_loss=pair_loss, **fractions([group[j]], steps)))
        shift = interval([r["circular_masking"] - r["shifted_masking"] for r in group])
        overlap_shift = interval([(r["overlaps"] - r["shifted_overlaps"]) / steps for r in group])
        channel_effect = interval([r["shared_minus_private_shift_effect"] for r in channel_control
                                   if r["policy"] == policy])
        report["fits"][policy] = dict(own_hazard=own.tolist(), pair_hazard=coupled.tolist(),
                                      own_forecast=own_forecast, pair_forecast=coupled_forecast,
                                      held_out=actual, aligned_minus_shifted=shift,
                                      overlaps_minus_shifted_per_tick=overlap_shift,
                                      shared_minus_private_shift_effect=channel_effect)
        ax = axes[i, 0]
        excerpt = sessions[split][:min(steps, 90)]
        for b, color in enumerate(("#1d7678", "#be651f")):
            times = np.flatnonzero(excerpt[:, b]) * DT_MS
            ax.vlines(times, b-.27, b+.27, color=color, lw=2)
        ax.set(yticks=[0, 1], yticklabels=["Bat A", "Bat B"], ylim=(-.52, 1.52),
               xlim=(-DT_MS, len(excerpt)*DT_MS), title=LABELS[policy])
        if i == 2:
            ax.set_xlabel(f"Time (ms), held-out seed {seeds[split]}")
        ax = axes[i, 1]
        for k, (data, name, color) in enumerate(((actual, "Observed", "#354652"),
                                                 (own_forecast, "Own history", "#aba9a3"),
                                                 (coupled_forecast, "Both histories", "#469a92"))):
            ax.bar(np.arange(2) + (k-1)*.25, [data["masked_fraction"], data["quiet_fraction"]],
                   width=.235, label=name, color=color)
        ax.set(xticks=[0, 1], xticklabels=["Masked calls", "Quiet windows"], ylim=(0, 1))
        if i == 0:
            ax.set_title("Held-out sessions")
            ax.legend(frameon=False, fontsize=8)
    rates = {(r["policy"], r["seed"]): r["catches"] / r["passes"] for r in rows}
    report["catch_rate_active_minus_control_pp"] = {
        control: interval([100 * (rates["active", s] - rates[control, s]) for s in seeds])
        for control in ("fixed", "bayesian")
    }
    tracking = {(r["policy"], r["seed"]): r["tracking_brier"] for r in rows}
    report["tracking_brier_active_minus_bayesian"] = interval([
        tracking["active", s] - tracking["bayesian", s] for s in seeds
    ])
    report["partner_catch_effect"] = interval([(r["catches_with"]-r["catches_without"])/r["partner_passes"]
                                               for r in partners])
    for name, data in (("per_seed", rows), ("partner", partners), ("held_out", held_out),
                       ("private_channels", channel_control)):
        with (directory / f"{name}.csv").open("w", newline="") as handle:
            write_rows(handle, data)
    (directory / "fits.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    fig.savefig(directory / "acoustic_fit.png", dpi=150)
    return report
