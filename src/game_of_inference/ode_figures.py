"""Headless figures and numerical outputs for a matched ODE comparison."""

from math import ceil

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator



INK = "#172d3b"
MUTED = "#536775"
OBSERVED = "#488a9d"
PREY = "#107769"
PREDATORS = "#ac4f17"
FIXED = "#763c86"


def line(color, label, style="-", **kwargs):
    return Line2D([], [], color=color, linestyle=style, label=label, **kwargs)


def panels(count, title, subtitle, legend):
    columns = min(count, 3)
    rows = ceil(count / columns)
    fig = Figure(figsize=((5.2 if columns == 3 else 6.3) * columns, 3.2 + 3.25 * rows), facecolor="white")
    FigureCanvasAgg(fig)
    axes = fig.subplots(rows, columns, sharex=True, sharey=True, squeeze=False).ravel()
    for ax in axes[count:]:
        ax.set_visible(False)
    for ax in axes[:count]:
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#a3b4bb")
        ax.tick_params(colors=MUTED, labelsize=9)
        ax.xaxis.set_major_locator(MaxNLocator(7, integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(6, integer=True))
    top = 1 - 2.25 / fig.get_figheight()
    fig.subplots_adjust(left=0.09 if columns > 1 else 0.13, right=0.975, top=top,
                        bottom=0.8 / fig.get_figheight(), wspace=0.16, hspace=0.48)
    fig.suptitle(title, x=0.065, y=0.971, ha="left", color=INK, fontsize=22, weight="bold")
    fig.text(0.065, 1 - 0.65 / fig.get_figheight(), subtitle, va="top", color=MUTED, fontsize=10)
    fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(0.055, 1 - 1.04 / fig.get_figheight()),
               ncol=min(len(legend), 3 if columns > 1 else 2), frameon=False, fontsize=9)
    return fig, axes[:count]


def panel_title(ax, fit, detail, labels):
    ax.set_title(labels[fit.model], loc="left", color=INK, fontsize=13, weight="bold", pad=24)
    ax.text(0, 1.022, detail, transform=ax.transAxes, color=MUTED, fontsize=9, va="bottom")


def observed_curve(fit):
    return fit.held_out if fit.held_out is not None else fit.training[0]


def phase_portraits(fits, subtitle, observed_label, ticks, *, labels):
    legend = [line(OBSERVED, observed_label), line(INK, "Fitted ODE", linewidth=2.3),
              line(FIXED, "Coexistence equilibrium", "None", marker="D"),
              line(PREY, "Zero prey growth", "--"), line(PREDATORS, "Zero predator growth", ":"),
              line(INK, "Initial populations", "None", marker="o", markerfacecolor="white")]
    fig, axes = panels(len(fits), "Predator–prey phase portraits", subtitle, legend)
    maxima = np.max([np.maximum(observed_curve(f).max(axis=0), f.prediction.max(axis=0)) for f in fits], axis=0)
    xmax, ymax = np.maximum(1, maxima * 1.08)
    gx, gy = np.meshgrid(np.linspace(xmax/32, xmax*0.98, 17), np.linspace(ymax/22, ymax*0.96, 11))
    for fit, ax in zip(fits, axes):
        rates = fit.rates
        dx, dy = rates.flow(gx, gy)
        speed = np.hypot(dx/xmax, dy/ymax)
        speed = np.where(speed == 0, 1, speed)
        ax.quiver(gx, gy, dx/speed, dy/speed, color="#acbfc6", angles="xy",
                  scale_units="xy", scale=25, width=0.0025, pivot="middle")
        if rates.b > 0:
            xx = np.array([0, xmax])
            ax.plot(xx, (rates.r - rates.a * xx) / rates.b, "--", color=PREY, lw=1.4)
        elif rates.a > 0:
            ax.axvline(rates.r / rates.a, ls="--", color=PREY, lw=1.4)
        if rates.c > 0:
            ax.axvline(rates.m / rates.c, ls=":", color=PREDATORS, lw=1.8)
        observed = observed_curve(fit)
        ax.plot(*observed.T, color=OBSERVED, lw=1.1, alpha=0.8)
        ax.plot(*fit.prediction.T, color=INK, lw=2.2)
        ax.plot(*fit.prediction[0], marker="o", mec=INK, mfc="white", ms=6)
        point = rates.coexistence()
        detail = "No isolated positive coexistence equilibrium"
        if point:
            ax.plot(point["prey"], point["predators"], "D", color=FIXED, mec="white", mew=0.7, ms=7)
            detail = f'{point["stability"].capitalize()} at {point["prey"]:.1f} prey, {point["predators"]:.1f} predators'
        if np.all(observed[-1] == 0):
            extinct_at = ticks[np.flatnonzero(np.all(observed == 0, axis=1))[0]]
            detail += f"  ·  Both extinct at tick {extinct_at}"
            ax.plot(0, 0, "s", color=OBSERVED, clip_on=False, ms=5)
        panel_title(ax, fit, detail, labels)
        ax.set(xlim=(0, xmax), ylim=(0, ymax), xlabel="Prey (animals)", ylabel="Predators (animals)")
        ax.label_outer()
    return fig
