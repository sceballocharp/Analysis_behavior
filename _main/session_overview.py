"""Compact, recorded-outcome overview for a loaded Go/NoGo session."""
from collections import deque

import numpy as np


COLORS = {"HIT": "#2ca02c", "MISS": "#ff7f0e", "CR": "#1f77b4", "FA": "#d62728"}


def session_outcomes(table):
    """Keep table order and trial positions, leaving other trial types unscored."""
    outcomes = []
    for _, row in table.iterrows():
        try:
            kind = float(row.get("TrialType", np.nan))
            score = float(row.get("Hit" if kind == 1 else "CR", np.nan))
        except (TypeError, ValueError):
            outcomes.append(None)
            continue
        outcomes.append(("HIT" if score == 1 else "MISS") if kind == 1 and score in (0, 1)
                        else ("CR" if score == 1 else "FA") if kind == 2 and score in (0, 1)
                        else None)
    return outcomes


def moving_rates(outcomes):
    """Last 25 valid trials per type, shown after 10 of that type."""
    windows = {"go": deque(maxlen=25), "nogo": deque(maxlen=25)}
    rates = {key: np.full(len(outcomes), np.nan) for key in windows}
    for index, outcome in enumerate(outcomes):
        if outcome in COLORS:
            kind = "go" if outcome in ("HIT", "MISS") else "nogo"
            windows[kind].append(int(outcome in ("HIT", "CR")))
        for kind, window in windows.items():
            if len(window) >= 10:
                rates[kind][index] = 100 * sum(window) / len(window)
    return rates


def draw_session_overview(figure, table, bounds=(0.35, 0.13, 0.62, 0.76)):
    """Draw one column with 1:3 panel heights; return axes for lifecycle cleanup."""
    left, bottom, width, height = bounds
    gap = 0.08
    usable = height - gap
    lane_ax = figure.add_axes((left, bottom + usable * .75 + gap, width, usable * .25))
    rate_ax = figure.add_axes((left, bottom, width, usable * .75), sharex=lane_ax)
    outcomes = session_outcomes(table)
    trials = np.arange(1, len(outcomes) + 1)
    for lane, (outcome, color) in enumerate(COLORS.items()):
        mask = np.array([value == outcome for value in outcomes], dtype=bool)
        lane_ax.scatter(trials[mask], np.full(mask.sum(), lane), marker="|", s=65, color=color)
        rate_ax.scatter(trials[mask], np.full(mask.sum(), 100 if outcome in ("HIT", "CR") else 0),
                        s=12, color=color, alpha=.65, zorder=3)
    lane_ax.set_yticks(range(4), list(COLORS))
    lane_ax.set_ylim(3.6, -.6)
    lane_ax.set_title("Session outcomes", loc="left", fontsize=10)
    lane_ax.tick_params(axis="x", labelbottom=False)
    rates = moving_rates(outcomes)
    for kind, label, color in (("go", "GO HIT", COLORS["HIT"]), ("nogo", "NoGo CR", COLORS["CR"])):
        rate_ax.plot(trials, rates[kind], color=color, linewidth=2, label=label, zorder=4)
    rate_ax.set_title("Moving rates: last 25 per type (min 10)", loc="left", fontsize=10)
    rate_ax.set_ylim(-6, 106)
    rate_ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    rate_ax.set_xlabel("Trial number")
    rate_ax.legend(loc="center left", fontsize=8)
    rate_ax.set_xlim(.5, max(1.5, len(outcomes) + .5))
    from matplotlib.ticker import MaxNLocator
    rate_ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    for ax in (lane_ax, rate_ax):
        ax.grid(axis="y", color="#eeeeee")
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    if not any(outcome in COLORS for outcome in outcomes):
        rate_ax.text(.5, .5, "No scored Go/NoGo trials", transform=rate_ax.transAxes, ha="center")
    return lane_ax, rate_ax
