"""Overall and Balanced individual learning from assigned Go/NoGo exports."""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit, OptimizeWarning
from scipy.special import expit, logit

THRESHOLDS = (70, 75, 80)


def calculate_binned_performance(batch, bin_size=25, trial_cut=None):
    """Non-overlapping total-trial bins, restarted within each stored session."""
    if not isinstance(bin_size, int) or isinstance(bin_size, bool) or bin_size < 1:
        raise ValueError("bin_size must be a positive integer.")
    trial_cut = {} if trial_cut is None else trial_cut
    if not isinstance(trial_cut, dict):
        raise ValueError("Animal trial cut must be a dictionary")
    first, last = trial_cut.get("start_trial", 1), trial_cut.get("end_trial")
    if not isinstance(first, int) or isinstance(first, bool) or first < 1:
        raise ValueError("start_trial must be a positive integer")
    if last is not None and (not isinstance(last, int) or isinstance(last, bool) or last < first):
        raise ValueError("end_trial must be null or an integer >= start_trial")
    columns = ["session", "bin_in_session", "trial_start", "trial_end", "n_scored",
               "n_go_scored", "n_nogo_scored", "overall_pct", "go_pct", "nogo_pct", "balanced_pct"]
    rows, cumulative_trials, discarded_trials, missing_sessions = [], 0, 0, []
    session_starts = []
    retained_trials = 0
    for session_number, session in enumerate(batch["performance_by_file"], 1):
        data = batch["trial_performance_by_file"].get(session)
        if data is None:
            missing_sessions.append(session)
            if trial_cut:
                raise ValueError(f"Cannot apply cumulative trial cuts with missing trial data: {session}")
            continue
        trial_type = np.asarray(data["trial_type"], dtype=float)
        correct = np.asarray(data["correct"], dtype=float)
        if trial_type.ndim != 1 or correct.shape != trial_type.shape:
            raise ValueError(f"Invalid trial array shapes: {session}")
        original_length = len(correct)
        offset = min(original_length, max(0, first - 1 - cumulative_trials))
        stop_at = original_length if last is None else min(original_length, max(0, last - cumulative_trials))
        trial_type, correct = trial_type[offset:stop_at], correct[offset:stop_at]
        retained_trials += len(correct)
        if len(correct) and cumulative_trials + 1 >= first:
            session_starts.append(dict(session=session, number=session_number,
                                       trial_start=cumulative_trials + 1))
        scored = np.isfinite(correct)
        if np.any(~np.isin(correct[scored], [0, 1])) or np.any(np.isinf(correct)):
            raise ValueError(f"Scored outcomes must be 0 or 1, or NaN if unscored: {session}")
        n_complete = len(correct) // bin_size * bin_size
        discarded_trials += len(correct) - n_complete
        for number, start in enumerate(range(0, n_complete, bin_size), 1):
            stop = start + bin_size
            types, outcomes = trial_type[start:stop], correct[start:stop]
            valid = np.isfinite(outcomes)
            go, nogo = valid & (types == 1), valid & (types == 2)
            overall = outcomes[valid].mean() if valid.any() else np.nan
            go_perf = outcomes[go].mean() if go.any() else np.nan
            nogo_perf = outcomes[nogo].mean() if nogo.any() else np.nan
            rows.append([session, number, cumulative_trials + offset + start + 1,
                         cumulative_trials + offset + stop, int(valid.sum()), int(go.sum()),
                         int(nogo.sum()), overall * 100, go_perf * 100, nogo_perf * 100,
                         (go_perf + nogo_perf) / 2 * 100])
        cumulative_trials += original_length
    comparison = pd.DataFrame(rows, columns=columns)
    comparison.attrs.update(bin_size=bin_size, n_trials=cumulative_trials,
                            n_discarded_trials=discarded_trials, missing_sessions=missing_sessions,
                            session_starts=session_starts, n_retained_trials=retained_trials,
                            trial_cut=dict(trial_cut))
    return comparison


def learning_sigmoid(x, baseline, gain, midpoint, scale):
    """Increasing sigmoid with baseline and plateau between 0 and 100%."""
    upper = baseline + (1 - baseline) * gain
    return 100 * (baseline + (upper - baseline) * expit((x - midpoint) / scale))


def assigned_animal_batches(exports, assignments):
    """Keep stored session order; deduplicate repeated exports per animal."""
    groups, identities = {}, {}
    for key, payload in exports.items():
        group = assignments.get(key)
        if not group:
            continue
        animal = str(payload.get("animal_name", "")).strip()
        if not animal:
            raise ValueError(f"Missing animal name: {Path(key).name}")
        identity = animal.casefold()
        if identity in identities and identities[identity][0] != group:
            raise ValueError(f"Animal {animal} is assigned to more than one group.")
        identities.setdefault(identity, (group, animal))
        batch = groups.setdefault(group, {}).setdefault(identities[identity][1],
            dict(performance_by_file={}, trial_performance_by_file={}))
        for session, performance in payload["performance_by_file"].items():
            normalized = str(Path(session)).casefold()
            data = payload["trial_performance_by_file"].get(session)
            if normalized in batch["performance_by_file"]:
                previous = batch["trial_performance_by_file"].get(normalized)
                if previous is None and data is None:
                    continue
                if previous is None or data is None or any(
                    not np.array_equal(np.asarray(previous[field], dtype=float),
                                       np.asarray(data[field], dtype=float), equal_nan=True)
                    for field in ("correct", "trial_type")):
                    raise ValueError(f"Conflicting duplicate session for {animal}: {session}")
                continue
            batch["performance_by_file"][normalized] = performance
            if data is not None:
                batch["trial_performance_by_file"][normalized] = data
    return groups


def fit_learning_curve(x, y):
    """Fit finite bin centres and mark crossings within observed coverage only."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    result = dict(parameters=None, crossings={t: None for t in THRESHOLDS},
                  status="Insufficient data (need at least 5 finite bins)")
    if len(x) < 5:
        return result
    if np.ptp(y) < 1e-8:
        result["status"] = "No identifiable learning fit (constant performance)"
        return result
    origin, span = float(x.min()), float(np.ptp(x))
    if span <= 0:
        return result
    scaled, best = (x - origin) / span, None
    for midpoint in (.25, .5, .75):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", OptimizeWarning)
                params, _ = curve_fit(learning_sigmoid, scaled, y,
                    p0=(min(y.min() / 100, .9), .9, midpoint, .15),
                    bounds=([0, 0, -2, .001], [1, 1, 3, 10]), maxfev=20000)
            error = np.sum((learning_sigmoid(scaled, *params) - y) ** 2)
            if best is None or error < best[0]:
                best = error, params
        except (ValueError, RuntimeError, FloatingPointError):
            continue
    if best is None:
        result["status"] = "Sigmoid fit failed"
        return result
    baseline, gain, midpoint, scale = best[1]
    params = (baseline, gain, origin + midpoint * span, scale * span)
    result.update(parameters=params, status="Fit available")
    upper = baseline + (1 - baseline) * gain
    for threshold in THRESHOLDS:
        fraction = (threshold / 100 - baseline) / (upper - baseline) if upper > baseline else np.nan
        if 0 < fraction < 1:
            crossing = params[2] + params[3] * logit(fraction)
            if x.min() <= crossing <= x.max():
                result["crossings"][threshold] = float(crossing)
    return result


def plot_trials_to_criterion(results, method="overall", threshold=75):
    """Show individual observed fit crossings and group mean ± SEM."""
    if method not in ("overall", "balanced") or threshold not in THRESHOLDS:
        raise ValueError("Select Overall/Balanced and a 70%, 75% or 80% criterion.")
    if not results:
        raise ValueError("Open individual learning curves first.")
    summary = {}
    for group, animals in results.items():
        reached, excluded = {}, {}
        for animal, record in animals.items():
            fit = record["methods"][method]
            value = fit["crossings"][threshold]
            if value is not None and np.isfinite(value):
                reached[animal] = float(value)
            else:
                excluded[animal] = ("criterion not reached in observed range"
                                    if fit["parameters"] is not None else fit["status"])
        values = np.asarray(list(reached.values()), dtype=float)
        summary[group] = dict(individual_trials=reached, excluded=excluded, n=len(values), n_total=len(animals),
                             trial_cuts={animal: record.get("trial_cut", {}) for animal, record in animals.items()},
                             mean=float(values.mean()) if len(values) else np.nan,
                             sem=float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else np.nan)
    return plot_saved_trials_to_criterion(dict(method=method, threshold_pct=threshold, groups=summary)), summary


def plot_saved_trials_to_criterion(data):
    """Replot a saved criterion dictionary without the batch data or fits."""
    method, threshold, summary = data["method"], data["threshold_pct"], data["groups"]
    fig, ax = plt.subplots(figsize=(max(7, len(summary) * 2), 6), layout="constrained")
    colors = plt.get_cmap("tab10")
    notes = []
    labels = []
    for index, (group, stat) in enumerate(summary.items()):
        color = colors(index % 10)
        reached = stat["individual_trials"]
        offsets = np.linspace(-.18, .18, len(reached)) if len(reached) > 1 else [0]
        for offset, (animal, value) in zip(offsets, reached.items()):
            ax.scatter(index + offset, value, color=color, zorder=3)
            ax.annotate(animal, (index + offset, value), xytext=(4, 4),
                        textcoords="offset points", fontsize=8)
        if reached:
            ax.errorbar(index + .28, stat["mean"],
                        yerr=stat["sem"] if stat["n"] > 1 else None,
                        fmt="D", color="black", capsize=5, zorder=4)
        else:
            ax.text(index, .03, "No observed crossings", ha="center", fontsize=8,
                    transform=ax.get_xaxis_transform())
        labels.append(f"{group}\n{stat['n']}/{stat['n_total']} reached")
        notes.extend(f"{group} / {animal}: {reason}" for animal, reason in stat["excluded"].items())
    ax.plot([], [], "D", color="black", label="Mean ± SEM (SEM requires ≥2 animals)")
    ax.set_xticks(range(len(labels)), labels)
    ax.set(ylabel=f"Estimated trials to {threshold}%", title=f"{method.capitalize()} — {threshold}% criterion")
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", alpha=.2)
    ax.legend(fontsize=8)
    if notes:
        import textwrap
        note_text = "\n".join(textwrap.fill(note, width=100) for note in notes)
        fig.set_figheight(6 + .18 * len(note_text.splitlines()))
        fig.supxlabel("Excluded from mean and SEM:\n" + note_text, fontsize=8, ha="left", x=.02)
    return fig


def plot_individual_learning(exports, assignments, trial_cuts=None):
    """One figure per animal, with Overall and Balanced columns."""
    batches = assigned_animal_batches(exports, assignments)
    trial_cuts = {} if trial_cuts is None else trial_cuts
    if not isinstance(trial_cuts, dict):
        raise ValueError("learning_trial_cuts must be an animal-name dictionary")
    cuts = {str(animal).casefold(): cut for animal, cut in trial_cuts.items()}
    if not any(batches.values()):
        raise ValueError("Assign animal batch PKLs to groups first.")
    figures, results = [], {}
    try:
        for group, animals in batches.items():
            results[group] = {}
            for animal, batch in animals.items():
                cut = cuts.get(animal.casefold(), {})
                table = calculate_binned_performance(batch, trial_cut=cut)
                excluded_tables = []
                if cut.get("start_trial", 1) > 1:
                    excluded_tables.append(calculate_binned_performance(batch, trial_cut={
                        "start_trial": 1, "end_trial": cut["start_trial"] - 1}))
                if cut.get("end_trial") is not None:
                    excluded_tables.append(calculate_binned_performance(batch, trial_cut={
                        "start_trial": cut["end_trial"] + 1, "end_trial": None}))
                excluded = pd.concat(excluded_tables, ignore_index=True) if excluded_tables else table.iloc[:0].copy()
                session_table = calculate_binned_performance(batch) if cut else table
                fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharex=True,
                                         sharey=True, layout="constrained")
                figures.append(fig)
                record = dict(binned_performance=table, excluded_binned_performance=excluded,
                              methods={}, trial_cut=dict(cut))
                results[group][animal] = record
                x = ((table.trial_start + table.trial_end) / 2).to_numpy(dtype=float)
                for ax, method in zip(axes, ("overall", "balanced")):
                    y = table[f"{method}_pct"].to_numpy(dtype=float)
                    fit = fit_learning_curve(x, y)
                    record["methods"][method] = fit
                    ax.plot(x, y, "o-", color="#4477AA", ms=3, alpha=.65, label="25-trial bins")
                    if len(excluded):
                        excluded_x = (excluded.trial_start + excluded.trial_end) / 2
                        ax.plot(excluded_x, excluded[f"{method}_pct"], linestyle="none", marker="x",
                                color="#888888", ms=5, alpha=.7, label="Excluded 25-trial bins (not fitted)")
                    for session in session_table.attrs["session_starts"]:
                        start = session["trial_start"]
                        ax.axvline(start, color="#777777", ls="--", lw=.8, alpha=.5)
                        ax.annotate(f"sess{session['number']} · x={start}",
                                    xy=(start, .98), xycoords=ax.get_xaxis_transform(),
                                    xytext=(3, 0), textcoords="offset points",
                                    rotation=90, ha="left", va="top", fontsize=8,
                                    color="#555555",
                                    bbox=dict(facecolor="white", edgecolor="none", alpha=.7, pad=1))
                    if fit["parameters"] is not None:
                        finite = np.isfinite(y)
                        xx = np.linspace(x[finite].min(), x[finite].max(), 500)
                        ax.plot(xx, learning_sigmoid(xx, *fit["parameters"]),
                                color="#222222", label="Sigmoid fit")
                    for threshold, color in zip(THRESHOLDS, ("#59A14F", "#F28E2B", "#B07AA1")):
                        crossing = fit["crossings"][threshold]
                        ax.axhline(threshold, color=color, ls=":", alpha=.55)
                        if crossing is not None:
                            ax.plot(crossing, threshold, "o", color=color)
                            ax.vlines(crossing, 0, threshold, color=color, ls="--", alpha=.7)
                        label = (f"{threshold}%: trial {crossing:.1f}" if crossing is not None
                                 else f"{threshold}%: no crossing in observed range")
                        ax.plot([], [], color=color, ls="--", label=label)
                    if fit["parameters"] is None:
                        ax.text(.02, .03, fit["status"], transform=ax.transAxes, fontsize=9)
                    ax.set(title=method.capitalize(), xlabel="Cumulative trial position", ylim=(0, 102))
                    ax.grid(alpha=.2)
                    ax.legend(fontsize=8, loc="best")
                axes[0].set_ylabel("Performance (%)")
                attrs = table.attrs
                cut_label = (f"\nTrial cut: {cut.get('start_trial', 1)}–{cut.get('end_trial') or 'end'}"
                             f" ({cut.get('reason', '')})" if cut else "")
                fig.suptitle(f"{group} / {animal} — individual learning\n"
                             f"25-trial bins within sessions; {attrs['n_discarded_trials']} tail trials discarded; "
                             f"{len(attrs['missing_sessions'])} sessions missing trial data" + cut_label)
        return figures, results
    except Exception:
        for figure in figures:
            plt.close(figure)
        raise
