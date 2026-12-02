"""Beginning/end fork-duration distributions from saved animal batch data."""
import numpy as np
import matplotlib.pyplot as plt
from individual_learning import assigned_animal_batches


def training_fork_windows(batch, window_trials=150):
    """Select first/last condition trials, then exclude unavailable durations."""
    if not isinstance(window_trials, int) or isinstance(window_trials, bool) or window_trials < 1:
        raise ValueError("window_trials must be a positive integer")
    types, durations = [], []
    for session in batch["performance_by_file"]:
        data = batch["trial_performance_by_file"].get(session)
        if data is None or "fork_duration_ms" not in data:
            raise ValueError(f"Missing saved fork data: {session}. Use Update selected PKLs: fork data.")
        if data.get("fork_analysis_status") == "not_applicable_dmts":
            continue
        trial_type = np.asarray(data["trial_type"], dtype=float)
        duration = np.asarray(data["fork_duration_ms"], dtype=float)
        if trial_type.ndim != 1 or duration.shape != trial_type.shape:
            raise ValueError(f"Invalid fork trial array shapes: {session}")
        types.append(trial_type)
        durations.append(duration)
    types = np.concatenate(types) if types else np.array([])
    durations = np.concatenate(durations) if durations else np.array([])
    result = {}
    for name, code in (("Go", 1), ("NoGo", 2)):
        values = durations[types == code]
        n = min(window_trials, len(values))
        windows = {}
        for label, chosen in (("Beginning", values[:n]), ("End", values[-n:] if n else values[:0])):
            valid = np.isfinite(chosen) & (chosen >= 0)
            windows[label] = dict(values=chosen[valid], n_selected=n,
                                  n_excluded=int((~valid).sum()))
        result[name] = dict(windows=windows, n_total=len(values),
                            overlap_trials=max(0, 2 * n - len(values)))
    return result


def summarize_group_fork_averages(results):
    """Summarize saved windows with equal animal weights, without plotting."""
    if not results:
        raise ValueError("Open individual fork-duration plots first.")
    summary = {}
    for group, animals in results.items():
        summary[group] = {}
        for condition in ("Go", "NoGo"):
            summary[group][condition] = {}
            for period in ("Beginning", "End"):
                means, excluded = {}, []
                for animal, record in animals.items():
                    values = np.asarray(record[condition]["windows"][period]["values"], dtype=float)
                    values = values[np.isfinite(values) & (values >= 0)]
                    if len(values):
                        means[animal] = float(values.mean())
                    else:
                        excluded.append(animal)
                values = np.array(list(means.values()))
                summary[group][condition][period] = dict(individual_means=means, excluded=excluded,
                    n=len(values), mean=float(values.mean()) if len(values) else np.nan,
                    sem=float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else np.nan)
    return summary


def plot_group_fork_averages(results):
    """Compare animal mean durations; animals have equal weight within groups."""
    summary = summarize_group_fork_averages(results)
    fig, axes = plt.subplots(1, 2, figsize=(max(11, len(results) * 4), 5),
                             sharey=True, layout="constrained")
    for ax, condition in zip(axes, ("Go", "NoGo")):
        for index, (group, records) in enumerate(summary.items()):
            periods = records[condition]
            animals = sorted(set().union(*(r["individual_means"] for r in periods.values())))
            jitter = dict(zip(animals, np.linspace(-.06, .06, len(animals))))
            for animal in animals:
                if all(animal in periods[p]["individual_means"] for p in ("Beginning", "End")):
                    ax.plot([index - .18 + jitter[animal], index + .18 + jitter[animal]],
                            [periods[p]["individual_means"][animal] for p in ("Beginning", "End")],
                            color="#999999", alpha=.4, lw=.8, zorder=1)
            for period, offset, color in (("Beginning", -.18, "#4477AA"), ("End", .18, "#CC6677")):
                stat = periods[period]
                for animal, mean in stat["individual_means"].items():
                    ax.scatter(index + offset + jitter[animal], mean, color=color, alpha=.7, s=24, zorder=2)
                if stat["n"]:
                    ax.errorbar(index + offset, stat["mean"],
                                yerr=stat["sem"] if stat["n"] > 1 else None,
                                fmt="D", color=color, markeredgecolor="black", capsize=5, zorder=3,
                                label=period + " mean ± SEM" if index == 0 else None)
                ax.text(index + offset, .02, f"n={stat['n']}", ha="center", fontsize=8,
                        color=color, transform=ax.get_xaxis_transform())
        ax.set_xticks(range(len(summary)), list(summary))
        ax.set(title=condition, ylim=(0, None))
        ax.grid(axis="y", alpha=.2)
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(fontsize=8)
    axes[0].set_ylabel("Mean fork duration per animal (ms)")
    fig.suptitle("Beginning vs end of training — group averages\n"
                 "First/last 150 trials per condition; dots = animals; equal animal weight; SEM requires ≥2 animals")
    return fig, summary


def plot_training_fork_distributions(exports, assignments, window_trials=150):
    """One figure per animal, Go/NoGo panels overlaying beginning and end."""
    batches = assigned_animal_batches(exports, assignments)
    figures, results, warnings = [], {}, []
    try:
        for group, animals in batches.items():
            for animal, batch in animals.items():
                try:
                    record = training_fork_windows(batch, window_trials)
                except (ValueError, KeyError, TypeError) as exc:
                    warnings.append(f"{group} / {animal}: {exc}")
                    continue
                all_values = [w["values"] for cond in record.values() for w in cond["windows"].values()
                              if len(w["values"])]
                if not all_values:
                    warnings.append(f"{group} / {animal}: no valid fork durations in selected windows")
                    continue
                results.setdefault(group, {})[animal] = record
                bins = np.histogram_bin_edges(np.concatenate(all_values), bins=30)
                fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True,
                                         layout="constrained")
                figures.append(fig)
                for ax, (condition, data) in zip(axes, record.items()):
                    for (label, window), color in zip(data["windows"].items(), ("#4477AA", "#CC6677")):
                        values = window["values"]
                        legend = f"{label}: n={len(values)}/{window['n_selected']}"
                        if len(values):
                            ax.hist(values, bins=bins, weights=np.full(len(values), 100 / len(values)),
                                    alpha=.4, color=color, edgecolor=color, label=legend)
                            ax.axvline(values.mean(), color=color, ls="--",
                                       label=f"{label} mean: {values.mean():.1f} ms")
                        else:
                            ax.plot([], [], color=color, label=legend + " (no valid data)")
                    notes = []
                    if data["n_total"] < window_trials:
                        notes.append(f"Only {data['n_total']} condition trials available")
                    if data["overlap_trials"]:
                        notes.append(f"Beginning/end overlap: {data['overlap_trials']} trials")
                    excluded = sum(w["n_excluded"] for w in data["windows"].values())
                    if excluded:
                        notes.append("Unavailable/invalid durations excluded; counts in legend")
                    if notes:
                        ax.text(.02, .98, "\n".join(notes), transform=ax.transAxes, va="top", fontsize=8,
                                bbox=dict(facecolor="white", edgecolor="none", alpha=.8))
                    ax.set(title=condition, xlabel="Fork duration (ms)")
                    ax.grid(axis="y", alpha=.2)
                    ax.legend(fontsize=8, loc="upper right")
                axes[0].set_ylabel("Trials within window (%)")
                fig.suptitle(f"{group} / {animal} — beginning vs end of training\n"
                             f"First and last {window_trials} trials per condition (stored session order)")
        if not figures:
            raise ValueError("No animals with usable saved fork data. " + "; ".join(warnings[:5]))
        return figures, results, warnings
    except Exception:
        for fig in figures:
            plt.close(fig)
        raise
