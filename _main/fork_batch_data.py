"""Persist compact, trial-aligned IR fork data and upgrade legacy batch PKLs."""
from pathlib import Path
import os
import pickle
import shutil
import tempfile
import numpy as np
import pandas as pd


def trial_fork_fields(summary, n_trials):
    """NaN means no analysis; zero means analyzed with no fork occupancy."""
    durations = np.full(n_trials, np.nan)
    fields = dict(fork_duration_ms=durations, fork_analysis_version=1)
    if summary is None:
        fields["fork_analysis_status"] = "not_applicable_dmts"
        return fields
    trials = summary["trials"]
    indices = trials["trial"].to_numpy(dtype=int) - 1
    if np.any(indices < 0) or np.any(indices >= n_trials) or len(set(indices)) != len(indices):
        raise ValueError("Invalid fork trial alignment")
    durations[indices] = trials["fork_duration_ms"].to_numpy(dtype=float)
    fields.update(fork_analysis_status="complete", fork_stay_threshold_ms=summary["stay_threshold_ms"],
                  fork_sample_rate_hz=summary["sample_rate_hz"],
                  fork_source_path=summary["file"], fork_session_start_time=summary.get("session_start_time"))
    return fields


def saved_fork_summary(path, performance, data):
    """Rebuild the group session format without opening source files."""
    if data.get("fork_analysis_status") == "not_applicable_dmts":
        return None
    types = np.asarray(data["trial_type"], dtype=float)
    durations = np.asarray(data["fork_duration_ms"], dtype=float)
    if types.ndim != 1 or durations.shape != types.shape:
        raise ValueError("Saved fork duration and trial type shapes differ")
    if np.any(np.isinf(durations)) or np.any(durations[np.isfinite(durations)] < 0):
        raise ValueError("Invalid saved fork durations")
    threshold = float(data["fork_stay_threshold_ms"])
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("Invalid saved fork threshold")
    keep = np.isfinite(durations) & np.isin(types, [1, 2])
    if not keep.any():
        raise ValueError("No eligible Go/NoGo trials with fork analysis")
    go = types[keep] == 1
    responded = durations[keep] >= threshold
    trials = pd.DataFrame(dict(trial=np.flatnonzero(keep) + 1, trial_type=types[keep].astype(int),
        fork_duration_ms=durations[keep], responded=responded,
        outcome=np.where(go, np.where(responded, "Hit", "Miss"),
                         np.where(responded, "FalseAlarm", "Correct"))))
    n_go, n_nogo = int(go.sum()), int((~go).sum())
    hits, crs = int((go & responded).sum()), int((~go & ~responded).sum())
    return dict(file=data.get("fork_source_path", str(path)), original_source_path=str(path),
        session_start_time=data.get("fork_session_start_time") or performance.get("session_start_time"),
        stay_threshold_ms=threshold, sample_rate_hz=data["fork_sample_rate_hz"],
        n_recorded_trials=len(types), n_analyzed_trials=len(trials), n_go=n_go, n_nogo=n_nogo,
        HIT=hits, CR=crs, hit_pct=100 * hits / n_go if n_go else np.nan,
        cr_pct=100 * crs / n_nogo if n_nogo else np.nan,
        performance_pct=100 * (hits + crs) / len(trials), trials=trials)


def upgrade_batch_fork_data(filename, reader=None):
    """Atomically enrich a legacy PKL; keep an original backup; retry failures later."""
    if reader is None:
        from group_file_export import extract_fork_summary
        reader = extract_fork_summary
    path = Path(filename).resolve()
    with path.open("rb") as stream:
        payload = pickle.load(stream)
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ValueError("Expected a version 1 animal batch export")
    trial_data = payload["trial_performance_by_file"]
    updated, errors = 0, []
    for source, performance in payload["performance_by_file"].items():
        if not isinstance(performance, dict) or "error" in performance:
            continue
        data = trial_data.get(source)
        if data is None:
            errors.append(f"{source}: missing per-trial data")
            continue
        if "fork_duration_ms" in data:
            continue
        try:
            session_path = Path(source)
            if not session_path.is_absolute():
                session_path = path.parent / session_path
            summary = reader(session_path)
            types = np.asarray(data["trial_type"])
            if summary is not None:
                if summary["n_recorded_trials"] != len(types):
                    raise ValueError("Source trial count differs from saved batch")
                indices = summary["trials"]["trial"].to_numpy(dtype=int) - 1
                if not np.array_equal(types[indices], summary["trials"]["trial_type"].to_numpy()):
                    raise ValueError("Source trial types differ from saved batch")
            trial_data[source] = dict(data, **trial_fork_fields(summary, len(types)))
            updated += 1
        except Exception as exc:
            errors.append(f"{source}: {exc}")
    if updated:
        backup = path.with_suffix(path.suffix + ".before_fork.bak")
        if not backup.exists():
            shutil.copy2(path, backup)
        descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
        try:
            with os.fdopen(descriptor, "wb") as stream:
                pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
    return payload, updated, errors
