"""Finished-tab mean GO-by-sound workflows, using existing analysis functions."""
from pathlib import Path
import os
import tempfile
import numpy as np
import matplotlib.pyplot as plt
from behavior_functions import compute_mean_go_by_sound_from_pkls, run_nwb_batch_analysis, run_folder_batch_analysis, save_batch_dict
from behavior_plots import plot_mean_go_by_sound, plot_mean_go_by_sound_with_sigmoid

DEFAULT_DATASETS = [
    dict(key="sounds", server_folder="Y:/Data/Behavior/Sebastian/GoNoGo_FM_SC/2_PTs_CatchTrials/pkl_files",
         local_folder="C:/Users/seceball/Dropbox/__idA/BathellierLab/Behavior/_DATA/SC_fmGoNoGo_Catchs/",
         output_prefix="mean_GO_SOUNDS_across_mice"),
    dict(key="sounds_hf", server_folder="Y:/Data/Behavior/Sebastian/GoNoGo_HF_Eya/2_PTs_CatchTrials/pkl_files",
         local_folder="C:/Users/seceball/Dropbox/__idA/BathellierLab/Behavior/_DATA/Sounds_HF_withCatchs/",
         output_prefix="mean_GO_SOUNDS_HF_across_mice"),
]

DEFAULT_FM_REBUILD = dict(
    nwb_root="Y:/Data/Behavior/Sebastian/GoNoGo_FM_SC/2_PTs_CatchTrials",
    output_folder="Y:/Data/Behavior/Sebastian/GoNoGo_FM_SC/2_PTs_CatchTrials/pkl_files",
    animals=["2911", "2912", "2913", "2914"])

DEFAULT_HF_REBUILD = dict(
    folder_root="Y:/Data/Behavior/Sebastian/GoNoGo_HF_Eya/2_PTs_CatchTrials",
    protocol_folder="Eya_HfGoNoGo_withCatchss",
    output_folder="Y:/Data/Behavior/Sebastian/GoNoGo_HF_Eya/2_PTs_CatchTrials/pkl_files",
    animals=["M902", "M903", "M904", "M905"])


def rebuild_hf_pkls(config, runner=None, progress=lambda text: None):
    """Use the shared raw-folder engine with Licks scoring for HF animals."""
    runner = run_folder_batch_analysis if runner is None else runner
    root, output = Path(config["folder_root"]), Path(config["output_folder"])
    protocol = config["protocol_folder"]
    if not protocol or Path(protocol).name != protocol:
        raise ValueError("HF protocol_folder must be a folder name")
    animals = config["animals"]
    if not isinstance(animals, list) or not animals:
        raise ValueError("HF rebuild requires a non-empty animals list")
    saved, errors = [], []
    for animal in animals:
        animal = str(animal).strip()
        if not animal.startswith("M") or not animal[1:].isdigit():
            raise ValueError("HF animal IDs must be M followed by digits")
        try:
            progress(f"Rebuilding HF PKL: {animal}")
            batch = runner(folder_root=root / animal / protocol, animal_name=animal,
                           hit_source="Licks", continue_on_error=False)
            failed = [key for key, data in batch.get("performance_by_session", {}).items()
                      if isinstance(data, dict) and "error" in data]
            if failed:
                raise ValueError(f"{len(failed)} sessions failed; existing PKL retained: {', '.join(failed)}")
            if not batch.get("hit_by_sound"):
                raise ValueError("No hit-by-sound results; existing PKL retained")
            output.mkdir(parents=True, exist_ok=True)
            target = output / f"animal_{animal}_batch_dict.pkl"
            descriptor, temporary = tempfile.mkstemp(prefix=target.stem + ".", suffix=".tmp", dir=output)
            os.close(descriptor)
            try:
                save_batch_dict(batch, Path(temporary))
                os.replace(temporary, target)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
            saved.append(str(target))
            progress(f"Saved rebuilt PKL: {target}")
        except Exception as exc:
            error = f"{animal}: {exc}"
            errors.append(error)
            progress(f"HF rebuild failed: {error}")
    return saved, errors


def rebuild_fm_pkls(config, progress=lambda text: None):
    """Reanalyse each animal with IR; replace each PKL only after a complete run."""
    root, output = Path(config["nwb_root"]), Path(config["output_folder"])
    animals = config["animals"]
    if not isinstance(animals, list) or not animals:
        raise ValueError("FM rebuild requires a non-empty animals list")
    saved, errors = [], []
    for animal in animals:
        animal = str(animal).strip()
        if not animal.isdigit():
            raise ValueError("FM animal IDs must contain digits only")
        try:
            progress(f"Rebuilding FM PKL: M{animal}")
            batch = run_nwb_batch_analysis(nwb_root=root / f"M{animal}", animal_name=animal,
                                           hit_source="IR", continue_on_error=False)
            if not batch.get("hit_by_sound"):
                raise ValueError("No hit-by-sound results; existing PKL retained")
            output.mkdir(parents=True, exist_ok=True)
            target = output / f"animal_{animal}_batch_dict.pkl"
            descriptor, temporary = tempfile.mkstemp(prefix=target.stem + ".", suffix=".tmp", dir=output)
            os.close(descriptor)
            try:
                save_batch_dict(batch, Path(temporary))
                os.replace(temporary, target)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
            saved.append(str(target))
            progress(f"Saved rebuilt PKL: {target}")
        except Exception as exc:
            error = f"M{animal}: {exc}"
            errors.append(error)
            progress(f"FM rebuild failed: {error}")
    return saved, errors


def plot_finished_go_comparison(results):
    """Overlay stored group means and their existing sigmoid fits."""
    labels = (("sounds", "FM_PTsCatch", "#4477AA"), ("sounds_hf", "HF_PTsCatch", "#CC6677"))
    for key, label, _ in labels:
        if key not in results or results[key].get("fit_result") is None:
            raise ValueError(f"Run {label} successfully with a sigmoid fit before comparing.")
    figure, ax = plt.subplots(figsize=(9, 6), dpi=120, layout="constrained")
    comparison = {}
    for key, label, color in labels:
        record = results[key]
        group, fit = record["group_go"], record["fit_result"]
        x = np.asarray(group["sound_in_khz"], dtype=float)
        mean = np.asarray(group["mean_go_pct"], dtype=float)
        sem = np.asarray(group["sem_go_pct"], dtype=float)
        ax.errorbar(x, mean, yerr=sem, fmt="o", color=color, capsize=3,
                    label=f"{label}: mean ± SEM (n={len(group['mouse_names'])})")
        ax.plot(fit["fit_x"], fit["fit_y"], color=color, lw=2,
                label=f"{label} fit: midpoint={fit['params']['x_mid']:.2f}, R²={fit['r_squared']:.2f}")
        comparison[label] = dict(sound_x=x.copy(), mean_go_pct=mean.copy(), sem_go_pct=sem.copy(),
                                 mouse_names=list(group["mouse_names"]), fit_result=fit,
                                 source_folder=record["source_folder"])
    ax.set(title="FM_PTsCatch vs HF_PTsCatch — GO by sound", xlabel="Sound", ylabel="GO trials (%)")
    ax.grid(axis="y", alpha=.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9)
    return figure, comparison


def load_finished_go_dataset(dataset):
    """Use server folder first, falling back locally when no server PKLs exist."""
    for key in ("server_folder", "local_folder"):
        candidate = dataset.get(key)
        if not candidate:
            continue
        folder = Path(candidate)
        if folder.is_dir() and any(folder.glob("*.pkl")):
            return folder, compute_mean_go_by_sound_from_pkls(folder)
    raise FileNotFoundError(f"No batch PKLs found in server/local folders for {dataset['key']}")


def plot_finished_go_dataset(group_go, folder, prefix):
    """Create both requested figures; preserve plots even when saving/fitting fails."""
    folder = Path(folder)
    if Path(prefix).name != prefix or not prefix:
        raise ValueError("Output prefix must be a filename, not a path")
    figures, paths, errors = [], [], []
    figure, _ = plot_mean_go_by_sound(group_go, title="Mean GO by sound across mice")
    figures.append(figure)
    png = folder / f"{prefix}.png"
    try:
        figure.savefig(png, dpi=300, bbox_inches="tight", facecolor="white")
        paths.append(str(png))
    except OSError as exc:
        errors.append(f"Could not save {png}: {exc}")
    fit = None
    try:
        figure, _, fit = plot_mean_go_by_sound_with_sigmoid(group_go, title="Mean GO by sound across mice")
        figures.append(figure)
    except (ValueError, RuntimeError) as exc:
        errors.append(f"Sigmoid fit unavailable: {exc}")
    if fit is not None:
        pdf = folder / f"{prefix}_withsigmoid.pdf"
        try:
            figure.savefig(pdf, dpi=300, bbox_inches="tight", facecolor="white")
            paths.append(str(pdf))
        except OSError as exc:
            errors.append(f"Could not save {pdf}: {exc}")
    return dict(group_go=group_go, fit_result=fit, figures=figures,
                source_folder=str(folder), saved_paths=paths, warnings=errors)
