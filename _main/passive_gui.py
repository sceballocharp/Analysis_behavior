"""Passive NWB loading and trial-aligned lick plots."""
from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import ttk, filedialog, scrolledtext, messagebox

import h5py
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk


def passive_lick_channels(data):
    return sorted(path.rsplit("/", 1)[0] for path in data
                  if path.startswith("acquisition/") and path.endswith("/data")
                  and "lick" in path.casefold())


def passive_signal(data, channel):
    """Decode an NWB TimeSeries using its own timing and conversion."""
    entry = data[channel + "/data"]
    values = np.asarray(entry["data"], dtype=float).reshape(-1)
    timing = data.get(channel + "/timestamps")
    if timing is not None:
        times = np.asarray(timing["data"], dtype=float)
    else:
        timing = data.get(channel + "/starting_time")
        rate = float(timing["attrs"].get("rate", 0)) if timing else 0
        if not np.isfinite(rate) or rate <= 0:
            raise ValueError(f"{channel}: missing valid sampling timing.")
        times = float(timing["data"]) + np.arange(len(values))/rate
    if times.shape != values.shape or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError(f"{channel}: invalid timestamps.")
    values = values * float(entry["attrs"].get("conversion", 1)) + float(entry["attrs"].get("offset", 0))
    return times, values, str(entry["attrs"].get("unit", ""))


def passive_lick_trials(data, channel, window_s=5.0, threshold=0.5):
    """Return lick onsets relative to trial start, respecting recorded timing."""
    if not np.isfinite(window_s) or window_s <= 0 or not np.isfinite(threshold):
        raise ValueError("Enter a positive time window and a finite lick threshold.")
    values = np.asarray(data[channel + "/data"]["data"], dtype=float).squeeze()
    if values.ndim != 1 or not len(values):
        raise ValueError("The lick channel must contain a nonempty one-dimensional signal.")
    timestamp = data.get(channel + "/timestamps")
    if timestamp is not None:
        times = np.asarray(timestamp["data"], dtype=float)
    else:
        timing = data.get(channel + "/starting_time")
        if timing is None:
            raise ValueError("The lick channel has no timestamps or sampling rate.")
        rate = float(timing["attrs"].get("rate", 0))
        if not np.isfinite(rate) or rate <= 0:
            raise ValueError("The lick channel sampling rate must be positive.")
        times = float(timing["data"]) + np.arange(len(values)) / rate
    if times.shape != values.shape or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("The lick channel has invalid timestamps.")
    entry = data[channel + "/data"]
    values = values * float(entry["attrs"].get("conversion", 1)) + float(entry["attrs"].get("offset", 0))
    starts_entry = data.get("intervals/trials/start_time")
    if starts_entry is None:
        raise ValueError("This NWB file has no intervals/trials/start_time table.")
    starts = np.asarray(starts_entry["data"], dtype=float)
    if starts.ndim != 1 or not len(starts) or not np.isfinite(starts).all() or np.any(np.diff(starts) <= 0):
        raise ValueError("Trial start times are missing or invalid.")
    ends = np.minimum(starts + window_s, np.r_[starts[1:], np.inf])
    stops_entry = data.get("intervals/trials/stop_time")
    if stops_entry is not None:
        stops = np.asarray(stops_entry["data"], dtype=float)
        if stops.shape != starts.shape or not np.isfinite(stops).all() or np.any(stops <= starts):
            raise ValueError("Trial stop times are invalid.")
        ends = np.minimum(ends, stops)
    active = np.isfinite(values) & (values > threshold)
    # A pulse lasting several samples represents one lick.
    onsets = times[active & ~np.r_[False, active[:-1]]]
    rows = [onsets[np.searchsorted(onsets, start):np.searchsorted(onsets, end)] - start
            for start, end in zip(starts, ends)]
    coverage = np.maximum(0, np.minimum(ends, times[-1]) - starts)
    return rows, coverage


def plot_passive_licks(data, channel, window_s=5.0, threshold=0.5, plot_layout=None):
    rows, coverage = passive_lick_trials(data, channel, window_s, threshold)
    reward_channel = "acquisition/Reward"
    reward_rows = None
    if reward_channel + "/data" in data:
        # Reward is a recorded digital pulse: mark its rising edge once.
        reward_rows, _ = passive_lick_trials(data, reward_channel, window_s, 0.5)
    layout = plot_layout or {}
    dpi = float(layout.get("dpi", 100))
    starts = np.asarray(data["intervals/trials/start_time"]["data"], dtype=float)
    sound_entry = data.get("intervals/trials/sound_ids")
    sound_ids = np.asarray(sound_entry["data"]) if sound_entry is not None else np.zeros(len(rows), dtype=int)
    if sound_ids.shape != starts.shape:
        raise ValueError("Sound IDs do not match the trial table.")
    groups = np.unique(sound_ids)
    # Normalize by all trial licks in the condition, including those outside
    # the displayed time window. Thus a cropped histogram can sum to <100%.
    stops_entry = data.get("intervals/trials/stop_time")
    if stops_entry is not None:
        full_window = max(window_s, float(np.max(np.asarray(stops_entry["data"]) - starts)))
    else:
        timing = data.get(channel + "/timestamps")
        if timing is not None:
            recording_end = float(np.asarray(timing["data"])[-1])
        else:
            timing = data[channel + "/starting_time"]
            recording_end = float(timing["data"]) + len(data[channel + "/data"]["data"]) / float(timing["attrs"]["rate"])
        full_window = max(window_s, recording_end - float(starts[0]))
    all_rows, _ = passive_lick_trials(data, channel, full_window, threshold)
    sound_path = "stimulus/presentation/SoundCopy"
    sound = data.get(sound_path + "/data")
    sound_values = sound_times = None
    if sound is not None:
        sound_values = np.asarray(sound["data"], dtype=float).squeeze()
        if sound_values.ndim != 1:
            raise ValueError("SoundCopy must be a one-dimensional recording.")
        sound_values = sound_values * float(sound["attrs"].get("conversion", 1)) + float(sound["attrs"].get("offset", 0))
        timestamps = data.get(sound_path + "/timestamps")
        if timestamps is not None:
            sound_times = np.asarray(timestamps["data"], dtype=float)
        else:
            timing = data.get(sound_path + "/starting_time")
            if timing is None or float(timing["attrs"].get("rate", 0)) <= 0:
                raise ValueError("SoundCopy is missing valid sampling timing.")
            sound_times = float(timing["data"]) + np.arange(len(sound_values)) / float(timing["attrs"]["rate"])
        if sound_times.shape != sound_values.shape or not np.isfinite(sound_times).all() or np.any(np.diff(sound_times) <= 0):
            raise ValueError("SoundCopy has invalid timestamps.")
    figure = Figure(figsize=(len(groups)*float(layout.get("subplot_width_px", 600))/dpi,
                             (5/3)*float(layout.get("subplot_height_px", 400))/dpi),
                    dpi=dpi, constrained_layout=True)
    axes = figure.subplots(3, len(groups), squeeze=False, sharex=True,
                           gridspec_kw={"height_ratios": [1, 3, 1]})
    from matplotlib.ticker import MaxNLocator
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], color="black", linewidth=.8, label="Lick onset")]
    if reward_rows is not None:
        handles.append(Line2D([0], [0], color="#E69F00", linewidth=1.5, label="Reward delivery"))
    for column, sound_id in enumerate(groups):
        top, ax, histogram = axes[:, column]
        selected = np.flatnonzero(sound_ids == sound_id)
        first = int(selected[0])
        top.set_title(f"Sound ID {sound_id} · {len(selected)} trials" if sound_entry is not None else "Sound")
        top.set_ylabel("SoundCopy")
        if sound_values is not None:
            left, right = np.searchsorted(sound_times, [starts[first], starts[first] + window_s])
            top.plot(sound_times[left:right] - starts[first], sound_values[left:right],
                     color="#4C78A8", linewidth=.6)
            top.text(.99, .95, f"Example: trial {first+1}", transform=top.transAxes,
                     ha="right", va="top", fontsize=8)
        else:
            top.text(.5, .5, "Sound recording unavailable", transform=top.transAxes, ha="center")
        for index, trial in enumerate(selected, 1):
            ax.axhspan(index-.5, index+.5, xmin=coverage[trial]/window_s, xmax=1,
                       facecolor="#EEEEEE", edgecolor="none")
            ax.vlines(rows[trial], index-.4, index+.4, color="black", linewidth=.8)
            if reward_rows is not None:
                ax.vlines(reward_rows[trial], index-.5, index+.5,
                          color="#E69F00", linewidth=1.5, zorder=3)
        ax.set(xlim=(0, window_s), ylim=(len(selected)+.5, .5),
               ylabel="Trial number (session)")
        ticks = np.unique(np.linspace(0, len(selected)-1, min(8, len(selected)), dtype=int))
        ax.set_yticks(ticks+1, labels=[str(selected[t]+1) for t in ticks])
        total_licks = sum(len(all_rows[trial]) for trial in selected)
        displayed_licks = np.concatenate([rows[trial] for trial in selected])
        edges = np.arange(0, window_s, .1)
        edges = np.r_[edges, window_s]
        counts, _ = np.histogram(displayed_licks, bins=edges)
        percentages = counts * (100.0 / total_licks) if total_licks else np.zeros(len(counts))
        histogram.bar(edges[:-1], percentages, width=np.diff(edges), align="edge",
                      color="#4C78A8", edgecolor="none")
        histogram.set(xlabel="Time from trial start (s)", ylabel="All licks (%)", ylim=(0, None))
        histogram.text(.99, .95, f"N = {total_licks} licks · 100 ms bins", transform=histogram.transAxes,
                       ha="right", va="top", fontsize=8)
        histogram.grid(axis="y", alpha=.2)
        if reward_rows is None:
            ax.text(1, 1.02, "Reward signal unavailable", transform=ax.transAxes,
                    ha="right", fontsize=8, color="#666666")
    axes[1, -1].legend(handles=handles, loc="upper right")
    ymax = max(ax.get_ylim()[1] for ax in axes[2])
    for ax in axes[2]:
        ax.set_ylim(0, ymax)
    figure.suptitle(f"Licks across trials — {channel.split('/')[-1]}")
    return figure


def load_passive_file(filename):
    """Materialize recording datasets without imposing behavioral trial fields."""
    data = {}
    with h5py.File(filename, "r") as handle:
        if "nwb_version" not in handle.attrs:
            raise ValueError("The selected file is not an NWB recording (missing nwb_version).")
        for name in ("acquisition", "stimulus", "intervals", "processing", "general",
                     "session_start_time", "session_description", "identifier"):
            item = handle.get(name)
            if item is None:
                continue
            if isinstance(item, h5py.Dataset):
                data[name] = item[()]
            else:
                def read_dataset(path, dataset):
                    if isinstance(dataset, h5py.Dataset):
                        data[f"{name}/{path}"] = {
                            "data": dataset[()], "attrs": dict(dataset.attrs),
                        }
                item.visititems(read_dataset)
    return data


class PassivePanel:
    def __init__(self, app):
        self.app = app
        self.root = app.root
        self.filename = tk.StringVar(value="")
        self.status_var = tk.StringVar(value="Choose an NWB file")
        self.data = None
        self.busy = False
        self.generation = 0
        self.viewer = None
        self.tab = ttk.Frame(app.main_notebook)
        app.main_notebook.add(self.tab, text="Passive")
        self.notebook = ttk.Notebook(self.tab, height=0)
        self.notebook.pack(fill="x")
        self.notebook.add(ttk.Frame(self.notebook), text="File")
        self.split = ttk.Panedwindow(self.tab, orient="horizontal")
        self.split.pack(fill="both", expand=True)
        left = ttk.Frame(self.split, width=360, padding=(10, 8, 10, 0))
        right = ttk.Frame(self.split, padding=(10, 8, 0, 0))
        self.split.add(left, weight=1)
        self.split.add(right, weight=3)
        ttk.Button(left, text="Browse NWB", command=self.browse).pack(fill="x")
        ttk.Label(left, textvariable=self.status_var, wraplength=300).pack(anchor="w", pady=6)
        ttk.Label(left, textvariable=self.filename, wraplength=300).pack(anchor="w")
        self.viewer_button = ttk.Button(left, text="Trial Viewer", command=self.open_viewer, state="disabled")
        self.viewer_button.pack(fill="x", pady=6)
        settings = ttk.LabelFrame(left, text="Licks across trials", padding=6)
        settings.pack(fill="x", pady=8)
        self.channel = tk.StringVar()
        self.channel_box = ttk.Combobox(settings, textvariable=self.channel, state="readonly")
        self.channel_box.pack(fill="x")
        self.window_s = tk.StringVar(value="5")
        self.threshold = tk.StringVar(value="0.5")
        for label, variable in (("Time window (s)", self.window_s), ("Lick threshold", self.threshold)):
            row = ttk.Frame(settings)
            row.pack(fill="x", pady=2)
            ttk.Label(row, text=label).pack(side="left")
            ttk.Entry(row, textvariable=variable, width=8).pack(side="right")
        ttk.Label(settings, text="Black: lick onset. Orange: reward delivery.\nGrey = outside trial or recording.",
                  wraplength=280).pack(anchor="w", pady=4)
        ttk.Label(left, text="Output").pack(anchor="w", pady=(10, 4))
        self.output = scrolledtext.ScrolledText(left, width=32, height=8, wrap="word",
                                               state="disabled")
        self.output.pack(fill="both", expand=True)
        ttk.Label(right, text="Plot").pack(anchor="w")
        figure = Figure(figsize=(6.5, 4.2), dpi=100)
        self.ax = figure.subplots()
        figure.tight_layout()
        self.canvas = FigureCanvasTkAgg(figure, right)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.canvas.mpl_connect("pick_event", self.on_pick)
        self.draw()

    def log(self, text):
        self.output.configure(state="normal")
        self.output.insert("end", text + "\n")
        self.output.see("end")
        self.output.configure(state="disabled")

    def browse(self):
        path = filedialog.askopenfilename(
            parent=self.root, title="Choose a Passive NWB file",
            initialdir=self.app.default_nwb_folder, filetypes=[("NWB files", "*.nwb")])
        if path:
            self.generation += 1
            self.filename.set(path)
            self.data, self.busy = None, False
            self.load()

    def on_pick(self, event):
        if event.artist.get_gid() == "passive_load":
            self.load()
        elif event.artist.get_gid() == "passive_licks":
            self.open_lick_plot()

    def open_lick_plot(self):
        if self.data is None:
            return
        try:
            figure = plot_passive_licks(self.data, self.channel.get(), float(self.window_s.get()),
                                        float(self.threshold.get()), self.app.preferences.get("plot_layout", {}))
        except Exception as exc:
            messagebox.showerror("Passive lick plot", str(exc), parent=self.root)
            return
        window = tk.Toplevel(self.root)
        window.title(f"Passive licks — {Path(self.filename.get()).name}")
        canvas = FigureCanvasTkAgg(figure, window)
        toolbar = NavigationToolbar2Tk(canvas, window, pack_toolbar=False)
        toolbar.pack(side="bottom", fill="x")
        canvas.get_tk_widget().pack(fill="both", expand=True)
        canvas.draw()

    def open_viewer(self):
        if self.data is None:
            return
        if self.viewer is not None and self.viewer.winfo_exists():
            self.viewer.lift()
            return
        data = self.data
        try:
            starts = np.asarray(data["intervals/trials/start_time"]["data"], dtype=float)
            if starts.ndim != 1 or not len(starts) or not np.isfinite(starts).all() or np.any(np.diff(starts) <= 0):
                raise ValueError("Invalid trial start times.")
            paths = passive_lick_channels(data) + [p for p in (
                "stimulus/presentation/SoundCopy", "acquisition/Reward",
                "acquisition/TrialType", "stimulus/presentation/WhichSound") if p + "/data" in data]
            signals = {p: passive_signal(data, p) for p in paths}
            signals = {p: s for p, s in signals.items() if len(s[0])}
            if not signals:
                raise ValueError("No supported passive signals found.")
            stop_entry = data.get("intervals/trials/stop_time")
            stops = (np.asarray(stop_entry["data"], dtype=float) if stop_entry is not None else
                     np.r_[starts[1:], max(s[0][-1] for s in signals.values())])
            if stops.shape != starts.shape or not np.isfinite(stops).all() or np.any(stops <= starts):
                raise ValueError("Invalid trial stop times.")
            threshold = float(self.threshold.get())
            if not np.isfinite(threshold):
                raise ValueError("Enter a finite lick threshold.")
        except Exception as exc:
            messagebox.showerror("Passive Trial Viewer", str(exc), parent=self.root)
            return
        window = tk.Toplevel(self.root)
        self.viewer = window
        window.title(f"Passive Trial Viewer — {Path(self.filename.get()).name}")
        window.geometry("1100x850")
        controls = ttk.Frame(window, padding=8)
        controls.pack(fill="x")
        index = tk.StringVar(value="1")
        status = tk.StringVar()
        ttk.Label(controls, text="Trial number:").pack(side="left")
        entry = ttk.Entry(controls, textvariable=index, width=8)
        entry.pack(side="left")
        figure = Figure(figsize=(10, 7), constrained_layout=True)
        axes = figure.subplots(len(signals), 1, sharex=True, squeeze=False)[:, 0]
        canvas = FigureCanvasTkAgg(figure, window)
        toolbar = NavigationToolbar2Tk(canvas, window, pack_toolbar=False)
        toolbar.pack(side="bottom", fill="x")
        canvas.get_tk_widget().pack(fill="both", expand=True)

        def render(delta=0):
            try:
                trial = int(index.get())-1
            except ValueError:
                trial = 0
            trial = min(max(trial+delta, 0), len(starts)-1)
            index.set(str(trial+1))
            start, stop = starts[trial], stops[trial]
            reward_times = np.array([])
            if "acquisition/Reward" in signals:
                times, values, _ = signals["acquisition/Reward"]
                active = np.isfinite(values) & (values > .5)
                onsets = times[active & ~np.r_[False, active[:-1]]]
                reward_times = onsets[(onsets >= start) & (onsets < stop)]-start
            for ax, (path, (times, values, unit)) in zip(axes, signals.items()):
                ax.clear()
                left, right = np.searchsorted(times, [start-.5, stop+.5])
                ax.step(times[left:right]-start, values[left:right], where="post", lw=.8, color="#4C78A8")
                ax.axvspan(0, stop-start, color="#4C78A8", alpha=.08)
                ax.axvline(0, color="green", ls="--", lw=1, label="Trial start")
                ax.axvline(stop-start, color="black", ls="--", lw=1, label="Trial end")
                for j, timestamp in enumerate(reward_times):
                    ax.axvline(timestamp, color="#E69F00", lw=1.5,
                               label="Recorded reward onset" if j == 0 else None)
                if path in passive_lick_channels(data):
                    ax.axhline(threshold, color="#777777", ls=":", label=f"Lick threshold: {threshold:g}")
                    active = np.isfinite(values) & (values > threshold)
                    onsets = times[active & ~np.r_[False, active[:-1]]]
                    onsets = onsets[(onsets >= start) & (onsets < stop)]-start
                    ax.plot(onsets, np.full(len(onsets), threshold), "|", color="black", markersize=8)
                ax.set_ylabel(path.split("/")[-1] + (f"\n{unit}" if unit else ""), fontsize=8)
                ax.grid(alpha=.2)
            axes[0].legend(loc="upper right", fontsize=7)
            axes[-1].set(xlabel="Time from trial start (s)", xlim=(-.5, stop-start+.5))
            details = []
            for key in ("trial_type", "sound_ids", "HMCF", "response_time"):
                field = data.get("intervals/trials/"+key)
                if field is not None and len(field["data"]) > trial:
                    value = field["data"][trial]
                    value = value.decode() if isinstance(value, bytes) else str(value)
                    details.append(f"{key}: {value}")
            status.set(f"{trial+1} / {len(starts)} | Session: {start:g}–{stop:g} s")
            figure.suptitle(f"Trial {trial+1} — " + " | ".join(details), fontsize=10)
            toolbar.update()
            canvas.draw()

        for label, command in (("Go", render), ("Previous", lambda: render(-1)), ("Next", lambda: render(1))):
            ttk.Button(controls, text=label, command=command).pack(side="left", padx=4)
        ttk.Label(controls, textvariable=status).pack(side="left", padx=8)
        entry.bind("<Return>", lambda event: render())
        def close():
            window.destroy()
            self.viewer = None
        window.protocol("WM_DELETE_WINDOW", close)
        render()

    def draw(self):
        self.ax.clear()
        self.ax.axis("off")
        if self.filename.get():
            loaded = self.data is not None
            self.app._canvas_button(
                16, 16, "Running..." if self.busy else "Loaded NWB file" if loaded else "Run NWB file",
                "passive_load", "#EEEEEE" if self.busy else "#F7FBFF" if loaded else "#F3FAF1",
                "#AAAAAA" if self.busy else "#4C78A8" if loaded else "#59A14F",
                enabled=not self.busy, ax=self.ax)
            if loaded and passive_lick_channels(self.data):
                self.app._canvas_button(182, 16, "Licks across trials", "passive_licks",
                                        "#F3FAF1", "#59A14F", ax=self.ax)
        self.app._draw_canvas_connections(self.ax)
        self.canvas.draw_idle()

    def load(self):
        if self.busy or not self.filename.get():
            return
        path, generation = self.filename.get(), self.generation
        if self.viewer is not None:
            self.viewer.destroy()
            self.viewer = None
        self.viewer_button.configure(state="disabled")
        self.busy, self.data = True, None
        self.status_var.set("Loading NWB file...")
        self.log(f"Loading: {path}")
        self.draw()
        messages = queue.Queue()

        def worker():
            try:
                messages.put((load_passive_file(path), None))
            except Exception as exc:
                messages.put((None, str(exc)))

        def poll():
            if generation != self.generation:
                return
            try:
                data, error = messages.get_nowait()
            except queue.Empty:
                self.root.after(100, poll)
                return
            self.busy = False
            self.data = data
            if error is not None:
                self.status_var.set("Loading failed; click Run NWB file to retry")
                self.log(f"Error: {error}")
            else:
                channels = passive_lick_channels(data)
                self.channel_box.configure(values=channels)
                self.channel.set(channels[0] if channels else "")
                if "intervals/trials/start_time" in data:
                    self.viewer_button.configure(state="normal")
                self.status_var.set(f"Loaded: {Path(path).name}")
                self.log(f"Loaded {len(data)} datasets from {Path(path).name}")
                if not channels:
                    self.log("No lick channel found in acquisition.")
            self.draw()

        threading.Thread(target=worker, daemon=True).start()
        self.root.after(100, poll)
