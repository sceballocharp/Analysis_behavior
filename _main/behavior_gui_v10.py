# -*- coding: utf-8 -*-

from pathlib import Path
from collections import Counter
from session_order import ordered_sessions, session_start_time
from animal_work import scan_sessions, discovery_status, discovery_complete, batch_complete
import threading
import queue
import math
import ast
import io
import traceback
from contextlib import redirect_stdout, redirect_stderr
import sys
import argparse
import json
import pickle
import re
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.transforms import Affine2D, ScaledTranslation
import numpy as np

CODE_folder = str(Path(__file__).resolve().parent)
sys.path.append(CODE_folder)

from behavior_functions import (
    load_session_data_fromFolder,
    load_session_data_fromFile,
    extract_performance,
    extract_hit_by_sound_IR,
    extract_hit_by_sound_licks,
    detect_ir_events,
    analyze_ir_by_trial,
    analyze_session_responses,
    analyze_lick_events_by_trial,
    find_nwb_files_for_animal,
    run_nwb_batch_analysis,
    run_folder_batch_analysis,
)
DEFAULT_SESSION_FOLDER = (
    r"C:/Users/seceball/Dropbox/__idA/BathellierLab/Behavior/_DATA/M588/20250526/112810_Data/"
)

DEFAULT_SESSION_FILE = (
    r"Y:/Bathellierlab_gaia/BASIL/BASIL_FAIR/BASILapp/NWB/SC_fmGO/"
)
DEFAULT_ANIMAL_NAME = ""

GUI_IMPORT_ERROR = None
if "--nogui" not in sys.argv:
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox, scrolledtext, ttk
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
    except Exception as exc:  # pragma: no cover - optional GUI deps
        GUI_IMPORT_ERROR = exc


def _get_plot_session_visualizations(force_agg: bool = False):
    if force_agg:
        import matplotlib
        matplotlib.use("Agg", force=True)
    from behavior_plots import plot_session_visualizations
    return plot_session_visualizations


class ScanMediaFoldersApp:
    def __init__(self, root, initial_folder: str | None = None, initial_file: str | None = None) -> None:
        self.root = root
        self.root.title("BEHAVIOR v10")
        window_width = 1500
        window_height = 800
        window_x = 0
        window_y = 0
        self.root.geometry(f"{window_width}x{window_height}+{window_x}+{window_y}")
        self.root.minsize(1200, 600)

        folder_startup_value = (initial_folder or "").strip() or DEFAULT_SESSION_FOLDER
        file_startup_value = (initial_file or "").strip() or DEFAULT_SESSION_FILE
        animal_startup_value = DEFAULT_ANIMAL_NAME
        print('__init__','folder_startup_value',folder_startup_value)
        print('__init__','file_startup_value',file_startup_value)
        
        self.folder_var = tk.StringVar(value=folder_startup_value)
        self.file_var = tk.StringVar(value=file_startup_value)
        self.animal_var = tk.StringVar(value=animal_startup_value)
        self.hit_source_var = tk.StringVar(value="IR")
        self.hit_source_status_var = tk.StringVar(value="Select an NWB file to detect its hit source.")
        self.active_input = "folder"
        self._single_input_selected = False
        self.nwb_groups: dict[str, list[Path]] = {}
        self.group_assignments = {}
        self.group_name_var = tk.StringVar(value="")
        self.group_exports = {}
        self.individual_learning_results = {}
        self.trials_to_criterion_data = {}
        self.training_fork_results = {}
        self.learning_criterion_method = "overall"
        self.learning_criterion_threshold = 75
        self.group_folder = None
        self.group_folders = []
        self.groups_loading = False
        self.group_folder_var = tk.StringVar(value="No folder selected")
        self.nwb_search_root = None
        self.nwb_loading = False
        self._gonogo_search_generation = 0
        self._gonogo_search_cancel = None
        self._gonogo_search_kind = None
        self.nwb_scanned_files: list[Path] = []
        self.nwb_group_var = tk.StringVar(value="")
        self.found_nwb_files: list[Path] = []
        self.found_session_folders: list[Path] = []
        self.batch_performance_by_file: dict[str, dict] = {}
        self.batch_trial_performance_by_file: dict[str, dict] = {}
        self.batch_trials_by_sound_id: dict[int, list[dict]] = {}
        self.batch_hit_by_sound: dict[int, dict] = {}
        self.current_folder_var = tk.StringVar(value="")
        self.status_var = tk.StringVar(value="Ready")
        self.is_running = False
        self._gonogo_batch_running = False
        self._gonogo_batch_generation = getattr(self, "_gonogo_batch_generation", 0) + 1
        self.scan_generation = 0
        self.trial_viewer_button: ttk.Button | None = None
        self.trial_viewer_window = None
        self.trial_viewer_canvas = None
        self.trial_viewer_toolbar = None
        self.trial_viewer_figure = None
        self.trial_plot_frame = None
        self.trial_index_var = None
        self.trial_viewer_status_var = None
        self.main_canvas_figure = None
        self.main_canvas = None
        self.main_canvas_ax = None
        self.main_canvas_pick_cid = None

        self.console_window = None
        self.console_namespace = {}
        self.console_session = None
        self.guide_window = None
        self.guide_settings_path = Path(CODE_folder) / "gui_preferences.json"
        try:
            preferences = json.loads(self.guide_settings_path.read_text(encoding="utf-8"))
            show_guide = preferences.get("show_guide_at_startup", True)
            if not isinstance(show_guide, bool):
                show_guide = True
        except (OSError, ValueError, AttributeError):
            preferences = {}
            show_guide = True
        self.preferences = preferences
        from gui_fonts import GuiFonts
        self.fonts = GuiFonts(preferences)
        self.fonts.apply(self.root)
        default_nwb_folder = preferences.get("default_nwb_folder", ".")
        self.default_nwb_folder = default_nwb_folder if isinstance(default_nwb_folder, str) and default_nwb_folder.strip() else "."
        self.show_guide_at_startup = tk.BooleanVar(value=show_guide)
        self._build_ui()
        self.folder_var.trace_add("write", lambda *_: self._sync_current_input_label())
        self.file_var.trace_add("write", lambda *_: self._sync_current_input_label())
        self._sync_current_input_label()
        self._write_output("GUI ready. Choose a folder or NWB file, then click its Run rectangle in the Plot panel.\n")

    def _save_guide_preference(self) -> None:
        try:
            self.preferences["show_guide_at_startup"] = self.show_guide_at_startup.get()
            self.guide_settings_path.write_text(
                json.dumps(self.preferences, indent=2),
                encoding="utf-8",
            )
        except OSError as exc:
            messagebox.showwarning(
                "Preference not saved",
                f"The guide setting applies for this session, but could not be saved:\n{exc}",
                parent=self.guide_window,
            )

    def _show_getting_started(self) -> None:
        if self.guide_window is not None and self.guide_window.winfo_exists():
            self.guide_window.deiconify()
            self.guide_window.lift()
            return
        window = tk.Toplevel(self.root)
        self.guide_window = window
        window.title("Getting started - BEHAVIOR v10")
        window.geometry("740x680")
        window.minsize(480, 360)
        frame = ttk.Frame(window, padding=20)
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text="Your first session", font=self.fonts.tk("guide_title")).pack(anchor="w")
        ttk.Label(frame, text="Follow these steps, then keep this guide open while you work.").pack(
            anchor="w", pady=(4, 12)
        )
        body = scrolledtext.ScrolledText(
            frame, wrap="word", font=self.fonts.tk("guide_body"), padx=12, pady=12,
            relief="flat", borderwidth=0, width=60, height=18,
        )
        body.pack(fill="both", expand=True)
        body.tag_configure("heading", font=self.fonts.tk("guide_heading"), foreground="#245783",
                           spacing1=12, spacing3=5)
        body.tag_configure("paragraph", spacing3=10)
        sections = [
            ("1. Choose a session", "Open the Folder or File tab. Click Browse FOLDER for a raw session folder, or Browse NWB for a .nwb file. Check the path under Current session folder before continuing."),
            ("2. Choose how hits are counted", "Under Hit source, choose IR for infrared sensor responses or Licks for lick responses. Choose the source appropriate for your experiment before clicking the Run rectangle in the Plot panel. To change it later, select the other source and run the analysis again."),
            ("3. Run the analysis", "Click the selected session rectangle labeled Run in the Plot panel. Status shows Running... while the session is processed. After a successful run, Output shows trial counts and analysis results, and Trial viewer becomes available. If an error appears, read the error message and Output, check your input, and try again."),
            ("4. Explore the results", "Read the summary in Output. In the Plot panel, click the colored boxes or dots for IR occupancy, Performance, or Hit by sound to open the available charts."),
            ("5. Look at individual trials", "Click Trial viewer after running a session. Use Previous and Next, or enter a Trial index and click Go. Indices start at 0, so index 0 is the first trial."),
            ("6. Keep your results", "In a separate plot window, use the Save icon on the Matplotlib toolbar to choose an image filename and location. The GUI has no CSV/JSON export button; those exports are available through terminal mode (--nogui with --outdir)."),
            ("Optional: analyze several sessions", "Open the Animal tab. Click Find NWB files and choose a parent folder; files are grouped by animal automatically. Choose a Detected animal and check its files in Output, then click Run All NWB Files in the canvas. For raw folders, enter Animal name, click Find folders, and click Run All Folders in the canvas. Use Batch performance in the Plot panel when it becomes available."),
            ("Need this guide again?", "Open Help > Getting started. Clear the checkbox below if you prefer to open the guide only when you need it."),
        ]
        for heading, paragraph in sections:
            body.insert("end", heading + "\n", "heading")
            body.insert("end", paragraph + "\n\n", "paragraph")
        body.configure(state="disabled")
        footer = ttk.Frame(frame)
        footer.pack(fill="x", pady=(14, 0))
        ttk.Checkbutton(
            footer, text="Show this guide at startup", variable=self.show_guide_at_startup,
            command=self._save_guide_preference,
        ).pack(side="left")
        ttk.Button(footer, text="Close guide", command=window.destroy).pack(side="right")
        window.bind("<Escape>", lambda _event: window.destroy())

    def _build_ui(self) -> None:
        """Assemble the main tabs from their layout, controls, and plot builders."""
        self._build_menu()

        self._build_main_tabs()

        controls_frame, right_frame, input_tab, meta_tab, groups_controls = self._build_gonogo_layout()

        self._build_gonogo_groups_controls(groups_controls)

        self._build_gonogo_input_controls(input_tab)

        self._build_gonogo_animal_controls(meta_tab)

        self._build_gonogo_output(controls_frame)

        self._build_gonogo_canvas(right_frame)

        from dmts_gui import DmtsPanel
        self.dmts = DmtsPanel(self)

        self._build_lever_panel()

        from passive_gui import PassivePanel
        self.passive = PassivePanel(self)

        self._configure_layout_reporting(controls_frame, right_frame)

    def _build_menu(self) -> None:
        """Add the application help menu."""
        menu_bar = tk.Menu(self.root)
        help_menu = tk.Menu(menu_bar, tearoff=False)
        help_menu.add_command(label="Getting started", command=self._show_getting_started)
        menu_bar.add_cascade(label="Help", menu=help_menu)
        self.root.configure(menu=menu_bar)

    def _build_main_tabs(self) -> None:
        """Create the header and top-level task tabs."""
        main_frame = ttk.Frame(self.root, padding=16)
        main_frame.pack(fill="both", expand=True)
        title_label = ttk.Label(
            main_frame,
            text="Behavior data analysis",
            font=self.fonts.tk("main_title"),
        )
        title_label.pack(anchor="w")

        description_label = ttk.Label(
            main_frame,
            text=(
                "Explore sessions and compare behavior across animals and groups."                
            ),
            wraplength=700,
        )
        description_label.pack(anchor="w", pady=(4, 14))

        self.main_notebook = ttk.Notebook(main_frame, style="Main.TNotebook")
        self.main_notebook.pack(fill="both", expand=True, pady=(0, 8))
        self.main_tab = ttk.Frame(self.main_notebook)
        self.main_notebook.add(self.main_tab, text="Go/noGo")

    def _build_gonogo_layout(self):
        """Create the Go/noGo tab strip, split panes, and control hosts."""
        # The subtab strip stays above both the full-width table and lower panels.
        notebook = ttk.Notebook(self.main_tab, height=0)
        self.notebook = notebook
        notebook.pack(fill="x")
        self.input_tab = ttk.Frame(notebook)
        self.animal_tab = ttk.Frame(notebook)
        self.groups_tab = ttk.Frame(notebook)
        self.finished_tab = ttk.Frame(notebook)
        notebook.add(self.input_tab, text="Folder or File")
        notebook.add(self.animal_tab, text="Animal")
        notebook.add(self.groups_tab, text="Groups")
        notebook.add(self.finished_tab, text="Finished")

        self.finished_panel = ttk.Frame(self.main_tab, padding=10)
        self.finished_figure = Figure(figsize=(12, 7), dpi=100, facecolor="white")
        self.finished_ax = self.finished_figure.add_axes([0, 0, 1, 1])
        self.finished_ax.set_axis_off()
        self._finished_mean_go_busy = False
        self.finished_mean_go_results = {}
        self.finished_canvas = FigureCanvasTkAgg(self.finished_figure, master=self.finished_panel)
        self.finished_canvas.mpl_connect("pick_event", self._handle_finished_canvas_pick)
        self.finished_canvas.draw()
        self.finished_canvas.get_tk_widget().pack(fill="both", expand=True)
        self._draw_finished_canvas()

        self.gonogo_vertical_split = ttk.Panedwindow(self.main_tab, orient="vertical")
        self.gonogo_vertical_split.pack(fill="both", expand=True)
        self.groups_table_panel = ttk.Frame(self.gonogo_vertical_split, padding=10, height=240)
        self._groups_table_height = 240
        self.layout_split = ttk.Panedwindow(self.gonogo_vertical_split, orient="horizontal")
        self.gonogo_vertical_split.add(self.layout_split, weight=1)
        controls_frame = ttk.Frame(self.layout_split, width=360, padding=(0, 8, 10, 0))
        right_frame = ttk.Frame(self.layout_split, padding=(10, 8, 0, 0))
        self.layout_split.add(controls_frame, weight=1)
        self.layout_split.add(right_frame, weight=3)
        self._initial_split_pending = True

        self.input_controls_host = ttk.Frame(controls_frame)
        self.input_controls_host.pack(fill="x")
        input_tab = ttk.Frame(self.input_controls_host, padding=10)
        meta_tab = ttk.Frame(self.input_controls_host, padding=10)
        groups_controls = ttk.Frame(self.input_controls_host, padding=10)
        self._gonogo_control_panels = {
            str(self.input_tab): input_tab,
            str(self.animal_tab): meta_tab,
            str(self.groups_tab): groups_controls,
        }
        input_tab.pack(fill="x")
        return controls_frame, right_frame, input_tab, meta_tab, groups_controls

    def _build_gonogo_groups_controls(self, groups_controls) -> None:
        """Build the group file table and assignment controls."""
        folder_buttons = ttk.Frame(self.groups_table_panel)
        folder_buttons.pack(anchor="w")
        ttk.Button(folder_buttons, text="Select PKL folder", command=self._load_group_folder).pack(side="left")
        ttk.Button(folder_buttons, text="Add PKL folder", command=lambda: self._load_group_folder(append=True)).pack(side="left", padx=(6, 0))
        ttk.Button(folder_buttons, text="Update selected PKLs: fork data", command=self._upgrade_selected_fork_data).pack(side="left", padx=(6, 0))
        ttk.Label(self.groups_table_panel, textvariable=self.group_folder_var, wraplength=1300).pack(anchor="w", pady=(6, 8))
        group_list_frame = ttk.Frame(self.groups_table_panel)
        group_list_frame.pack(fill="both", expand=True)
        self.group_file_list = ttk.Treeview(
            group_list_frame, columns=("animal", "file", "sessions", "trials", "group"), show="headings", height=5, selectmode="extended",
        )
        for key, label, width in (("animal", "Animal", 120), ("file", "PKL file", 400),
                                  ("sessions", "Sessions", 90), ("trials", "Trials", 90), ("group", "Group", 140)):
            self.group_file_list.heading(key, text=label)
            self.group_file_list.column(key, width=width, stretch=key == "file")
        group_scroll = ttk.Scrollbar(group_list_frame, orient="vertical", command=self.group_file_list.yview)
        self.group_file_list.configure(yscrollcommand=group_scroll.set)
        group_horizontal = ttk.Scrollbar(group_list_frame, orient="horizontal", command=self.group_file_list.xview)
        self.group_file_list.configure(xscrollcommand=group_horizontal.set)
        group_list_frame.columnconfigure(0, weight=1)
        group_list_frame.rowconfigure(0, weight=1)
        self.group_file_list.grid(row=0, column=0, sticky="nsew")
        group_scroll.grid(row=0, column=1, sticky="ns")
        group_horizontal.grid(row=1, column=0, sticky="ew")
        assignment_controls = ttk.Frame(groups_controls)
        assignment_controls.pack(fill="x", pady=(8, 0))
        ttk.Label(assignment_controls, text="Group:").pack(anchor="w")
        self.group_name_selector = ttk.Combobox(assignment_controls, textvariable=self.group_name_var, width=20)
        self.group_name_selector.pack(fill="x", pady=(3, 6))
        group_actions = ttk.Frame(assignment_controls)
        group_actions.pack(fill="x")
        group_actions.columnconfigure((0, 1), weight=1, uniform="group_actions")
        for index, (label, command) in enumerate((
            ("Assign to group", self._assign_selected_group),
            ("Remove assignment", self._remove_selected_group),
            ("Save assignments", self._save_group_assignments),
            ("Load assignments", self._load_group_assignments),
        )):
            ttk.Button(group_actions, text=label, command=command).grid(
                row=index // 2, column=index % 2, sticky="ew",
                padx=(0, 4) if index % 2 == 0 else (4, 0), pady=2,
            )
        ttk.Label(groups_controls, text="Select multiple files with Ctrl or Shift. Assignments are saved separately from PKL data.", wraplength=300).pack(anchor="w", pady=(5, 0))
        self.notebook.bind("<<NotebookTabChanged>>", self._select_gonogo_layout)

    def _build_gonogo_input_controls(self, input_tab) -> None:
        """Build session browsing, trial viewing, and hit-source controls."""
        ttk.Label(input_tab, text="Session input:").grid(
            row=0, column=0, sticky="w", padx=(0, 10)
        )

        browse_row = ttk.Frame(input_tab)
        browse_row.grid(row=1, column=0, sticky="ew", pady=(6, 0))
        browse_row.columnconfigure((0, 1, 2), weight=1, uniform="browse")
        browse_button = ttk.Button(
            browse_row, text="Browse FOLDER", command=self._browse_folder
        )
        browse_button.grid(row=0, column=2, sticky="ew", padx=(4, 0))

        browse_button2 = ttk.Button(
            browse_row, text="Browse NWB", command=self._browse_nwb
        )
        browse_button2.grid(row=0, column=0, sticky="ew", padx=(0, 4))
        from nwb_repair import show_repair_dialog
        ttk.Button(browse_row, text="Repair NWB", command=lambda:
                   show_repair_dialog(self.root, self.file_var.get())).grid(
                       row=0, column=1, sticky="ew", padx=4)

        self.trial_viewer_button = ttk.Button(
            input_tab,
            text="Trial viewer",
            command=self._open_trial_viewer,
            state="disabled",
        )
        self.trial_viewer_button.grid(row=3, column=0, sticky="ew", pady=(6, 0))
        input_tab.columnconfigure(0, weight=1)

        ttk.Label(input_tab, text="Hit source:").grid(
            row=4, column=0, sticky="w", pady=(10, 0), padx=(0, 10)
        )
        ttk.Radiobutton(
            input_tab,
            text="IR",
            variable=self.hit_source_var,
            value="IR",
            command=self._manual_hit_source,
        ).grid(row=5, column=0, sticky="w", pady=(4, 0))
        ttk.Radiobutton(
            input_tab,
            text="Licks",
            variable=self.hit_source_var,
            value="Licks",
            command=self._manual_hit_source,
        ).grid(row=6, column=0, sticky="w", pady=(4, 0))
        ttk.Label(input_tab, textvariable=self.hit_source_status_var, wraplength=300).grid(
            row=7, column=0, sticky="w", pady=(6, 0))

    def _build_gonogo_animal_controls(self, meta_tab) -> None:
        """Build animal search and detected-animal selection controls."""
        ttk.Label(meta_tab, text="Animal name (override):").grid(
            row=2, column=0, sticky="w", pady=(10, 0)
        )
        animal_entry = ttk.Entry(meta_tab, textvariable=self.animal_var, width=30)
        animal_entry.grid(row=3, column=0, sticky="ew", pady=(4, 0))
        animal_entry.bind("<Return>", self._search_nwb_animal_override)
        ttk.Button(meta_tab, text="Search name", command=self._search_nwb_animal_override).grid(
            row=4, column=0, sticky="ew", pady=(6, 0)
        )
        search_buttons = ttk.Frame(meta_tab)
        search_buttons.grid(row=0, column=0, sticky="w")
        self.find_nwb_button = ttk.Button(
            search_buttons, text="Find NWB files", command=self._find_nwb_files_for_animal)
        self.find_nwb_button.pack(side="left")
        self.find_folders_button = ttk.Button(
            search_buttons, text="Find folders", command=self._find_session_folders_for_animal)
        self.find_folders_button.pack(side="left", padx=(8, 0))
        detected_animal_frame = ttk.Frame(meta_tab)
        detected_animal_frame.grid(row=1, column=0, sticky="ew", pady=(10, 0))
        ttk.Label(detected_animal_frame, text="Detected animal:").pack(anchor="w")
        self.nwb_group_selector = ttk.Combobox(
            detected_animal_frame, textvariable=self.nwb_group_var, state="readonly", width=30,
        )
        self.nwb_group_selector.pack(side="left", fill="x", expand=True)
        self.nwb_group_selector.bind("<<ComboboxSelected>>", self._select_nwb_group)
        meta_tab.columnconfigure(0, weight=1)

    def _build_gonogo_output(self, controls_frame) -> None:
        """Show the current session, status, and output console."""
        ttk.Label(controls_frame, text="Current session folder:").pack(anchor="w", pady=(8, 0))
        current_folder_label = ttk.Label(
            controls_frame,
            textvariable=self.current_folder_var,
            wraplength=300,
        )
        current_folder_label.pack(anchor="w")

        status_frame = ttk.Frame(controls_frame)
        status_frame.pack(fill="x", pady=(12, 10))
        ttk.Label(status_frame, text="Status:").pack(side="left")
        ttk.Label(status_frame, textvariable=self.status_var, wraplength=260).pack(side="left", padx=(6, 0))
        
        ttk.Label(controls_frame, text="Output").pack(anchor="w")
        self.output_text = scrolledtext.ScrolledText(
            controls_frame, wrap="word", width=32, height=6,
            font=self.fonts.tk("output"),
        )
        self.output_text.pack(fill="both", expand=True, pady=(4, 0))
        self.output_text.configure(state="disabled")

    def _build_gonogo_canvas(self, right_frame) -> None:
        """Create the Go/noGo plot canvas and connect its pick handler."""
        ttk.Label(right_frame, text="Plot").pack(anchor="w")

        self.main_canvas_figure = Figure(figsize=(6.5, 4.2), dpi=100)
        self.main_canvas_ax = self.main_canvas_figure.add_subplot(1, 1, 1)
        self.main_canvas_ax.set_facecolor("white")
        self.main_canvas_ax.set_xticks([])
        self.main_canvas_ax.set_yticks([])
        for spine in self.main_canvas_ax.spines.values():
            spine.set_visible(False)
        self.main_canvas_figure.tight_layout()
        self.main_canvas = FigureCanvasTkAgg(self.main_canvas_figure, master=right_frame)
        self.main_canvas_pick_cid = self.main_canvas.mpl_connect(
            "pick_event",
            self._handle_main_canvas_pick,
        )
        self._draw_canvas_connections()
        self.main_canvas.draw()
        self.main_canvas.get_tk_widget().pack(fill="both", expand=True)

    def _build_lever_panel(self) -> None:
        """Build the Lever tab using its dedicated panel class."""
        from lever_gui import LeverPanel

        self.lever = LeverPanel(self)
        self._lever_initial_split_pending = True

    def _configure_layout_reporting(self, controls_frame, right_frame) -> None:
        """Connect debounced layout reporting for the completed panels."""
        # Debounce geometry events so divider drags produce readable console output.
        self._layout_report_job = None
        self._last_layout_sizes = None
        self.root.bind("<Configure>", self._queue_layout_size_report, add="+")
        self.layout_split.bind("<Configure>", self._queue_layout_size_report, add="+")
        controls_frame.bind("<Configure>", self._queue_layout_size_report, add="+")
        right_frame.bind("<Configure>", self._queue_layout_size_report, add="+")
        self.layout_split.bind("<ButtonRelease-1>", self._queue_layout_size_report, add="+")
        self.dmts.split.bind("<ButtonRelease-1>", self._queue_layout_size_report, add="+")
        self.main_notebook.bind("<<NotebookTabChanged>>", self._queue_layout_size_report, add="+")
        self._queue_layout_size_report()

    def _select_gonogo_layout(self, _event=None) -> None:
        selected = self.notebook.select()
        if selected == str(self.finished_tab):
            self.gonogo_vertical_split.pack_forget()
            self.finished_panel.pack(fill="both", expand=True)
            self._draw_finished_canvas()
            return
        self.finished_panel.pack_forget()
        if not self.gonogo_vertical_split.winfo_manager():
            self.gonogo_vertical_split.pack(fill="both", expand=True)
        for key, panel in self._gonogo_control_panels.items():
            if key == selected:
                panel.pack(fill="x")
            else:
                panel.pack_forget()
        panes = self.gonogo_vertical_split.panes()
        table_visible = str(self.groups_table_panel) in panes
        if selected == str(self.groups_tab) and not table_visible:
            self.gonogo_vertical_split.insert(0, self.groups_table_panel, weight=0)
            self.root.after_idle(self._restore_groups_table_height)
        elif selected != str(self.groups_tab) and table_visible:
            self._groups_table_height = self.gonogo_vertical_split.sashpos(0)
            self.gonogo_vertical_split.forget(self.groups_table_panel)
        self._draw_selected_input_box()

    def _restore_groups_table_height(self) -> None:
        if str(self.groups_table_panel) in self.gonogo_vertical_split.panes():
            height = self.gonogo_vertical_split.winfo_height()
            self.gonogo_vertical_split.sashpos(0, min(self._groups_table_height, max(100, height - 300)))

    def _queue_layout_size_report(self, _event=None) -> None:
        if self._layout_report_job is not None:
            self.root.after_cancel(self._layout_report_job)
        self._layout_report_job = self.root.after(150, self._print_layout_sizes)

    def _print_layout_sizes(self) -> None:
        self._layout_report_job = None
        dmts_selected = self.main_notebook.select() == str(self.dmts.tab)
        split = self.dmts.split if dmts_selected else self.layout_split
        canvas = self.dmts.canvas if dmts_selected else self.main_canvas
        pending_attr = "_dmts_initial_split_pending" if dmts_selected else "_initial_split_pending"
        if self.main_notebook.select() == str(self.lever.tab):
            split, canvas = self.lever.split, self.lever.canvas
            pending_attr = "_lever_initial_split_pending"
        if not split.winfo_ismapped():
            return
        panels = [self.root.nametowidget(name) for name in split.panes()]
        pending_owner = self.dmts if dmts_selected else self
        if getattr(pending_owner, pending_attr):
            setattr(pending_owner, pending_attr, False)
            available_width = sum(panel.winfo_width() for panel in panels)
            split.sashpos(0, round(available_width * 0.25))
            self._queue_layout_size_report()
            return
        widgets = [self.root, split, *panels, canvas.get_tk_widget()]
        sizes = tuple((widget.winfo_width(), widget.winfo_height()) for widget in widgets)
        if sizes == self._last_layout_sizes:
            return
        self._last_layout_sizes = sizes
        panel_width = sum(width for width, _height in sizes[2:4])
        parts = []
        for index, (label, (width, height)) in enumerate(zip(
            ("GUI", "Resizable area", "Left controls", "Right plot panel", "Canvas"), sizes
        )):
            share = f" ({width / panel_width:.1%})" if index in (2, 3) and panel_width else ""
            parts.append(f"{label}: {width} x {height} px{share}")
        print("[Layout] " + " | ".join(parts), flush=True)

    def _reset_session(self) -> None:
        self._single_input_selected = False
        self._gonogo_search_generation += 1
        if self._gonogo_search_cancel is not None:
            self._gonogo_search_cancel.set()
        self.nwb_loading = False
        self._gonogo_search_kind = None
        self._refresh_gonogo_animal_controls()
        # Ignore any worker results belonging to the previous selection.
        self._close_session_console()
        self.console_namespace = {}
        self.console_session = None
        self.scan_generation += 1
        self.is_running = False
        self._gonogo_batch_running = False
        self._gonogo_batch_generation = getattr(self, "_gonogo_batch_generation", 0) + 1
        self._close_trial_viewer()
        for name in (
            "session_target_folder", "single_session_datadict", "single_session_performance",
            "single_session_hit_by_sound", "single_session_ir_events", "single_session_trial_ir_analysis",
        ):
            if hasattr(self, name):
                delattr(self, name)
        self.found_nwb_files = []
        self.found_session_folders = []
        self.batch_performance_by_file = {}
        self.batch_trial_performance_by_file = {}
        self.batch_trials_by_sound_id = {}
        self.batch_hit_by_sound = {}
        self.folder_var.set("")
        self.file_var.set("")
        self.animal_var.set("")
        self.status_var.set("Ready - choose a session")
        self.trial_viewer_button.configure(state="disabled")
        self.main_canvas_ax.clear()
        self.main_canvas_ax.set_xticks([])
        self.main_canvas_ax.set_yticks([])
        for spine in self.main_canvas_ax.spines.values():
            spine.set_visible(False)
        self._draw_canvas_connections()
        self.main_canvas.draw()

    def _browse_folder(self) -> None:
        initial_dir = self.folder_var.get() or "."
        selected = filedialog.askdirectory(initialdir=initial_dir)
        if selected:
            self._reset_session()
            self.active_input = "folder"
            if not self.hit_source_var.get():
                self.hit_source_var.set("IR")
            self.hit_source_status_var.set("Folder input: choose IR or Licks manually.")
            self._single_input_selected = True
            self.folder_var.set(selected)
            self._sync_current_input_label()
            self._draw_selected_input_box()
            self._start_scan()

    def _browse_nwb(self):
        initial_dir = self.file_var.get() or "."
        selected = filedialog.askopenfilename(
            initialdir=initial_dir,
            filetypes=[("NWB files", "*.nwb"), ("All files", "*.*")],
        )
        if selected:
            self._reset_session()
            self.active_input = "file"
            self._single_input_selected = True
            self.file_var.set(selected)
            self._sync_current_input_label()
            self._draw_selected_input_box()
            self._detect_nwb_hit_source(selected)

    def _manual_hit_source(self):
        self.hit_source_status_var.set(f"Manual override: {self.hit_source_var.get()} (rerun to apply).")

    @staticmethod
    def _normalize_trigger_type(value):
        if isinstance(value, bytes):
            value = value.decode("utf-8", errors="replace")
        value = str(value).strip().casefold()
        return {"ir": "IR", "infrared": "IR", "irfork": "IR", "lick": "Licks", "licks": "Licks"}.get(value)

    @staticmethod
    def _read_nwb_hit_source(filename):
        source = None
        detail = "TriggerType missing"
        try:
            import h5py
            with h5py.File(filename, "r") as handle:
                group = handle.get("acquisition/Parameters")
                if group is not None and "key" in group and "value" in group:
                    for key, value in zip(group["key"][:], group["value"][:]):
                        key = key.decode("utf-8", errors="replace") if isinstance(key, bytes) else str(key)
                        if key.strip().casefold().replace("_", "") == "triggertype":
                            source = ScanMediaFoldersApp._normalize_trigger_type(value)
                            raw = value.decode("utf-8", errors="replace") if isinstance(value, bytes) else str(value)
                            detail = f"TriggerType={raw}"
                            break
        except (OSError, ValueError, TypeError) as exc:
            detail = f"Cannot read metadata: {exc}"
        return source, detail

    def _detect_nwb_hit_source(self, filename):
        self.hit_source_var.set("")
        self._set_running_state(True)
        self.status_var.set("Reading NWB metadata...")
        generation = self.scan_generation
        messages = queue.Queue()
        def worker():
            try:
                messages.put(self._read_nwb_hit_source(filename))
            except Exception as exc:
                messages.put((None, f"Cannot read metadata: {exc}"))
        def poll():
            if generation != self.scan_generation:
                return
            try:
                source, detail = messages.get_nowait()
            except queue.Empty:
                self.root.after(100, poll)
                return
            self._set_running_state(False)
            if source:
                self.hit_source_var.set(source)
                message = f"Detected {source} ({detail}). Manual override available."
            else:
                message = f"Hit source unknown ({detail}). Select IR or Licks before running."
            self.hit_source_status_var.set(message)
            self._write_output(message + "\n")
            if source:
                self._start_scan()
            else:
                self.status_var.set("Choose IR or Licks, then run analysis")
        threading.Thread(target=worker, daemon=True).start()
        self.root.after(100, poll)

    @staticmethod
    def _infer_animal_name_from_nwb_filename(nwb_path: Path) -> str | None:
        stem = Path(nwb_path).stem
        patterns = [
            r"(?:^|[_-])sub[_-]?([A-Za-z0-9]+)(?=$|[_-])",
            r"(?:^|[_-])(M\d+[A-Za-z0-9]*)(?=$|[_-])",
        ]
        for pattern in patterns:
            match = re.search(pattern, stem, flags=re.IGNORECASE)
            if match:
                return match.group(1)
        # Other common names: animal_session-1, animal_ses-2, animal_20260930.
        match = re.match(r"^(.+?)[_-](?:ses(?:sion)?[_-]?\d+|20\d{6})(?:[_-]|$)", stem, re.IGNORECASE)
        if match:
            return match.group(1)
        return None

    @classmethod
    def _group_nwb_files(cls, paths):
        groups = {}
        names = {}
        unidentified = []
        for path in sorted(paths):
            animal = cls._infer_animal_name_from_nwb_filename(path)
            if not animal:
                unidentified.append(path)
                continue
            canonical = names.setdefault(animal.casefold(), animal)
            groups.setdefault(canonical, []).append(path)
        return groups, unidentified

    def _select_nwb_group(self, _event=None) -> None:
        animal = self.nwb_group_var.get()
        files = self.nwb_groups.get(animal, [])
        if not files:
            return
        self._reset_session()
        self.animal_var.set(animal)
        self.found_nwb_files = list(files)
        self.active_input = "file"
        self.current_folder_var.set(f"Animal {animal} | {len(files)} NWB files")
        self.status_var.set(f"{animal}: {len(files)} NWB file(s) ready")
        self._write_output(f"Selected animal {animal}: {len(files)} NWB file(s).\n")
        for path in files:
            self._write_output(f"  {path}\n")
        self._draw_selected_input_box()

    def _search_nwb_animal_override(self, _event=None) -> None:
        animal = self.animal_var.get().strip()
        if not animal:
            messagebox.showinfo("Animal name", "Enter an animal name to search.")
            return
        if self.nwb_search_root is None:
            messagebox.showinfo("Choose a folder", "Click Find NWB files to scan a folder first, then search the animal name.")
            return
        # Search every scanned path, including files automatic detection could not identify.
        matches = [path for path in self.nwb_scanned_files
                   if animal.casefold() in str(path).casefold()]
        self._reset_session()
        self.animal_var.set(animal)
        self.nwb_group_var.set("")
        if not matches:
            self.status_var.set(f"No NWB files match {animal}")
            self._write_output(f"Manual search: no NWB files match '{animal}' under {self.nwb_search_root}.\n")
            return
        self.found_nwb_files = sorted(matches)
        self.active_input = "file"
        self.current_folder_var.set(f"Animal {animal} | {len(matches)} NWB files")
        self.status_var.set(f"Manual search: {animal}, {len(matches)} NWB file(s)")
        self._write_output(f"Manual name search '{animal}': {len(matches)} matching NWB paths.\n")
        for path in self.found_nwb_files:
            self._write_output(f"  {path}\n")
        self._draw_selected_input_box()

    def _refresh_gonogo_animal_controls(self):
        for name, kind, label in (("find_nwb_button", "nwb", "Find NWB files"),
                                  ("find_folders_button", "folder", "Find folders")):
            button = getattr(self, name, None)
            if button is not None:
                busy = self.nwb_loading and self._gonogo_search_kind == kind
                button.configure(text="Running..." if busy else label,
                                 state="disabled" if busy else "normal")
        self.nwb_group_selector.configure(state="disabled" if self.nwb_loading else "readonly")

    def _find_nwb_files_for_animal(self) -> None:
        root_dir = filedialog.askdirectory(title="Choose a folder containing NWB sessions",
                                           initialdir=self.default_nwb_folder)
        if root_dir:
            self._start_gonogo_animal_search(Path(root_dir), "nwb")

    def _find_session_folders_for_animal(self) -> None:
        animal = self.animal_var.get().strip()
        if not animal:
            messagebox.showerror("Missing animal name", "Please enter an animal name first.")
            return
        root_dir = filedialog.askdirectory(initialdir=self.folder_var.get() or ".")
        if root_dir:
            self._start_gonogo_animal_search(Path(root_dir), "folder", animal)

    def _start_gonogo_animal_search(self, folder, kind, animal=""):
        self._reset_session()
        self.animal_var.set(animal)
        self.nwb_groups = {}
        self.nwb_scanned_files = []
        self.nwb_search_root = None
        self.nwb_group_var.set("")
        self.nwb_group_selector.configure(values=())
        self.nwb_loading = True
        self._gonogo_search_kind = kind
        cancel = threading.Event()
        self._gonogo_search_cancel = cancel
        generation = self._gonogo_search_generation
        messages = queue.Queue()
        paths, warnings, errors = [], [], []
        self.status_var.set("Scanning subfolders...")
        self._write_output(f"Searching: {folder}\n")
        self._refresh_gonogo_animal_controls()
        self._draw_selected_input_box()

        def poll():
            if cancel.is_set() or generation != self._gonogo_search_generation:
                return
            for _ in range(100):
                try:
                    event, payload = messages.get_nowait()
                except queue.Empty:
                    break
                if event == "progress":
                    directories, found = payload
                    paths.extend(found)
                    self.status_var.set(discovery_status(directories, len(paths), kind))
                    for path in found:
                        self._write_output(f"{path}\n")
                elif event in ("warning", "error"):
                    (warnings if event == "warning" else errors).append(payload)
                    self._write_output(f"{event.title()}: {payload}\n")
                else:
                    self.nwb_loading = False
                    self._gonogo_search_kind = None
                    if kind == "nwb":
                        self.nwb_scanned_files = sorted(paths)
                        self.nwb_search_root = folder
                        self.nwb_groups, unidentified = self._group_nwb_files(paths)
                        animals = sorted(self.nwb_groups, key=str.casefold)
                        self.nwb_group_selector.configure(values=animals)
                        summary = discovery_complete(len(paths), kind, len(warnings))
                        if animals:
                            summary += f" {len(animals)} animals; select an animal."
                        elif paths:
                            summary += " Enter an animal name and use Search name."
                        for path in unidentified:
                            self._write_output(f"Animal unidentified: {path}\n")
                    else:
                        self.found_session_folders = sorted(paths)
                        self.active_input = "folder"
                        self.current_folder_var.set(f"Animal {animal} | {len(paths)} session folders")
                        summary = discovery_complete(len(paths), kind, len(warnings))
                    if errors:
                        summary = "Search failed: " + errors[-1]
                    self.status_var.set(summary)
                    self._write_output(summary + "\n")
                    self._refresh_gonogo_animal_controls()
                    self._draw_selected_input_box()
                    return
            self.root.after(100, poll)

        threading.Thread(target=scan_sessions, args=(folder, kind, animal, cancel, messages), daemon=True).start()
        self.root.after(100, poll)

    def _run_all_found_nwb_files(self) -> None:
        self._start_gonogo_animal_batch(tuple(self.found_nwb_files), "nwb")

    def _run_all_found_session_folders(self) -> None:
        self._start_gonogo_animal_batch(tuple(self.found_session_folders), "folder")

    def _start_gonogo_animal_batch(self, paths, kind):
        if self._gonogo_batch_running or self.nwb_loading:
            return
        if not paths:
            self.status_var.set("No sessions found. Find sessions and select an animal first.")
            return
        hit_source = self.hit_source_var.get()
        if hit_source not in ("IR", "Licks"):
            self.status_var.set("Choose IR or Licks before running batch analysis.")
            return
        self.batch_performance_by_file = {}
        self.batch_trial_performance_by_file = {}
        self.batch_trials_by_sound_id = {}
        self.batch_hit_by_sound = {}
        hit_source = self.hit_source_var.get()
        self._write_output("-----------------------------------\n")
        self._write_output(
            f"Running batch performance on {len(paths)} sessions...\n"
        )
        self._write_output(f"Hit source: {hit_source}\n")

        self._gonogo_batch_running = True
        self._gonogo_batch_generation += 1
        generation = self._gonogo_batch_generation
        self._gonogo_batch_total = len(paths)
        messages = queue.Queue()
        self._gonogo_batch_progress = f"Analyzing 0/{len(paths)} files"
        self.status_var.set(self._gonogo_batch_progress)
        self._draw_selected_input_box()

        def worker():
            batch_performance_by_file = {}
            batch_trial_performance_by_file = {}
            batch_trials_by_sound_id = {}
            batch_hit_by_sound = {}
            report = lambda text: messages.put(("log", text))
            errors = []
            for index, nwb_path in enumerate(paths, 1):
                if generation != self._gonogo_batch_generation:
                    return
                messages.put(("progress", f"Analyzing {index}/{len(paths)} files"))
                try:
                    data_session_dict = (load_session_data_fromFile(nwb_path) if kind == "nwb"
                                         else load_session_data_fromFolder(nwb_path))
                    single_session_performance = extract_performance(data_session_dict)
                    single_session_performance["session_start_time"] = session_start_time(data_session_dict)
                    ir_events, trial_ir_analysis, single_hit_by_sound = analyze_session_responses(
                        data_session_dict, hit_source)
                    session_key = str(nwb_path)
                    results_table = data_session_dict["ResultsTable"]
                    trial_type = np.asarray(results_table["TrialType"], dtype=int)
                    hit = np.asarray(results_table["Hit"], dtype=int)
                    cr = np.asarray(results_table["CR"], dtype=int)
                    correct = np.full(len(results_table), np.nan, dtype=float)
                    correct[trial_type == 1] = hit[trial_type == 1]
                    correct[trial_type == 2] = cr[trial_type == 2]
                    if 'DMTSOutcome' in results_table:
                        outcome = results_table['DMTSOutcome']
                        correct = np.where(outcome.isin(['Hit', 'Correct']), 1.,
                                           np.where(outcome.isin(['Miss', 'FalseAlarm']), 0., np.nan))
                    batch_trial_performance_by_file[session_key] = {
                        "trial_type": trial_type,
                        "correct": correct,
                    }
                    try:
                        from group_file_export import extract_fork_summary
                        from fork_batch_data import trial_fork_fields
                        fork_summary = extract_fork_summary(
                            nwb_path, session=data_session_dict, analysis=trial_ir_analysis)
                        batch_trial_performance_by_file[session_key].update(
                            trial_fork_fields(fork_summary, len(results_table)))
                    except Exception as exc:
                        report(f"Fork data unavailable: {nwb_path.name}: {exc}; performance retained.\n")
                    _append_trials_by_sound_id(
                        batch_trials_by_sound_id,
                        data_session_dict,
                        nwb_path,
                    )
                    _merge_hit_by_sound(batch_hit_by_sound, single_hit_by_sound)
                    batch_performance_by_file[session_key] = single_session_performance
                    report(f"OK: {nwb_path.name} -> {single_session_performance}\n")
                except Exception as exc:
                    batch_trial_performance_by_file.pop(str(nwb_path), None)
                    errors.append({"file": str(nwb_path), "error": str(exc)})
                    report(f"ERROR: {nwb_path.name} -> {exc}\n")

            messages.put(("done", (batch_performance_by_file,
                batch_trial_performance_by_file, batch_trials_by_sound_id, batch_hit_by_sound, errors)))

        def poll():
            if generation != self._gonogo_batch_generation:
                return
            for _ in range(100):
                try:
                    kind, payload = messages.get_nowait()
                except queue.Empty:
                    break
                if kind == "log":
                    self._write_output(payload)
                elif kind == "progress":
                    self._gonogo_batch_progress = payload
                    self.status_var.set(payload)
                    self._draw_selected_input_box()
                elif kind == "done":
                    (self.batch_performance_by_file, self.batch_trial_performance_by_file,
                     self.batch_trials_by_sound_id, self.batch_hit_by_sound, self._gonogo_batch_errors) = payload
                    self._gonogo_batch_running = False
                    self._finish_gonogo_nwb_batch()
                    return
            self.root.after(100, poll)

        threading.Thread(target=worker, daemon=True).start()
        self.root.after(100, poll)

    def _finish_gonogo_nwb_batch(self):
        self.batch_performance_by_file = ordered_sessions(self.batch_performance_by_file)
        self.batch_trial_performance_by_file = {
            key: self.batch_trial_performance_by_file[key]
            for key in self.batch_performance_by_file
            if key in self.batch_trial_performance_by_file
        }
        summary = batch_complete(len(self.batch_performance_by_file), len(self._gonogo_batch_errors))
        self._write_output(summary + "\n")
        self._write_output("Trials grouped by SoundId across sessions:\n")
        for sound_id in sorted(self.batch_trials_by_sound_id):
            n_trials = len(self.batch_trials_by_sound_id[sound_id])
            self._write_output(f"  Sound {sound_id}: {n_trials} trial(s)\n")
        self._write_output("Hit by SoundId across sessions:\n")
        for sound_id in sorted(self.batch_hit_by_sound):
            stats = self.batch_hit_by_sound[sound_id]
            self._write_output(
                f"  Sound {sound_id}: {stats['n_FAs']}/{stats['n_trials']} "
                f"({stats['FAs_pct']:.2f}%)\n"
            )
        self.status_var.set(summary)
        self._draw_selected_input_box()

    def _start_scan(self) -> None:
        if self.is_running:
            return
        folder_text = self.folder_var.get().strip()
        file_text = self.file_var.get().strip()

        target_folder = Path(folder_text) if folder_text else None
        target_file = Path(file_text) if file_text else None

        is_valid_folder = bool(
            target_folder is not None
            and target_folder.exists()
            and target_folder.is_dir()
        )
        is_valid_file = bool(
            target_file is not None
            and target_file.exists()
            and target_file.is_file()
            and target_file.suffix.lower() == ".nwb"
        )

        if not (is_valid_folder or is_valid_file):
            messagebox.showerror(
                "Invalid input",
                (
                    "Input must be an existing session folder or .nwb file."
                ),
            )
            return

        use_file = self.active_input == "file" and is_valid_file
        use_folder = self.active_input == "folder" and is_valid_folder
        if not (use_file or use_folder):
            # Fallback if active input is stale.
            use_file = is_valid_file
            use_folder = not use_file and is_valid_folder

        selected_path = target_file if use_file else target_folder

        if self.hit_source_var.get() not in ("IR", "Licks"):
            messagebox.showinfo("Hit source unknown", "Select IR or Licks before running the analysis.", parent=self.root)
            return

        self._set_running_state(True)
        self._sync_current_input_label()
        animal_name = self.animal_var.get().strip()
        self._write_output("-----------------------------------\n")
        if animal_name:
            self._write_output(f"Animal: {animal_name}\n")
        hit_source = self.hit_source_var.get()
        self._write_output(f"Hit source: {hit_source}\n")
        self._write_output(f"Starting scan for: {selected_path}\n")

        messages = queue.Queue()
        generation = self.scan_generation
        def poll():
            if generation != self.scan_generation:
                return
            for _ in range(100):
                try:
                    kind, payload = messages.get_nowait()
                except queue.Empty:
                    break
                if kind == "progress":
                    self.status_var.set(payload)
                else:
                    callback, args = payload
                    callback(*args)
                    return
            self.root.after(100, poll)
        worker = threading.Thread(
            target=self._run_scan_worker,
            args=(selected_path, hit_source, messages),
            daemon=True,
        )
        
        worker.start()
        self.root.after(100, poll)

    def _deliver_scan_result(self, generation, callback, *args) -> None:
        if generation == self.scan_generation:
            callback(*args)

    def _run_scan_worker(self, target_path: Path, hit_source: str, messages) -> None:
        try:
            messages.put(("progress", f"Loading session: {target_path.name}"))
            is_valid_folder = target_path.is_dir()
            is_valid_file = target_path.is_file() and target_path.suffix.lower() == ".nwb"
            print('_run_scan_worker', is_valid_folder, is_valid_file)

            if is_valid_folder:
                data_session_dict = load_session_data_fromFolder(target_path)
            elif is_valid_file:
                data_session_dict = load_session_data_fromFile(target_path)
            else:
                raise ValueError(f"Unsupported input: {target_path}")
            
            messages.put(("progress", "Analyzing session responses..."))
            single_session_performance = extract_performance(data_session_dict)
            
            print('extract_performance ok')
            ir_events, trial_ir_analysis, hit_by_sound = analyze_session_responses(
                data_session_dict, hit_source)
            
            messages.put(("done", (self._handle_scan_success, (
                target_path, data_session_dict, single_session_performance,
                hit_by_sound, ir_events, trial_ir_analysis))))
        except Exception as exc:
            messages.put(("done", (self._handle_scan_error, (target_path, exc))))

    def _handle_scan_success(
        self,
        target_folder: Path,
        data_session_dict: dict,
        single_session_performance: dict,
        hit_by_sound: dict,
        ir_events: dict | None,
        trial_ir_analysis: dict | None,
    ) -> None:
        
        self.session_target_folder = target_folder
        self.single_session_datadict = data_session_dict
        self.single_session_performance = single_session_performance
        self.single_session_hit_by_sound = hit_by_sound
        self.single_session_ir_events = ir_events
        self.single_session_trial_ir_analysis = trial_ir_analysis

        self._write_output('nTrials: ' + str(data_session_dict['nTotalTrials']) + '\n')
        if trial_ir_analysis is not None:
            self._write_output(f"IR valid events: {len(ir_events['debut_fork'])}\n")
            self._write_output(f"Analyzed trials (IRxTrial): {trial_ir_analysis['n_analyzed_trials']}\n")
            self._write_output(f"Stay>={trial_ir_analysis['stay_threshold_ms']:g}ms at reward window "
                               f"(percIRFork={trial_ir_analysis['perc_ir_fork']:g}%): "
                               f"{trial_ir_analysis['pct_above_threshold']:.1f}%\n")
        elif 'dmts_analysis' in data_session_dict:
            dmts = data_session_dict['dmts_analysis']
            self._write_output(f"DMTS: dual-channel lick analysis; minimum {dmts['minimum']} lick(s).\n")
            self._write_output(f"Match: {single_session_performance['n_go']}; nonmatch: {single_session_performance['n_nogo']}; blank: {single_session_performance['n_blank']}.\n")
            self._write_output(f"Recalculated / saved outcome differences: {dmts['mismatch_count']}.\n")
            if dmts['missing_channels']:
                self._write_output("Missing channels: " + ', '.join(dmts['missing_channels']) + ".\n")
            if dmts['saved_fallback_count']:
                self._write_output(f"Using saved outcomes for {dmts['saved_fallback_count']} trials without complete dual-channel data.\n")
            self._write_output("Trial timing uses recorded sound onset or coarse trial markers plus protocol durations.\n")
        else:
            self._write_output("Licks: counting signal events; IR occupancy analysis skipped.\n")
        if hit_by_sound:
            self._write_output("DMTS accuracy by test SoundId:\n" if 'dmts_analysis' in data_session_dict else "Hit by SoundId:\n")
            for sid, stats in hit_by_sound.items():
                self._write_output(
                    f"  Sound {sid}: {stats['n_FAs']}/{stats['n_trials']} "
                    f"({stats['FAs_pct']:.2f}%)\n"
                )
        self._draw_selected_input_box()
        if self.trial_viewer_button is not None:
            self.trial_viewer_button.configure(state="normal")
        if self.trial_viewer_window is not None and self.trial_viewer_window.winfo_exists():
            self._render_trial_viewer_plot()
        self._finish_scan(target_folder)

    def _handle_scan_error(self, target_folder: Path, exc: Exception) -> None:
        self._write_output(f"Error while scanning {target_folder}: {exc}\n")
        messagebox.showerror("Scan error", f"Could not process folder:\n{target_folder}\n\n{exc}")
        self._finish_scan(target_folder)
        self.status_var.set(f"Analysis failed: {target_folder.name}")

    def _finish_scan(
        self,
        target_folder: Path) -> None:
        
        self._set_running_state(False)
        self.status_var.set(f"Done: {target_folder.name}")

    def _sync_current_input_label(self) -> None:
        folder_text = self.folder_var.get().strip()
        file_text = self.file_var.get().strip()

        if self.active_input == "file":
            if file_text:
                self.current_folder_var.set(f"NWB | {file_text}")
            elif folder_text:
                self.current_folder_var.set(f"Folder | {folder_text}")
            else:
                self.current_folder_var.set("(none)")
            return

        if folder_text:
            self.current_folder_var.set(f"Folder | {folder_text}")
        elif file_text:
            self.current_folder_var.set(f"NWB | {file_text}")
        else:
            self.current_folder_var.set("(none)")
        
    def _set_running_state(self, is_running: bool) -> None:
        self.is_running = is_running
        self._draw_selected_input_box()
        if self.trial_viewer_button is not None:
            has_session = hasattr(self, "single_session_datadict")
            state = "disabled" if is_running or not has_session else "normal"
            self.trial_viewer_button.configure(state=state)
        if is_running:
            self.status_var.set("Running...")
        self.root.update_idletasks()

    def _write_output(self, text: str) -> None:
        self.output_text.configure(state="normal")
        self.output_text.insert("end", text)
        self.output_text.see("end")
        self.output_text.configure(state="disabled")
        self.root.update_idletasks()

    # Visualizations 
    @staticmethod
    def _read_group_export(path):
        with Path(path).open("rb") as stream:
            payload = pickle.load(stream)
        required = {"schema_version", "animal_name", "performance_by_file",
                    "trial_performance_by_file", "trials_by_sound_id", "hit_by_sound", "rolling_trial_data"}
        if not isinstance(payload, dict) or not required.issubset(payload):
            raise ValueError("Not a batch export from this GUI")
        if payload["schema_version"] != 1:
            raise ValueError("Unsupported batch export version")
        if not isinstance(payload["performance_by_file"], dict):
            raise ValueError("Invalid session performance data")
        rolling = payload["rolling_trial_data"]
        if not isinstance(rolling, dict) or "trial_index" not in rolling:
            raise ValueError("Missing rolling trial data")
        return payload

    def _load_group_folder(self, *, append=False) -> None:
        if self.groups_loading:
            return
        selected = filedialog.askdirectory(
            title="Select a folder containing batch PKL exports",
            initialdir=str(self.group_folder) if self.group_folder else self.preferences.get("default_pkl_folder", "."))
        if selected:
            self._start_group_load(folder=Path(selected), append=append)

    def _upgrade_selected_fork_data(self):
        """Enrich selected legacy batch exports on a worker; preserve originals."""
        if self.groups_loading:
            return
        selected = tuple(self.group_file_list.selection())
        if not selected:
            messagebox.showinfo("Update fork data", "Select animal PKL rows to update first.", parent=self.root)
            return
        self.groups_loading = True
        self.individual_learning_results = {}
        self.status_var.set("Updating fork data in selected PKLs...")
        self.training_fork_results = {}
        self._draw_selected_input_box()
        messages = queue.Queue()

        def worker():
            for filename in selected:
                try:
                    from fork_batch_data import upgrade_batch_fork_data
                    payload, count, errors = upgrade_batch_fork_data(filename)
                    messages.put(("updated", filename, (payload, count, errors)))
                except Exception as exc:
                    messages.put(("error", filename, str(exc)))
            messages.put(("done", None, None))

        failures = []
        totals = {"sessions": 0}
        def poll():
            for _ in range(20):
                try:
                    kind, filename, value = messages.get_nowait()
                except queue.Empty:
                    self.root.after(50, poll)
                    return
                if kind == "done":
                    self.groups_loading = False
                    self._refresh_group_assignments()
                    self.status_var.set(f"Fork update: {totals['sessions']} sessions added; {len(failures)} errors")
                    if failures:
                        messagebox.showwarning("Fork update incomplete", "\n".join(failures[:15]), parent=self.root)
                    return
                if kind == "error":
                    failures.append(f"{filename}: {value}")
                    self._write_output(f"Fork update failed: {filename}: {value}\n")
                else:
                    payload, count, errors = value
                    self.group_exports[filename] = payload
                    totals["sessions"] += count
                    failures.extend(errors)
                    self._write_output(f"{Path(filename).name}: {count} sessions updated; {len(errors)} errors. "
                                       "Original backup: .pkl.before_fork.bak (created on first update).\n")
                    for error in errors:
                        self._write_output(error + "\n")
            self.root.after(50, poll)

        threading.Thread(target=worker, daemon=True).start()
        self.root.after(50, poll)

    def _start_group_load(self, *, folder=None, append=True, manifest=None):
        """Read files on a worker; only the Tk poller updates widgets/state."""
        if self.groups_loading:
            return
        existing = dict(self.group_exports) if append else {}
        current_base = self.group_folder
        self.groups_loading = True
        self.status_var.set("Groups: loading...")
        self._draw_selected_input_box()
        messages = queue.Queue()

        def worker():
            try:
                if manifest is not None:
                    manifest_path = Path(manifest).resolve()
                    data = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
                    if not isinstance(data, dict) or data.get("schema_version") != 1 or not isinstance(data.get("assignments"), dict):
                        raise ValueError("Invalid group assignments file")
                    mapping = data["assignments"]
                    if any(value is not None and (not isinstance(value, str) or not value.strip() or value.strip().casefold() == "unassigned") for value in mapping.values()):
                        raise ValueError("Each assignment must be a group name or null")
                    saved_base = data.get("base_folder")
                    if saved_base is not None and (not isinstance(saved_base, str) or not saved_base.strip()):
                        raise ValueError("Invalid base folder in group assignments")
                    base = (manifest_path.parent / saved_base if saved_base else current_base or manifest_path.parent).resolve()
                    paths = [(base / name, group) for name, group in mapping.items()]
                else:
                    base = Path(folder).resolve()
                    paths = [(path, None) for path in sorted(base.iterdir())
                             if path.is_file() and path.suffix.lower() == ".pkl"]
                messages.put(("start", base, None))
                for path, group in paths:
                    try:
                        path = path.resolve()
                        if path.suffix.lower() != ".pkl":
                            raise ValueError("Expected a PKL file")
                        key = str(path)
                        payload = existing.get(key)
                        is_new = payload is None
                        if is_new:
                            payload = self._read_group_export(path)
                            # Validate everything needed by the table on the worker.
                            payload["animal_name"]
                            len(payload["rolling_trial_data"]["trial_index"])
                            len(payload["performance_by_file"])
                            existing[key] = payload
                        messages.put(("file", path, (payload, group, is_new)))
                    except Exception as exc:
                        messages.put(("skip", str(path), str(exc)))
            except Exception as exc:
                messages.put(("error", None, str(exc)))
            finally:
                messages.put(("done", None, None))

        counts = dict(added=0, duplicates=0, applied=0, skipped=0)
        fatal = False

        def poll():
            nonlocal fatal
            finished = False
            for _ in range(20):
                try:
                    kind, path, value = messages.get_nowait()
                except queue.Empty:
                    break
                if kind == "start":
                    if not append:
                        self.group_exports = {}
                        self.group_assignments = {}
                        self.group_name_var.set("")
                        self.group_name_selector.configure(values=())
                        self.group_folders = []
                        self.group_file_list.delete(*self.group_file_list.get_children())
                    if not append or self.group_folder is None:
                        self.group_folder = path
                    if manifest is None and path not in self.group_folders:
                        self.group_folders.append(path)
                elif kind == "file":
                    payload, group, is_new = value
                    key = str(path)
                    if key not in self.group_exports:
                        self.group_file_list.insert("", "end", iid=key,
                            values=(payload["animal_name"], path.name, len(payload["performance_by_file"]),
                                    len(payload["rolling_trial_data"]["trial_index"]), "Unassigned"))
                        self.group_exports[key] = payload
                        counts["added"] += 1
                    else:
                        counts["duplicates"] += 1
                    if path.parent not in self.group_folders:
                        self.group_folders.append(path.parent)
                    if manifest is not None:
                        if group is None:
                            self.group_assignments.pop(key, None)
                        else:
                            self.group_assignments[key] = group.strip()
                            counts["applied"] += 1
                elif kind == "skip":
                    counts["skipped"] += 1
                    self._write_output(f"Skipped PKL {path}: {value}\n")
                elif kind == "error":
                    fatal = True
                    self._write_output(f"Groups load failed: {value}\n")
                    messagebox.showerror("Groups load failed", value, parent=self.root)
                elif kind == "done":
                    finished = True
                    break
            if finished:
                self.groups_loading = False
                self.group_folder_var.set("\n".join(map(str, self.group_folders)) or "No folder selected")
                summary = ("Groups load failed. " if fatal else "Groups: ") + (
                    f"{len(self.group_exports)} PKL files loaded; {counts['added']} added; "
                    f"{counts['duplicates']} already listed; {counts['applied']} assignments applied; "
                    f"{counts['skipped']} skipped.")
                self.status_var.set(summary)
                self._write_output(summary + "\n")
                self._refresh_group_assignments()
            else:
                self.status_var.set(f"Groups: loading... {counts['added']} added; {counts['skipped']} skipped")
                self.root.after(50, poll)

        threading.Thread(target=worker, daemon=True).start()
        self.root.after(50, poll)

    def _refresh_group_assignments(self):
        self.individual_learning_results = {}
        self.trials_to_criterion_data = {}
        self.training_fork_results = {}
        for key in self.group_exports:
            self.group_file_list.set(key, "group", self.group_assignments.get(key, "Unassigned"))
        self.group_name_selector.configure(values=sorted(set(self.group_assignments.values()), key=str.casefold))
        self._draw_selected_input_box()

    def _assign_selected_group(self):
        if self.groups_loading:
            return
        selection = self.group_file_list.selection()
        name = self.group_name_var.get().strip()
        if not selection or not name or name.casefold() == "unassigned":
            messagebox.showinfo("Assign group", "Select files and enter a group name other than Unassigned.", parent=self.root)
            return
        name = next((existing for existing in self.group_assignments.values()
                     if existing.casefold() == name.casefold()), name)
        for key in selection:
            self.group_assignments[key] = name
        self._refresh_group_assignments()
        self._write_output(f"Assigned {len(selection)} PKL file(s) to {name}. Save group assignments to keep these changes.\n")

    def _remove_selected_group(self):
        if self.groups_loading:
            return
        for key in self.group_file_list.selection():
            self.group_assignments.pop(key, None)
        self._refresh_group_assignments()

    def _group_assignment_file_key(self, key):
        path = Path(key)
        if path.is_relative_to(self.group_folder):
            return path.relative_to(self.group_folder).as_posix()
        return path.as_posix()

    def _save_group_assignments(self):
        if self.groups_loading:
            return
        if self.group_folder is None or not self.group_exports:
            messagebox.showinfo("Groups", "Load a PKL folder first.", parent=self.root)
            return
        filename = filedialog.asksaveasfilename(parent=self.root, title="Save group assignments",
            initialdir=str(self.group_folder), initialfile="group_assignments.json",
            defaultextension=".json", filetypes=[("JSON files", "*.json")])
        if not filename:
            return
        try:
            data = {"schema_version": 1, "base_folder": str(self.group_folder), "assignments": {
                self._group_assignment_file_key(key): self.group_assignments.get(key)
                for key in self.group_exports}}
            Path(filename).write_text(json.dumps(data, indent=2), encoding="utf-8")
        except (OSError, ValueError) as exc:
            messagebox.showerror("Save failed", str(exc), parent=self.root)
            return
        self._write_output(f"Saved group assignments: {filename}\n")

    def _load_group_assignments(self):
        if self.groups_loading:
            return
        filename = filedialog.askopenfilename(parent=self.root, title="Load group assignments",
            initialdir=str(self.group_folder) if self.group_folder else ".",
            filetypes=[("JSON files", "*.json")])
        if filename:
            self._start_group_load(manifest=Path(filename))

    def _open_single_animal_curves(self):
        if self.groups_loading:
            return
        try:
            from individual_learning import plot_individual_learning
            figures, results = plot_individual_learning(
                self.group_exports, self.group_assignments,
                trial_cuts=self.preferences.get("learning_trial_cuts", {}))
        except (ValueError, KeyError, TypeError, RuntimeError) as exc:
            messagebox.showerror("Single animal plot unavailable", str(exc), parent=self.root)
            return
        self.group_learning_figures = figures
        self.individual_learning_results = results
        self.trials_to_criterion_data = {}
        self._draw_selected_input_box()
        for group, animals in results.items():
            for animal, record in animals.items():
                for method, fit in record["methods"].items():
                    crossings = "; ".join(
                        f"{threshold}%: " + (f"trial {value:.1f}" if value is not None else "no observed crossing")
                        for threshold, value in fit["crossings"].items())
                    self._write_output(f"{group} / {animal} / {method}: {fit['status']}; {crossings}\n")
        self._write_output("Individual learning: Overall and Balanced; session-based 25-trial bins; "
                           "sigmoid crossings at 70%, 75%, 80% within observed data only.\n")
        plt.show(block=False)

    def _open_training_fork_distributions(self):
        if self.groups_loading:
            return
        try:
            from group_fork_training import plot_training_fork_distributions
            figures, results, warnings = plot_training_fork_distributions(
                self.group_exports, self.group_assignments, window_trials=150)
        except (ValueError, KeyError, TypeError, RuntimeError) as exc:
            messagebox.showerror("Training fork durations unavailable", str(exc), parent=self.root)
            return
        self.training_fork_figures = figures
        self.training_fork_results = results
        self.training_fork_warnings = warnings
        self._draw_selected_input_box()
        for group, animals in results.items():
            for animal, conditions in animals.items():
                for condition, record in conditions.items():
                    counts = "; ".join(f"{label}: {len(window['values'])}/{window['n_selected']} valid"
                                       for label, window in record["windows"].items())
                    self._write_output(f"{group} / {animal} / {condition}: {counts}; "
                                       f"{record['overlap_trials']} overlapping trials.\n")
        for warning in warnings:
            self._write_output(f"Fork distribution skipped: {warning}\n")
        if warnings:
            messagebox.showwarning("Some animals skipped", "\n".join(warnings[:15]), parent=self.root)
        plt.show(block=False)

    def _open_group_fork_averages(self):
        if self.groups_loading or not self.training_fork_results:
            return
        try:
            from group_fork_training import plot_group_fork_averages
            figure, summary = plot_group_fork_averages(self.training_fork_results)
        except (ValueError, KeyError, TypeError, RuntimeError) as exc:
            messagebox.showerror("Group fork averages unavailable", str(exc), parent=self.root)
            return
        self.group_fork_average_figure = figure
        self.group_fork_average_summary = summary
        for group, conditions in summary.items():
            for condition, periods in conditions.items():
                for period, stat in periods.items():
                    self._write_output(f"{group} / {condition} / {period}: n={stat['n']}, "
                                       f"mean={stat['mean']:.1f} ms, SEM={stat['sem']:.1f} ms; "
                                       f"no valid durations: {', '.join(stat['excluded']) or 'none'}.\n")
        plt.show(block=False)

    def _save_fork_data(self):
        """Save selected windows and group statistics for source-free replotting."""
        if self.groups_loading or not self.training_fork_results:
            return
        filename = filedialog.asksaveasfilename(
            parent=self.root, title="Save fork-duration data",
            initialdir=str(self.group_folder) if self.group_folder else ".",
            initialfile="fork_duration_results.pkl", defaultextension=".pkl",
            filetypes=[("Pickle files", "*.pkl")])
        if not filename:
            return
        try:
            import os
            import tempfile
            from datetime import datetime, timezone
            from group_fork_training import summarize_group_fork_averages
            payload = dict(
                schema_version=1, data_type="gonogo_fork_durations",
                saved_at_utc=datetime.now(timezone.utc).isoformat(),
                settings=dict(window_trials=150, conditions=["Go", "NoGo"],
                              periods=["Beginning", "End"], units="ms",
                              session_order="stored_export_order", animal_weighting="equal",
                              selection_policy="first_last_condition_trials_before_excluding_invalid_durations"),
                source_exports=list(self.group_exports),
                group_assignments=dict(self.group_assignments),
                fork_results=self.training_fork_results,
                group_averages=summarize_group_fork_averages(self.training_fork_results),
                warnings=getattr(self, "training_fork_warnings", []))
            path = Path(filename)
            descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
            try:
                with os.fdopen(descriptor, "wb") as stream:
                    pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)
                os.replace(temporary, path)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
        except (OSError, pickle.PickleError, ValueError, KeyError, TypeError) as exc:
            messagebox.showerror("Fork data export failed", str(exc), parent=self.root)
            return
        self._write_output(f"Saved fork-duration windows and group averages to: {filename}\n")

    def _open_trials_to_criterion(self):
        if self.groups_loading or not self.individual_learning_results:
            return
        try:
            from individual_learning import plot_trials_to_criterion
            figure, summary = plot_trials_to_criterion(
                self.individual_learning_results, self.learning_criterion_method,
                self.learning_criterion_threshold)
        except (ValueError, KeyError, TypeError, RuntimeError) as exc:
            messagebox.showerror("Trials to criterion unavailable", str(exc), parent=self.root)
            return
        self.trials_to_criterion_figure = figure
        self.trials_to_criterion_summary = summary
        from copy import deepcopy
        self.trials_to_criterion_data.setdefault(self.learning_criterion_method, {})[
            self.learning_criterion_threshold] = dict(
                schema_version=1, method=self.learning_criterion_method,
                threshold_pct=self.learning_criterion_threshold, bin_size=25,
                crossing_policy="within_observed_range", groups=deepcopy(summary))
        self._write_output(
            f"Saved criterion dictionary: trials_to_criterion_data['{self.learning_criterion_method}']"
            f"[{self.learning_criterion_threshold}] (in memory).\n")
        for group, stat in summary.items():
            self._write_output(f"{group}: {self.learning_criterion_method}, {self.learning_criterion_threshold}%; "
                               f"n={stat['n']}, mean={stat['mean']:.1f}, SEM={stat['sem']:.1f}\n")
            for animal, reason in stat["excluded"].items():
                self._write_output(f"  {animal}: {reason}; excluded from mean and SEM.\n")
        plt.show(block=False)

    def _save_learning_data(self):
        """Export learning bins, excluded bins, fits, crossings and group summaries."""
        if self.groups_loading or not self.individual_learning_results:
            return
        filename = filedialog.asksaveasfilename(
            parent=self.root, title="Save all learning-curve data",
            initialdir=str(self.group_folder) if self.group_folder else ".",
            initialfile="learning_curves.pkl", defaultextension=".pkl",
            filetypes=[("Pickle files", "*.pkl")])
        if not filename:
            return
        try:
            import os
            import tempfile
            from datetime import datetime, timezone
            payload = dict(
                schema_version=1, data_type="gonogo_learning_curves",
                saved_at_utc=datetime.now(timezone.utc).isoformat(),
                settings=dict(bin_size=25, thresholds_pct=[70, 75, 80],
                              methods=["overall", "balanced"],
                              crossing_policy="within_observed_range",
                              selected_method=self.learning_criterion_method,
                              selected_threshold_pct=self.learning_criterion_threshold),
                source_exports=list(self.group_exports),
                group_assignments=dict(self.group_assignments),
                learning_results=self.individual_learning_results,
                trials_to_criterion=self.trials_to_criterion_data)
            path = Path(filename)
            descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
            try:
                with os.fdopen(descriptor, "wb") as stream:
                    pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)
                os.replace(temporary, path)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
        except (OSError, pickle.PickleError) as exc:
            messagebox.showerror("Learning data export failed", str(exc), parent=self.root)
            return
        self._write_output(f"Saved all learning-curve data to: {filename}\n")

    def _draw_canvas_connections(self, ax=None):
        """Connect visible rectangles using the preference-defined action IDs."""
        from canvas_connections import draw_connections
        ax = self.main_canvas_ax if ax is None else ax
        if ax is not None:
            draw_connections(ax, self.preferences)

    def _canvas_rectangle_size(self, rectangle_type="ACTION"):
        """Read named rectangle dimensions; old preferences retain defaults."""
        defaults = {"ACTION": (150, 50), "SETTING": (75, 25)}
        if rectangle_type not in defaults:
            raise ValueError(f"Unknown canvas rectangle type: {rectangle_type}")
        layout = self.preferences.get("canvas_layout", {})
        rectangles = layout.get("rectangles", {}) if isinstance(layout, dict) else {}
        configured = rectangles.get(rectangle_type, {}) if isinstance(rectangles, dict) else {}
        if not isinstance(configured, dict):
            configured = {}
        dimensions = []
        for key, default in zip(("width_px", "height_px"), defaults[rectangle_type]):
            value = configured.get(key, default)
            dimensions.append(value if isinstance(value, (int, float)) and not isinstance(value, bool)
                              and math.isfinite(value) and value > 0 else default)
        return tuple(dimensions)

    def _canvas_button(self, x, y, label, action, facecolor, edgecolor, enabled=True, ax=None, grid=True, rectangle_type="ACTION", align_bottom=False):
        """Draw an ACTION or SETTING rectangle using preference dimensions.

        Existing callers use the original 16-margin, 166/66-pitch grid. Convert
        those logical positions here so every panel shares the same spacing.
        Floating buttons can opt out of grid conversion with grid=False.
        align_bottom places a small button at the bottom of its ACTION-sized cell.
        """
        layout = self.preferences.get("canvas_layout", {})
        if not isinstance(layout, dict):
            layout = {}

        def spacing(key, default):
            value = layout.get(key, default)
            if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0:
                return value
            return default

        width, height = self._canvas_rectangle_size(rectangle_type)
        action_width, action_height = self._canvas_rectangle_size("ACTION")
        margin = spacing("starting_margin_px", 15)
        if grid:
            x = margin + (x - 16) / 166 * (action_width + spacing("horizontal_gap_px", 25))
            y = margin + (y - 16) / 66 * (action_height + spacing("vertical_gap_px", 25))
            if align_bottom:
                y += max(0, action_height - height)
        else:
            x = margin + x - 16
            y = max(margin, min(y, ax.bbox.height - height - margin)) if ax is not None else max(margin, y)
        ax = self.main_canvas_ax if ax is None else ax
        transform = Affine2D().scale(1, -1) + ScaledTranslation(0, 1, ax.transAxes)
        button = Rectangle((x, y), width, height, transform=transform,
                           facecolor=facecolor, edgecolor=edgecolor,
                           linewidth=1, picker=enabled)
        button.set_gid(action)
        ax.add_patch(button)
        font = self.fonts.mpl("canvas_buttons")
        if rectangle_type == "SETTING":
            font["fontsize"] *= .8
        ax.text(x + width / 2, y + height / 2, label, transform=transform,
                ha="center", va="center", **font,
                color="#222222")
        return button

    def _draw_finished_canvas(self):
        ax = self.finished_ax
        ax.clear()
        ax.axis("off")
        busy = self._finished_mean_go_busy
        self._canvas_button(16, 16, "Rebuild PKLs", "finished_rebuild_fm",
                            "#EEEEEE" if busy else "#F3FAF1", "#AAAAAA" if busy else "#59A14F",
                            enabled=not busy, ax=ax, rectangle_type="SETTING", align_bottom=True)
        self._canvas_button(182, 16, "Rebuild PKLs", "finished_rebuild_hf",
                            "#EEEEEE" if busy else "#F3FAF1", "#AAAAAA" if busy else "#59A14F",
                            enabled=not busy, ax=ax, rectangle_type="SETTING", align_bottom=True)
        for index, (key, label) in enumerate((("sounds", "FM_PTsCatch"), ("sounds_hf", "HF_PTsCatch"))):
            self._canvas_button(16 + index * 166, 82, label,
                                "finished_mean_go_" + key, "#EEEEEE" if busy else "#F3FAF1",
                                "#AAAAAA" if busy else "#59A14F", enabled=not busy, ax=ax)
        ready = not busy and all(self.finished_mean_go_results.get(key, {}).get("fit_result") is not None
                                 for key in ("sounds", "sounds_hf"))
        self._canvas_button(348, 82, "Compare curves\nand fits", "finished_compare_go",
                            "#F3FAF1" if ready else "#EEEEEE", "#59A14F" if ready else "#AAAAAA",
                            enabled=ready, ax=ax)
        self.finished_canvas.draw_idle()

    def _handle_finished_canvas_pick(self, event):
        action = event.artist.get_gid()
        if action == "finished_rebuild_fm":
            self._rebuild_finished_pkls("fm")
        elif action == "finished_rebuild_hf":
            self._rebuild_finished_pkls("hf")
        elif action == "finished_mean_go_sounds":
            self._run_finished_mean_go_by_sound("sounds")
        elif action == "finished_mean_go_sounds_hf":
            self._run_finished_mean_go_by_sound("sounds_hf")
        elif action == "finished_compare_go":
            self._compare_finished_go_by_sound()

    def _rebuild_finished_pkls(self, kind):
        if self._finished_mean_go_busy:
            return
        from finished_go_sound import DEFAULT_FM_REBUILD, DEFAULT_HF_REBUILD
        if kind not in ("fm", "hf"):
            raise ValueError("Unknown Finished rebuild dataset")
        default = DEFAULT_FM_REBUILD if kind == "fm" else DEFAULT_HF_REBUILD
        label = kind.upper()
        settings = self.preferences.get("finished_mean_go_by_sound", {})
        config = settings.get(kind + "_rebuild", default) if isinstance(settings, dict) else default
        self._finished_mean_go_busy = True
        self.finished_mean_go_results.pop("sounds" if kind == "fm" else "sounds_hf", None)
        self.finished_comparison_data = None
        self._draw_finished_canvas()
        self.status_var.set(f"Rebuilding {label} animal PKLs...")
        messages = queue.Queue()

        def worker():
            try:
                from finished_go_sound import rebuild_fm_pkls, rebuild_hf_pkls
                progress = lambda text: messages.put(("progress", text))
                if kind == "fm":
                    saved, errors = rebuild_fm_pkls(config, progress=progress)
                else:
                    saved, errors = rebuild_hf_pkls(config, progress=progress)
                messages.put(("done", (saved, errors)))
            except Exception as exc:
                messages.put(("done", ([], [str(exc)])))

        def poll():
            for _ in range(20):
                try:
                    kind, payload = messages.get_nowait()
                except queue.Empty:
                    self.root.after(50, poll)
                    return
                if kind == "progress":
                    self.status_var.set(payload)
                    self._write_output(payload + "\n")
                else:
                    saved, errors = payload
                    setattr(self, f"finished_{kind}_rebuild_results", dict(saved_paths=saved, errors=errors))
                    self._finished_mean_go_busy = False
                    self._draw_finished_canvas()
                    summary = f"{label} rebuild: {len(saved)} PKLs saved; {len(errors)} errors."
                    self.status_var.set(summary)
                    self._write_output(summary + "\n")
                    if errors:
                        messagebox.showwarning(f"{label} rebuild incomplete", "\n".join(errors), parent=self.root)
                    return
            self.root.after(50, poll)

        threading.Thread(target=worker, daemon=True).start()
        self.root.after(50, poll)

    def _compare_finished_go_by_sound(self):
        if self._finished_mean_go_busy:
            return
        try:
            from finished_go_sound import plot_finished_go_comparison
            self.finished_comparison_figure, self.finished_comparison_data = plot_finished_go_comparison(
                self.finished_mean_go_results)
        except (ValueError, KeyError, TypeError) as exc:
            messagebox.showinfo("Finished comparison", str(exc), parent=self.root)
            return
        plt.show(block=False)

    def _run_finished_mean_go_by_sound(self, dataset_key):
        if self._finished_mean_go_busy:
            return
        from finished_go_sound import DEFAULT_DATASETS
        config = self.preferences.get("finished_mean_go_by_sound", {})
        datasets = config.get("datasets", DEFAULT_DATASETS) if isinstance(config, dict) else DEFAULT_DATASETS
        if not isinstance(datasets, list) or not datasets:
            messagebox.showerror("Finished plots", "Configure a non-empty dataset list in finished_mean_go_by_sound.", parent=self.root)
            return
        datasets = [dataset for dataset in datasets if isinstance(dataset, dict) and dataset.get("key") == dataset_key]
        if len(datasets) != 1:
            messagebox.showerror("Finished plots", f"Configure exactly one dataset with key {dataset_key!r}.", parent=self.root)
            return
        self._finished_mean_go_busy = True
        self.finished_mean_go_results.pop(dataset_key, None)
        self._draw_finished_canvas()
        self.status_var.set("Finished: loading mean GO-by-sound datasets...")
        messages = queue.Queue()

        def worker():
            from finished_go_sound import load_finished_go_dataset
            for dataset in datasets:
                try:
                    folder, group_go = load_finished_go_dataset(dataset)
                    messages.put(("data", dataset, (folder, group_go)))
                except Exception as exc:
                    messages.put(("error", dataset, str(exc)))
            messages.put(("done", None, None))

        errors = []
        def poll():
            try:
                kind, dataset, payload = messages.get_nowait()
            except queue.Empty:
                self.root.after(50, poll)
                return
            if kind == "done":
                self._finished_mean_go_busy = False
                self._draw_finished_canvas()
                self.status_var.set(f"Finished: {dataset_key}; {len(errors)} warnings")
                if errors:
                    messagebox.showwarning("Finished plots", "\n".join(errors), parent=self.root)
                return
            if kind == "error":
                error = f"{dataset}: {payload}"
                errors.append(error)
                self._write_output(error + "\n")
            else:
                folder, group_go = payload
                try:
                    from finished_go_sound import plot_finished_go_dataset
                    key = dataset["key"]
                    self._write_output(f"Finished {key}: loading batch PKLs from {folder}\n")
                    record = plot_finished_go_dataset(group_go, folder, dataset["output_prefix"])
                    self.finished_mean_go_results[key] = record
                    for path in record["saved_paths"]:
                        self._write_output(f"Saved: {path}\n")
                    for warning in record["warnings"]:
                        errors.append(f"{key}: {warning}")
                        self._write_output(f"{key}: {warning}\n")
                    plt.show(block=False)
                except Exception as exc:
                    errors.append(f"{dataset}: {exc}")
                    self._write_output(f"Finished plot failed: {exc}\n")
            self.root.after(50, poll)

        threading.Thread(target=worker, daemon=True).start()
        self.root.after(50, poll)

    def _draw_groups_canvas(self) -> None:
        ax = self.main_canvas_ax
        ax.clear()
        ax.axis("off")
        if self.groups_loading:
            self._canvas_button(16, 16, "Loading...", "groups_loading",
                                "#EEEEEE", "#AAAAAA", enabled=False, ax=ax)
        elif self.group_exports and self.group_assignments:
            layout = self.preferences.get("canvas_layout", {})
            layout = layout if isinstance(layout, dict) else {}

            def spacing(key, default):
                value = layout.get(key, default)
                return value if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0 else default

            action_width, action_height = self._canvas_rectangle_size("ACTION")
            setting_width, setting_height = self._canvas_rectangle_size("SETTING")
            margin = spacing("starting_margin_px", 15)
            gap_x, gap_y = spacing("horizontal_gap_px", 25), spacing("vertical_gap_px", 25)
            x_step, y_step = setting_width + gap_x, setting_height + gap_y
            content_width = max(action_width, 3 * setting_width + 2 * gap_x)
            first_y = margin + action_height + gap_y
            plot_y = first_y + 2 * y_step
            save_y = plot_y + action_height + gap_y
            transform = Affine2D().scale(1, -1) + ScaledTranslation(0, 1, ax.transAxes)
            padding = min(8, margin)
            if self.individual_learning_results:
                region = Rectangle((margin - padding, margin - padding),
                                   content_width + 2 * padding,
                                   save_y + action_height - margin + 2 * padding,
                                   transform=transform, facecolor="#EDF3FA", edgecolor="#B7C9DC",
                                   linewidth=1, picker=False, zorder=-1)
                ax.add_patch(region)
            self._canvas_button(16, 16, "Individual\nlearning curves", "plot_single_animal_curves",
                                "#F3FAF1", "#59A14F", ax=ax)
            fork_x = 16 + content_width + padding + gap_x
            self._canvas_button(fork_x, margin, "Fork durations\nBeginning / end", "plot_training_fork_distributions",
                                "#F3FAF1", "#59A14F", ax=ax, grid=False)
            if self.training_fork_results:
                self._canvas_button(fork_x, first_y, "Group\naverages", "plot_group_fork_averages",
                                    "#F3FAF1", "#59A14F", ax=ax, grid=False, rectangle_type="ACTION")
                self._canvas_button(fork_x, first_y + action_height + gap_y,
                                    "Save fork data\n(.pkl)", "save_fork_data",
                                    "#F3FAF1", "#59A14F", ax=ax, grid=False, rectangle_type="ACTION")
            if self.individual_learning_results:
                for index, method in enumerate(("overall", "balanced")):
                    selected = method == self.learning_criterion_method
                    self._canvas_button(16 + index * x_step, first_y,
                                        ("✓ " if selected else "") + method.capitalize(),
                                        "criterion_method_" + method,
                                        "#B8DDB0" if selected else "#EEEEEE", "#59A14F", ax=ax,
                                        grid=False, rectangle_type="SETTING")
                for index, threshold in enumerate((70, 75, 80)):
                    selected = threshold == self.learning_criterion_threshold
                    self._canvas_button(16 + index * x_step, first_y + y_step,
                                        ("✓ " if selected else "") + f"{threshold}%",
                                        f"criterion_threshold_{threshold}",
                                        "#B8DDB0" if selected else "#EEEEEE", "#59A14F", ax=ax,
                                        grid=False, rectangle_type="SETTING")
                self._canvas_button(16, plot_y, "Plot trials\nto criterion", "plot_trials_to_criterion",
                                    "#F3FAF1", "#59A14F", ax=ax, grid=False, rectangle_type="ACTION")
                self._canvas_button(16, save_y, "Save learning data\n(.pkl)", "save_learning_data",
                                    "#F3FAF1", "#59A14F", ax=ax, grid=False, rectangle_type="ACTION")
        self._draw_canvas_connections()
        self.main_canvas.draw_idle()

    def _draw_animal_canvas(self) -> None:
        ax = self.main_canvas_ax
        ax.clear()
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        files = self.found_nwb_files
        folders = self.found_session_folders
        if files or folders:
            busy = self._gonogo_batch_running
            action = "run_all_nwb" if files else "run_all_folders"
            label = "Running..." if busy else "Run all NWB\nfiles" if files else "Run all\nfolders"
            self._canvas_button(16, 16, label, action,
                                "#EEEEEE" if busy else "#F3FAF1",
                                "#AAAAAA" if busy else "#59A14F", enabled=not busy)
            if self.batch_performance_by_file and not busy:
                self._canvas_button(182, 16, "Plot Batch\nPerformance", "plot_batch_session_performance",
                                    "#F3FAF1", "#59A14F")
                self._canvas_button(16, 82, "Export batch\ndata (.pkl)", "export_batch_data",
                                    "#F3FAF1", "#59A14F")
        self._draw_canvas_connections()
        self.main_canvas.draw()

    def _draw_selected_input_box(self) -> None:
        if self.main_canvas_ax is None or self.main_canvas is None:
            return

        if self.notebook.select() == str(self.groups_tab):
            self._draw_groups_canvas()
            return
        if self.notebook.select() == str(self.animal_tab):
            self._draw_animal_canvas()
            return
        self.main_canvas_ax.set_axis_on()
        if not self._single_input_selected or (not self.file_var.get().strip() and not self.folder_var.get().strip()):
            self.main_canvas_ax.clear()
            self.main_canvas_ax.axis("off")
            self._draw_canvas_connections()
            self.main_canvas.draw()
            return

        if self.active_input == "file":
            selected_path = Path(self.file_var.get().strip())
            input_label = "NWB file"
        else:
            selected_path = Path(self.folder_var.get().strip())
            input_label = "Folder"

        if self.active_input == "file" and self.found_nwb_files:
            n_files = len(self.found_nwb_files)
            display_name = f"{n_files} NWB file" + ("" if n_files == 1 else "s") + " found"
        elif self.active_input == "folder" and self.found_session_folders:
            n_folders = len(self.found_session_folders)
            display_name = f"{n_folders} session folder" + ("" if n_folders == 1 else "s") + " found"
        else:
            display_name = selected_path.name or str(selected_path)

        ax = self.main_canvas_ax
        ax.clear()
        ax.set_facecolor("white")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

        loaded_nwb = self.active_input == "file" and hasattr(self, "single_session_datadict")
        run_label = "Loaded NWB file" if loaded_nwb else f"Run {input_label}"
        self._canvas_button(16, 16, "Running..." if self.is_running else run_label,
                            "run_session", "#EEEEEE" if self.is_running else "#F7FBFF" if loaded_nwb else "#F3FAF1",
                            "#AAAAAA" if self.is_running else "#4C78A8" if loaded_nwb else "#59A14F",
                            enabled=not self.is_running)
        if hasattr(self, "single_session_datadict"):
            self._canvas_button(16, 82, "Session\nvariables", "session_console", "#F3FAF1", "#59A14F")
            self._canvas_button(182, 16, "Session overview", "plot_session_overview", "#F3FAF1", "#59A14F")
            self._canvas_button(182, 82, "IR occupancy", "plot_ir_occupancy_by_sound", "#F3FAF1", "#59A14F")
            self._canvas_button(182, 148, "Performance", "plot_performance", "#F3FAF1", "#59A14F")
            self._canvas_button(182, 214, "Hit by sound", "plot_hit_by_sound", "#F3FAF1", "#59A14F")
        self._draw_canvas_connections()
        self.main_canvas.draw()

    def _handle_main_canvas_pick(self, event) -> None:
        action = event.artist.get_gid() or ""
        if action == "save_fork_data":
            self._save_fork_data()
            return
        if action == "save_learning_data":
            self._save_learning_data()
            return
        if action == "plot_group_fork_averages":
            self._open_group_fork_averages()
            return
        if action == "plot_training_fork_distributions":
            self._open_training_fork_distributions()
            return
        if action.startswith("criterion_method_"):
            self.learning_criterion_method = action.removeprefix("criterion_method_")
            self._draw_selected_input_box()
            return
        if action.startswith("criterion_threshold_"):
            self.learning_criterion_threshold = int(action.removeprefix("criterion_threshold_"))
            self._draw_selected_input_box()
            return
        if action == "plot_trials_to_criterion":
            self._open_trials_to_criterion()
            return
        if event.artist.get_gid() == "run_all_nwb":
            self._run_all_found_nwb_files()
        elif event.artist.get_gid() == "run_all_folders":
            self._run_all_found_session_folders()
        elif event.artist.get_gid() == "plot_single_animal_curves":
            self._open_single_animal_curves()
        elif event.artist.get_gid() == "export_batch_data":
            self._export_batch_data()
        elif event.artist.get_gid() == "run_session":
            if self.notebook.select() != str(self.animal_tab):
                self._start_scan()
        elif event.artist.get_gid() == "session_console":
            self._open_session_console()
        elif event.artist.get_gid() == "plot_ir_occupancy_by_sound":
            self._open_ir_occupancy_plot()
        elif event.artist.get_gid() == "plot_session_overview":
            self._open_session_overview_plot()
        elif event.artist.get_gid() == "plot_performance":
            self._open_performance_plot()
        elif event.artist.get_gid() == "plot_hit_by_sound":
            self._open_hit_by_sound_plot()
        elif event.artist.get_gid() == "plot_batch_session_performance":
            self._open_batch_session_performance_plot()

    def _close_session_console(self) -> None:
        if self.console_window is not None and self.console_window.winfo_exists():
            self.console_window.destroy()
        self.console_window = None

    def _open_session_console(self) -> None:
        if not hasattr(self, "single_session_datadict"):
            return
        if self.console_window is not None and self.console_window.winfo_exists():
            self.console_window.deiconify()
            self.console_window.lift()
            return
        window = tk.Toplevel(self.root)
        self.console_window = window
        window.title("Session variables - Python console")
        window.geometry("720x380")
        window.minsize(480, 260)
        window.protocol("WM_DELETE_WINDOW", self._close_session_console)
        frame = ttk.Frame(window, padding=14)
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text="Inspect the loaded session", font=self.fonts.tk("console_title")).pack(anchor="w")
        ttk.Label(frame, text="Write Python below, then click Execute. Results appear in Output.").pack(anchor="w", pady=(4, 8))
        self.console_input = scrolledtext.ScrolledText(frame, wrap="none", font=self.fonts.tk("console_input"), height=8)
        self.console_input.pack(fill="both", expand=True)
        self.console_input.insert("1.0", "print(single_session_datadict.keys())")
        ttk.Label(frame, text="Commands run as Python and can modify session data and files.").pack(anchor="w", pady=(8, 4))
        controls = ttk.Frame(frame)
        controls.pack(fill="x")
        ttk.Button(controls, text="Execute", command=self._execute_session_command).pack(side="left")
        ttk.Button(controls, text="Close", command=self._close_session_console).pack(side="right")
        self.console_input.focus_set()

    def _execute_session_command(self) -> None:
        if self.is_running or not hasattr(self, "single_session_datadict"):
            self._write_output("Console: load a session and wait for analysis to finish first.\n")
            return
        source = self.console_input.get("1.0", "end-1c").strip()
        if not source:
            return
        if self.console_session is not self.single_session_datadict:
            self.console_namespace = {"np": np, "__name__": "__session_console__"}
            self.console_session = self.single_session_datadict
        for name in (
            "single_session_datadict", "single_session_performance", "single_session_hit_by_sound",
            "single_session_ir_events", "single_session_trial_ir_analysis",
        ):
            self.console_namespace[name] = getattr(self, name)
        self._write_output("\n>>> " + source.replace("\n", "\n... ") + "\n")
        captured = io.StringIO()
        with redirect_stdout(captured), redirect_stderr(captured):
            try:
                tree = ast.parse(source, filename="<session console>", mode="exec")
                # Display a final expression, as in an interactive Python console.
                expression = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
                exec(compile(tree, "<session console>", "exec"), self.console_namespace)
                if expression is not None:
                    result = eval(compile(ast.Expression(expression.value), "<session console>", "eval"), self.console_namespace)
                    if result is not None:
                        print(repr(result))
            except BaseException:
                traceback.print_exc()
        self._write_output(captured.getvalue() or "Command completed (no output).\n")

    def _open_ir_occupancy_plot(self) -> None:
        if not hasattr(self, "single_session_datadict"):
            messagebox.showinfo(
                "No session loaded",
                "Run a session before opening the IR occupancy plot.",
            )
            return

        from behavior_plots import plot_ir_occupancy_by_sound

        occupancy = self.single_session_trial_ir_analysis
        if occupancy is not None:
            occupancy = analyze_ir_by_trial(
                self.single_session_datadict,
                self.single_session_ir_events,
                occupancy_mode="full_trial",
                response_tail_s=1.0,
            )
        fig = plot_ir_occupancy_by_sound(
            self.single_session_datadict,
            occupancy,
            plot_layout=self.preferences.get("plot_layout", {}),
            show=True,
            block=False,
        )
        if fig is None:
            messagebox.showinfo(
                "No IR occupancy",
                "No IR occupancy data are available for this session.",
            )
            return
        self._write_output("Opened IR occupancy by sound plot.\n")

    def _open_session_overview_plot(self) -> None:
        if not hasattr(self, "single_session_datadict"):
            messagebox.showinfo("No session loaded", "Run a session before opening the session overview.")
            return
        from session_overview import draw_session_overview
        fig = plt.figure(figsize=(9, 7))
        fig.canvas.manager.set_window_title("Session overview")
        draw_session_overview(fig, self.single_session_datadict["ResultsTable"],
                              bounds=(.10, .10, .86, .80))
        plt.show(block=False)
        self._write_output("Opened session overview plot.\n")

    def _open_performance_plot(self) -> None:
        if not hasattr(self, "single_session_datadict"):
            messagebox.showinfo(
                "No session loaded",
                "Run a session before opening the performance plot.",
            )
            return

        from behavior_plots import plot_performance

        plot_performance(
            self.single_session_performance,
            self.single_session_datadict,
            trial_ir_analysis=self.single_session_trial_ir_analysis,
            plot_layout=self.preferences.get("plot_layout", {}),
            show=True,
            block=False,
        )
        self._write_output("Opened performance plot.\n")

    def _open_hit_by_sound_plot(self) -> None:
        if not hasattr(self, "single_session_hit_by_sound"):
            messagebox.showinfo(
                "No session loaded",
                "Run a session before opening the hit-by-sound plot.",
            )
            return

        from behavior_plots import plot_hit_by_sound

        table = self.single_session_datadict.get("ResultsTable")
        sound_trial_types = None
        if table is not None and {"SoundId", "TrialType"}.issubset(table.columns):
            sound_trial_types = {int(sid): values for sid, values in
                                 table.groupby("SoundId")["TrialType"].unique().items()}
        analysis = self.single_session_trial_ir_analysis
        subtitle = None
        if analysis is not None:
            duration_s = analysis["reward_window_ms"] / 1000
            threshold_ms = analysis["stay_threshold_ms"]
            percentage = analysis["perc_ir_fork"]
            subtitle = (f"Response window: {duration_s:g} s | "
                        f"IR occupancy threshold: ≥{threshold_ms:g} ms ({percentage:g}%)")
        else:
            from dmts_analysis import is_dmts_lick
            if not is_dmts_lick(self.single_session_datadict):
                from behavior_functions import _session_response_window_s
                duration_s = _session_response_window_s(self.single_session_datadict)
                subtitle = f"Response window: {duration_s:g} s | Lick threshold: ≥5 events"
        fig = plot_hit_by_sound(
            self.single_session_hit_by_sound,
            sound_trial_types=sound_trial_types,
            plot_settings=self.preferences.get("hit_by_sound_plot", {}),
            subtitle=subtitle,
            show=True,
            block=False,
        )
        if fig is None:
            messagebox.showinfo(
                "No hit-by-sound data",
                "No hit-by-sound data are available for this session.",
            )
            return
        self._write_output("Opened hit by sound plot.\n")

    def _export_batch_data(self) -> None:
        if self._gonogo_batch_running or self.nwb_loading or not self.batch_performance_by_file:
            return
        filename = filedialog.asksaveasfilename(
            parent=self.root, title="Export batch analysis",
            defaultextension=".pkl", filetypes=[("Pickle files", "*.pkl")],
            initialfile=f"{_safe_name(self.animal_var.get() or 'animal')}_batch_analysis.pkl",
        )
        if not filename:
            return
        try:
            from behavior_plots import batch_rolling_trial_data
            payload = {
                "schema_version": 1,
                "animal_name": self.animal_var.get(),
                "performance_by_file": self.batch_performance_by_file,
                "trial_performance_by_file": self.batch_trial_performance_by_file,
                "trials_by_sound_id": self.batch_trials_by_sound_id,
                "hit_by_sound": self.batch_hit_by_sound,
                "rolling_trial_data": batch_rolling_trial_data(
                    self.batch_performance_by_file, self.batch_trial_performance_by_file, window=25),
            }
            with Path(filename).open("wb") as output:
                pickle.dump(payload, output, protocol=pickle.HIGHEST_PROTOCOL)
        except Exception as exc:
            self._write_output(f"Batch export failed: {exc}\n")
            messagebox.showerror("Export failed", str(exc), parent=self.root)
            return
        self._write_output(f"Exported batch data and 25-trial rolling averages to: {filename}\n")

    def _open_batch_session_performance_plot(self) -> None:
        if self._gonogo_batch_running or self.nwb_loading:
            return
        if not self.batch_performance_by_file:
            messagebox.showinfo(
                "No batch data",
                "Run all NWB files for one animal before opening the batch performance plot.",
            )
            return

        from behavior_plots import plot_batch_session_performance

        fig = plot_batch_session_performance(
            self.batch_performance_by_file,
            trial_performance_by_file=self.batch_trial_performance_by_file,
            plot_layout=self.preferences.get("plot_layout", {}),
            show=True,
            block=False,
        )
        if fig is None:
            messagebox.showinfo(
                "No batch performance",
                "No valid batch performance data are available.",
            )
            return
        self._write_output("Opened batch performance plot.\n")

    def _open_trial_viewer(self) -> None:
        if not hasattr(self, "single_session_datadict"):
            messagebox.showinfo(
                "No session loaded",
                "Run a session first, then open the trial viewer.",
            )
            return

        if self.trial_viewer_window is not None and self.trial_viewer_window.winfo_exists():
            self.trial_viewer_window.lift()
            return

        self.trial_viewer_window = tk.Toplevel(self.root)
        self.trial_viewer_window.title("Trial viewer")
        self.trial_viewer_window.geometry("1150x920")
        self.trial_viewer_window.protocol("WM_DELETE_WINDOW", self._close_trial_viewer)

        controls = ttk.Frame(self.trial_viewer_window, padding=10)
        controls.pack(fill="x")
        trial_row = ttk.Frame(controls)
        trial_row.pack(fill="x")
        nav_row = ttk.Frame(controls)
        nav_row.pack(fill="x", pady=(8, 0))

        ttk.Label(trial_row, text="Trial index:").pack(side="left", padx=(0, 4))
        self.trial_index_var = tk.StringVar(value="0")
        trial_entry = ttk.Entry(trial_row, textvariable=self.trial_index_var, width=8)
        trial_entry.pack(side="left")
        trial_entry.bind("<Return>", lambda _event: self._render_trial_viewer_plot())
        ttk.Button(trial_row, text="Go", command=self._render_trial_viewer_plot).pack(
            side="left", padx=(6, 0)
        )
        ttk.Button(nav_row, text="Previous", command=lambda: self._change_trial(-1)).pack(
            side="left"
        )
        ttk.Button(nav_row, text="Next", command=lambda: self._change_trial(1)).pack(
            side="left", padx=(6, 0)
        )
        self.trial_viewer_status_var = tk.StringVar(value="")
        ttk.Label(nav_row, textvariable=self.trial_viewer_status_var).pack(
            side="left", padx=(14, 0)
        )

        self.trial_plot_frame = ttk.Frame(self.trial_viewer_window, padding=(10, 0, 10, 10))
        self.trial_plot_frame.pack(fill="both", expand=True)
        self._render_trial_viewer_plot()

    def _close_trial_viewer(self) -> None:
        if self.trial_viewer_toolbar is not None:
            self.trial_viewer_toolbar.destroy()
            self.trial_viewer_toolbar = None
        if self.trial_viewer_figure is not None:
            plt.close(self.trial_viewer_figure)
        self.trial_viewer_figure = None
        self.trial_viewer_canvas = None
        if self.trial_viewer_window is not None:
            self.trial_viewer_window.destroy()
        self.trial_viewer_window = None

    def _trial_count(self) -> int:
        if 'dmts_analysis' in self.single_session_datadict:
            return len(self.single_session_datadict['dmts_analysis']['trials'])
        data_trial_id = np.asarray(self.single_session_datadict["trialID"]["full"])
        return int((data_trial_id == 99).sum())

    def _get_trial_index_from_viewer(self) -> int:
        max_index = max(self._trial_count() - 1, 0)
        try:
            trial_index = int(self.trial_index_var.get())
        except (TypeError, ValueError):
            trial_index = 0
        trial_index = min(max(trial_index, 0), max_index)
        self.trial_index_var.set(str(trial_index))
        return trial_index

    def _change_trial(self, delta: int) -> None:
        current_index = self._get_trial_index_from_viewer()
        max_index = max(self._trial_count() - 1, 0)
        next_index = min(max(current_index + delta, 0), max_index)
        self.trial_index_var.set(str(next_index))
        self._render_trial_viewer_plot()

    def _render_trial_viewer_plot(self) -> None:
        if self.trial_plot_frame is None:
            return

        from behavior_plots import plot_trial_ir_and_sound

        trial_index = self._get_trial_index_from_viewer()
        if self.trial_viewer_toolbar is not None:
            self.trial_viewer_toolbar.destroy()
            self.trial_viewer_toolbar = None
        if self.trial_viewer_canvas is not None:
            self.trial_viewer_canvas.get_tk_widget().destroy()
            self.trial_viewer_canvas = None
        if self.trial_viewer_figure is not None:
            plt.close(self.trial_viewer_figure)
            self.trial_viewer_figure = None

        self.trial_viewer_figure = plot_trial_ir_and_sound(
            self.single_session_datadict,
            trial_ir_analysis=self.single_session_trial_ir_analysis,
            ir_events=self.single_session_ir_events,
            trial_index=trial_index,
            result_fields=["TrialsId", "SoundId", "TrialType", "Hit", "Miss", "CR", "FA"],
            show=False,
            block=False,
        )
        self.trial_viewer_canvas = FigureCanvasTkAgg(
            self.trial_viewer_figure,
            master=self.trial_plot_frame,
        )
        self.trial_viewer_canvas.draw()
        self.trial_viewer_toolbar = NavigationToolbar2Tk(
            self.trial_viewer_canvas, self.trial_plot_frame, pack_toolbar=False)
        self.trial_viewer_toolbar.update()
        self.trial_viewer_toolbar.pack(side="bottom", fill="x")
        self.trial_viewer_canvas.get_tk_widget().pack(fill="both", expand=True)
        if self.trial_viewer_status_var is not None:
            self.trial_viewer_status_var.set(
                f"Showing {trial_index} / {max(self._trial_count() - 1, 0)}"
            )

    def _update_plots(self) -> None:
        plot_session_visualizations = _get_plot_session_visualizations(force_agg=False)
        plot_session_visualizations(
            self.single_session_datadict,
            self.single_session_performance,
            self.single_session_ir_events,
            self.single_session_trial_ir_analysis,
            hit_by_sound=getattr(self, "single_session_hit_by_sound", None),
            show=True,
            block=False,
        )

def _safe_name(text: str) -> str:
    return "".join(char if char.isalnum() else "_" for char in text).strip("_")


def _to_json_key(key):
    key = _to_builtin(key)
    if isinstance(key, (str, int, float, bool)) or key is None:
        return key
    return str(key)


def _to_builtin(value):
    if isinstance(value, dict):
        return {_to_json_key(key): _to_builtin(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_builtin(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (bytes, bytearray)):
        try:
            return value.decode("utf-8")
        except UnicodeDecodeError:
            return value.hex()
    if hasattr(value, "to_dict"):
        try:
            if hasattr(value, "columns"):
                return _to_builtin(value.to_dict(orient="records"))
            return _to_builtin(value.to_dict())
        except TypeError:
            pass
    if hasattr(value, "item"):
        return _to_builtin(value.item())
    if isinstance(value, float) and value != value:
        return None
    return value


def _get_hit_by_sound_func(hit_source: str):
    if hit_source == "Licks":
        return extract_hit_by_sound_licks
    return extract_hit_by_sound_IR


def _get_session_date(data_session_dict: dict, source_path: Path) -> str:
    parameters = data_session_dict.get("parameters", {})
    if isinstance(parameters, dict):
        return str(parameters.get("date", source_path.stem))
    if hasattr(parameters, "columns") and "date" in parameters.columns:
        try:
            return str(parameters["date"].iloc[0])
        except Exception:
            pass
    if source_path.parent.name:
        return source_path.parent.name
    try:
        return str(parameters["date"])
    except Exception:
        return source_path.stem


def _append_trials_by_sound_id(
    trials_by_sound_id: dict[int, list[dict]],
    data_session_dict: dict,
    source_path: Path,
) -> None:
    results_table = data_session_dict.get("ResultsTable")
    if results_table is None or results_table.empty:
        return

    session_date = _get_session_date(data_session_dict, source_path)
    for trial_index, row in results_table.iterrows():
        try:
            sound_id = int(row["SoundId"])
        except (KeyError, TypeError, ValueError):
            continue

        trials_by_sound_id.setdefault(sound_id, []).append(
            {
                "session_date": session_date,
                "nwb_file": source_path.name,
                "nwb_path": str(source_path),
                "trial_index": int(trial_index),
                "trial": _to_builtin(row.to_dict()),
            }
        )


def _merge_hit_by_sound(
    batch_hit_by_sound: dict[int, dict],
    single_hit_by_sound: dict,
) -> None:
    for sound_id, stats in single_hit_by_sound.items():
        sound_id = int(sound_id)
        current = batch_hit_by_sound.setdefault(
            sound_id,
            {
                "n_trials": 0,
                "n_FAs": 0,
                "FAs_pct": 0.0,
            },
        )
        current["n_trials"] += int(stats.get("n_trials", 0))
        current["n_FAs"] += int(stats.get("n_FAs", 0))

    for stats in batch_hit_by_sound.values():
        n_trials = stats["n_trials"]
        if n_trials > 0:
            stats["FAs_pct"] = round((stats["n_FAs"] / n_trials) * 100.0, 2)


def run_nogui(
    folder: Path,
    nwb_file: Path,
    outdir: Path,
    show_plots: bool = False,
    hit_source: str = "IR",
) -> None:
    use_folder = folder.exists() and folder.is_dir()
    use_file = nwb_file.exists() and nwb_file.is_file() and nwb_file.suffix.lower() == ".nwb"
    if not (use_folder or use_file):
        raise FileNotFoundError(f"Invalid session input: folder={folder} file={nwb_file}")

    session_data = load_session_data_fromFile(nwb_file) if use_file else load_session_data_fromFolder(folder)
    source_path = nwb_file if use_file else folder

    performance = extract_performance(session_data)
    ir_events, trial_ir_analysis, hit_by_sound = analyze_session_responses(
        session_data, hit_source)

    outdir.mkdir(parents=True, exist_ok=True)
    session_id = _safe_name(f"{source_path.parent.name}_{source_path.name}")
    results_csv = outdir / f"{session_id}_results_table.csv"
    summary_json = outdir / f"{session_id}_summary.json"

    session_data["ResultsTable"].to_csv(results_csv, index=False)
    summary = {
        "folder": str(source_path),
        "nTotalTrials": int(session_data["nTotalTrials"]),
        "performance": _to_builtin(performance),
        "hit_source": hit_source,
        "hit_by_sound": _to_builtin(hit_by_sound),
        "trial_types": _to_builtin(list(session_data["trialID"]["types"])),
    }
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Session folder: {source_path}")
    print(f"nTotalTrials: {summary['nTotalTrials']}")
    print(f"Performance: {performance}")
    print(f"Hit source: {hit_source}")
    print(f"Saved results table: {results_csv}")
    print(f"Saved summary: {summary_json}")

    if show_plots:
        plot_session_visualizations = _get_plot_session_visualizations(force_agg=True)
        figures = plot_session_visualizations(
            session_data,
            performance,
            ir_events,
            trial_ir_analysis,
            hit_by_sound=hit_by_sound,
            show=False,
            block=False,
        )
        saved_plot_paths = []
        for idx, fig in enumerate(figures, start=1):
            plot_path = outdir / f"{session_id}_plot_{idx}.png"
            fig.savefig(plot_path, dpi=150, bbox_inches="tight")
            saved_plot_paths.append(plot_path)
        try:
            import matplotlib.pyplot as plt
            plt.close("all")
        except Exception:
            pass
        print("Saved plots:")
        for plot_path in saved_plot_paths:
            print(f"- {plot_path}")

    return session_data,performance,ir_events,trial_ir_analysis,hit_by_sound


def run_nogui_folder_batch(
    folder_root: Path,
    animal_name: str,
    outdir: Path,
    hit_source: str = "IR",
) -> dict:
    """Run the shared folder engine and export its JSON summary."""
    payload = _to_builtin(run_folder_batch_analysis(
        folder_root=folder_root, animal_name=animal_name, hit_source=hit_source))
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    batch_id = _safe_name(f"{animal_name}_folder_batch")
    batch_json = outdir / f"{batch_id}_performance.json"
    batch_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved folder batch performance: {batch_json}")
    return payload


def save_batch_dict(batch_dict: dict, save_path: Path) -> Path:
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with save_path.open("wb") as file:
        pickle.dump(batch_dict, file)
    print(f"Saved batch dict: {save_path}")
    return save_path


def load_batch_dict(save_path: Path) -> dict:
    save_path = Path(save_path)
    with save_path.open("rb") as file:
        batch_dict = pickle.load(file)
    print(f"Loaded batch dict: {save_path}")
    return batch_dict


def load_batch_dicts(batch_paths) -> list[dict]:
    if isinstance(batch_paths, (str, Path)):
        batch_path = Path(batch_paths)
        if batch_path.is_dir():
            paths = sorted(batch_path.glob("*.pkl"))
        else:
            paths = [batch_path]
    else:
        paths = [Path(path) for path in batch_paths]

    if not paths:
        raise FileNotFoundError("No .pkl batch files found.")

    batch_dicts = []
    for path in paths:
        batch_dict = load_batch_dict(path)
        batch_dict["_pkl_path"] = str(path)
        batch_dicts.append(batch_dict)
    return batch_dicts


def run_nogui_nwb_batch(
                        nwb_root: Path,
                        animal_name: str,
                        outdir: Path,
                        hit_source: str = "IR",
                        ) -> dict:
    batch_payload = run_nwb_batch_analysis(
        nwb_root,
        animal_name,
        hit_source=hit_source,
        continue_on_error=True,
        verbose=True,
    )

    outdir.mkdir(parents=True, exist_ok=True)
    batch_id = _safe_name(f"{batch_payload['animal_name']}_nwb_batch")
    batch_json = outdir / f"{batch_id}_performance.json"
    payload = {
        "animal_name": batch_payload["animal_name"],
        "nwb_root": batch_payload["nwb_root"],
        "n_files": batch_payload["n_files"],
        "hit_source": batch_payload["hit_source"],
        "performance_by_file": _to_builtin(batch_payload["performance_by_file"]),
        "hit_by_sound": _to_builtin(batch_payload["hit_by_sound"]),
        "trials_by_sound_id": _to_builtin(batch_payload["trials_by_sound_id"]),
    }
    batch_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved batch performance: {batch_json}")
    return payload

def main() -> None:
    
    parser = argparse.ArgumentParser(description="Behavior session GUI and no-GUI runner")
    parser.add_argument(
        "--nogui",
        action="store_true",
        help="Run session extraction in terminal mode and save analysis files.",
    )
    parser.add_argument(
        "--folder",
        type=Path,
        default=Path(DEFAULT_SESSION_FOLDER),
        help="Session folder to process.",
    )
    parser.add_argument(
        "--file",
        type=Path,
        default=Path(DEFAULT_SESSION_FILE),
        help="Session file to process.",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=Path("analysis_exports"),
        help="Output folder for no-GUI exports.",
    )
    parser.add_argument(
        "--show-plots",
        action="store_true",
        help="When using --nogui, generate plots via behavior_plots.py and save PNG files in outdir.",
    )
    parser.add_argument(
        "--hit-source",
        choices=["IR", "Licks"],
        default="IR",
        help="Source used for hit-by-sound analysis.",
    )
    parser.add_argument(
        "--batch-nwb",
        action="store_true",
        help="In --nogui mode: run batch NWB processing by animal name.",
    )
    parser.add_argument(
        "--batch-folder",
        action="store_true",
        help="In --nogui mode: run batch processing on raw session folders by animal name.",
    )
    parser.add_argument(
        "--animal",
        type=str,
        default="",
        help="Animal name filter for --batch-nwb.",
    )
    parser.add_argument(
        "--nwb-root",
        type=Path,
        default=Path(DEFAULT_SESSION_FILE),
        help="Root folder where NWB files are searched for --batch-nwb.",
    )
    parser.add_argument(
        "--folder-root",
        type=Path,
        default=Path(DEFAULT_SESSION_FOLDER).parent.parent,
        help="Root folder where raw session folders are searched for --batch-folder.",
    )
    args = parser.parse_args()

    if args.nogui:
        if args.batch_folder:
            run_nogui_folder_batch(
                args.folder_root,
                args.animal,
                args.outdir,
                hit_source=args.hit_source,
            )
            return
        if args.batch_nwb:
            run_nogui_nwb_batch(
                args.nwb_root,
                args.animal,
                args.outdir,
                hit_source=args.hit_source,
            )
            return
        run_nogui(
            args.folder,
            args.file,
            args.outdir,
            show_plots=args.show_plots,
            hit_source=args.hit_source,
        )
        return

    if GUI_IMPORT_ERROR is not None:
        raise RuntimeError(
            f"GUI dependencies are not available in this Python environment: {GUI_IMPORT_ERROR}"
        ) from GUI_IMPORT_ERROR

    # Spyder/IPython reruns can keep a stale default Tk root alive.
    if tk._default_root is not None:
        try:
            tk._default_root.destroy()
        except Exception:
            pass
        try:
            plt.close("all")
        except Exception:
            pass

    root = tk.Tk()
    app = ScanMediaFoldersApp(root, initial_folder=str(args.folder), initial_file = str(args.file))
    if app.show_guide_at_startup.get():
        root.after_idle(app._show_getting_started)
    root.mainloop()


if __name__ == "__main__":
    main()

