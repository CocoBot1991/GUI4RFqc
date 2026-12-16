#!/usr/bin/env python3
"""Interactive staged receiver-function QC desktop GUI for local HDF5 and CSV inputs."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import traceback
from typing import NamedTuple
import webbrowser

import numpy as np
import pandas as pd
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

if __package__:
    from .core import DEFAULT_PARAMS
    from .data import load_dataset
    from .event_waveforms import (
        index_manifest,
        load_event_waveforms,
        prepare_filtered_zrt,
        show_event_waveforms,
    )
    from .pipeline.rf_utils import cal_snr, resolve_waveform_path
    from .session import Session
    from .shortcuts import close_on_q, text_widget
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from gui4rfqc.core import DEFAULT_PARAMS
    from gui4rfqc.data import load_dataset
    from gui4rfqc.event_waveforms import (
        index_manifest,
        load_event_waveforms,
        prepare_filtered_zrt,
        show_event_waveforms,
    )
    from gui4rfqc.pipeline.rf_utils import cal_snr, resolve_waveform_path
    from gui4rfqc.session import Session
    from gui4rfqc.shortcuts import close_on_q, text_widget


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = REPO_ROOT / "example_data"
POSITIVE, NEGATIVE = "#2166ac", "#c62828"
INK, MUTED, GRID = "#263746", "#617484", "#dbe4eb"
STAGES = {
    "Decon": ("SNR1", "SNR2", "epsilon", "PKA", "AKA", "F"),
    "Trace": ("type4", "type5", "type6"),
    "Stat": ("SW", "COR", "RFQI"),
}
STAGE_PANELS = {
    "Decon": ("SNR1", "SNR2", "PKA", "AKA", "epsilon", "F"),
    "Trace": ("type4_peak", "type5_diff", "type6_longest_s"),
    "Stat": STAGES["Stat"],
}
LABELS = {
    "event_id": "Event",
    "time": "Origin",
    "baz": "BAZ",
    "p_s_per_km": "p (s/km)",
    "state": "Decision",
    "type4": "Type 4",
    "type5": "Type 5",
    "type6": "Type 6",
    "type4_peak": "T4 peak",
    "type5_diff": "T5 Δamp",
    "type6_longest_s": "T6 run (s)",
    "type6_windows": "T6 intervals",
    "iterations_R": "Iterations",
    "group_status": "Reference",
}
WINDOW_LABELS = {
    "aka_window": "AKA amplitude",
    "type4_window": "Type 4 first arrival",
    "type5_reference_window": "Type 5 reference",
    "type5_coda_window": "Type 5 coda",
    "type6_window": "Type 6 search",
    "stack_window": "Robust stack",
    "cor_window": "Correlation",
}
STATUS_COLORS = {"unreviewed": INK, "accepted": "#226640", "rejected": "#944944"}
DISPLAY_MODES = {"RF R": "R", "RF ZRT": "ZRT"}
VIEW_MODES = ("All", "Live", "Unreviewed", "Excluded")
PAGE_SIZES = (10, 20, 40, 80, 120)
DETAIL_WAVEFORM_WINDOW = (-60, 85)
GROUP_FIELDS = ("version", "station", "year", "baz_bin", "p_bin")
GROUP_TITLES = {
    "version": "Gaussian",
    "station": "Station",
    "year": "Year",
    "baz_bin": "BAZ",
    "p_bin": "p (s/km)",
}
GROUP_KEYS = {"version": "g", "station": "s", "year": "t", "baz_bin": "b", "p_bin": "p"}
COMPARE_VERSIONS = ("RF0.5", "RF1.0")


def fmt(value):
    if isinstance(value, (bool, np.bool_)):
        return "Hit" if value else "Clear"
    if isinstance(value, (float, np.floating, int, np.integer)):
        return f"{value:.4g}" if np.isfinite(value) else "—"
    if value is None or value is pd.NA:
        return "—"
    return str(value)


def numeric(value, label):
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be numeric") from exc
    if not np.isfinite(number):
        raise ValueError(f"{label} must be finite")
    return number


def ordered_records(frame, ids, states, key, ascending, view="All"):
    """Return stable records for the table, gather and all-page cutoff."""
    ids = [
        item
        for item in ids
        if view == "All"
        or (view == "Live" and states[item].state != "rejected")
        or (view == "Unreviewed" and states[item].state == "unreviewed")
        or (view == "Excluded" and states[item].state == "rejected")
    ]
    part = frame.loc[ids]
    if key == "state":
        part = part.assign(state=[states[item].state for item in ids])
    keys = [key] if key == "event_id" else [key, "event_id"]
    return list(
        part.sort_values(keys, ascending=[ascending] + [True] * (len(keys) - 1), na_position="last", kind="stable").index
    )


def lobe_polygons(times, samples, row, gain):
    """Close RF lobes at interpolated zero crossings, preserving sample amplitudes."""
    if len(times) < 2:
        return [], []
    crossings = np.flatnonzero((samples[:-1] >= 0) != (samples[1:] >= 0))
    starts = np.r_[0, crossings + 1]
    stops = np.r_[crossings + 1, samples.size]
    zeros = times[crossings] - samples[crossings] * (times[crossings + 1] - times[crossings]) / (
        samples[crossings + 1] - samples[crossings]
    )
    boundaries = np.r_[times[0], zeros, times[-1]]
    positive, negative = [], []
    for i, (start, stop) in enumerate(zip(starts, stops)):
        y = samples[start:stop]
        if np.any(y):
            x = np.r_[boundaries[i], times[start:stop], boundaries[i + 1]]
            target = positive if y[0] >= 0 else negative
            target.append(np.column_stack((x, np.r_[row, row + gain * y, row])))
    return positive, negative


def component_references(records, reference, weights):
    """Project the live radial stack weights onto the existing Z and T RFs."""
    active = weights.dropna()
    weight_sum = active.sum()
    if weight_sum <= 0:
        return {}
    times = reference.times
    result = {}
    for name in "ZT":
        total = np.zeros_like(times, dtype=float)
        for item, weight in active.items():
            trace = records[item].components[name]
            samples = np.interp(times, trace.times, trace.data)
            if not np.isfinite(samples).all():
                break
            total += weight * samples
        else:
            result[name] = (times, total / weight_sum)
    return result


def load_filtered_zrt(record, manifest, waveform_root):
    """Read the exact corrected SAC Z/N/E group and mirror RF preparation."""
    from obspy import UTCDateTime
    from rf import RFStream, read_rf

    manifest = Path(manifest).expanduser().resolve()
    index = index_manifest(manifest, manifest.stat().st_mtime_ns)

    location = record.location or "--"
    key = (record.event_id, record.network, record.station, location, record.band)
    groups = index.get(key, [])
    if len(groups) != 1:
        raise ValueError(f"Expected one manifest group for {' · '.join(key)}, found {len(groups)}")
    paths = groups[0]["paths"]
    stream = RFStream()
    for component in "ZNE":
        path = resolve_waveform_path(paths[component], waveform_root)
        traces = read_rf(str(path), format="SAC")
        if len(traces) != 1 or not traces[0].stats.channel.endswith(component):
            raise ValueError(f"Expected one corrected {component} trace in {path}")
        stream.extend(traces)
    attrs = record.components["R"].attrs
    onset = UTCDateTime(record.metadata.get("onset") or attrs["onset"])
    baz = numeric(record.metadata["baz"], "back azimuth")
    freqmin = numeric(record.metadata["freqmin"], "low corner")
    freqmax = numeric(record.metadata["freqmax"], "high corner")
    prepare_filtered_zrt(stream, onset, baz, freqmin, freqmax)
    return stream, paths


class DetailWaveforms(NamedTuple):
    traces: dict[str, tuple[np.ndarray, np.ndarray]]
    snr1: float
    snr2: float
    complete1: bool
    complete2: bool
    paths: dict[str, str]


def load_detail_waveforms(record, manifest, waveform_root):
    stream, paths = load_filtered_zrt(record, manifest, waveform_root)
    radial = stream.select(component="R")[0]
    onset = radial.stats.onset
    signal = int((onset - radial.stats.starttime) / radial.stats.delta)

    def measure(length, gap=None):
        npts = int(length / radial.stats.delta)
        offset = int(npts / 5) if gap is None else int(gap / radial.stats.delta)
        first, last = signal - npts - offset, signal + npts
        complete = npts > 0 and first >= 0 and last <= len(radial.data)
        score = cal_snr(radial.data[signal:last], radial.data[first : signal - offset]) if complete else np.nan
        return score, complete

    snr1, complete1 = measure(50)
    snr2, complete2 = measure(10, 1)
    traces = {}
    start, stop = DETAIL_WAVEFORM_WINDOW
    for trace in stream:
        times = trace.times() - float(trace.stats.onset - trace.stats.starttime)
        take = (times >= start - 1e-7) & (times <= stop + 1e-7)
        traces[trace.stats.channel[-1]] = (times[take], trace.data[take])
    return DetailWaveforms(traces, snr1, snr2, complete1, complete2, paths)


class QCApp(tk.Tk):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.title("GUI4RFqc · Receiver Function Quality Control")
        system = self.tk.call("tk", "windowingsystem")
        self.aqua = system == "aqua"
        self.blocked_state = (
            0x4 | 0x8 | 0x10
            if self.aqua
            else 0x4 | 0x20000
            if system == "win32"
            else 0x4 | 0x8 | 0x20 | 0x40 | 0x80
        )
        max_width, max_height = self.winfo_screenwidth(), self.winfo_screenheight()
        self.geometry(f"{min(1510, max_width - 55)}x{min(925, max_height - 90)}+22+36")
        self.minsize(860, 600)
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rf-qc")
        self.future = None
        self.session = None
        self.previewed = None
        self.preview_context = None
        self.preview_error = ""
        self.current_group = None
        self.groups = pd.DataFrame()
        self.group_members = {}
        self.page_ids = []
        self.checked_ids = set()
        self.page_data = {}
        self.page_data_key = None
        self.reference_data = {}
        self.reference_source = None
        self.display_mode = "RF R"
        self.page = 0
        self.selected = None
        self.sort_key, self.ascending = "time", True
        self.rule_widgets = {}
        self.interactive = []
        self.selection_artists = []
        self.requested_close = False
        self.unsaved = False
        self.plot_revision = 0
        self.active_plot_revision = None
        self.protocol("WM_DELETE_WINDOW", self._close)
        self._build()
        self.bind("<KeyPress>", self._key)
        self._submit("Opening RF inputs…", self._open_session, self._loaded)

    def _build(self):
        style = ttk.Style(self)
        style.configure("QC.Title.TLabel", font=("TkDefaultFont", 18, "bold"), foreground=INK)
        style.configure("QC.Note.TLabel", foreground=MUTED)
        style.configure("QC.Treeview", rowheight=23)
        style.configure("QC.Treeview.Heading", font=("TkDefaultFont", 11, "bold"))
        header = ttk.Frame(self, padding=(13, 10, 13, 5))
        header.pack(fill="x")
        ttk.Label(header, text="Receiver Function QC", style="QC.Title.TLabel").pack(side="left")
        self.summary = tk.StringVar(value="Opening RF inputs…")
        ttk.Label(header, textvariable=self.summary, style="QC.Note.TLabel").pack(side="right")
        selectors = ttk.Frame(self, padding=(13, 2, 13, 5))
        selectors.pack(fill="x")
        self.group_fields = {}
        modifier = "Command" if self.aqua else "Control"
        for shortcut, field in enumerate(GROUP_FIELDS, start=1):
            cell = ttk.Frame(selectors)
            cell.pack(side="left", padx=(0, 8))
            ttk.Label(cell, text=f"{GROUP_TITLES[field]} [{GROUP_KEYS[field].upper()}]").pack(anchor="w")
            widget = ttk.Combobox(cell, width=10 if field in ("p_bin", "baz_bin") else 8, state="readonly")
            widget.pack(fill="x")
            widget.bind("<<ComboboxSelected>>", lambda event, name=field: self._choose_group(name))
            self.bind(f"<{modifier}-KeyPress-{shortcut}>", lambda event, name=field: self._cycle_group(name))
            self.group_fields[field] = widget

        self.reference = self._button(selectors, "References", self._references)
        self.reference.pack(side="right", anchor="s")
        components = ttk.Frame(selectors)
        components.pack(side="right", anchor="s", padx=(0, 4))
        self._combo(components, "Display", "display", tuple(DISPLAY_MODES), self.display_mode, self._display_change, 8)
        controls = ttk.Frame(self, padding=(13, 1, 13, 5))
        controls.pack(fill="x")
        self._combo(controls, "Stage", "stage", list(STAGES), "Decon", self._stage_change, 8)
        self._combo(controls, "Scope", "scope", ["Group", "Station", "Version"], "Group", self._stage_change, 8)
        self._combo(controls, "View", "view", VIEW_MODES, "All", self._view_change, 11)
        self.rules_button = self._button(controls, "Rules…", self._rules)
        self.rules_button.pack(side="left", padx=(3, 4))
        self._button(controls, "Windows…", self._windows).pack(side="left", padx=4)
        self.apply_button = self._button(controls, "Apply preview [A]", self._apply)
        self.apply_button.pack(side="left", padx=4)
        self.preview_button = self._button(controls, "Preview", self._preview)
        self.preview_button.pack(side="left", padx=4)
        self.iteration_button = self._button(controls, "Iterate Stat", self._iterate)
        self.iteration_button.pack(side="left", padx=4)

        paned = ttk.Panedwindow(self, orient="horizontal")
        paned.pack(fill="both", expand=True, padx=10)
        left = ttk.Frame(paned)
        right = ttk.Frame(paned, padding=(5, 0, 3, 0), width=440)
        paned.add(left, weight=4)
        paned.add(right, weight=2)
        self.figure = Figure(figsize=(8.2, 6.6), dpi=95, facecolor="white")
        self.canvas = FigureCanvasTkAgg(self.figure, master=left)
        self.toolbar = NavigationToolbar2Tk(self.canvas, left, pack_toolbar=False)
        self.toolbar.pack(side="bottom", fill="x")
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.canvas.mpl_connect("button_press_event", self._graph_pick)

        page_checks = ttk.Frame(right)
        page_checks.grid(row=0, column=0, sticky="ew", pady=(0, 3))
        self.page_check_var = tk.BooleanVar(value=False)
        self.page_check = ttk.Checkbutton(
            page_checks,
            text="Select page (0)",
            variable=self.page_check_var,
            command=self._toggle_page_checks,
        )
        self.page_check.pack(side="left")
        self.check_status = tk.StringVar(value="Highlighted trace")
        ttk.Label(page_checks, textvariable=self.check_status, style="QC.Note.TLabel").pack(side="right", padx=(6, 0))

        self.tree = ttk.Treeview(right, style="QC.Treeview", show="headings", selectmode="browse", height=20)
        self.tree.grid(row=1, column=0, sticky="nsew")
        ys = ttk.Scrollbar(right, orient="vertical", command=self.tree.yview)
        xs = ttk.Scrollbar(right, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=ys.set, xscrollcommand=xs.set)
        ys.grid(row=1, column=1, sticky="ns")
        xs.grid(row=2, column=0, sticky="ew")
        right.columnconfigure(0, weight=1, minsize=290)
        right.rowconfigure(1, weight=1)
        self.tree.tag_configure("accepted", foreground=STATUS_COLORS["accepted"])
        self.tree.tag_configure("rejected", foreground=STATUS_COLORS["rejected"])
        self.tree.tag_configure("preview", background="#fff2d9")
        self.tree.bind("<<TreeviewSelect>>", self._tree_pick)
        self.tree.bind("<Button-1>", self._tree_check_click)
        self.tree.bind("<Double-1>", self._tree_double_click)
        self.tree.bind("<space>", self._tree_check_key)

        edits = ttk.Frame(right, padding=(0, 5))
        edits.grid(row=3, column=0, sticky="ew")
        decisions = ttk.Frame(edits)
        decisions.pack(anchor="w")
        for name, state in (("Accept", "accepted"), ("Reject", "rejected"), ("Restore", "unreviewed")):
            self._button(decisions, name, lambda value=state: self._decision(value)).pack(side="left", padx=(0, 5))
        inspection = ttk.Frame(edits)
        inspection.pack(anchor="w", pady=(3, 0))
        for name, action in (
            ("Details", self._details),
            ("Event waveforms", self._event_waveforms),
            ("Compare", lambda: self._details(compare=True)),
        ):
            self._button(inspection, name, action).pack(side="left", padx=(0, 5))
        self.selected_text = tk.StringVar(value="Select a trace in the gather or table.")
        ttk.Label(right, textvariable=self.selected_text, wraplength=360, style="QC.Note.TLabel").grid(
            row=4, column=0, sticky="ew", pady=(0, 4)
        )

        footer = ttk.Frame(self, padding=(13, 4, 13, 3))
        footer.pack(fill="x")
        self._button(footer, "‹", lambda: self._change_page(-1)).pack(side="left")
        self.page_label = tk.StringVar(value="Page —")
        ttk.Label(footer, textvariable=self.page_label, width=20, anchor="center").pack(side="left")
        self._button(footer, "›", lambda: self._change_page(1)).pack(side="left", padx=(0, 10))
        page_sizes = sorted({*PAGE_SIZES, self.args.page_size})
        self._combo(footer, "Rows", "page_size", page_sizes, str(self.args.page_size), self._view_change, 4)
        ttk.Label(footer, text="Display gain").pack(side="left", padx=(5, 4))
        self.gain_var = tk.StringVar(value="auto")
        gain = ttk.Entry(footer, width=8, textvariable=self.gain_var)
        gain.pack(side="left")
        gain.bind("<Return>", lambda event: self._change_gain())
        self._button(footer, "Set", self._change_gain).pack(side="left", padx=4)
        self.gain_text = tk.StringVar()
        ttk.Label(footer, textvariable=self.gain_text, style="QC.Note.TLabel").pack(side="left", padx=4)
        self.cutoff_button = self._button(footer, "Cutoff from selection…", self._cutoff)
        self.cutoff_button.pack(side="right")
        self.redo_button = self._button(footer, "Redo", lambda: self._history("redo"))
        self.undo_button = self._button(footer, "Undo", lambda: self._history("undo"))
        self.redo_button.pack(side="right", padx=3)
        self.undo_button.pack(side="right", padx=3)

        self.status = tk.StringVar()
        ttk.Label(
            self,
            textvariable=self.status,
            style="QC.Note.TLabel",
            padding=(13, 2, 13, 6),
            wraplength=max(680, self.winfo_screenwidth() - 150),
        ).pack(fill="x")
        self._build_menu()

    def _button(self, parent, label, command):
        button = ttk.Button(parent, text=label, command=command)
        self.interactive.append(button)
        return button

    def _combo(self, parent, label, field, values, value, action, width):
        ttk.Label(parent, text=label).pack(side="left", padx=(0, 4))
        widget = ttk.Combobox(parent, values=values, width=width, state="readonly")
        widget.set(value)
        widget.pack(side="left", padx=(0, 8))
        widget.bind("<<ComboboxSelected>>", lambda event: action())
        setattr(self, field, widget)

    def _build_menu(self):
        menu = tk.Menu(self)
        file = tk.Menu(menu, tearoff=False)
        file.add_command(label="Save session", command=self._save_now)
        file.add_command(label="Export figure…", command=self._export_figure)
        file.add_command(label="Export decisions and metrics…", command=self._export_tables)
        file.add_command(label="Export accepted H5…", command=self._export_accepted)
        file.add_separator()
        file.add_command(label="Quit", command=self._close)
        menu.add_cascade(label="File", menu=file)
        view = tk.Menu(menu, tearoff=False)
        view.add_command(label="Event waveforms…", command=self._event_waveforms)
        view.add_command(label="Compare selected event…", command=lambda: self._details(compare=True))
        view.add_command(label="Show unreviewed", command=lambda: self._set_view("Unreviewed"))
        view.add_command(label="Show excluded", command=lambda: self._set_view("Excluded"))
        view.add_command(label="Next station", command=self._next_station)
        menu.add_cascade(label="View", menu=view)
        sort = tk.Menu(menu, tearoff=False)
        for column in (
            "time",
            "event_id",
            "baz",
            "p_s_per_km",
            "state",
            *STAGES["Decon"],
            *STAGE_PANELS["Trace"],
            *STAGES["Stat"],
        ):
            sort.add_command(label=LABELS.get(column, column), command=lambda name=column: self._sort(name))
        sort.add_separator()
        sort.add_command(label="Reverse current order", command=lambda: self._sort(self.sort_key))
        menu.add_cascade(label="Sort", menu=sort)
        help_menu = tk.Menu(menu, tearoff=False)
        help_menu.add_command(label="User Manual (English PDF)", command=lambda: self._open_manual("EN"))
        help_menu.add_command(label="使用手册 (中文 PDF)", command=lambda: self._open_manual("ZH"))
        menu.add_cascade(label="Help", menu=help_menu)
        self.config(menu=menu)

    def _open_manual(self, lang="EN"):
        docs = REPO_ROOT / "docs"
        candidates = (
            (docs / "GUI4RFqc_User_Manual_EN.pdf", docs / "manual_en.html")
            if lang == "EN"
            else (docs / "GUI4RFqc_User_Manual_ZH.pdf", docs / "manual_zh.html")
        )
        for path in candidates:
            if path.is_file():
                if not webbrowser.open(path.resolve().as_uri()):
                    messagebox.showinfo("User Manual", str(path.resolve()), parent=self)
                return
        messagebox.showinfo("User Manual", f"Manual not found under {docs}", parent=self)

    def _open_session(self):
        dataset = load_dataset(self.args.root, versions=self.args.version, stations=self.args.stations)
        return Session.load(dataset, self.args.session) if self.args.session.is_file() else Session(dataset)

    def _loaded(self, session):
        self.session = session
        saved_rules = session.gui_state.get("rules", {})
        valid_rules = isinstance(saved_rules, dict) and all(
            isinstance(entry, (list, tuple))
            and len(entry) == 3
            and isinstance(entry[0], bool)
            and all(isinstance(bound, str) for bound in entry[1:])
            for entry in saved_rules.values()
        )
        if valid_rules:
            self.rule_widgets = {key: tuple(values) for key, values in saved_rules.items()}
        mode = session.gui_state.get("display")
        if isinstance(mode, str) and mode == "Waveform ZRT":
            mode = "RF R"
            session.gui_state["display"] = mode
        elif not isinstance(mode, str) or mode not in DISPLAY_MODES:
            mode = "RF ZRT" if session.gui_state.get("components") == "ZRT" else "RF R"
        self.display_mode = mode
        self.display.set(mode)
        view = session.gui_state.get("view", "All")
        if view in VIEW_MODES:
            self.view.set(view)
        self._refresh_index()
        if not len(self.groups):
            self.status.set("The selected inputs contain no reviewable receiver functions.")
            if self.args.selftest:
                self.args.selftest_failed = True
                self.destroy()
            return
        first = self.groups.loc[self.groups.n_total.idxmax()]
        self._set_group(first.name)
        self._render(
            f"Session  {self.args.session}"
            if valid_rules
            else "Saved rules are invalid. Open Rules to set new thresholds."
        )
        if self.args.selftest:
            self.after(30, self._check_selftest)

    def _check_selftest(self):
        if self.future is not None or self.active_plot_revision is None:
            self.after(40, self._check_selftest)
            return
        self.canvas.draw()
        if tuple(self.page_ids) != self.tree.get_children() or self.gather_ax is None:
            self.args.selftest_failed = True
        self.destroy()

    def report_callback_exception(self, exc_type, exc, tb):
        traceback.print_exception(exc_type, exc, tb)
        self.status.set(f"{exc_type.__name__}: {exc}")
        if self.args.selftest:
            self.args.selftest_failed = True
            self.destroy()

    def _submit(self, description, action, done=None):
        if self.future is not None:
            return False
        self.status.set(description)
        self.future = self.worker.submit(action)
        self._sync_buttons()

        def poll():
            if not self.future.done():
                self.after(40, poll)
                return
            future, self.future = self.future, None
            object_ready = False
            try:
                result = future.result()
                object_ready = True
                self.status.set("")
                if done is not None:
                    done(result)
            except Exception as exc:
                message = f"{type(exc).__name__}: {exc}"
                self.status.set(message)
                if self.args.selftest or self.session is None:
                    traceback.print_exc()
                if self.args.selftest:
                    self.args.selftest_failed = True
                    self.destroy()
                    return
                messagebox.showerror("Receiver Function QC", message, parent=self)
            self._sync_buttons()
            if not object_ready and self.session is not None and self.current_group is not None:
                self._refresh_summary()
            if self.requested_close:
                self._close()

        self.after(40, poll)
        return True

    def _sync_buttons(self):
        enabled = self.session is not None and self.future is None
        for button in self.interactive:
            button.state(["!disabled"] if enabled else ["disabled"])
        self.page_check.state(["!disabled"] if enabled and self.page_ids else ["disabled"])
        for combo in [*self.group_fields.values(), self.stage, self.scope, self.view, self.page_size, self.display]:
            combo.configure(state="readonly" if enabled else "disabled")
        if enabled:
            self.apply_button.state(["!disabled"] if self.previewed and self.previewed.hits else ["disabled"])
            self.iteration_button.state(["!disabled"] if self.stage.get() == "Stat" else ["disabled"])
            self.undo_button.state(["!disabled"] if self.session.can_undo else ["disabled"])
            self.redo_button.state(["!disabled"] if self.session.can_redo else ["disabled"])

    def _ready(self):
        return self.session is not None and self.current_group is not None and self.future is None

    def _refresh_index(self):
        self.groups = self.session.current_groups.copy()
        self.group_members = self.session.metrics.groupby("group", sort=False).groups

    def _field_label(self, field, value):
        if field == "baz_bin":
            width = self.session.params["group_baz_width_deg"]
            return f"{value * width:g}–{(value + 1) * width:g}°"
        if field == "p_bin":
            width = self.session.params["group_slowness_width_s_per_km"]
            return f"{value * width:.6g}–{(value + 1) * width:.6g}"
        return str(value)

    def _set_group(self, group):
        self.current_group = group
        subset = self.groups
        for field, widget in self.group_fields.items():
            choices = [self._field_label(field, item) for item in sorted(subset[field].unique())]
            selected = self.groups.at[group, field]
            widget.configure(values=choices)
            widget.set(self._field_label(field, selected))
            subset = subset.loc[subset[field] == selected]

    def _choose_group(self, field):
        if not self._ready():
            return
        subset = self.groups
        for name, widget in self.group_fields.items():
            subset = subset.loc[subset[name].map(lambda value: self._field_label(name, value)) == widget.get()]
            if name == field:
                break
        if len(subset):
            self._show_group(self.current_group if self.current_group in subset.index else subset.n_total.idxmax())

    def _cycle_group(self, field):
        """Advance one selector to its next available value and refresh in place."""
        if not self._ready():
            return
        current = self.groups.loc[self.current_group]
        frame = self.groups
        for name in GROUP_FIELDS:
            if name == field:
                break
            frame = frame.loc[frame[name] == current[name]]
        values = sorted(frame[field].unique())
        title = GROUP_TITLES[field]
        if len(values) <= 1:
            self.status.set(f"Only one {title} value is available for the current selection.")
            return
        here = current[field]
        index = values.index(here) if here in values else -1
        target = values[(index + 1) % len(values)]
        subset = frame.loc[frame[field] == target]
        preferred = subset
        for name in GROUP_FIELDS[GROUP_FIELDS.index(field) + 1 :]:
            narrowed = preferred.loc[preferred[name] == current[name]]
            if not len(narrowed):
                break
            preferred = narrowed
        group = (preferred if len(preferred) else subset).n_total.idxmax()
        self._show_group(group, f"{title} → {self._field_label(field, target)}")

    def _show_group(self, group, status=None):
        self.page, self.selected = 0, None
        self._set_group(group)
        self._render(status)

    def _refresh_summary(self):
        group = self.groups.loc[self.current_group]
        status = f"N {group.n_total}  ·  Live {group.n_active}  ·  n_eff {fmt(group.effective_n)}"
        if pd.notna(group.converged):
            state = "Converged" if group.converged else "Unconverged"
            status += f"  ·  {state} ({fmt(group.iterations)})"
        labels = {
            "too_few": "Too few for reference",
            "low_sample": "Low sample",
            "invalid_beam": "Invalid reference",
            "no_common_time_grid": "No common grid",
        }
        if group.group_status != "ready":
            status += f"  ·  {labels.get(group.group_status, group.group_status)}"
        if "weight_concentrated" in group.get("group_warning", ""):
            status += "  ·  Low n_eff"
        self.summary.set(status)

    def _scope_ids(self):
        row = self.groups.loc[self.current_group]
        if self.scope.get() == "Group":
            return list(self.group_members[self.current_group])
        frame = self.session.metrics
        selection = frame.version.eq(row.version)
        if self.scope.get() == "Station":
            selection &= frame.station.eq(row.station)
        return list(frame.index[selection])

    def _stage_change(self):
        self._render()

    def _view_change(self):
        if self._ready():
            view = self.view.get()
            if view != self.session.gui_state.get("view", "All"):
                self.session.gui_state["view"] = view
                self.unsaved = True
            self.page = 0
            self._render()

    def _display_change(self):
        if self._ready():
            self.display_mode = self.display.get()
            self.session.gui_state["display"] = self.display_mode
            self.unsaved = True
            self._render()

    def _set_view(self, view):
        if self._ready():
            self.view.set(view)
            self._view_change()

    def _sort(self, key):
        if self._ready():
            if key != "state" and key not in self.session.metrics.columns:
                return
            self.ascending = not self.ascending if key == self.sort_key else True
            self.sort_key = key
            self.page = 0
            self._render()

    def _change_page(self, direction):
        if self._ready():
            self.page += direction
            self.selected = None
            self._render()

    def _change_gain(self):
        if not self._ready() or self.active_plot_revision != self.plot_revision:
            return
        value = self.gain_var.get().strip().lower()
        try:
            if value != "auto" and numeric(value, "Display gain") <= 0:
                raise ValueError("Display gain must be positive")
        except ValueError:
            self.status.set("Enter a positive display gain or auto.")
            return
        self._draw_gather()

    def _page_traces(self, ids, focus, mode):
        data = {}
        names = DISPLAY_MODES[mode]
        for item in ids:
            record = self.session.dataset.records[item]
            data[item] = {}
            for name in names:
                trace = record.components[name]
                times = trace.times
                mask = (times >= focus[0] - 1e-8) & (times <= focus[1] + 1e-8)
                data[item][name] = (times[mask], trace.data[mask])
        return data

    def _render(self, status=None):
        if not self._ready():
            return
        self._refresh_summary()
        self._refresh_auto_preview()
        members = list(self.group_members[self.current_group])
        ordered = ordered_records(
            self.session.metrics,
            members,
            self.session.states,
            self.sort_key,
            self.ascending,
            self.view.get(),
        )
        limit = int(self.page_size.get())
        pages = max(1, (len(ordered) + limit - 1) // limit)
        self.page = min(max(self.page, 0), pages - 1)
        start = self.page * limit
        page_ids = ordered[start : start + limit]
        if page_ids != self.page_ids:
            self.checked_ids.clear()
        self.page_ids = page_ids
        if self.selected not in self.page_ids:
            self.selected = self.page_ids[0] if self.page_ids else None
        self.page_label.set(f"{self.page + 1}/{pages}    {len(ordered)} traces")
        self._fill_table(start)
        self.plot_revision += 1
        revision = self.plot_revision
        ids = tuple(self.page_ids)
        focus = tuple(self.session.params["focus_window"])
        mode = self.display_mode
        page_key = (frozenset(ids), focus, mode)
        reference = (
            self.session.current_beams.get(self.current_group)
            if self.groups.at[self.current_group, "reference_available"]
            else None
        )
        read_traces = self.page_data_key != page_key
        read_references = mode == "RF ZRT" and reference is not None and reference is not self.reference_source

        def read():
            traces = self._page_traces(ids, focus, mode) if read_traces else self.page_data
            references = self.reference_data
            if read_references:
                weights = self.session.metrics.loc[members, "SW_raw"]
                references = component_references(self.session.dataset.records, reference, weights)
            return traces, references

        def plotted(data):
            self.page_data, self.reference_data = data
            self.page_data_key = page_key
            if read_references:
                self.reference_source = reference
            self._draw_gather()
            self.active_plot_revision = revision
            preview_status = (
                self._preview_summary(self.previewed) if self.previewed is not None else self.preview_error
            )
            self.status.set(" · ".join(filter(None, (status, preview_status))))

        if read_traces or read_references:
            self._submit("Reading displayed RF traces…", read, plotted)
        else:
            plotted((self.page_data, self.reference_data))
            self._sync_buttons()

    def _fill_table(self, start):
        stage_columns = STAGES[self.stage.get()]
        diagnostics = STAGE_PANELS["Trace"] if self.stage.get() == "Trace" else ()
        columns = (
            "checked",
            "row",
            "event_id",
            "state",
            *stage_columns,
            *diagnostics,
            "baz",
            "p_s_per_km",
            "time",
            "iterations_R",
        )
        columns = tuple(
            name for name in columns if name in self.session.metrics.columns or name in ("checked", "row", "state")
        )
        self.tree.configure(columns=columns)
        for name in columns:
            if name == "checked":
                self.tree.heading(name, text="✓")
                self.tree.column(name, width=30, minwidth=30, stretch=False, anchor="center")
                continue
            label = LABELS.get(name, "#" if name == "row" else name)
            if name == self.sort_key:
                label += " ↑" if self.ascending else " ↓"
            width = {"row": 34, "event_id": 124, "state": 86, "time": 185}.get(name, 74)
            self.tree.heading(name, text=label, command=lambda key=name: self._sort(key))
            self.tree.column(
                name,
                width=width,
                minwidth=30,
                stretch=False,
                anchor="w" if name in ("event_id", "state", "time") else "e",
            )
        self.tree.delete(*self.tree.get_children())
        self.tree.yview_moveto(0)
        frame = self.session.metrics
        hits = self.previewed.hits if self.previewed is not None else {}
        for number, item in enumerate(self.page_ids, start + 1):
            decision = self.session.states[item]
            row = frame.loc[item]
            values = ["☑" if item in self.checked_ids else "☐"]
            values.extend(
                number if name == "row" else decision.state if name == "state" else fmt(row[name])
                for name in columns[1:]
            )
            tags = (decision.state, "preview") if item in hits else (decision.state,)
            self.tree.insert("", "end", iid=item, values=values, tags=tags)
        self._select(self.selected, reveal=True)
        self._sync_checks()

    def _sync_checks(self):
        count = len(self.checked_ids)
        total = len(self.page_ids)
        self.page_check.configure(text=f"Select page ({total})")
        self.page_check_var.set(total > 0 and count == total)
        self.page_check.state(["alternate"] if 0 < count < total else ["!alternate"])
        self.page_check.state(["!disabled"] if total and self._ready() else ["disabled"])
        self.check_status.set(f"{count} checked" if count else "Highlighted trace")

    def _toggle_page_checks(self):
        if self._ready() and self.page_ids:
            self._set_page_checks(len(self.checked_ids) != len(self.page_ids))

    def _set_page_checks(self, checked):
        self.checked_ids = set(self.page_ids) if checked else set()
        for item in self.page_ids:
            self.tree.set(item, "checked", "☑" if checked else "☐")
        self._sync_checks()

    def _toggle_trace_check(self, item):
        if not self._ready() or not item or not self.tree.exists(item):
            return
        if item in self.checked_ids:
            self.checked_ids.remove(item)
        else:
            self.checked_ids.add(item)
        self.tree.set(item, "checked", "☑" if item in self.checked_ids else "☐")
        self._sync_checks()

    def _tree_check_click(self, event):
        if self.tree.identify_region(event.x, event.y) == "cell" and self.tree.identify_column(event.x) == "#1":
            self._toggle_trace_check(self.tree.identify_row(event.y))
            return "break"

    def _tree_double_click(self, event):
        if self.tree.identify_region(event.x, event.y) == "cell":
            if self.tree.identify_column(event.x) == "#1":
                return "break"
            self._details()

    def _tree_check_key(self, _event):
        self._toggle_trace_check(self.tree.focus() or self.selected)
        return "break"

    def _get_gain(self):
        value = self.gain_var.get().strip().lower()
        if value != "auto":
            try:
                result = numeric(value, "Display gain")
                if result > 0:
                    return result
            except ValueError:
                pass
        peaks = self.session.metrics.loc[self.group_members[self.current_group], "PKA"].to_numpy(float)
        peaks = peaks[np.isfinite(peaks) & (peaks > 0)]
        return 0.43 / np.quantile(peaks, 0.9) if peaks.size else 1.0

    def _draw_gather(self):
        self.figure.clear()
        self.selection_artists = []
        names = DISPLAY_MODES[self.display_mode]
        fields = tuple(name for name in STAGE_PANELS[self.stage.get()] if name in self.session.metrics.columns)
        width = 5 if names == "R" else 8 / len(names)
        grid = self.figure.add_gridspec(
            2,
            len(names) + len(fields),
            left=0.075,
            bottom=0.12,
            top=0.91,
            right=0.982,
            wspace=0.17,
            hspace=0.12,
            height_ratios=(10, 1),
            width_ratios=[width] * len(names) + [1] * len(fields),
        )
        self.gather_axes = {}
        self.reference_axes = {}
        for col, name in enumerate(names):
            self.gather_axes[name] = self.figure.add_subplot(
                grid[0, col],
                sharex=self.gather_axes.get("Z"),
                sharey=self.gather_axes.get("Z"),
            )
            self.reference_axes[name] = self.figure.add_subplot(
                grid[1, col],
                sharex=self.gather_axes[name],
                sharey=self.reference_axes.get("Z"),
            )
        self.gather_ax = self.gather_axes["R"]
        self.metric_axes = [
            self.figure.add_subplot(grid[0, len(names) + i], sharey=self.gather_ax) for i, _ in enumerate(fields)
        ]
        self.row_axes = (*self.gather_axes.values(), *self.metric_axes)
        self.toolbar.update()
        focus = self.session.params["focus_window"]
        gain = self._get_gain()
        self.gain_text.set(f"× {gain:.4g} row/RF")
        tags = "  ·  ".join(widget.get() for widget in self.group_fields.values())
        self.figure.suptitle(f"{tags}  ·  R RF metrics  ·  Common display gain × {gain:.4g}", fontsize=9, color=MUTED)

        count = len(self.page_ids)
        self.gather_ax.set_ylim(max(count - 0.25, 0.5), -0.75)
        group_hits = self.previewed.hits if self.previewed is not None else {}
        self.plot_row = {item: i for i, item in enumerate(self.page_ids)}
        decisions = [self.session.states[item].state for item in self.page_ids]
        for name, ax in self.gather_axes.items():
            ax.set(xlim=focus)
            ax.set_title(f"{name} RF", loc="left", fontsize=10, color=INK, weight="bold")
            ax.axvline(0, lw=0.85, color=MUTED, ls="--", zorder=1)
            ax.tick_params(labelbottom=False, labelleft=False, left=False)
            if count:
                self._draw_component(ax, name, gain, decisions)
            else:
                ax.text(0.5, 0.5, "No traces in this view", transform=ax.transAxes, color=MUTED, ha="center", va="center", fontsize=8)
        first = next(iter(self.gather_axes.values()))
        start = self.page * int(self.page_size.get())
        tick_step = max(1, int(np.ceil(count / 16)))
        tick_rows = range(0, count, tick_step)
        first.set_yticks(list(tick_rows), [str(start + i + 1) for i in tick_rows])
        first.tick_params(labelleft=True, left=True)
        first.set_ylabel("Sorted row", fontsize=9, color=MUTED)

        for item in self.page_ids:
            if item in group_hits:
                row = self.plot_row[item]
                for ax in self.row_axes:
                    ax.axhspan(row - 0.46, row + 0.46, color="#ffebbd", zorder=0)

        frame = self.session.metrics.loc[self.page_ids]
        marks = [STATUS_COLORS[state] for state in decisions]
        for field, ax in zip(fields, self.metric_axes):
            values = pd.to_numeric(frame[field], errors="coerce").to_numpy(dtype=float)
            ax.scatter(values, np.arange(count), s=9, c=marks, linewidths=0, zorder=3)
            if count and not np.isfinite(values).any():
                ax.text(0.5, 0.5, "—", transform=ax.transAxes, ha="center", color=MUTED)
            ax.set_title(LABELS.get(field, field), fontsize=8, color=INK, pad=7)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
            ax.tick_params(labelleft=False, left=False, axis="y")

        self._draw_references()
        for ax in (*self.row_axes, *self.reference_axes.values()):
            ax.grid(axis="x", color=GRID, alpha=0.9)
            ax.tick_params(labelsize=8 if ax not in self.metric_axes else 7, colors=MUTED)
            for spine in ax.spines.values():
                spine.set_color(GRID)
        self._highlight()
        self._select(self.selected)
        self.canvas.draw_idle()

    def _draw_component(self, ax, name, gain, decisions):
        by_color = defaultdict(list)
        trace_lines = defaultdict(list)
        for i, (item, decision) in enumerate(zip(self.page_ids, decisions)):
            times, amplitudes = self.page_data[item][name]
            plus, minus = lobe_polygons(times, amplitudes, i, -gain)
            alpha = 0.23 if decision == "rejected" else 0.77
            by_color[POSITIVE, alpha].extend(plus)
            by_color[NEGATIVE, alpha].extend(minus)
            trace_lines[decision].append(np.column_stack((times, i - gain * amplitudes)))
        for (color, alpha), polygons in by_color.items():
            ax.add_collection(PolyCollection(polygons, facecolor=color, edgecolor="none", alpha=alpha, zorder=2))
        for state, lines in trace_lines.items():
            ax.add_collection(LineCollection(lines, colors=STATUS_COLORS[state], linewidths=0.42, alpha=0.75, zorder=3))

    def _draw_references(self):
        traces = {}
        group = self.current_group
        if self.groups.at[group, "reference_available"]:
            reference = self.session.current_beams[group]
            traces["R"] = (reference.times, reference.raw_beam)
            if reference is self.reference_source:
                traces.update(self.reference_data)
        limit = max((float(np.max(np.abs(traces[name][1]))) for name in self.reference_axes if name in traces), default=1.0) or 1.0
        for name, ax in self.reference_axes.items():
            ax.set_title("Group reference", loc="left", fontsize=8, color=INK)
            ax.axvline(0, lw=0.8, color=MUTED, ls="--", zorder=1)
            ax.axhline(0, lw=0.5, color=GRID, zorder=1)
            ax.set_ylim(-1.08 * limit, 1.08 * limit)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
            if name in traces:
                self._fill_signed_reference(ax, *traces[name])
            else:
                ax.text(0.5, 0.5, "Reference unavailable", transform=ax.transAxes, color=MUTED, ha="center", va="center", fontsize=8)
        first = next(iter(self.reference_axes.values()))
        first.set_ylabel("RF amplitude", fontsize=8, color=MUTED)
        for ax in list(self.reference_axes.values())[1:]:
            ax.tick_params(labelleft=False, left=False)
        self.reference_axes["R"].set_xlabel("Time from theoretical P (s)", fontsize=9, color=MUTED)

    @staticmethod
    def _fill_signed_reference(ax, times, values, label=None):
        ax.fill_between(times, 0, values, where=values >= 0, interpolate=True, color=POSITIVE, linewidth=0, zorder=2)
        ax.fill_between(times, 0, values, where=values < 0, interpolate=True, color=NEGATIVE, linewidth=0, zorder=2)
        ax.plot(times, values, color=INK, lw=0.55, zorder=3, label=label)

    def _select(self, item, reveal=False):
        self.selected = item
        if item is None:
            self.selected_text.set("Select a trace in the gather or table.")
            return
        if self.tree.exists(item) and self.tree.selection() != (item,):
            self.tree.selection_set(item)
        if reveal and self.tree.exists(item):
            self.tree.focus(item)
            self.tree.see(item)
        record = self.session.dataset.records[item]
        decision = self.session.states[item]
        text = f"{record.event_id}  ·  {record.network}.{record.station}.{record.location}.{record.band}  ·  {decision.state}"
        if decision.reason:
            text += f"  ·  {decision.reason}"
        self.selected_text.set(text)

    def _highlight(self):
        for artist in self.selection_artists:
            artist.remove()
        self.selection_artists = []
        if self.selected in self.plot_row:
            row = self.plot_row[self.selected]
            self.selection_artists = [ax.axhspan(row - 0.44, row + 0.44, color="#c7e3f7", zorder=0.5) for ax in self.row_axes]

    def _tree_pick(self, _event):
        if self.tree.selection():
            item = self.tree.selection()[0]
            self._select(item)
            if hasattr(self, "plot_row"):
                self._highlight()
                self.canvas.draw_idle()

    def _graph_pick(self, event):
        if (
            not self._ready()
            or self.active_plot_revision != self.plot_revision
            or self.toolbar.mode
            or event.button != 1
            or not hasattr(self, "row_axes")
            or event.inaxes not in self.row_axes
            or event.ydata is None
        ):
            return
        row = round(event.ydata)
        if 0 <= row < len(self.page_ids):
            self._select(self.page_ids[row], reveal=True)
            self._highlight()
            self.canvas.draw_idle()

    def _invalidate_preview(self):
        self.previewed = None
        self.preview_context = None
        self.preview_error = ""

    def _rules(self):
        if not self._ready():
            return
        stage = self.stage.get()
        dialog = self._dialog(f"{stage} rules")
        panel = ttk.Frame(dialog, padding=14)
        panel.pack(fill="both", expand=True)
        explanation = "Enable a row to reject traces outside its range. Leave an endpoint blank to keep that side open."
        if stage == "Trace":
            explanation += " Blank endpoints use the Type 4, 5 or 6 criterion."
        ttk.Label(panel, text=explanation, wraplength=470).grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 10))
        for column, title in enumerate(("Reject by", "Minimum", "Maximum")):
            ttk.Label(panel, text=title).grid(row=1, column=column, sticky="w")
        variables = {}
        for row, name in enumerate(STAGES[stage], 2):
            current = self.rule_widgets.get(name, (False, "", ""))
            flag = tk.BooleanVar(dialog, current[0])
            lower, upper = (tk.StringVar(dialog, value) for value in current[1:])
            variables[name] = (flag, lower, upper)
            label = LABELS.get(name, name)
            if stage == "Trace":
                label += f" · {LABELS[STAGE_PANELS[stage][row - 2]]}"
            ttk.Checkbutton(panel, text=label, variable=flag).grid(row=row, column=0, sticky="w", pady=2)
            ttk.Entry(panel, width=12, textvariable=lower).grid(row=row, column=1, padx=5, pady=2)
            ttk.Entry(panel, width=12, textvariable=upper).grid(row=row, column=2, padx=5, pady=2)
        message = tk.StringVar(dialog)
        ttk.Label(panel, textvariable=message, foreground=NEGATIVE, wraplength=460).grid(
            row=9, column=0, columnspan=3, sticky="w", pady=6
        )

        def save():
            values = {key: tuple(var.get() for var in entry) for key, entry in variables.items()}
            try:
                self._parse_rules(stage, values)
            except ValueError as exc:
                message.set(str(exc))
                return
            dialog.destroy()
            self._store_rules(values)

        ttk.Button(panel, text="Done", command=save).grid(row=10, column=2, sticky="e")
        ttk.Button(panel, text="Cancel", command=dialog.destroy).grid(row=10, column=1, sticky="e")

    def _store_rules(self, values):
        self.rule_widgets.update(values)
        self.session.gui_state["rules"] = {key: list(entry) for key, entry in self.rule_widgets.items()}
        self.unsaved = True
        self._invalidate_preview()
        self._save_now(redraw=True)

    @staticmethod
    def _parse_rules(stage, values):
        rules = {}
        for i, name in enumerate(STAGES[stage]):
            enabled, low, high = values.get(name, (False, "", ""))
            if not enabled:
                continue
            label = LABELS.get(name, name)
            minimum = numeric(low, f"{label} minimum") if low.strip() else None
            maximum = numeric(high, f"{label} maximum") if high.strip() else None
            if minimum is None and maximum is None:
                if stage == "Trace":
                    rules[name] = ("==", 1)
                    continue
                raise ValueError(f"Set a minimum or maximum for {label}.")
            if minimum is not None and maximum is not None and minimum > maximum:
                raise ValueError(f"{label} minimum exceeds its maximum.")
            metric = STAGE_PANELS[stage][i] if stage == "Trace" else name
            rules[metric] = {key: value for key, value in (("min", minimum), ("max", maximum)) if value is not None}
        return rules

    def _dialog(self, title, modal=True):
        dialog = tk.Toplevel(self)
        dialog.title(title)
        if modal:
            dialog.transient(self)
            dialog.grab_set()
            dialog.focus_set()
        dialog.bind("<Escape>", lambda event: dialog.destroy())
        close_on_q(dialog)
        return dialog

    def _windows(self):
        if not self._ready():
            return
        dialog = self._dialog("Windows and grouping")
        panel = ttk.Frame(dialog, padding=14)
        panel.pack(fill="both", expand=True)
        params = self.session.params
        windows = {
            "focus_window": "Focus, amplitude and reference",
            **{key: value for key, value in WINDOW_LABELS.items() if key in params},
        }
        fields = ("type6_duration_s", "group_baz_width_deg", "group_slowness_width_s_per_km")
        field_labels = ("Type 6 minimum duration (s)", "BAZ bin width (°)", "p bin width (s/km)")
        entries = {}
        ttk.Label(panel, text="Window from theoretical P (s)").grid(row=0, column=0, sticky="w")
        ttk.Label(panel, text="Start").grid(row=0, column=1, sticky="w")
        ttk.Label(panel, text="End").grid(row=0, column=2, sticky="w")
        for row, (key, label) in enumerate(windows.items(), 1):
            ttk.Label(panel, text=label).grid(row=row, column=0, sticky="w", padx=(0, 10))
            variables = [tk.StringVar(dialog, f"{value:g}") for value in params[key]]
            entries[key] = variables
            for column, variable in enumerate(variables, 1):
                ttk.Entry(panel, width=10, textvariable=variable).grid(row=row, column=column, padx=4, pady=2)
        row = len(windows) + 1
        for key, label in zip(fields, field_labels):
            if key not in params:
                continue
            ttk.Label(panel, text=label).grid(row=row, column=0, sticky="w")
            entries[key] = tk.StringVar(dialog, f"{params[key]:g}")
            ttk.Entry(panel, width=10, textvariable=entries[key]).grid(row=row, column=1, padx=4, pady=2)
            row += 1
        message = tk.StringVar(dialog, "Trace windows must fit in the focus window.")
        ttk.Label(panel, textvariable=message, wraplength=400).grid(row=row, column=0, columnspan=3, sticky="w", pady=8)

        def save():
            try:
                updated = {
                    key: [numeric(var.get(), key) for var in editor]
                    if isinstance(editor, list)
                    else numeric(editor.get(), key)
                    for key, editor in entries.items()
                }
                focus_lo, focus_hi = updated["focus_window"]
                for key, label in windows.items():
                    if key == "focus_window":
                        continue
                    lo, hi = updated[key]
                    if not focus_lo <= lo < hi <= focus_hi:
                        raise ValueError(f"{label} must be increasing and inside the focus window.")
                baz_width = updated.get("group_baz_width_deg", 45)
                if not 0 < baz_width <= 360 or not np.isclose(360 / baz_width, round(360 / baz_width)):
                    raise ValueError("BAZ width must be positive and divide 360°.")
                if updated.get("group_slowness_width_s_per_km", 0.01) <= 0:
                    raise ValueError("p width must be positive.")
            except ValueError as exc:
                message.set(str(exc))
                return
            dialog.destroy()
            self._mutate("Recomputing windows and groups…", lambda: self.session.update_params(updated))

        ttk.Button(panel, text="Recompute", command=save).grid(row=row + 1, column=2, sticky="e")
        ttk.Button(panel, text="Cancel", command=dialog.destroy).grid(row=row + 1, column=1, sticky="e")

    def _preview(self):
        if not self._ready():
            return
        self._invalidate_preview()
        self._refresh_auto_preview()
        message = (
            f"Enable at least one {self.stage.get()} rule."
            if self.previewed is None and not self.preview_error
            else None
        )
        self._render(message)

    def _refresh_auto_preview(self):
        stage = self.stage.get()
        context = (stage, self.scope.get(), self.current_group)
        if context == self.preview_context:
            return
        self._invalidate_preview()
        self.preview_context = context
        try:
            rules = self._parse_rules(stage, self.rule_widgets)
            if rules:
                self.previewed = self.session.preview(rules, self._scope_ids())
        except (KeyError, ValueError) as exc:
            self.preview_error = f"{stage} preview unavailable · {exc}"

    def _preview_summary(self, preview):
        live = self.groups.at[self.current_group, "n_active"]
        selected_hits = sum(item in preview.hits for item in self.group_members[self.current_group])
        stage, scope, _ = self.preview_context
        return (
            f"{stage} preview · {scope} scope · {len(preview.hits)} hits · "
            f"{preview.remaining} live in scope after apply · {live - selected_hits} in displayed group"
        )

    def _apply(self):
        if not self._ready() or self.previewed is None or not self.previewed.hits:
            return
        preview, context = self.previewed, self.preview_context
        self._mutate(
            f"Applying {context[0]} preview…",
            lambda: self.session.apply(preview),
            f"Rejected {len(preview.hits)} traces from the {context[0]} preview.",
        )

    def _iterate(self):
        if not self._ready() or self.stage.get() != "Stat":
            return
        if self.previewed is None or self.preview_context[0] != "Stat" or not self.previewed.hits:
            self.status.set("Preview the Stat rules before iterating.")
            return
        preview = self.previewed
        scope_ids = self._scope_ids()
        if not messagebox.askyesno(
            "Iterate Stat",
            "Apply the Stat rules, rebuild the group references, "
            "and repeat until no additional traces are rejected?",
            parent=self,
            default="no",
        ):
            return
        self._mutate(
            "Iterating Stat and refreshing group references…",
            lambda: self.session.iterate_stat(preview.rules, scope_ids),
            lambda result: (
                f"Stat applied {sum(bool(p.hits) for p in result.passes)} passes "
                f"and rejected {result.rejected_count} traces."
                + (" Reached the pass limit." if result.reached_limit else "")
            ),
        )

    def _mutate(self, status, action, summary=None):
        if not self._ready():
            return
        group = self.groups.loc[self.current_group]
        version, station = group["version"], group["station"]
        self._invalidate_preview()

        def work():
            result = action()
            try:
                self.session.save(self.args.session)
            except (OSError, ValueError) as exc:
                return result, str(exc)
            return result, ""

        def refreshed(outcome):
            result, save_issue = outcome
            self.unsaved = bool(save_issue)
            self._refresh_index()
            current = self.current_group
            if self.selected is not None:
                linked = self.session.metrics.at[self.selected, "group"]
                if linked in self.groups.index:
                    current = linked
            if current not in self.groups.index:
                subset = self.groups[(self.groups.version == version) & (self.groups.station == station)]
                current = (subset if len(subset) else self.groups).n_total.idxmax()
                self.page = 0
            if current != self.current_group:
                self.page = 0
            self._set_group(current)
            text = summary(result) if callable(summary) else summary or "Session saved."
            self._render(f"Session save failed · {save_issue}" if save_issue else text)

        self._submit(status, work, refreshed)

    def _decision(self, state):
        if not self._ready():
            return

        batch = bool(self.checked_ids)
        candidates = (item for item in self.page_ids if item in self.checked_ids) if batch else (self.selected,)
        targets = tuple(
            item for item in candidates if item is not None and self.session.states[item].state != state
        )
        if not targets:
            if batch:
                self._set_page_checks(False)
                self.status.set(f"All checked traces were already {state}.")
            return

        if state == "unreviewed" and not batch and self.session.states[targets[0]].state == "accepted":
            reason = "manual restore to unreviewed"
        else:
            reason = "manual restore" if state == "unreviewed" else f"manual {state}"

        def report(count):
            if not batch:
                return "Session saved."
            self.checked_ids.clear()
            verb = {"accepted": "Accepted", "rejected": "Rejected", "unreviewed": "Restored"}[state]
            return f"{verb} {count} {'trace' if count == 1 else 'traces'}."

        self._mutate(
            f"Updating decision to {state}…",
            lambda: self.session.set_state(targets, state, reason),
            report,
        )

    def _cutoff(self):
        if not self._ready() or self.selected is None:
            return
        if self.sort_key in ("time", "event_id", "state", "baz", "p_s_per_km"):
            self.status.set("Sort by a numerical QC metric before setting a cutoff.")
            return
        frame = self.session.metrics
        sorted_ids = ordered_records(frame, self._scope_ids(), self.session.states, self.sort_key, self.ascending, "Live")
        if self.selected not in sorted_ids:
            self.status.set("Select a live trace to set a cutoff.")
            return
        value = frame.at[self.selected, self.sort_key]
        if pd.isna(value):
            self.status.set("Select a trace with a finite metric to set a cutoff.")
            return
        hits = [item for item in sorted_ids[sorted_ids.index(self.selected) :] if pd.notna(frame.at[item, self.sort_key])]
        direction = "ascending" if self.ascending else "descending"
        label = LABELS.get(self.sort_key, self.sort_key)
        scope = self.scope.get()
        if not messagebox.askyesno(
            "Apply sorted cutoff",
            f"Reject {len(hits)} live traces from the selected row to the end "
            f"of the {direction} {label} order across all pages of this {scope.lower()}?",
            parent=self,
            default="no",
        ):
            return
        reason = f"manual cutoff from {label} {fmt(value)} ({direction}, {scope.lower()})"
        self._mutate(
            "Applying sorted cutoff…",
            lambda: self.session.set_state(hits, "rejected", reason),
            f"Rejected {len(hits)} traces across the {scope.lower()} scope.",
        )

    def _history(self, direction):
        if self._ready():
            self._mutate(
                f"{direction.title()}…",
                getattr(self.session, direction),
                lambda result: f"{direction.title()} completed." if result else f"No action to {direction}.",
            )

    def _next_station(self):
        if not self._ready():
            return
        version = self.groups.at[self.current_group, "version"]
        current = self.groups.at[self.current_group, "station"]
        subset = self.groups.loc[self.groups.version == version]
        stations = sorted(subset.station.unique())
        if len(stations) < 2:
            return
        station = stations[(stations.index(current) + 1) % len(stations)]
        self._show_group(subset.loc[subset.station == station].n_total.idxmax())

    def _save_now(self, *, redraw=False):
        if self._ready():

            def save():
                try:
                    self.session.save(self.args.session)
                except (OSError, ValueError) as exc:
                    if not redraw:
                        raise
                    return str(exc)
                return ""

            def saved(save_issue):
                self.unsaved = bool(save_issue)
                message = f"Session save failed · {save_issue}" if save_issue else f"Saved {self.args.session}"
                if redraw:
                    self._render(message)
                else:
                    self.status.set(message)

            self._submit("Saving session…", save, saved)

    def _export_figure(self):
        if not self._ready() or self.active_plot_revision != self.plot_revision:
            return
        target = filedialog.asksaveasfilename(
            parent=self,
            title="Export displayed RF figure",
            defaultextension=".png",
            initialfile="qc-gather.png",
            filetypes=[("PNG image", "*.png"), ("PDF", "*.pdf")],
        )
        if not target:
            return
        path = Path(target)
        try:
            self._check_destination(path)
            self.figure.savefig(path, dpi=180)
        except (OSError, ValueError) as exc:
            messagebox.showerror("Figure export failed", str(exc), parent=self)
        else:
            self.status.set(f"Exported {path}")

    def _export_tables(self):
        if not self._ready():
            return
        target = filedialog.askdirectory(parent=self, title="Export decisions and metrics")
        if target:
            folder = Path(target)
            self._submit(
                "Exporting tables…",
                lambda: (self._check_destination(folder), self.session.export(folder)),
                lambda result: self.status.set(f"Exported review tables to {folder}"),
            )

    def _export_accepted(self):
        if not self._ready():
            return
        count = sum(decision.state == "accepted" for decision in self.session.states.values())
        if not count:
            self.status.set("Accept at least one event before exporting H5.")
            return
        target = filedialog.asksaveasfilename(
            parent=self,
            title=f"Export {count} accepted Z/R/T triples",
            defaultextension=".h5",
            initialfile="accepted-rf.h5",
            filetypes=[("HDF5", "*.h5")],
        )
        if target:
            path = Path(target)
            self._submit(
                "Exporting full unnormalized accepted traces…",
                lambda: (self._check_destination(path), self.session.export_accepted(path)),
                lambda result: self.status.set(f"Exported {count} accepted triples to {path}"),
            )

    def _check_destination(self, path):
        resolved = path.resolve()
        root = self.session.dataset.root
        parent = root.parent if root.name in ("RF0.5", "RF1.0") else root
        input_dirs = {(parent / version).resolve() for version in ("RF0.5", "RF1.0")}
        if any(resolved == folder or folder in resolved.parents for folder in input_dirs):
            raise ValueError("Choose an export location outside the RF input directories.")

    def _references(self):
        if not self._ready():
            return
        group = self.current_group
        snapshot = self.session.current_groups.loc[group]
        dialog = self._dialog("Group references", modal=False)
        info = ttk.Frame(dialog, padding=10)
        info.pack(fill="x")
        ttk.Label(
            info,
            text=f"{snapshot.version}  ·  {snapshot.station}  ·  {snapshot.year}  ·  "
            f"{self.group_fields['baz_bin'].get()}  ·  p {self.group_fields['p_bin'].get()} s/km",
        ).pack(anchor="w")
        ttk.Label(info, text=self.summary.get(), style="QC.Note.TLabel").pack(anchor="w")
        figure = Figure(figsize=(8, 5), dpi=95, layout="constrained")
        axs = figure.subplots(2, 1, sharex=True)
        focus = self.session.params["focus_window"]
        params = self.session.params
        widths = ("group_baz_width_deg", "group_slowness_width_s_per_km")
        compatible = all(params[key] == DEFAULT_PARAMS[key] for key in widths)
        sources = [(self.session.current_beams, self.session.current_groups, "Live")]
        if compatible:
            sources.insert(0, (self.session.baseline_beams, self.session.baseline_groups, "Initial"))
        else:
            ttk.Label(
                info,
                text="Initial references use the default 45° and 0.01 s/km bins.",
                style="QC.Note.TLabel",
            ).pack(anchor="w")
        for mapping, groups, kind in sources:
            reference = mapping.get(group)
            if reference is None or not groups.at[group, "reference_available"]:
                continue
            for ax, values in zip(axs, (reference.raw_beam, reference.normalized_beam)):
                if kind == "Live":
                    self._fill_signed_reference(ax, reference.times, values, label="Live")
                else:
                    ax.plot(reference.times, values, color=MUTED, ls="--", lw=1.1, label="Initial", zorder=4)
        for ax, label in zip(axs, ("Raw-amplitude reference", "Unit-amplitude reference")):
            ax.set(xlim=focus, ylabel="RF amplitude", title=label)
            ax.axvline(0, color=MUTED, ls="--", lw=0.7)
            if ax.lines[:-1]:
                ax.legend(loc="upper right")
            else:
                ax.text(0.5, 0.5, "Reference unavailable", transform=ax.transAxes, color=MUTED, ha="center", va="center")
            ax.grid(color=GRID)
        axs[-1].set_xlabel("Time from theoretical P (s)")
        self._embed_figure(dialog, figure)

    def _details(self, compare=False):
        if not self._ready() or self.selected is None:
            return
        primary = self.session.dataset.records[self.selected]
        if compare:
            records, message = self._compare_records(primary)
            if records is None:
                self.status.set(message)
                messagebox.showinfo("Compare", message, parent=self)
                return
        else:
            records = [primary]

        def read():
            result = []
            for record in records:
                traces = {name: (trace.times, trace.data) for name, trace in record.components.items()}
                if compare:
                    result.append((record, traces, None, ""))
                    continue
                try:
                    raw = load_detail_waveforms(record, self.args.manifest, self.args.waveform_root)
                    raw_issue = ""
                except (OSError, ValueError, KeyError, IndexError) as exc:
                    raw, raw_issue = None, str(exc)
                result.append((record, traces, raw, raw_issue))
            return compare, result

        self._submit(f"Reading {primary.event_id} details…", read, self._display_details)

    def _compare_records(self, primary):
        """Return the same trace from RF0.5 and RF1.0 in that order, or a reason."""
        loaded = sorted({record.version for record in self.session.dataset.records.values()})
        if len(loaded) < 2:
            return None, (
                f"Compare needs both Gaussian versions; this session loaded only {', '.join(loaded) or 'no version'}."
            )
        fields = ("network", "station", "location", "event_id", "band")
        key = tuple(getattr(primary, field) for field in fields)
        matches = {
            record.version: record
            for record in self.session.dataset.records.values()
            if tuple(getattr(record, field) for field in fields) == key
        }
        records = []
        for version in COMPARE_VERSIONS:
            record = matches.get(version)
            if record is None:
                return None, (
                    f"Compare found no {version} record for {primary.event_id} "
                    f"{primary.network}.{primary.station}.{primary.location or '--'}.{primary.band}."
                )
            records.append(record)
        return records, ""

    def _event_waveforms(self):
        if not self._ready() or self.selected is None:
            return
        record = self.session.dataset.records[self.selected]
        self._submit(
            f"Reading waveforms for {record.event_id}…",
            lambda: load_event_waveforms(record, self.args.manifest, self.args.waveform_root, self.args.canonical),
            self._display_event_waveforms,
        )

    def _display_event_waveforms(self, data):
        return show_event_waveforms(self, data)

    def _display_details(self, payload):
        compare, records = payload
        primary = records[0][0]
        if compare:
            self._display_compare(primary, [(record, traces) for record, traces, _, _ in records])
            return
        dialog = self._dialog(f"{primary.event_id} · {primary.station} · RF details", modal=False)
        screen_width, screen_height = dialog.winfo_screenwidth(), dialog.winfo_screenheight()
        width = min(1100, screen_width - 55)
        height = min(820 if len(records) == 1 else 870, screen_height - 95)
        dialog.geometry(f"{width}x{height}+{(screen_width - width) // 2}+{(screen_height - height) // 2}")
        tabs = ttk.Notebook(dialog)
        tabs.pack(fill="both", expand=True, padx=5, pady=5)
        chart = ttk.Frame(tabs)
        notes = ttk.Frame(tabs)
        tabs.add(chart, text="Waveforms")
        tabs.add(notes, text="Metadata and diagnostics")

        figure = Figure(figsize=(11.5, 7.4 if len(records) == 1 else 9), dpi=90, layout="constrained")
        figure.get_layout_engine().set(h_pad=0.025, hspace=0.01)
        figure.supxlabel("Time from theoretical P (s)", fontsize=9)
        grid = figure.subplots(4 * len(records), 2)
        rf_time_axis, waveform_time_axis = grid[0]
        rf_window = (
            min(times[0] for _, traces, _, _ in records for times, _ in traces.values()),
            max(times[-1] for _, traces, _, _ in records for times, _ in traces.values()),
        )
        rf_limit = max((float(np.max(np.abs(y))) for _, traces, _, _ in records for _, y in traces.values()), default=1) or 1
        waveform_limit = (
            max(
                (float(np.max(np.abs(y))) for _, _, raw, _ in records if raw is not None for _, y in raw.traces.values() if y.size),
                default=1,
            )
            or 1
        )
        radial_samples = [raw.traces["R"][1] for _, _, raw, _ in records if raw is not None]
        radial_limit = max((float(np.max(np.abs(y))) for y in radial_samples if y.size), default=1) or 1
        decision_text = []
        for i, (record, traces, raw, _raw_issue) in enumerate(records):
            first = 4 * i
            decision = self.session.states[record.id]
            decision_text.append(f"{record.version} {decision.state}")
            for row, component in enumerate("ZRT"):
                ax = grid[first + row, 0]
                waveform = grid[first + row, 1]
                if ax is not rf_time_axis:
                    ax.sharex(rf_time_axis)
                    waveform.sharex(waveform_time_axis)
                times, values = traces[component]
                ax.fill_between(times, 0, values, where=values >= 0, interpolate=True, color=POSITIVE, linewidth=0)
                ax.fill_between(times, 0, values, where=values < 0, interpolate=True, color=NEGATIVE, linewidth=0)
                ax.plot(times, values, lw=0.45, color=INK)
                ax.set(ylim=(-rf_limit * 1.08, rf_limit * 1.08), ylabel=f"{component} RF")
                waveform.set(ylim=(-waveform_limit * 1.08, waveform_limit * 1.08), ylabel=f"{component} waveform")
                if row == 0:
                    ax.set_title(f"{record.version} · {decision.state}", fontsize=11, loc="left")
                    waveform.set_title("Pre-deconvolution ZRT · filtered corrected SAC", fontsize=11, loc="left")
                if raw is not None and raw.traces[component][0].size:
                    waveform.plot(*raw.traces[component], lw=0.65, color="black")
                elif row == 1:
                    waveform.text(
                        0.5,
                        0.5,
                        "Corrected SAC unavailable in this window. See diagnostics.",
                        transform=waveform.transAxes,
                        ha="center",
                        color=MUTED,
                        fontsize=9,
                    )
            radial = grid[first + 3, 0]
            radial.sharex(waveform_time_axis)
            grid[first + 3, 1].set_visible(False)
            radial.set(ylabel="Filtered R", ylim=(-radial_limit * 1.08, radial_limit * 1.08))
            radial.axvspan(-60, -10, color="#e6dcca", alpha=0.65, label="SNR1 noise")
            radial.axvspan(0, 50, color="#cde1ed", alpha=0.65, label="SNR1 signal")
            radial.axvspan(-11, -1, facecolor="none", edgecolor="#826747", lw=0.75, hatch="//", label="SNR2 noise")
            radial.axvspan(0, 10, facecolor="none", edgecolor=POSITIVE, lw=0.75, hatch="//", label="SNR2 signal")
            if raw is not None and raw.traces["R"][0].size:
                radial.plot(*raw.traces["R"], lw=0.6, color="black")
                radial.set_title(
                    f"Filtered corrected SAC · SNR1 {fmt(raw.snr1)} dB · SNR2 {fmt(raw.snr2)} dB",
                    loc="left",
                    fontsize=9,
                )
            else:
                radial.text(
                    0.5,
                    0.5,
                    "Corrected SAC unavailable. See diagnostics.",
                    transform=radial.transAxes,
                    ha="center",
                    color=MUTED,
                    fontsize=9,
                )
            radial.legend(loc="upper right", fontsize=7, ncols=2)
        rf_time_axis.set_xlim(rf_window)
        waveform_time_axis.set_xlim(DETAIL_WAVEFORM_WINDOW)
        for ax in grid.flat:
            if not ax.get_visible():
                continue
            ax.axvline(0, color=MUTED, ls="--", lw=0.65)
            ax.axhline(0, color=MUTED, lw=0.4)
            ax.grid(axis="x", color=GRID)
            ax.tick_params(labelsize=8)
            ax.tick_params(axis="x", length=2.5, pad=2)
        self._embed_figure(chart, figure)

        text = tk.Text(notes, wrap="word", padx=14, pady=12, width=86, height=30)
        scrollbar = ttk.Scrollbar(notes, orient="vertical", command=text.yview)
        text.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        text.pack(fill="both", expand=True)
        for record, _, raw, raw_issue in records:
            decision = self.session.states[record.id]
            text.insert(
                "end",
                f"{record.version}  ·  {record.event_id}  ·  "
                f"{record.network}.{record.station}.{record.location}.{record.band}\n"
                f"Decision  {decision.state}   {decision.reason}\n\n",
            )
            row = self.session.metrics.loc[record.id]
            baseline = self.session.baseline.loc[record.id]
            fields = (
                *STAGES["Decon"],
                *STAGES["Trace"],
                "type4_peak",
                "type5_reference_peak",
                "type5_coda_peak",
                "type5_diff",
                "type5_diff_raw",
                "type6_longest_s",
                "type6_windows",
                *STAGES["Stat"],
                "SW_raw",
                "RFQI_raw",
                "trace_status",
                "group_status",
                "group_warning",
                "iterations_R",
            )
            text.insert("end", "Metric                         Current          Initial\n")
            for field in fields:
                if field in row:
                    text.insert("end", f"{LABELS.get(field, field):<30} {fmt(row[field]):<16} {fmt(baseline[field])}\n")
            text.insert("end", "\nCorrected SAC radial\n")
            if raw is not None:
                text.insert(
                    "end",
                    f"SNR1  {fmt(raw.snr1)} dB   Complete windows  {raw.complete1}\n"
                    f"SNR2  {fmt(raw.snr2)} dB   Complete windows  {raw.complete2}\n",
                )
                text.insert("end", "\n".join(raw.paths.values()) + "\n")
            else:
                text.insert("end", f"{raw_issue}\n")
            text.insert("end", "\nRF source metadata\n")
            for key, value in sorted(record.metadata.items()):
                text.insert("end", f"{key:<30} {fmt(value)}\n")
            text.insert("end", "\n")
        text.configure(state="disabled", font="TkFixedFont")
        self.status.set(f"{primary.event_id} · {' · '.join(decision_text)}")

    def _display_compare(self, primary, pairs):
        """Show RF0.5 and RF1.0 side by side with one native scale per component row."""
        dialog = self._dialog(f"{primary.event_id} · {primary.station} · Gaussian comparison", modal=False)
        screen_width, screen_height = dialog.winfo_screenwidth(), dialog.winfo_screenheight()
        width = min(1120, screen_width - 55)
        height = min(790, screen_height - 95)
        dialog.geometry(f"{width}x{height}+{(screen_width - width) // 2}+{(screen_height - height) // 2}")
        interval = (
            min(times[0] for _, traces in pairs for times, _ in traces.values()),
            max(times[-1] for _, traces in pairs for times, _ in traces.values()),
        )
        limits = {
            component: max((float(np.max(np.abs(traces[component][1]))) for _, traces in pairs), default=1) or 1
            for component in "ZRT"
        }
        header = ttk.Frame(dialog, padding=(10, 6, 10, 0))
        header.pack(fill="x")
        ttk.Label(
            header,
            text=(
                f"{primary.event_id}  ·  native unnormalized RF  ·  row amplitude "
                + "  ".join(f"{name} ±{limits[name]:.4g}" for name in "ZRT")
            ),
            font=("TkDefaultFont", 11, "bold"),
        ).pack(anchor="w")
        ttk.Label(
            header,
            text=(
                f"Left {pairs[0][0].version}  ·  right {pairs[1][0].version}  ·  "
                "each Z, R and T row shares one vertical scale and one time axis across versions."
            ),
            style="QC.Note.TLabel",
            wraplength=width - 40,
        ).pack(anchor="w", pady=(2, 0))
        tabs = ttk.Notebook(dialog)
        tabs.pack(fill="both", expand=True, padx=5, pady=5)
        chart = ttk.Frame(tabs)
        notes = ttk.Frame(tabs)
        tabs.add(chart, text="RF waveforms")
        tabs.add(notes, text="Metadata and diagnostics")

        figure = Figure(figsize=(11.2, 7.0), dpi=90, layout="constrained")
        figure.supxlabel("Time from theoretical P (s)", fontsize=9)
        grid = figure.subplots(3, 2, sharex=True, sharey="row")
        for column, (record, traces) in enumerate(pairs):
            decision = self.session.states[record.id]
            for row, component in enumerate("ZRT"):
                ax = grid[row, column]
                times, values = traces[component]
                ax.fill_between(times, 0, values, where=values >= 0, interpolate=True, color=POSITIVE, linewidth=0)
                ax.fill_between(times, 0, values, where=values < 0, interpolate=True, color=NEGATIVE, linewidth=0)
                ax.plot(times, values, lw=0.45, color=INK)
                if row == 0:
                    ax.set_title(f"{record.version} · {decision.state}", fontsize=11, loc="left")
                if column == 0:
                    ax.set_ylabel(f"{component} RF\n±{limits[component]:.3g}")
                ax.set_ylim(-limits[component] * 1.08, limits[component] * 1.08)
                ax.axvline(0, color=MUTED, ls="--", lw=0.65)
                ax.axhline(0, color=MUTED, lw=0.4)
                ax.grid(axis="x", color=GRID)
                ax.tick_params(labelsize=8)
                ax.tick_params(axis="x", length=2.5, pad=2, labelbottom=True)
        grid[0, 0].set_xlim(interval)
        self._embed_figure(chart, figure)

        text = tk.Text(notes, wrap="word", padx=14, pady=12, width=86, height=30)
        scrollbar = ttk.Scrollbar(notes, orient="vertical", command=text.yview)
        text.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        text.pack(fill="both", expand=True)
        fields = (
            *STAGES["Decon"],
            *STAGES["Trace"],
            "type4_peak",
            "type5_reference_peak",
            "type5_coda_peak",
            "type5_diff",
            "type5_diff_raw",
            "type6_longest_s",
            "type6_windows",
            *STAGES["Stat"],
            "SW_raw",
            "RFQI_raw",
            "trace_status",
            "group_status",
            "group_warning",
            "iterations_R",
        )
        for record, _ in pairs:
            decision = self.session.states[record.id]
            text.insert(
                "end",
                f"{record.version}  ·  {record.event_id}  ·  "
                f"{record.network}.{record.station}.{record.location}.{record.band}\n"
                f"Decision  {decision.state}   {decision.reason}\n\n",
            )
            row = self.session.metrics.loc[record.id]
            baseline = self.session.baseline.loc[record.id]
            text.insert("end", "Metric                         Current          Initial\n")
            for field in fields:
                if field in row:
                    text.insert("end", f"{LABELS.get(field, field):<30} {fmt(row[field]):<16} {fmt(baseline[field])}\n")
            text.insert("end", "\nRF source metadata\n")
            for key, value in sorted(record.metadata.items()):
                text.insert("end", f"{key:<30} {fmt(value)}\n")
            text.insert("end", "\n")
        text.insert(
            "end",
            "Compare draws the saved, unnormalized RF only. Use Details or Event waveforms for corrected-SAC views.\n",
        )
        text.configure(state="disabled", font="TkFixedFont")
        states = " · ".join(f"{record.version} {self.session.states[record.id].state}" for record, _ in pairs)
        amplitudes = " · ".join(f"{name} ±{limits[name]:.4g}" for name in "ZRT")
        self.status.set(f"{primary.event_id} · {states} · row amplitude {amplitudes}")

    @staticmethod
    def _embed_figure(parent, figure):
        canvas = FigureCanvasTkAgg(figure, master=parent)
        toolbar = NavigationToolbar2Tk(canvas, parent, pack_toolbar=False)
        toolbar.pack(side="bottom", fill="x")
        canvas.get_tk_widget().pack(fill="both", expand=True)
        canvas.draw_idle()

    def _key(self, event):
        if not self._ready() or self._typing(event):
            return
        if event.state & self.blocked_state:
            return
        key = event.keysym.lower()
        bindings = {
            "i": lambda: self.tree.focus_set(),
            "o": self._cutoff,
            "j": lambda: self._history("undo"),
            "u": lambda: self._history("redo"),
            "x": lambda: self._set_view("All" if self.view.get() == "Excluded" else "Excluded"),
            "a": self._apply,
            "y": lambda: self._decision("accepted"),
            "n": lambda: self._decision("rejected"),
            "d": self._details,
            "e": self._event_waveforms,
            "c": lambda: self._details(compare=True),
            "prior": lambda: self._change_page(-1),
            "next": lambda: self._change_page(1),
        }
        bindings.update({GROUP_KEYS[field]: (lambda name=field: self._cycle_group(name)) for field in GROUP_FIELDS})
        if key in bindings:
            bindings[key]()
            return "break"

    def _typing(self, event=None):
        """True when a text control owns the keystroke or the focus."""
        if event is not None and text_widget(event.widget):
            return True
        try:
            focused = self.focus_get()
        except (KeyError, tk.TclError):
            focused = None
        return text_widget(focused)

    def _close(self):
        if self.future is not None:
            if not self.requested_close:
                self.status.set("Closing after the current operation…")
            self.requested_close = True
        else:
            self.requested_close = False
            if not self.unsaved or messagebox.askyesno("Unsaved QC session", "Close with unsaved changes?", parent=self, default="no"):
                self.destroy()


def _discover_default_file(data_dir: Path, pattern: str, fallback: Path) -> Path:
    if data_dir.is_dir():
        matches = sorted(data_dir.glob(pattern))
        if matches:
            return matches[0]
    return fallback


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=DEFAULT_ROOT,
        help="directory containing RF0.5 and RF1.0 (default: bundled example_data)",
    )
    parser.add_argument(
        "--version",
        choices=("RF0.5", "RF1.0"),
        action="append",
        help="load one Gaussian version; repeat for both",
    )
    parser.add_argument("--stations", nargs="+", help="limit input to selected stations")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="manifest of corrected SAC Z/N/E paths for Details and Event waveforms",
    )
    parser.add_argument(
        "--waveform-root",
        type=Path,
        default=None,
        help="root directory containing the corrected SAC paths",
    )
    parser.add_argument("--canonical", type=Path, help="optional canonical event-origin CSV for Event waveforms")
    parser.add_argument("--session", type=Path, help="local JSON session to create or resume")
    parser.add_argument("--page-size", type=int, default=80, help="positive number of traces per page")
    parser.add_argument("--selftest", action="store_true", help="draw one page, check the widgets, then exit")
    args = parser.parse_args(argv)
    if args.page_size < 1:
        parser.error("--page-size must be a positive integer")
    args.root = args.root.expanduser().resolve()
    data_dir = args.root / "data"
    if args.manifest is None:
        args.manifest = _discover_default_file(data_dir, "waveform4rf_*.dat", data_dir / "waveform4rf_ULM.dat")
    args.manifest = args.manifest.expanduser().resolve()
    if args.waveform_root is None:
        args.waveform_root = args.root / "waveform_rf"
    args.waveform_root = args.waveform_root.expanduser().resolve()
    if args.canonical is not None:
        args.canonical = args.canonical.expanduser().resolve()
    else:
        candidate = _discover_default_file(data_dir, "catalog_*.csv", data_dir / "catalog_ulm_demo.csv")
        if candidate.is_file():
            args.canonical = candidate.resolve()
    if args.session is None:
        session_key = repr((str(args.root), sorted(set(args.version or ())), sorted(set(args.stations or ()))))
        name = sha256(session_key.encode()).hexdigest()[:12]
        args.session = REPO_ROOT / "results" / f"session-{name}.json"
    args.session = args.session.expanduser().resolve()
    if any(folder in ("RF0.5", "RF1.0") for folder in args.session.parts[:-1]):
        parser.error("--session must be outside RF input directories")
    args.selftest_failed = False
    return args


def main(argv=None):
    args = parse_args(argv)
    app = QCApp(args)
    try:
        app.mainloop()
    finally:
        app.worker.shutdown()
    return 1 if args.selftest_failed else 0


if __name__ == "__main__":
    sys.exit(main())
