"""Read and compare corrected SAC and pre-deconvolution waveforms by event."""

from collections import Counter, defaultdict
import csv
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np

from .pipeline.rf_utils import read_zne_groups, resolve_waveform_path
from .shortcuts import close_on_q


WINDOW = (-60, 85)
STATION_ROW_HEIGHT = 290
COMPACT_ROW_HEIGHT = 150
OVERVIEW_MIN_ROW_HEIGHT = 55
COMPONENTS = ("ZNE", "ZRT")
DISPLAY_SCALES = ("Per panel", "Shared")
DISPLAY_LAYOUTS = ("Overview", "Compact", "Comfortable")
RAW_DISPLAYS = ("Linear detrend", "Demean", "Unprocessed")
RAW_TITLES = dict(zip(RAW_DISPLAYS, ("Detrended ZNE", "Demeaned ZNE", "Raw ZNE")))


@dataclass
class Waveform:
    times: np.ndarray
    samples: np.ndarray


@dataclass
class StationWaveforms:
    identity: tuple[str, str, str, str]
    label: str
    current_station: bool
    selected_group: bool
    raw: dict[str, Waveform] = field(default_factory=dict)
    pre_rf: dict[str, Waveform] = field(default_factory=dict)
    latitude: float = np.nan
    issues: list[str] = field(default_factory=list)


@dataclass
class EventWaveformsData:
    event_id: str
    version: str
    station: str
    freqmin: float
    freqmax: float
    rows: list[StationWaveforms]
    issues: list[str] = field(default_factory=list)


@lru_cache(maxsize=4)
def index_manifest(path, modified_ns):
    """Index all ZNE groups by event and complete waveform identity."""
    del modified_ns
    index = defaultdict(list)
    for group in read_zne_groups(path):
        key = (
            group["event_id"],
            group["network"],
            group["station"],
            group["location"] or "--",
            group["band"],
        )
        index[key].append(group)
    return index


def prepare_filtered_zrt(stream, onset, baz, freqmin, freqmax):
    """Apply the RF pre-deconvolution filtering and NE->RT rotation in place."""
    reference = stream[0].stats
    if not 0 < freqmin < freqmax < reference.sampling_rate / 2:
        raise ValueError("Bandpass must lie strictly below Nyquist")
    for trace in stream:
        if (
            trace.stats.npts != reference.npts
            or trace.stats.sampling_rate != reference.sampling_rate
            or abs(trace.stats.starttime - reference.starttime) > reference.delta * 0.001
        ):
            raise ValueError("Unaligned corrected SAC component time axes")
        if not np.isfinite(trace.data).all():
            raise ValueError("Nonfinite corrected SAC data")
        trace.stats.starttime = reference.starttime
        trace.stats.onset = onset
    stream.detrend()
    stream.taper(max_percentage=0.05)
    stream.filter("bandpass", freqmin=freqmin, freqmax=freqmax, corners=4, zerophase=True)
    stream.rotate("NE->RT", back_azimuth=baz)


@lru_cache(maxsize=4)
def _canonical_origins(path, modified_ns):
    del modified_ns
    with path.open(newline="", encoding="utf-8-sig") as source:
        return {row["event"]: row["time_utc"] for row in csv.DictReader(source)}


def _window(trace, onset):
    times = trace.times() - float(onset - trace.stats.starttime)
    take = (times >= WINDOW[0] - 1e-7) & (times <= WINDOW[1] + 1e-7)
    return Waveform(times[take], trace.data[take])


def _load_station(row, paths, waveform_root, canonical, freqmin, freqmax):
    from rf import RFStream, read_rf, rfstats

    traces = RFStream()
    for component in COMPONENTS[0]:
        try:
            path = resolve_waveform_path(paths[component], waveform_root)
            found = read_rf(str(path), format="SAC")
            if len(found) != 1:
                raise ValueError(f"Expected one SAC trace in {path.name}, found {len(found)}")
            stats = found[0].stats
            identity = (stats.network, stats.station, stats.location or "--", stats.channel[:-1])
            if identity != row.identity or stats.channel[-1:] != component:
                raise ValueError(f"Unexpected SAC trace {found[0].id} in {path.name}")
            traces.extend(found)
        except Exception as exc:
            row.issues.append(f"{component} SAC: {exc}")

    if not traces:
        return
    reference = traces[0].stats
    row.latitude = float(reference.get("station_latitude", np.nan))
    if canonical is not None:
        for trace in traces:
            event_time = trace.stats.get("event_time")
            if event_time is None or abs(event_time - canonical) > 1e-5:
                row.issues.append(
                    f"{trace.stats.channel}: SAC origin {event_time} differs from "
                    f"canonical origin {canonical}"
                )

    try:
        geometry = rfstats(reference.copy(), phase="P", tt_model="iasp91", dist_range=None)
    except Exception as exc:
        row.issues.append(f"Theoretical P unavailable: {exc}")
        return

    for trace in traces:
        component = trace.stats.channel[-1]
        waveform = _window(trace, geometry.onset)
        if waveform.samples.size == 0:
            row.issues.append(f"{component}: No samples in the theoretical P window")
            continue
        row.raw[component] = waveform
    if len(traces) != len(COMPONENTS[0]):
        row.issues.append("Pre-deconvolution ZRT requires all three SAC components")
        return
    try:
        prepare_filtered_zrt(traces, geometry.onset, geometry.back_azimuth, freqmin, freqmax)
        for trace in traces:
            waveform = _window(trace, geometry.onset)
            if not np.isfinite(waveform.samples).all():
                raise ValueError("Nonfinite output after filtering and rotation")
            if waveform.samples.size:
                row.pre_rf[trace.stats.channel[-1]] = waveform
    except Exception as exc:
        row.pre_rf.clear()
        row.issues.append(f"Pre-deconvolution ZRT: {exc}")


def load_event_waveforms(record, manifest, waveform_root, canonical_path=None):
    """Use the event's SAC manifest groups regardless of RF or QC availability."""
    from obspy import UTCDateTime

    manifest = Path(manifest).expanduser().resolve()
    waveform_root = Path(waveform_root).expanduser().resolve()
    index = index_manifest(manifest, manifest.stat().st_mtime_ns)
    group_items = [(key[1:], groups) for key, groups in index.items() if key[0] == record.event_id]
    try:
        freqmin, freqmax = (float(record.metadata[key]) for key in ("freqmin", "freqmax"))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("RF bandpass corners must be recorded as numbers") from exc
    if not 0 < freqmin < freqmax < np.inf:
        raise ValueError("RF bandpass corners must be finite and increasing")
    result = EventWaveformsData(record.event_id, record.version, record.station, freqmin, freqmax, [])
    selected = (record.network, record.station, record.location or "--", record.band)

    canonical = None
    if canonical_path is not None:
        try:
            path = Path(canonical_path).expanduser().resolve()
            origins = _canonical_origins(path, path.stat().st_mtime_ns)
            canonical = UTCDateTime(origins[record.event_id])
        except (KeyError, OSError, ValueError) as exc:
            result.issues.append(f"Canonical origin unavailable for {record.event_id}: {exc}")

    for identity, groups in group_items:
        for number, group in enumerate(groups, start=1):
            label = ".".join(identity)
            if len(groups) > 1:
                label += f" ({number}/{len(groups)})"
            row = StationWaveforms(identity, label, identity[:2] == selected[:2], identity == selected)
            _load_station(row, group["paths"], waveform_root, canonical, freqmin, freqmax)
            result.rows.append(row)
    result.rows.sort(key=lambda row: (-row.latitude if np.isfinite(row.latitude) else np.inf, row.identity))
    if not any(row.selected_group for row in result.rows):
        result.issues.append(f"Selected group {'.'.join(selected)} is absent from the event manifest.")
    return result


def initial_event_waveforms_row(data):
    """Start at the exact channel group when it is present."""
    for index, row in enumerate(data.rows):
        if row.selected_group:
            return index
    for index, row in enumerate(data.rows):
        if row.current_station:
            return index
    return 0


def _panel_peak(waveforms):
    return max(
        (float(np.max(np.abs(wave.samples), where=np.isfinite(wave.samples), initial=0)) for wave in waveforms.values()),
        default=0.0,
    )


def _raw_for_display(waveforms, mode):
    """Create display samples and fit the baseline using only the P-relative window."""
    display = {}
    for component, wave in waveforms.items():
        take = (wave.times >= WINDOW[0] - 1e-7) & (wave.times <= WINDOW[1] + 1e-7)
        times = wave.times[take]
        samples = wave.samples[take].astype(np.float64)
        valid = np.isfinite(times) & np.isfinite(samples)
        samples[~valid] = np.nan
        if mode != "Unprocessed" and valid.any():
            amplitudes = samples[valid]
            amplitudes -= amplitudes.mean()
            if mode == "Linear detrend":
                elapsed = times[valid].astype(np.float64)
                elapsed -= elapsed.mean()
                variance = elapsed @ elapsed
                if variance > 0:
                    amplitudes -= elapsed * ((elapsed @ amplitudes) / variance)
            samples[valid] = amplitudes
        display[component] = Waveform(times, samples)
    return display


def _draw_waveforms(ax, components, waveforms, peak, background, outline, strong, *, dense):
    ax.set_facecolor(background)
    for spine in ax.spines.values():
        spine.set_color(outline)
        spine.set_linewidth(1.8 if strong else 0.8)
    ax.set_ylim(-0.53, 2.53)
    ax.set_yticks([2, 1, 0], list(components), fontsize=7 if dense else 8)
    ax.tick_params(axis="y", length=0, pad=5)
    ax.tick_params(axis="x", labelsize=8)
    ax.axvline(0, color="#557789", linestyle="--", linewidth=0.8)
    gain = 0.43 / (peak or 1.0)
    if waveforms:
        ax.text(
            1,
            1.01,
            f"Gain ×{gain:.2g}",
            va="bottom",
            ha="right",
            transform=ax.transAxes,
            color="#536a78",
            fontsize=6.5 if dense else 7.5,
        )
    for y, component in zip((2, 1, 0), components):
        ax.axhline(y, color="#dbe4e8", linewidth=0.55)
        waveform = waveforms.get(component)
        if waveform is None or not np.isfinite(waveform.samples).any():
            ax.text(
                0.5,
                y,
                "Unavailable",
                va="center",
                ha="center",
                transform=ax.get_yaxis_transform(),
                color="#62737e",
                fontsize=8,
            )
            continue
        samples = np.where(np.isfinite(waveform.samples), waveform.samples, np.nan).astype(float)
        ax.plot(waveform.times, y + gain * samples, color="#253640", linewidth=0.7)


def draw_event_waveforms(
    figure,
    data,
    *,
    scale="Per panel",
    raw_display=RAW_DISPLAYS[0],
    layout=DISPLAY_LAYOUTS[0],
    row_height=None,
):
    """Render all station groups and return the station locator markers."""
    figure.clear()
    rows = data.rows
    count = max(1, len(rows))
    overview = layout == "Overview"
    dense = layout != "Comfortable"
    if row_height is None:
        if overview:
            row_height = max(OVERVIEW_MIN_ROW_HEIGHT, figure.get_figheight() * figure.dpi / count)
        else:
            row_height = COMPACT_ROW_HEIGHT if layout == "Compact" else STATION_ROW_HEIGHT
    height = count * row_height
    figure.set_size_inches(figure.get_figwidth(), height / figure.dpi, forward=False)
    if not rows:
        figure.text(
            0.5,
            0.5,
            f"No SAC groups for {data.event_id} in the waveform manifest.",
            ha="center",
            va="center",
            color="#3b4c59",
        )
        return []
    counts = Counter(row.identity[:2] for row in rows)
    if overview:
        top, bottom = min(25, height / 5), min(42, height / 4)
        gap = min(11, (height - top - bottom) / (2 * count))
    else:
        top, bottom = (27, 36) if dense else (33, 48)
        gap = top + bottom
    panel_height = (height - top - bottom - gap * (count - 1)) / count
    grid = figure.add_gridspec(
        len(rows),
        3,
        left=0.025,
        right=0.978,
        top=1 - top / height,
        bottom=bottom / height,
        hspace=gap / panel_height,
        wspace=0.14,
        width_ratios=(0.38, 1, 1),
    )
    markers = []
    first_trace_axis = None
    for index, row in enumerate(rows):
        label = figure.add_subplot(grid[index, 0])
        label.set_axis_off()
        station = ".".join(row.identity[:2])
        channel = ".".join(row.identity[2:])
        if row.label.endswith(")"):
            channel += " " + row.label.rsplit(" ", 1)[-1]
        tag = "Selected group" if row.selected_group else "Current station" if row.current_station else ""
        if counts[row.identity[:2]] == 1 and row.selected_group:
            tag = "Current station"
        highlight = "#fff1d2" if row.selected_group else "#fff7e6" if row.current_station else "#fbfcfd"
        outline = "#a6691e" if row.selected_group else "#caa05f" if row.current_station else "#c8d5dc"
        markers.append(
            label.plot(
                [-0.06, -0.06],
                [0.54, 0.99],
                transform=label.transAxes,
                clip_on=False,
                linewidth=2,
                color="#337887",
                visible=False,
            )[0]
        )
        label.text(0, 0.82, station, transform=label.transAxes, size=9 if dense else 10, weight="bold", color="#233747")
        label.text(0, 0.59, channel, transform=label.transAxes, size=7 if dense else 8, color="#536a78")
        if tag:
            label.text(0, 0.35, tag, transform=label.transAxes, size=7 if dense else 8, weight="bold", color="#865513")
        if row.issues:
            label.text(0, 0.12, "See waveform issues", transform=label.transAxes, size=7 if dense else 7.5, color="#865513")

        panels = (_raw_for_display(row.raw, raw_display), row.pre_rf)
        peaks = tuple(_panel_peak(waves) for waves in panels)
        if scale == "Shared":
            peaks = (max(peaks),) * len(panels)
        for column, (components, waves, peak) in enumerate(zip(COMPONENTS, panels, peaks), start=1):
            axis = figure.add_subplot(grid[index, column], sharex=first_trace_axis)
            if first_trace_axis is None:
                first_trace_axis = axis
            _draw_waveforms(axis, components, waves, peak, highlight, outline, row.selected_group, dense=dense)
            if not overview or index == 0:
                title = (f"{RAW_TITLES[raw_display]} · Corrected SAC", "Pre-deconvolution ZRT")[column - 1]
                axis.set_title(title, loc="left", fontsize=9 if dense else 10, weight="bold", pad=5 if dense else 7)
            if overview and index < count - 1:
                axis.tick_params(axis="x", bottom=False, labelbottom=False)
        if not overview or index == count - 1:
            offset = 5 if dense else 12
            figure.text(
                0.572,
                1 - ((index + 1) * row_height - offset) / height,
                "Time relative to theoretical P (s)",
                ha="center",
                fontsize=8 if dense else 9,
            )
    first_trace_axis.set_xlim(*WINDOW)
    return markers


def show_event_waveforms(parent, data):
    """Open a modeless comparison with station navigation, zoom and a save toolbar."""
    import tkinter as tk
    from tkinter import ttk
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
    from matplotlib.figure import Figure

    dialog = tk.Toplevel(parent)
    dialog.title(f"Event Waveforms · {data.event_id}")
    default_width = min(1220, dialog.winfo_screenwidth() - 55)
    default_height = min(750, dialog.winfo_screenheight() - 75)
    dialog.geometry(f"{default_width}x{default_height}")
    close_on_q(dialog)

    header = ttk.Frame(dialog, padding=(14, 10, 14, 5))
    header.pack(fill="x")
    station_count = len({row.identity[:2] for row in data.rows})
    ttk.Label(
        header,
        text=f"{data.event_id}   ·   {station_count} stations   ·   {len(data.rows)} SAC groups",
        font=("TkDefaultFont", 13, "bold"),
    ).pack(anchor="w")
    ttk.Label(
        header,
        text=f"Corrected SAC and {data.version} preparation "
        f"({data.freqmin:g}–{data.freqmax:g} Hz)   ·   Gain applies to all three components",
    ).pack(anchor="w", pady=(3, 0))

    controls = ttk.Frame(dialog, name="controls", padding=(14, 2, 14, 5))
    controls.pack(fill="x")
    ttk.Label(controls, text="Jump to station").pack(side="left", padx=(0, 6))
    station_choice = ttk.Combobox(
        controls,
        name="station_choice",
        width=34,
        state="readonly" if data.rows else "disabled",
        values=[row.label + (" · Current station" if row.current_station else "") for row in data.rows],
    )
    station_choice.pack(side="left")
    issues = [*data.issues, *(f"{row.label}: {issue}" for row in data.rows for issue in row.issues)]
    if issues:

        def show_issues():
            report = tk.Toplevel(dialog)
            report.title(f"Waveform Issues · {data.event_id}")
            report.geometry("780x360")
            close_on_q(report)
            text = tk.Text(report, wrap="word", padx=10, pady=10)
            scroll = ttk.Scrollbar(report, command=text.yview)
            text.configure(yscrollcommand=scroll.set)
            scroll.pack(side="right", fill="y")
            text.pack(side="left", fill="both", expand=True)
            text.insert("1.0", "\n\n".join(issues))
            text.configure(state="disabled")

        ttk.Button(controls, text=f"Waveform issues ({len(issues)})", command=show_issues).pack(side="right")

    scale = tk.StringVar(dialog, DISPLAY_SCALES[0])
    scale_choice = ttk.Combobox(
        controls,
        name="scale_choice",
        textvariable=scale,
        values=DISPLAY_SCALES,
        state="readonly",
        width=9,
    )
    scale_choice.pack(side="right", padx=(5, 8))
    ttk.Label(controls, text="Display scale").pack(side="right")

    display_controls = ttk.Frame(dialog, name="display_controls", padding=(14, 0, 14, 6))
    display_controls.pack(fill="x")
    ttk.Label(display_controls, text="ZNE display").pack(side="left", padx=(0, 6))
    raw_display_choice = ttk.Combobox(
        display_controls,
        name="raw_display_choice",
        values=RAW_DISPLAYS,
        state="readonly",
        width=16,
    )
    raw_display_choice.current(0)
    raw_display_choice.pack(side="left")
    layout_choice = ttk.Combobox(
        display_controls,
        name="layout_choice",
        values=DISPLAY_LAYOUTS,
        state="readonly",
        width=14,
    )
    layout_choice.current(0)
    layout_choice.pack(side="right", padx=(5, 0))
    ttk.Label(display_controls, text="Layout").pack(side="right")

    count = max(1, len(data.rows))
    overview_min_height = max(480, min(count * OVERVIEW_MIN_ROW_HEIGHT + 156, default_height))
    dialog.minsize(720, overview_min_height)
    layout = layout_choice.get()
    height = max(count * OVERVIEW_MIN_ROW_HEIGHT, default_height - 156)
    plots = ttk.Frame(dialog, name="plots")
    viewport = tk.Canvas(
        plots,
        name="viewport",
        background="white",
        borderwidth=0,
        highlightthickness=0,
        yscrollincrement=1,
    )
    scrollbar = ttk.Scrollbar(plots, orient="vertical", command=viewport.yview)
    viewport.pack(side="left", fill="both", expand=True)

    figure = Figure(figsize=(11, height / 100), dpi=100, facecolor="white")
    markers = draw_event_waveforms(figure, data, row_height=height / count)
    located = initial_event_waveforms_row(data) if data.rows else -1
    if located >= 0:
        station_choice.current(located)
        markers[located].set_visible(True)
    canvas = FigureCanvasTkAgg(figure, master=viewport)
    plot_widget = canvas.get_tk_widget()
    plot_window = viewport.create_window(0, 0, anchor="nw", window=plot_widget, height=height)
    toolbar = NavigationToolbar2Tk(canvas, dialog, pack_toolbar=False)
    toolbar.pack(side="bottom", fill="x")
    plots.pack(fill="both", expand=True)

    def resize_viewport(event):
        nonlocal height
        resized_overview = layout == "Overview" and event.height != height
        if resized_overview:
            height = event.height
        viewport.itemconfigure(plot_window, width=event.width, height=height)
        viewport.configure(scrollregion=(0, 0, event.width, height))
        if resized_overview:
            redraw()

    def locate_station(index):
        nonlocal located
        if index >= 0 and index != located:
            markers[located].set_visible(False)
            markers[index].set_visible(True)
            located = index
            station_choice.current(index)
            canvas.draw_idle()

    def jump_to_station(index):
        locate_station(index)
        if index >= 0 and layout != "Overview":
            viewport.yview_moveto(index / count)

    def sync_station_choice(first, last):
        scrollbar.set(first, last)
        if data.rows and layout != "Overview":
            top, bottom = float(first) * height, float(last) * height
            row_height = height / count
            row_top = located * row_height
            if top <= row_top + 1 and bottom >= row_top + row_height - 1:
                return
            index = min(int((top + row_height / 2) // row_height), count - 1)
            locate_station(index)

    def scroll(event):
        if layout == "Overview" or toolbar.mode:
            return
        if event.num in (4, 5):
            distance = 48 if event.num == 4 else -48
        elif sys.platform == "darwin":
            distance = max(-72, min(72, event.delta * 8))
        else:
            distance = round(event.delta * 48 / 120)
        viewport.yview_scroll(-distance, "units")
        return "break"

    def redraw():
        nonlocal markers
        limits = [(axis.get_xlim(), axis.get_ylim()) for axis in figure.axes]
        markers = draw_event_waveforms(
            figure,
            data,
            scale=scale.get(),
            raw_display=raw_display_choice.get(),
            layout=layout,
            row_height=height / count,
        )
        if located >= 0:
            markers[located].set_visible(True)
        toolbar.update()
        if limits != [(axis.get_xlim(), axis.get_ylim()) for axis in figure.axes]:
            toolbar.push_current()
            for axis, (x_limits, y_limits) in zip(figure.axes, limits):
                axis.set_xlim(x_limits)
                axis.set_ylim(y_limits)
            toolbar.push_current()
        canvas.draw_idle()

    def change_layout():
        nonlocal layout, height
        layout = layout_choice.get()
        if layout == "Overview":
            scrollbar.pack_forget()
            dialog.minsize(720, overview_min_height)
            height = viewport.winfo_height()
        else:
            scrollbar.pack(side="right", fill="y", before=viewport)
            dialog.minsize(720, 480)
            row_height = COMPACT_ROW_HEIGHT if layout == "Compact" else STATION_ROW_HEIGHT
            height = count * row_height
        viewport.itemconfigure(plot_window, height=height)
        viewport.configure(scrollregion=(0, 0, viewport.winfo_width(), height))
        redraw()
        if layout == "Overview":
            viewport.yview_moveto(0)
        else:
            jump_to_station(located)

    viewport.bind("<Configure>", resize_viewport)
    viewport.configure(yscrollcommand=sync_station_choice)
    station_choice.bind("<<ComboboxSelected>>", lambda _event: jump_to_station(station_choice.current()))
    scale_choice.bind("<<ComboboxSelected>>", lambda _event: redraw())
    raw_display_choice.bind("<<ComboboxSelected>>", lambda _event: redraw())
    layout_choice.bind("<<ComboboxSelected>>", lambda _event: change_layout())
    for widget in (viewport, plot_widget, scrollbar):
        widget.bind("<MouseWheel>", scroll)
        if dialog.tk.call("tk", "windowingsystem") == "x11":
            widget.bind("<Button-4>", scroll)
            widget.bind("<Button-5>", scroll)
    return dialog
