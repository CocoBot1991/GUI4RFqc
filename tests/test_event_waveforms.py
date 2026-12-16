"""Regression tests for the event-wide SAC comparison."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import SkipTest, TestCase

import numpy as np

from gui4rfqc.event_waveforms import (
    COMPACT_ROW_HEIGHT,
    EventWaveformsData,
    STATION_ROW_HEIGHT,
    StationWaveforms,
    WINDOW,
    Waveform,
    draw_event_waveforms,
    initial_event_waveforms_row,
    load_event_waveforms,
    show_event_waveforms,
)


def setUpModule():
    try:
        import obspy  # noqa: F401
        import rf  # noqa: F401
        import tkinter  # noqa: F401
    except ImportError as exc:
        raise SkipTest("ObsPy, rf and Tkinter are needed for the waveform comparison") from exc


class EventWaveformTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.manifest = self.root / "events.dat"
        self.canonical = self.root / "origins.csv"
        self.canonical.write_text("event,time_utc\nTEST,2012-01-01T00:00:00Z\n")
        self.paths = []

    def _add_group(self, station, latitude, *, location="--", directory="TEST", fault=None):
        from obspy.io.sac import SACTrace

        folder = self.root / directory
        folder.mkdir(exist_ok=True)
        for index, component in enumerate("ZNE"):
            path = folder / f"TEST.XX.{station}.{location}.BH{component}.sac"
            self.paths.append(path.relative_to(self.root).as_posix())
            if component == "E" and fault == "missing":
                continue
            times = np.arange(8000) / 20
            data = (
                np.where(times < 100, 0.0002, 0.000001)
                * np.sin(2 * np.pi * 0.5 * times + index)
            ).astype("float32")
            if component == "E" and fault == "nonfinite":
                data[2200] = np.nan
            header = SACTrace(
                data=data,
                delta=0.05,
                nzyear=2012,
                nzjday=1,
                nzhour=0,
                nzmin=0,
                nzsec=0,
                nzmsec=0,
                o=0,
                b=620.225 if component == "N" and fault == "shift" else 620,
                stla=latitude,
                stlo=-96,
                evla=-35,
                evlo=-72,
                evdp=40,
                knetwk="XX",
                kstnm=station,
                khole="" if location == "--" else location,
                kcmpnm=f"BH{component}",
            )
            header.write(str(path))
        self.manifest.write_text("\n".join(self.paths) + "\n")

    def _load(self, version="RF0.5", canonical=None):
        record = SimpleNamespace(
            event_id="TEST",
            station="FOCUS",
            network="XX",
            location="",
            band="BH",
            version=version,
            metadata={"freqmin": 0.05, "freqmax": 2 * float(version[2:])},
            components={},
        )
        return load_event_waveforms(record, self.manifest, self.root, canonical or self.canonical)

    def test_keeps_all_groups_and_isolates_waveform_errors(self):
        self._add_group("FOCUS", 50, directory="alternate")
        self._add_group("NOFILE", 53, fault="missing")
        self._add_group("OFFSET", 52, fault="shift")
        self._add_group("BAD", 51, fault="nonfinite")
        self._add_group("FOCUS", 50)
        self._add_group("FOCUS", 50, location="10")
        data = self._load()

        self.assertFalse(data.issues)
        self.assertEqual([row.identity[1] for row in data.rows], ["NOFILE", "OFFSET", "BAD", "FOCUS", "FOCUS", "FOCUS"])
        self.assertEqual([row.current_station for row in data.rows], [False] * 3 + [True] * 3)
        self.assertEqual([row.selected_group for row in data.rows], [False] * 3 + [True, True, False])
        self.assertEqual(len({row.label for row in data.rows}), 6)
        self.assertEqual([set(row.raw) for row in data.rows], [set("ZN")] + [set("ZNE")] * 5)
        self.assertEqual([set(row.pre_rf) for row in data.rows], [set()] * 3 + [set("ZRT")] * 3)
        for row, message in zip(data.rows, ("E SAC", "Unaligned", "Nonfinite")):
            self.assertIn(message, " ".join(row.issues))
        difference = data.rows[1].raw["N"].times[0] - data.rows[1].raw["Z"].times[0]
        self.assertAlmostEqual(abs(difference), 0.025, places=4)

        from matplotlib.figure import Figure

        self.assertEqual(initial_event_waveforms_row(data), 3)
        figure = Figure()
        draw_event_waveforms(figure, data)
        self.assertEqual(len(figure.axes), 18)
        self.assertEqual(figure.axes[1].get_title(loc="left"), "Detrended ZNE · Corrected SAC")
        self.assertEqual(figure.axes[2].get_title(loc="left"), "Pre-deconvolution ZRT")
        for axis in (figure.axes[10], figure.axes[11]):
            self.assertEqual(axis.get_xlim(), WINDOW)
            self.assertEqual(axis.spines["top"].get_linewidth(), 1.8)
            self.assertFalse(axis.collections)

    def test_bandpass_changes_preparation_but_not_raw_samples(self):
        self._add_group("FOCUS", 50)
        first = self._load()
        second = self._load("RF1.0")
        for component in "ZNE":
            np.testing.assert_array_equal(
                first.rows[0].raw[component].samples,
                second.rows[0].raw[component].samples,
            )
        self.assertEqual((first.freqmin, first.freqmax, second.freqmax), (0.05, 1, 2))
        self.assertGreater(
            np.max(np.abs(first.rows[0].pre_rf["R"].samples - second.rows[0].pre_rf["R"].samples)),
            1e-9,
        )

    def test_per_panel_scale_keeps_pre_rf_visible_with_large_raw_baseline(self):
        from matplotlib.figure import Figure

        times = np.array([-1.0, 0.0, 1.0])
        raw = np.array([199.0, 200.0, 201.0])
        pre_rf = np.array([-1.0, 0.0, 1.0])
        row = StationWaveforms(
            ("XX", "FOCUS", "--", "BH"),
            "XX.FOCUS.--.BH",
            True,
            True,
            raw={"Z": Waveform(times, raw)},
            pre_rf={"Z": Waveform(times, pre_rf)},
        )
        data = EventWaveformsData("TEST", "RF0.5", "FOCUS", 0.05, 1.0, [row])
        figure = Figure()

        draw_event_waveforms(figure, data, raw_display="Unprocessed")
        original, processed = figure.axes[1:]
        self.assertNotEqual(original.texts[0].get_text(), processed.texts[0].get_text())
        samples = processed.lines[2].get_ydata()
        np.testing.assert_allclose(samples, 2 + 0.43 * pre_rf)

        draw_event_waveforms(figure, data, scale="Shared", raw_display="Unprocessed")
        original, processed = figure.axes[1:]
        self.assertEqual(original.texts[0].get_text(), processed.texts[0].get_text())
        gain = 0.43 / 201
        np.testing.assert_allclose(original.lines[2].get_ydata(), 2 + gain * raw)
        np.testing.assert_allclose(processed.lines[2].get_ydata(), 2 + gain * pre_rf)
        np.testing.assert_array_equal(row.raw["Z"].samples, [199, 200, 201])
        np.testing.assert_array_equal(row.pre_rf["Z"].samples, [-1, 0, 1])

    def test_zne_display_processing_uses_the_p_window_and_actual_times(self):
        from matplotlib.figure import Figure

        times = np.array([-61.0, -3.0, -1.0, 0.0, 5.0, 10.0, 86.0])
        signal = np.array([5.0, -8.0, 3.0, 0.0])
        raw = 2000 + 60 * times
        raw[[1, 3, 4, 5]] += signal
        raw[2] = np.nan
        raw[[0, 6]] = 1e8
        prepared = np.array([-1.0, 0.0, 1.0])
        row = StationWaveforms(
            ("XX", "FOCUS", "--", "BH"),
            "XX.FOCUS.--.BH",
            True,
            True,
            raw={"Z": Waveform(times, raw), "N": Waveform(np.array([0.0, 0.0]), np.array([710.0, 730.0]))},
            pre_rf={"Z": Waveform(np.array([-1.0, 0.0, 1.0]), prepared)},
        )
        data = EventWaveformsData("TEST", "RF0.5", "FOCUS", 0.05, 1.0, [row])
        figure = Figure()
        before = raw.copy()
        cases = (
            ("Linear detrend", "Detrended", np.array([5.0, np.nan, -8.0, 3.0, 0.0]), np.array([-10.0, 10.0])),
            ("Demean", "Demeaned", raw[1:-1] - np.nanmean(raw[1:-1]), np.array([-10.0, 10.0])),
            ("Unprocessed", "Raw", raw[1:-1], np.array([710.0, 730.0])),
        )
        for mode, title, expected_z, expected_n in cases:
            with self.subTest(mode=mode):
                draw_event_waveforms(figure, data, raw_display=mode)
                original, processed = figure.axes[1:]
                self.assertEqual(original.get_title(loc="left"), f"{title} ZNE · Corrected SAC")
                peak = max(np.nanmax(np.abs(expected_z)), np.max(np.abs(expected_n)))
                np.testing.assert_array_equal(original.lines[2].get_xdata(), times[1:-1])
                np.testing.assert_allclose(original.lines[2].get_ydata(), 2 + 0.43 * expected_z / peak)
                np.testing.assert_allclose(original.lines[4].get_ydata(), 1 + 0.43 * expected_n / peak)
                np.testing.assert_allclose(processed.lines[2].get_ydata(), 2 + 0.43 * prepared)
                np.testing.assert_array_equal(row.raw["Z"].samples, before)
                np.testing.assert_array_equal(row.raw["N"].samples, [710.0, 730.0])
                np.testing.assert_array_equal(row.pre_rf["Z"].samples, [-1.0, 0.0, 1.0])

    def test_canonical_mismatch_reports_without_retiming_sac(self):
        self._add_group("FOCUS", 50)
        expected = self._load()
        other_catalog = self.root / "wrong_origins.csv"
        other_catalog.write_text("event,time_utc\nTEST,2012-01-01T00:00:21Z\n")
        result = self._load(canonical=other_catalog)
        issues = result.rows[0].issues
        self.assertEqual(len(issues), 3)
        self.assertTrue(all("differs from canonical origin" in issue for issue in issues))
        np.testing.assert_array_equal(result.rows[0].raw["Z"].times, expected.rows[0].raw["Z"].times)


class EventWaveformsDialogTests(TestCase):
    def test_tk_scroll_locate_resize_and_scale(self):
        import tkinter as tk
        from matplotlib.backends.backend_tkagg import NavigationToolbar2Tk

        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"Tk needs a graphical session: {exc}")
        self.addCleanup(root.destroy)
        root.withdraw()

        for count in (1, 3, 8):
            with self.subTest(station_count=count):
                waves = {name: Waveform(np.array([-1.0, 0.0, 1.0]), np.array([-1.0, 0.0, 1.0])) for name in "ZNE"}
                rows = [
                    StationWaveforms(
                        ("XX", f"STA{index}", "--", "BH"),
                        f"XX.STA{index}.--.BH",
                        index == count - 1,
                        index == count - 1,
                        raw=waves,
                    )
                    for index in range(count)
                ]
                data = EventWaveformsData("TEST", "RF0.5", f"STA{count - 1}", 0.05, 1.0, rows)
                dialog = show_event_waveforms(root, data)
                try:
                    root.update()
                    viewport = dialog.nametowidget("plots.viewport")
                    toolbar = next(
                        widget for widget in dialog.winfo_children() if isinstance(widget, NavigationToolbar2Tk)
                    )
                    controls = dialog.nametowidget("controls")
                    station = dialog.nametowidget("controls.station_choice")
                    scale = dialog.nametowidget("controls.scale_choice")
                    layout = dialog.nametowidget("display_controls.layout_choice")
                    raw_display = dialog.nametowidget("display_controls.raw_display_choice")
                    figure = toolbar.canvas.figure
                    content_height = STATION_ROW_HEIGHT * count
                    plot = toolbar.canvas.get_tk_widget()

                    def select(choice, index):
                        choice.current(index)
                        choice.event_generate("<<ComboboxSelected>>")
                        root.update()

                    self.assertEqual(layout.get(), "Overview")
                    self.assertEqual(raw_display.get(), "Linear detrend")
                    self.assertEqual(len(figure.axes), 3 * count)
                    self.assertEqual(plot.winfo_height(), viewport.winfo_height())
                    self.assertEqual(station.current(), count - 1)
                    self.assertEqual(len(station["values"]), count)
                    self.assertEqual(viewport.yview(), (0.0, 1.0))
                    self.assertEqual(sum(bool(axis.get_title(loc="left")) for axis in figure.axes), 2)
                    self.assertEqual(len(figure.texts), 1)
                    self.assertEqual(bool(figure.axes[1].get_xticklabels()), count == 1)
                    self.assertTrue(figure.axes[-1].get_xticklabels())
                    self.assertTrue(figure.axes[3 * (count - 1)].lines[0].get_visible())
                    if count > 1:
                        self.assertFalse(figure.axes[0].lines[0].get_visible())
                    select(station, 0)
                    self.assertEqual(viewport.yview(), (0.0, 1.0))
                    self.assertTrue(figure.axes[0].lines[0].get_visible())
                    select(station, count - 1)

                    limits = (-12.0, 21.0)
                    figure.axes[1].set_xlim(limits)
                    select(raw_display, 1)
                    self.assertEqual(figure.axes[1].get_title(loc="left"), "Demeaned ZNE · Corrected SAC")
                    self.assertEqual(figure.axes[-1].get_xlim(), limits)
                    select(layout, 1)
                    self.assertEqual(plot.winfo_height(), COMPACT_ROW_HEIGHT * count)
                    self.assertEqual(station.current(), count - 1)
                    self.assertEqual(figure.axes[-1].get_xlim(), limits)
                    select(layout, 2)
                    self.assertEqual(plot.winfo_height(), content_height)
                    self.assertEqual(station.current(), count - 1)
                    self.assertEqual(figure.axes[-1].get_xlim(), limits)
                    self.assertAlmostEqual(viewport.yview()[1], 1.0)
                    select(layout, 0)
                    self.assertEqual(plot.winfo_height(), viewport.winfo_height())
                    self.assertEqual(station.current(), count - 1)
                    self.assertEqual(figure.axes[-1].get_xlim(), limits)
                    self.assertEqual(viewport.yview(), (0.0, 1.0))
                    panel_height = figure.axes[1].bbox.height
                    previous_view_height = viewport.winfo_height()
                    dialog.geometry("900x520")
                    root.update()
                    self.assertNotEqual(viewport.winfo_height(), previous_view_height)
                    self.assertEqual(plot.winfo_height(), viewport.winfo_height())
                    self.assertNotEqual(figure.axes[1].bbox.height, panel_height)
                    self.assertEqual(station.current(), count - 1)
                    self.assertEqual(figure.axes[-1].get_xlim(), limits)
                    self.assertEqual(viewport.yview(), (0.0, 1.0))

                    dialog.geometry("1060x725")
                    select(layout, 2)
                    self.assertEqual(plot.winfo_height(), content_height)
                    if count == 1:
                        self.assertEqual(viewport.yview(), (0.0, 1.0))
                        continue
                    self.assertGreaterEqual(viewport.winfo_height(), STATION_ROW_HEIGHT)
                    self.assertLess(viewport.winfo_height(), 3 * STATION_ROW_HEIGHT)

                    select(station, 0)
                    self.assertEqual(viewport.yview()[0], 0.0)
                    plot.event_generate("<MouseWheel>", delta=-120)
                    root.update()
                    self.assertGreater(viewport.yview()[0], 0.0)
                    wheel_view = viewport.yview()
                    controls.event_generate("<MouseWheel>", delta=-120)
                    root.update()
                    self.assertEqual(viewport.yview(), wheel_view)
                    toolbar.pan()
                    plot.event_generate("<MouseWheel>", delta=-120)
                    root.update()
                    self.assertEqual(viewport.yview(), wheel_view)
                    toolbar.pan()

                    select(station, 1)
                    first, last = (position * content_height for position in viewport.yview())
                    self.assertEqual(station.current(), 1)
                    self.assertLessEqual(first, STATION_ROW_HEIGHT)
                    self.assertGreaterEqual(last, 2 * STATION_ROW_HEIGHT)
                    if count == 8:
                        self.assertAlmostEqual(first, STATION_ROW_HEIGHT, delta=1)
                    previous_view = viewport.yview()
                    select(scale, 1)
                    self.assertEqual(viewport.yview(), previous_view)
                    self.assertEqual(figure.axes[-1].get_xlim(), limits)
                    toolbar.home()
                    self.assertEqual(figure.axes[-1].get_xlim(), WINDOW)

                    panel_height = figure.axes[1].bbox.height
                    previous_view_height = viewport.winfo_height()
                    dialog.geometry("900x520")
                    root.update()
                    self.assertNotEqual(viewport.winfo_height(), previous_view_height)
                    self.assertAlmostEqual(figure.axes[1].bbox.height, panel_height)
                    self.assertEqual(plot.winfo_height(), content_height)
                    select(station, count - 1)
                    self.assertEqual(station.current(), count - 1)
                    self.assertAlmostEqual(viewport.yview()[1], 1.0)
                finally:
                    dialog.destroy()
