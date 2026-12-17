"""Exercise the single-key shortcuts, popup close keys and the RF-only Compare view."""

from __future__ import annotations

import csv
from datetime import datetime, timedelta
import gc
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from types import SimpleNamespace
from unittest import SkipTest, TestCase
from unittest.mock import patch

import h5py
import numpy as np

from gui4rfqc.app import NEGATIVE, POSITIVE


def setUpModule():
    try:
        import tkinter  # noqa: F401
    except ImportError as exc:
        raise SkipTest("Tkinter is unavailable in the test interpreter") from exc


def _starttime(origin):
    stamp = datetime.fromisoformat(origin.replace("Z", "+00:00"))
    return (stamp - timedelta(seconds=5)).strftime("%Y-%m-%dT%H:%M:%SZ")


def make_version(root, version, station, events, blank_bins=False):
    """Write one synthetic RF version with raw (unnormalized) Z/R/T traces."""
    folder = Path(root) / version
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    with h5py.File(folder / f"rf.{station}.h5", "w") as handle:
        handle.attrs.update(normalization="none", rf_schema_version="5.0", rf_provenance_id="test")
        for event_id, origin, baz, slowness in events:
            row = dict(
                ID=event_id,
                network="NW",
                station=station,
                location="--",
                band="AB",
                status="ok",
                reason="",
                time=origin,
                baz="" if blank_bins else baz,
                p_s_per_km="" if blank_bins else slowness,
                SNR1=20.0,
                SNR2=10.0,
                F=0.8,
                epsilon=0.2,
                iterations_R=25,
                gauss=float(version[2:]),
                schema_version="5.0",
                provenance_id="test",
            )
            rows.append(row)
            base = np.sin(np.arange(361) * 0.25 + (0.7 if version == "RF1.0" else 0.0))
            for component, factor in zip("ZRT", (1.0, 2.0, 0.5)):
                path = f"waveforms/NW.{station}./{event_id}/AB{component}"
                trace = handle.create_dataset(path, data=base * factor)
                trace.attrs.update(
                    network="NW",
                    station=station,
                    location="",
                    channel=f"AB{component}",
                    event_id=event_id,
                    starttime=_starttime(origin),
                    onset=origin,
                    delta=0.25,
                    F=0.8,
                    epsilon=0.2,
                    radial_snr1=20.0,
                    radial_snr2=10.0,
                    iterations=25,
                    rf_gauss=float(version[2:]),
                )
    with (folder / f"info.{station}.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


ABC = [
    ("A0", "2024-06-01T00:00:00Z", 30.0, 0.045),
    ("A1", "2024-06-02T00:00:00Z", 30.0, 0.045),
    ("A2", "2025-01-01T00:00:00Z", 30.0, 0.045),
    ("A3", "2025-01-02T00:00:00Z", 120.0, 0.075),
    ("A4", "2025-01-03T00:00:00Z", 30.0, 0.045),
    ("A5", "2025-01-04T00:00:00Z", 120.0, 0.075),
    ("A6", "2025-01-05T00:00:00Z", 30.0, 0.075),
    ("A7", "2025-01-06T00:00:00Z", 120.0, 0.045),
]
DEF = [
    ("D0", "2023-03-01T00:00:00Z", 30.0, 0.045),
    ("D1", "2023-03-02T00:00:00Z", 30.0, 0.045),
]


def make_grid(root, blank_bins=False):
    for version in ("RF0.5", "RF1.0"):
        make_version(root, version, "ABC", ABC, blank_bins)
        make_version(root, version, "DEF", DEF, blank_bins)


def press(app, keysym):
    return app._key(SimpleNamespace(keysym=keysym, widget=app.tree, state=0))


class GuiTestCase(TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.apps = []

    def tearDown(self):
        while self.apps:
            app = self.apps.pop()
            try:
                app.destroy()
            except Exception:
                pass
            app.worker.shutdown()
            del app
        gc.collect()

    def wait(self, app):
        deadline = monotonic() + 60
        while app.future is not None and monotonic() < deadline:
            app.update()
            sleep(0.02)
        self.assertIsNone(app.future, app.status.get())
        app.update()

    def start(self, *extra, page_size="2"):
        from gui4rfqc.app import QCApp, parse_args

        args = parse_args(
            [
                "--root",
                str(self.root),
                "--session",
                str(self.root / "session.json"),
                "--page-size",
                page_size,
                *extra,
            ]
        )
        error = patch(
            "gui4rfqc.app.messagebox.showerror",
            side_effect=AssertionError("GUI reported an error"),
        )
        error.start()
        self.addCleanup(error.stop)
        app = QCApp(args)
        self.apps.append(app)
        app.withdraw()
        self.wait(app)
        return args, app


class ShortcutTests(GuiTestCase):
    def test_selection_keys_cycle_cascade_and_wrap(self):
        import json

        make_grid(self.root)
        _, app = self.start()
        self.assertEqual(
            [widget.master.winfo_children()[0].cget("text") for widget in app.group_fields.values()],
            ["Gaussian [G]", "Station [S]", "Year [T]", "BAZ [B]", "p (s/km) [P]"],
        )
        modifier = "Command" if app.aqua else "Control"
        self.assertTrue(app.bind(f"<{modifier}-KeyPress-1>"))
        self.assertEqual(app.groups.at[app.current_group, "station"], "ABC")
        self.assertEqual(int(app.groups.at[app.current_group, "year"]), 2024)
        self.assertEqual(app.group_fields["station"]["values"], ("ABC", "DEF"))
        self.assertEqual(app.group_fields["year"]["values"], ("2024", "2025"))
        before = app.current_group
        page = tuple(app.page_ids)
        self.assertEqual(len(page), 2)

        press(app, "G")
        self.wait(app)
        self.assertEqual(app.group_fields["version"].get(), "RF1.0")
        self.assertEqual(json.loads(app.current_group)[0], "RF1.0")
        self.assertEqual(int(app.groups.at[app.current_group, "year"]), 2024)
        self.assertEqual(app.status.get(), "Gaussian → RF1.0")
        self.assertNotEqual(tuple(app.page_ids), page)
        self.assertEqual(tuple(app.page_ids), tuple(app.tree.get_children()))
        press(app, "g")
        self.wait(app)
        self.assertEqual(app.group_fields["version"].get(), "RF0.5")
        self.assertEqual(app.current_group, before)

        press(app, "s")
        self.wait(app)
        self.assertEqual(app.group_fields["station"].get(), "DEF")
        self.assertEqual(app.group_fields["year"]["values"], ("2023",))
        self.assertEqual(app.group_fields["baz_bin"]["values"], ("0–45°",))
        group = app.current_group
        press(app, "t")
        self.wait(app)
        self.assertEqual(app.current_group, group)
        self.assertEqual(app.status.get(), "Only one Year value is available for the current selection.")

        press(app, "s")
        self.wait(app)
        self.assertEqual(app.group_fields["station"].get(), "ABC")
        self.assertEqual(app.group_fields["year"].get(), "2024")
        press(app, "t")
        self.wait(app)
        self.assertEqual(app.group_fields["year"].get(), "2025")
        self.assertEqual(app.group_fields["baz_bin"]["values"], ("0–45°", "90–135°"))
        self.assertEqual(app.group_fields["p_bin"]["values"], ("0.04–0.05", "0.07–0.08"))
        self.assertEqual(app.status.get(), "Year → 2025")

        p_before = app.group_fields["p_bin"].get()
        press(app, "p")
        self.wait(app)
        self.assertNotEqual(app.group_fields["p_bin"].get(), p_before)
        self.assertTrue(app.status.get().startswith("p (s/km) → "))
        baz_before = app.group_fields["baz_bin"].get()
        press(app, "b")
        self.wait(app)
        self.assertNotEqual(app.group_fields["baz_bin"].get(), baz_before)
        self.assertTrue(app.status.get().startswith("BAZ → "))
        self.assertEqual(tuple(app.page_ids), tuple(app.tree.get_children()))

        while app.group_fields["year"].get() != "2024":
            press(app, "t")
            self.wait(app)
        self.assertEqual(app.group_fields["baz_bin"]["values"], ("0–45°",))
        group = app.current_group
        press(app, "b")
        self.wait(app)
        self.assertEqual(app.current_group, group)
        self.assertEqual(app.status.get(), "Only one BAZ value is available for the current selection.")

    def test_selection_keys_ignore_empty_inputs(self):
        make_grid(self.root, blank_bins=True)
        _, app = self.start()
        self.assertIsNotNone(app.session)
        self.assertIsNone(app.current_group)
        self.assertIn("no reviewable receiver functions", app.status.get())
        press(app, "g")
        press(app, "y")
        self.assertIsNone(app.current_group)
        self.assertFalse(app.session.history)

    def test_keys_ignore_text_focus_and_modifier_keys(self):
        from tkinter import ttk

        make_grid(self.root)
        _, app = self.start()
        group = app.current_group
        entry = ttk.Entry(app)
        entry.pack()
        app.update()

        app._key(SimpleNamespace(keysym="g", widget=entry, state=0))
        app._key(SimpleNamespace(keysym="y", widget=entry, state=0))
        self.assertEqual(app.current_group, group)
        self.assertTrue(all(state.state == "unreviewed" for state in app.session.states.values()))
        app._key(SimpleNamespace(keysym="s", widget=app.group_fields["station"], state=0))
        self.assertEqual(app.current_group, group)
        app._key(SimpleNamespace(keysym="g", widget=app.tree, state=0x4))
        app._key(SimpleNamespace(keysym="y", widget=app.tree, state=0x4))
        app._key(SimpleNamespace(keysym="g", widget=app.tree, state=app.blocked_state))
        self.assertEqual(app.current_group, group)
        self.assertTrue(all(state.state == "unreviewed" for state in app.session.states.values()))

        app.geometry("+4000+4000")
        app.deiconify()
        app.update()
        entry.focus_set()
        app.update()
        self.assertIs(app.focus_get(), entry)
        app._key(SimpleNamespace(keysym="y", widget=app.tree, state=0))
        self.assertTrue(all(state.state == "unreviewed" for state in app.session.states.values()))

        app.tree.focus_set()
        app.update()
        self.assertFalse(app._typing(SimpleNamespace(keysym="y", widget=app.tree, state=0)))
        self.assertTrue(app._typing(SimpleNamespace(keysym="g", widget=app.group_fields["station"], state=0)))
        app.event_generate("<KeyPress>", keysym="g")
        self.wait(app)
        self.assertEqual(app.group_fields["version"].get(), "RF1.0")
        app.withdraw()

    def test_auto_preview_refreshes_and_applies_only_on_demand(self):
        from tkinter import Toplevel, ttk

        from gui4rfqc.data import load_dataset
        from gui4rfqc.session import Session

        make_grid(self.root)
        session = Session(load_dataset(self.root))
        session.gui_state["rules"] = {"SNR1": [True, "21", ""]}
        session.save(self.root / "session.json")
        _, app = self.start(page_size="1")

        def select(combo, value):
            combo.set(value)
            combo.event_generate("<<ComboboxSelected>>")
            self.wait(app)

        def check_hits(count):
            self.assertEqual(len(app.previewed.hits), count)
            self.assertEqual(app.apply_button.instate(["!disabled"]), count > 0)
            self.assertIn(f"{count} hits", app.status.get())
            self.assertEqual(
                {item for item in app.page_ids if "preview" in app.tree.item(item, "tags")},
                set(app.page_ids) & app.previewed.hits.keys(),
            )

        check_hits(2)
        startup = app.previewed
        app._change_page(1)
        self.wait(app)
        check_hits(2)
        app._sort("time")
        self.wait(app)
        check_hits(2)
        self.assertIs(app.previewed, startup)
        press(app, "t")
        self.wait(app)
        check_hits(2)
        self.assertNotEqual(app.previewed.scope_ids, startup.scope_ids)
        select(app.scope, "Station")
        check_hits(len(ABC))
        press(app, "s")
        self.wait(app)
        check_hits(len(DEF))
        select(app.scope, "Version")
        check_hits(len(ABC) + len(DEF))
        press(app, "g")
        self.wait(app)
        check_hits(len(ABC) + len(DEF))
        self.assertTrue(all(app.session.dataset.records[item].version == "RF1.0" for item in app.previewed.hits))
        select(app.stage, "Trace")
        self.assertIsNone(app.previewed)
        self.assertTrue(app.apply_button.instate(["disabled"]))
        self.assertTrue(all("preview" not in app.tree.item(item, "tags") for item in app.page_ids))
        select(app.stage, "Decon")
        check_hits(len(ABC) + len(DEF))
        self.assertFalse(app.session.history)

        accepted = app.selected
        press(app, "y")
        self.wait(app)
        check_hits(len(ABC) + len(DEF))
        self.assertIn(accepted, app.previewed.hits)
        hits = set(app.previewed.hits)
        states_before_keys = dict(app.session.states)
        for widget, state in (
            (ttk.Entry(app), 0),
            (app.scope, 0),
            (app.tree, 0x4),
            (app.tree, app.blocked_state & ~0x4),
        ):
            self.assertIsNone(app._key(SimpleNamespace(keysym="a", widget=widget, state=state)))
        self.assertEqual(app.session.states, states_before_keys)
        self.assertEqual(app.session.states[accepted].state, "accepted")

        app.geometry("+4000+4000")
        app.deiconify()
        app.update()
        app.tree.focus_set()
        app.update()
        with patch.object(app.session, "save", side_effect=OSError("test save failure")):
            app.event_generate("<KeyPress>", keysym="a")
            self.wait(app)
        self.assertTrue(app.unsaved)
        self.assertTrue(app.status.get().startswith("Session save failed · test save failure"))
        self.assertEqual({item for item, choice in app.session.states.items() if choice.state == "rejected"}, hits)
        self.assertEqual(app.session.states[accepted].state, "rejected")
        check_hits(0)
        press(app, "A")
        app.apply_button.invoke()
        self.assertIsNone(app.future)
        self.assertEqual([command["action"] for command in app.session.history].count("apply_rules"), 1)
        press(app, "j")
        self.wait(app)
        check_hits(len(hits))
        press(app, "u")
        self.wait(app)
        check_hits(0)
        press(app, "j")
        self.wait(app)

        before_windows = app.previewed
        app._mutate("Recomputing windows and groups…", lambda: app.session.update_params({"group_baz_width_deg": 30}))
        self.wait(app)
        check_hits(len(hits))
        self.assertNotEqual(app.previewed.revision, before_windows.revision)

        app.rules_button.invoke()
        dialog = next(child for child in app.winfo_children() if isinstance(child, Toplevel))
        panel = dialog.winfo_children()[0]
        next(
            child for child in panel.winfo_children() if isinstance(child, ttk.Checkbutton) and child["text"] == "SNR1"
        ).invoke()
        next(
            child for child in panel.winfo_children() if isinstance(child, ttk.Button) and child["text"] == "Done"
        ).invoke()
        self.wait(app)
        self.assertIsNone(app.previewed)
        self.assertTrue(app.apply_button.instate(["disabled"]))
        self.assertTrue(all("preview" not in app.tree.item(item, "tags") for item in app.page_ids))
        self.assertTrue(
            all(app.session.states[item].state == "unreviewed" for item in hits if item != accepted)
        )
        self.assertEqual(app.session.states[accepted].state, "accepted")

    def test_invalid_saved_rules_do_not_apply(self):
        from gui4rfqc.data import load_dataset
        from gui4rfqc.session import Session

        make_grid(self.root)
        session = Session(load_dataset(self.root))
        session.gui_state["rules"] = {"SNR1": [True, "invalid threshold", ""]}
        session.save(self.root / "session.json")
        _, app = self.start()
        self.assertIn("SNR1 minimum must be numeric", app.status.get())
        self.assertIsNone(app.previewed)
        self.assertTrue(app.apply_button.instate(["disabled"]))
        press(app, "a")
        self.assertFalse(app.session.history)

    def test_decision_keys_match_the_buttons(self):
        import json

        make_grid(self.root)
        args, app = self.start()
        first, second = app.page_ids
        self.assertEqual(len(app.page_ids), 2)

        press(app, "y")
        self.wait(app)
        self.assertEqual(app.session.states[first].state, "accepted")
        self.assertEqual(app.session.states[second].state, "unreviewed")
        self.assertEqual(app.checked_ids, set())
        self.assertFalse(app.unsaved)
        saved = json.loads(Path(args.session).read_text())
        self.assertEqual(saved["states"][first]["state"], "accepted")
        self.assertEqual(saved["states"][second]["state"], "unreviewed")

        app.page_check.invoke()
        self.assertEqual(app.checked_ids, set(app.page_ids))
        press(app, "n")
        self.wait(app)
        self.assertEqual(app.status.get(), "Rejected 2 traces.")
        self.assertEqual(app.checked_ids, set())
        self.assertTrue(all(app.session.states[item].state == "rejected" for item in (first, second)))

        press(app, "j")
        self.wait(app)
        self.assertEqual(app.session.states[first].state, "accepted")
        self.assertEqual(app.session.states[second].state, "unreviewed")
        press(app, "j")
        self.wait(app)
        self.assertEqual(app.session.states[first].state, "unreviewed")
        self.assertFalse(app.session.can_undo)

        with patch.object(app, "_details") as details, patch.object(app, "_event_waveforms") as waveforms:
            press(app, "d")
            details.assert_called_once_with()
            details.reset_mock()
            press(app, "e")
            waveforms.assert_called_once_with()
            press(app, "c")
            details.assert_called_once_with(compare=True)


class PopupTests(GuiTestCase):
    def test_q_closes_only_the_current_popup(self):
        from tkinter import ttk

        make_grid(self.root)
        _, app = self.start()
        first = app._dialog("First popup", modal=False)
        second = app._dialog("Second popup", modal=False)
        entry = ttk.Entry(first)
        entry.pack()
        app.update()

        entry.focus_set()
        app.update()
        entry.event_generate("<KeyPress>", keysym="q")
        app.update()
        self.assertEqual(entry.get(), "q")
        self.assertTrue(first.winfo_exists())
        self.assertTrue(second.winfo_exists())

        first.focus_set()
        app.update()
        for keysym in ("a", "Down", "space"):
            first.event_generate("<KeyPress>", keysym=keysym)
            app.update()
            self.assertTrue(first.winfo_exists(), f"{keysym} must not close the popup")
        first.event_generate("<KeyPress>", keysym="q", state=app.blocked_state)
        app.update()
        self.assertTrue(first.winfo_exists(), "modified Q must not close the popup")
        first.event_generate("<KeyPress>", keysym="q")
        app.update()
        self.assertFalse(first.winfo_exists())
        self.assertTrue(second.winfo_exists())
        self.assertTrue(app.winfo_exists())

        second.focus_set()
        app.update()
        second.event_generate("<KeyPress>", keysym="q")
        app.update()
        self.assertFalse(second.winfo_exists())
        self.assertTrue(app.winfo_exists())
        self.assertNotEqual(app._key(SimpleNamespace(keysym="q", widget=app.tree, state=0)), "break")
        self.assertTrue(app.winfo_exists())


class CompareTests(GuiTestCase):
    def capture_compare(self, app):
        with patch.object(app, "_embed_figure", wraps=app._embed_figure) as embed:
            app._details(compare=True)
            self.wait(app)
        embed.assert_called_once()
        chart, figure = embed.call_args.args
        return chart, figure, chart.winfo_toplevel()

    def test_compare_shows_two_rf_columns_with_one_unmodified_scale(self):
        from matplotlib.backend_bases import MouseEvent
        from matplotlib.backends.backend_tkagg import NavigationToolbar2Tk
        from matplotlib.colors import to_rgba

        make_grid(self.root)
        _, app = self.start()
        selected = app.selected
        with patch("gui4rfqc.app.load_detail_waveforms", side_effect=AssertionError("Compare must not read SAC")):
            chart, figure, dialog = self.capture_compare(app)
        try:
            self.assertEqual(len(figure.axes), 6)
            axes = figure.axes
            self.assertEqual(
                [axis.get_ylabel().splitlines()[0] for axis in (axes[0], axes[2], axes[4])],
                ["Z RF", "R RF", "T RF"],
            )
            self.assertTrue(axes[0].get_title(loc="left").startswith("RF0.5"))
            self.assertTrue(axes[1].get_title(loc="left").startswith("RF1.0"))
            for axis in axes:
                self.assertEqual(axis.get_ylabel() == "", axis in (axes[1], axes[3], axes[5]))
                self.assertNotIn("waveform", axis.get_ylabel().lower())
                self.assertNotEqual(axis.get_ylabel(), "Filtered R")
                self.assertEqual(len(axis.patches), 0)
                self.assertEqual(len(axis.collections), 2)
                np.testing.assert_allclose(axis.collections[0].get_facecolor()[0], to_rgba(POSITIVE))
                np.testing.assert_allclose(axis.collections[1].get_facecolor()[0], to_rgba(NEGATIVE))
            for other in axes[1:]:
                self.assertTrue(axes[0].get_shared_x_axes().joined(axes[0], other))
            for row in range(3):
                self.assertTrue(axes[2 * row].get_shared_y_axes().joined(axes[2 * row], axes[2 * row + 1]))

            records = [app.session.dataset.records[selected]]
            records.append(
                next(
                    record
                    for record in app.session.dataset.records.values()
                    if record.version == "RF1.0"
                    and record.event_id == records[0].event_id
                    and record.station == records[0].station
                    and record.band == records[0].band
                )
            )
            limits = {
                component: max(float(np.max(np.abs(record.components[component].data))) for record in records)
                for component in "ZRT"
            }
            for column, record in enumerate(records):
                for row, component in enumerate("ZRT"):
                    axis = axes[2 * row + column]
                    np.testing.assert_array_equal(axis.lines[0].get_ydata(), record.components[component].data)
            for row, component in enumerate("ZRT"):
                for axis in axes[2 * row : 2 * row + 2]:
                    np.testing.assert_allclose(axis.get_ylim(), (-limits[component] * 1.08, limits[component] * 1.08))
            for axis in axes:
                np.testing.assert_allclose(axis.get_xlim(), axes[0].get_xlim())
            self.assertNotEqual(
                np.max(np.abs(records[0].components["Z"].data)),
                np.max(np.abs(records[0].components["T"].data)),
            )
            header = [child for child in dialog.winfo_children() if child.winfo_class() == "TFrame"][0]
            title = [child.cget("text") for child in header.winfo_children()][0]
            self.assertIn("native unnormalized RF", title)
            for component in "ZRT":
                self.assertIn(f"{component} ±{limits[component]:.4g}", title)

            toolbar = next(child for child in chart.winfo_children() if isinstance(child, NavigationToolbar2Tk))
            self.assertTrue(toolbar.winfo_viewable())
            self.assertEqual(toolbar.winfo_y() + toolbar.winfo_height(), chart.winfo_height())
            canvas = toolbar.canvas
            canvas.draw()
            target = axes[0]
            before_ticks = target.get_xticks().tolist()
            home = target.get_xlim()
            toolbar.zoom()
            for kind, (time, level) in (("button_press_event", (1, 0.2)), ("button_release_event", (5, 0.75))):
                x, y = target.get_xaxis_transform().transform((time, level))
                event = MouseEvent(kind, canvas, x, y, button=1)
                self.assertIs(event.inaxes, target)
                canvas.callbacks.process(kind, event)
            canvas.draw()
            for axis in axes:
                np.testing.assert_allclose(axis.get_xlim(), (1, 5), atol=0.4)
                self.assertNotEqual(axis.get_xticks().tolist(), before_ticks)
            for axis in axes:
                labels = [
                    label
                    for tick, label in zip(axis.get_xticks(), axis.get_xticklabels())
                    if axis.get_xlim()[0] <= tick <= axis.get_xlim()[1] and label.get_text()
                ]
                self.assertTrue(labels, axis.get_ylabel())
                for label in labels:
                    self.assertTrue(label.get_visible(), axis.get_ylabel())
                    bounds = label.get_window_extent(canvas.get_renderer())
                    self.assertTrue(figure.bbox.contains(bounds.x0, bounds.y0), axis.get_ylabel())
                    self.assertTrue(figure.bbox.contains(bounds.x1, bounds.y1), axis.get_ylabel())
            toolbar.home()
            for axis in axes:
                np.testing.assert_allclose(axis.get_xlim(), home)
        finally:
            dialog.destroy()

    def test_compare_reports_a_missing_gaussian_version(self):
        make_grid(self.root)
        _, app = self.start("--version", "RF0.5")
        with patch("gui4rfqc.app.messagebox.showinfo") as info:
            app._details(compare=True)
            self.wait(app)
        self.assertIsNone(app.future)
        info.assert_called_once()
        self.assertIn("needs both Gaussian versions", info.call_args.args[1])
        self.assertIn("RF0.5", app.status.get())
        self.assertEqual(len([child for child in app.winfo_children() if child.winfo_class() == "Toplevel"]), 0)
