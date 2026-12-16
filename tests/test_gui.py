"""Test GUI ordering, RF plot geometry, and live review on bundled or synthetic inputs."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from types import SimpleNamespace
from unittest import SkipTest, TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd


def setUpModule():
    try:
        import tkinter  # noqa: F401
    except ImportError as exc:
        raise SkipTest("Tkinter is unavailable in the test interpreter") from exc


class DisplayLogicTests(TestCase):
    def test_cutoff_order_includes_all_rows_and_excludes_rejected(self):
        from gui4rfqc.app import ordered_records

        count = 180
        ids = [str(i) for i in range(count)]
        frame = pd.DataFrame({"event_id": ids, "RFQI": np.arange(count, dtype=float)}, index=ids)
        frame.at["179", "RFQI"] = np.nan
        states = {item: SimpleNamespace(state="unreviewed") for item in ids}
        states["87"].state = "accepted"
        states["89"].state = "rejected"
        ordered = ordered_records(frame, ids, states, "RFQI", True, "Live")
        self.assertEqual(len(ordered), 179)
        self.assertEqual(ordered[120], "121")
        self.assertEqual(ordered[-1], "179")
        self.assertIn("87", ordered)
        self.assertNotIn("89", ordered)
        self.assertEqual(ordered_records(frame, ids, states, "RFQI", False, "Excluded"), ["89"])
        unreviewed = ordered_records(frame, ids, states, "RFQI", True, "Unreviewed")
        self.assertEqual(unreviewed, [item for item in ordered if item != "87"])

    def test_signed_lobes_interpolate_and_use_common_gain(self):
        from gui4rfqc.app import lobe_polygons

        times = np.array([0.0, 1.0, 2.0])
        samples = np.array([1.0, -1.0, 2.0])
        original = samples.copy()
        positives, negatives = lobe_polygons(times, samples, 3, -0.5)
        np.testing.assert_allclose(positives[0][-1], [0.5, 3])
        np.testing.assert_allclose(positives[-1][0], [4 / 3, 3])
        self.assertLess(positives[0][1, 1], 3)
        self.assertGreater(negatives[0][1, 1], 3)
        np.testing.assert_array_equal(samples, original)

    def test_component_references_use_live_radial_weights_on_common_grid(self):
        from gui4rfqc.app import component_references

        native = np.array([-1.0, 0.0, 1.0])
        beam = SimpleNamespace(times=np.array([-0.5, 0.0, 0.5]))
        records = {
            "first": SimpleNamespace(
                components={
                    "Z": SimpleNamespace(times=native, data=np.array([0.0, 1.0, 2.0])),
                    "T": SimpleNamespace(times=native, data=np.array([0.0, -2.0, -4.0])),
                }
            ),
            "second": SimpleNamespace(
                components={
                    "Z": SimpleNamespace(times=native, data=np.array([2.0, 3.0, 4.0])),
                    "T": SimpleNamespace(times=native, data=np.array([2.0, 0.0, -2.0])),
                }
            ),
        }
        weights = pd.Series({"second": 3.0, "excluded": np.nan, "first": 1.0})
        reference = component_references(records, beam, weights)
        np.testing.assert_array_equal(reference["Z"][0], beam.times)
        np.testing.assert_allclose(reference["Z"][1], [2.0, 2.5, 3.0])
        np.testing.assert_allclose(reference["T"][1], [0.5, -0.5, -1.5])

    def test_group_labels_show_edges_from_indices_and_widths(self):
        from gui4rfqc.app import QCApp

        app = SimpleNamespace(
            session=SimpleNamespace(
                params={"group_baz_width_deg": 45, "group_slowness_width_s_per_km": 0.01}
            )
        )
        self.assertEqual(QCApp._field_label(app, "baz_bin", 5), "225–270°")
        self.assertEqual(QCApp._field_label(app, "p_bin", 4), "0.04–0.05")
        app.session.params["group_baz_width_deg"] = 30
        app.session.params["group_slowness_width_s_per_km"] = 0.005
        self.assertEqual(QCApp._field_label(app, "baz_bin", 5), "150–180°")
        self.assertEqual(QCApp._field_label(app, "p_bin", 4), "0.02–0.025")

    def test_rules_can_be_disabled_default_flags_or_numeric_bounds(self):
        from gui4rfqc.app import QCApp

        self.assertEqual(QCApp._parse_rules("Decon", {}), {})
        self.assertEqual(
            QCApp._parse_rules("Trace", {"type4": (True, "", ""), "type6": (True, "", "5")}),
            {"type4": ("==", 1), "type6_longest_s": {"max": 5}},
        )
        self.assertEqual(
            QCApp._parse_rules("Decon", {"SNR1": (True, "2", "9"), "F": (False, "0.5", "")}),
            {"SNR1": {"min": 2, "max": 9}},
        )
        with self.assertRaises(ValueError):
            QCApp._parse_rules("Stat", {"SW": (True, "0.8", "0.2")})


class InteractiveGuiTests(TestCase):
    def wait_for_gui(self, app):
        deadline = monotonic() + 45
        while app.future is not None and monotonic() < deadline:
            app.update()
            sleep(0.02)
        self.assertIsNone(app.future, app.status.get())
        app.update()

    def test_page_checkbox_batch_actions_and_history(self):
        from tkinter import TclError

        from gui4rfqc.app import QCApp, parse_args
        from tests.test_session import make_station

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for version in ("RF0.5", "RF1.0"):
                make_station(root, version, "ABC")
            args = parse_args(["--root", tmp, "--session", str(root / "session.json"), "--page-size", "2"])
            try:
                app = QCApp(args)
            except TclError as exc:
                self.skipTest(f"Tk display unavailable: {exc}")
            try:
                app.withdraw()
                self.wait_for_gui(app)
                self.assertEqual(tuple(app.page_size["values"]), ("2", "10", "20", "40", "80", "120"))
                first, second = app.page_ids
                self.assertEqual(app.selected, first)
                self.assertEqual(app.page_check["text"], "Select page (2)")

                app._toggle_trace_check(second)
                self.assertEqual(app.checked_ids, {second})
                self.assertEqual(app.tree.set(second, "checked"), "☑")
                self.assertTrue(app.page_check.instate(["alternate", "!selected"]))
                self.assertEqual(app.tree.selection(), (first,))
                self.assertEqual(app.selected, first)
                self.assertEqual(app.check_status.get(), "1 checked")

                def click(label):
                    next(widget for widget in app.interactive if widget["text"] == label).invoke()
                    self.wait_for_gui(app)

                click("Accept")
                self.assertTrue(app.session.states[second].override)
                self.assertEqual(app.session.states[first].state, "unreviewed")
                self.assertFalse(app.checked_ids)
                self.assertIn("Accepted 1 trace.", app.status.get())

                app.page_check.invoke()
                self.assertEqual(app.checked_ids, {first, second})
                self.assertTrue(app.page_check.instate(["selected", "!alternate"]))
                app._change_page(1)
                self.wait_for_gui(app)
                other_page = app.page_ids.copy()
                self.assertFalse(app.checked_ids)
                self.assertTrue(app.page_check.instate(["!selected", "!alternate"]))

                app._change_page(-1)
                self.wait_for_gui(app)
                app.page_check.invoke()
                self.assertEqual(app.checked_ids, {first, second})
                app.page_check.invoke()
                self.assertFalse(app.checked_ids)
                app.page_check.invoke()
                app.display.set("RF ZRT")
                app._display_change()
                self.wait_for_gui(app)
                self.assertEqual(app.checked_ids, {first, second})
                app.view.set("Live")
                app._view_change()
                self.wait_for_gui(app)
                self.assertEqual(app.checked_ids, {first, second})

                click("Reject")
                self.assertIn("Rejected 2 traces.", app.status.get())
                self.assertEqual(app.session.states[first].state, "rejected")
                self.assertEqual(app.session.states[second].state, "rejected")
                self.assertEqual(app.page_ids, other_page)
                self.assertFalse(app.checked_ids)
                self.assertTrue(all(app.session.states[item].state == "unreviewed" for item in other_page))
                self.assertEqual(app.groups.at[app.current_group, "n_active"], 2)
                click("Undo")
                self.assertEqual(app.session.states[first].state, "unreviewed")
                self.assertTrue(app.session.states[second].override)
                self.assertEqual(app.groups.at[app.current_group, "n_active"], 4)
                menu = app.nametowidget(app["menu"])
                view_menu = app.nametowidget(menu.entrycget("View", "menu"))
                decisions = app.session.states.copy()
                stats = app.session.metrics.copy()
                view_menu.invoke("Show unreviewed")
                self.wait_for_gui(app)
                self.assertEqual(app.view.get(), "Unreviewed")
                self.assertEqual(app.page_ids, [first, other_page[0]])
                self.assertEqual(app.session.states, decisions)
                pd.testing.assert_frame_equal(app.session.metrics, stats)
                app._set_view("Live")
                self.wait_for_gui(app)
                click("Redo")

                app.view.set("All")
                app._view_change()
                self.wait_for_gui(app)
                app.page_check.invoke()
                history = app.session.history.copy()
                click("Reject")
                self.assertEqual(app.session.history, history)
                self.assertFalse(app.checked_ids)
                app.page_check.invoke()
                click("Restore")
                self.assertIn("Restored 2 traces.", app.status.get())
                self.assertEqual(app.groups.at[app.current_group, "n_active"], 4)
                click("Undo")
                self.assertEqual(app.groups.at[app.current_group, "n_active"], 2)

                app.page_check.invoke()
                app._sort("time")
                self.wait_for_gui(app)
                self.assertFalse(app.checked_ids)
                self.assertEqual(set(app.page_ids), set(other_page))

                app.page_check.invoke()
                other_group = next(group for group in app.groups.index if group != app.current_group)
                app._show_group(other_group)
                self.wait_for_gui(app)
                self.assertFalse(app.checked_ids)
                app._set_view("Excluded")
                self.wait_for_gui(app)
                self.assertEqual(app.page_ids, [])
                self.assertTrue(app.page_check.instate(["disabled"]))
            finally:
                app.destroy()
                app.worker.shutdown()

    def test_bundled_ulm_demo_end_to_end_gui(self):
        demo_root = Path(__file__).resolve().parents[1] / "example_data"
        if not (demo_root / "RF0.5" / "rf.ULM.h5").is_file():
            self.skipTest("Bundled CN.ULM demo dataset has not been generated yet")

        from gui4rfqc.app import QCApp, load_detail_waveforms, parse_args
        from gui4rfqc.session import Session

        with TemporaryDirectory() as tmp:
            saved = Path(tmp) / "session.json"
            args = parse_args(["--root", str(demo_root), "--stations", "ULM", "--session", str(saved)])
            app = QCApp(args)
            app.withdraw()
            try:
                with patch("gui4rfqc.app.messagebox.showerror", side_effect=AssertionError("GUI error")):
                    self.wait_for_gui(app)
                    self.assertTrue(app.page_ids)
                    self.assertEqual(app.display.get(), "RF R")
                    record = app.session.dataset.records[app.selected]
                    raw = load_detail_waveforms(record, args.manifest, args.waveform_root)
                    self.assertAlmostEqual(raw.snr1, float(record.metadata["SNR1"]), places=5)
                    self.assertAlmostEqual(raw.snr2, float(record.metadata["SNR2"]), places=5)
                    app._decision("accepted")
                    self.wait_for_gui(app)
                    recovered = Session.load(app.session.dataset, saved)
                    self.assertEqual(recovered.states[app.selected].state, "accepted")
            finally:
                app.destroy()
                app.worker.shutdown()
