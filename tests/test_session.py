"""Exercise HDF5 pairing, explicit decisions, and persistent review history."""

import csv
import json
from pathlib import Path
from shutil import copytree
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np
from pandas.testing import assert_frame_equal

from gui4rfqc.data import load_dataset
from gui4rfqc.session import Decision, Session


def make_station(root, version, station):
    folder = root / version
    folder.mkdir(exist_ok=True)
    rows = []
    values = np.sin(np.arange(361) * 0.25)
    with h5py.File(folder / f"rf.{station}.h5", "w") as handle:
        handle.attrs.update(normalization="none", rf_schema_version="5.0", rf_provenance_id="test")
        for event in range(5):
            metadata = dict(
                ID=f"id{event}",
                network="NW",
                station=station,
                location="--",
                band="AB",
                status="ok",
                reason="",
                time=f"2025-01-0{event + 1}T00:00:00Z",
                baz=30.0,
                p_s_per_km=0.07,
                SNR1=20 - 4 * event,
                SNR2=10,
                F=0.8,
                epsilon=0.2,
                iterations_R=25,
                gauss=float(version[2:]),
                schema_version="5.0",
                provenance_id="test",
            )
            rows.append(metadata)
            if event == 4:
                metadata.update(status="rejected", reason="test exclusion")
                continue
            for component in "ZRT":
                path = f"waveforms/NW.{station}./id{event}/AB{component}"
                trace = handle.create_dataset(path, data=values * (event + 1))
                trace.attrs.update(
                    network="NW",
                    station=station,
                    location="",
                    channel=f"AB{component}",
                    event_id=f"id{event}",
                    starttime="2024-12-31T23:59:55Z",
                    onset="2025-01-01T00:00:00Z",
                    delta=0.25,
                    F=metadata["F"],
                    epsilon=metadata["epsilon"],
                    radial_snr1=metadata["SNR1"],
                    radial_snr2=metadata["SNR2"],
                    iterations=metadata["iterations_R"],
                    rf_gauss=metadata["gauss"],
                )
    with (folder / f"info.{station}.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for version in ("RF0.5", "RF1.0"):
            make_station(self.root, version, "ABC")
        self.dataset = load_dataset(self.root)
        self.session = Session(self.dataset)
        self.ids = [rid for rid, record in self.dataset.records.items() if record.version == "RF0.5"]

    def test_preview_exact_once_and_rechecks_accepted(self):
        first, second, third, fourth = self.ids
        self.assertEqual(self.session.states[first], Decision())
        self.assertEqual(self.session.metrics.at[first, "n_active"], 4)
        self.assertTrue(np.isfinite(self.session.baseline.at[first, "RFQI"]))
        preview = self.session.preview({"SNR1": {"min": 13, "max": 18}}, self.ids)
        self.assertEqual(set(preview.hits), {first, third, fourth})
        self.session.set_state(first, "accepted", "clear Ps")
        with self.assertRaisesRegex(ValueError, "expired"):
            self.session.apply(preview)
        preview = self.session.preview({"SNR1": {"min": 13, "max": 18}}, self.ids)
        self.assertEqual(set(preview.hits), {first, third, fourth})
        self.assertEqual(self.session.apply(preview), 3)
        with self.assertRaisesRegex(ValueError, "expired"):
            self.session.apply(preview)
        self.assertEqual(self.session.states[first].state, "rejected")
        self.assertIn("SNR1", self.session.states[first].reason)
        self.assertTrue(np.isnan(self.session.metrics.at[second, "RFQI"]))
        self.assertTrue(np.isfinite(self.session.baseline.at[second, "RFQI"]))
        previous_reason = self.session.states[third].reason
        self.session.set_state(third, "unreviewed")
        self.assertTrue(np.isnan(self.session.metrics.at[second, "RFQI"]))
        self.session.set_state(first, "accepted", "manually restored")
        self.assertTrue(np.isfinite(self.session.metrics.at[second, "RFQI"]))
        self.assertTrue(self.session.undo())
        self.assertTrue(np.isnan(self.session.metrics.at[second, "RFQI"]))
        self.assertTrue(self.session.undo())
        self.assertEqual(self.session.states[third].reason, previous_reason)
        self.assertTrue(self.session.redo())
        self.assertEqual(self.session.states[third], Decision())
        self.assertTrue(self.session.redo())
        self.assertEqual(self.session.states[first].state, "accepted")

    def test_iteration_and_param_undo(self):
        preview = self.session.preview({"COR": {"min": 1.1}}, self.ids)
        result = self.session.iterate_stat(preview.rules, self.ids)
        self.assertEqual(result.rejected_count, 4)
        self.assertEqual(len(result.passes), 2)
        self.assertTrue(self.session.undo())
        self.assertEqual(self.session.metrics.at[self.ids[0], "n_active"], 4)
        preview = self.session.preview({"SNR1": ("<", 15)}, self.ids)
        self.session.update_params({"group_baz_width_deg": 30})
        group = self.session.metrics.at[self.ids[0], "group"]
        self.assertEqual(self.session.current_groups.at[group, "baz_lo"], 30)
        with self.assertRaisesRegex(ValueError, "expired"):
            self.session.apply(preview)
        self.session.undo()
        self.assertEqual(self.session.params["group_baz_width_deg"], 45)

    def test_failed_batch_refresh_keeps_decisions_and_history_retryable(self):
        targets = self.ids[:2]
        group = self.session.metrics.at[targets[0], "group"]
        original_states = self.session.states.copy()
        original_metrics = self.session.metrics.copy()
        original_groups = self.session.current_groups.copy()
        original_beam = self.session.current_beams[group]
        stats = "gui4rfqc.session._statistics"
        with patch(stats, side_effect=RuntimeError("statistics failed")):
            with self.assertRaisesRegex(RuntimeError, "statistics failed"):
                self.session.set_state(targets, "rejected", "manual rejected")
        self.assertEqual(self.session.states, original_states)
        self.assertFalse(self.session.can_undo)
        self.assertEqual(self.session.history, [])
        assert_frame_equal(self.session.metrics, original_metrics)
        assert_frame_equal(self.session.current_groups, original_groups)
        self.assertIs(self.session.current_beams[group], original_beam)

        with patch.object(self.session, "_refresh", wraps=self.session._refresh) as refresh:
            self.assertEqual(self.session.set_state(targets, "rejected", "manual rejected"), 2)
        refresh.assert_called_once()
        self.assertEqual(self.session.current_groups.at[group, "n_active"], 2)
        self.assertEqual(len(self.session.history), 1)
        batch_states = self.session.states.copy()
        with patch(stats, side_effect=RuntimeError("statistics failed")):
            with self.assertRaisesRegex(RuntimeError, "statistics failed"):
                self.session.undo()
        self.assertEqual(self.session.states, batch_states)
        self.assertTrue(self.session.can_undo)
        self.assertFalse(self.session.can_redo)
        self.assertEqual(len(self.session.history), 1)
        self.assertTrue(self.session.undo())
        self.assertEqual(self.session.states, original_states)
        self.assertTrue(self.session.redo())
        self.assertEqual(self.session.states, batch_states)

    def test_persist_export_relocate_and_guard(self):
        first, second, *_ = self.ids
        self.session.set_state(first, "accepted", "explicit acceptance")
        self.session.set_state(second, "rejected", "impulsive artifact")
        self.session.undo()
        self.session.gui_state["rules"] = {"SNR1": [True, "3", ""]}
        out = self.root / "qc"
        outputs = self.session.export(out)
        self.assertEqual(self.session.summary()["review_state"], {"accepted": 1, "rejected": 0, "unreviewed": 7})
        self.assertIn("test exclusion", outputs["failures.csv"].read_text())
        self.assertEqual(json.loads(outputs["summary.json"].read_text())["input_failure_counts"], {"rejected": 2})
        duplicate = self.root / "copy"
        for version in ("RF0.5", "RF1.0"):
            copytree(self.root / version, duplicate / version)
        relocated = load_dataset(duplicate)
        self.assertEqual(relocated.fingerprint, self.dataset.fingerprint)
        with patch.object(Session, "_refresh", side_effect=AssertionError("duplicate stack refresh")):
            restored = Session.load(relocated, outputs["session.json"])
        assert_frame_equal(restored.metrics, self.session.metrics)
        assert_frame_equal(restored.metrics, restored.baseline)
        assert_frame_equal(restored.current_groups, restored.baseline_groups)
        self.assertEqual(restored.gui_state, {"rules": {"SNR1": [True, "3", ""]}})
        legacy_payload = json.loads(outputs["session.json"].read_text())
        del legacy_payload["gui_state"]
        legacy_path = out / "legacy_session.json"
        legacy_path.write_text(json.dumps(legacy_payload))
        self.assertEqual(Session.load(relocated, legacy_path).gui_state, {})
        self.assertTrue(restored.states[first].override)
        self.assertTrue(restored.redo())
        self.assertEqual(restored.states[second].reason, "impulsive artifact")
        trace = self.dataset.records[first].components["R"]
        self.assertEqual(self.session.export_accepted(out / "accepted.h5"), 1)
        with h5py.File(out / "accepted.h5", "r") as handle:
            self.assertEqual(set(handle), {"RF0.5"})
            self.assertEqual(len(handle["RF0.5/waveforms/NW.ABC./id0"]), 3)
            written = handle["RF0.5" + trace.h5_path]
            np.testing.assert_array_equal(written[:], trace.data)
            self.assertEqual(dict(written.attrs), trace.attrs)
        subset = Session(load_dataset(self.root, versions="RF0.5"))
        with self.assertRaisesRegex(ValueError, "overwrite"):
            subset.export_accepted(self.root / "RF1.0" / "rf.OTHER.h5")
        csv_path = duplicate / "RF1.0" / "info.ABC.csv"
        csv_path.write_text(csv_path.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "inputs changed"):
            Session.load(load_dataset(duplicate), outputs["session.json"])

    def test_mismatched_components_and_time_axis_raise(self):
        path = self.root / "RF0.5" / "rf.ABC.h5"
        with h5py.File(path, "a") as handle:
            handle["waveforms/NW.ABC./id0/ABR"].attrs["rf_gauss"] = 1.0
        with self.assertRaisesRegex(ValueError, "Gaussian"):
            load_dataset(self.root)
        with h5py.File(path, "a") as handle:
            trace = handle["waveforms/NW.ABC./id0/ABR"]
            trace.attrs["rf_gauss"] = 0.5
            trace.attrs["starttime"] = "2024-12-31T23:59:56Z"
        with self.assertRaisesRegex(ValueError, "relative time axis"):
            load_dataset(self.root)


if __name__ == "__main__":
    unittest.main()
