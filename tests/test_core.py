"""Boundary and numerical regressions for the QC measurements."""

import unittest

import numpy as np

from gui4rfqc.core import (
    group_bins,
    pearson,
    rfqi,
    robust_stack,
    trace_metrics,
    validated_params,
)


class TraceTests(unittest.TestCase):
    def setUp(self):
        self.times = np.arange(-5.0, 85.25, 0.25)

    def test_amplitude_and_half_open_type5_boundary(self):
        data = np.zeros_like(self.times)
        data[self.times == -2] = -3
        data[self.times == 0] = -1
        data[self.times == 5] = -2
        data[self.times == 10] = 4
        data[self.times == 12] = 10
        actual = trace_metrics(self.times, data)
        self.assertEqual(actual["PKA"], 4)
        self.assertEqual(actual["AKA"], 10 / 49)
        self.assertTrue(actual["type4"])
        self.assertEqual(actual["type4_peak"], 0)
        self.assertEqual(actual["type5_reference_peak"], 1)
        self.assertEqual(actual["type5_coda_peak"], 4)
        self.assertEqual(actual["type5_diff_raw"], 3)
        self.assertEqual(actual["type5_growth"], 0.75)

    def test_type6_exact_endpoint_and_relative_tolerance(self):
        data = np.ones_like(self.times)
        actual = trace_metrics(self.times, data)
        self.assertEqual(actual["type6_windows"], 13)
        self.assertEqual(actual["type6_longest_s"], 8)
        for scale in (1, 1e-9, 1e9):
            scaled = data * scale
            scaled[self.times == 10] = 1e-13 * scale
            actual = trace_metrics(self.times, scaled)
            self.assertEqual(actual["type6_windows"], 12)
            self.assertEqual(actual["type6_longest_s"], 8)
            scaled[self.times == 5] = 0
            actual = trace_metrics(self.times, scaled)
            self.assertFalse(actual["type6"])
            self.assertEqual(actual["type6_longest_s"], 5)
        actual = trace_metrics(self.times, np.zeros_like(self.times))
        self.assertTrue(np.isnan(actual["type6"]))
        self.assertEqual(actual["trace_status"], "no_focus_energy")

    def test_partial_focus_and_validation(self):
        with self.assertRaisesRegex(ValueError, "focus window"):
            validated_params({"focus_window": [-1, 10]})
        with self.assertRaisesRegex(ValueError, "divide"):
            validated_params({"group_baz_width_deg": 40.01})
        self.assertEqual(
            trace_metrics(self.times[40:], np.ones(len(self.times) - 40))["trace_status"],
            "invalid_focus",
        )


class GroupTests(unittest.TestCase):
    def test_group_boundaries_and_utc_year(self):
        self.assertEqual(group_bins("2025-12-31T21:00:00-07:00", 360.0, 0.07), (2026, 0, 7))
        self.assertEqual(group_bins("2025-01-01T00:00:00Z", 45.0, 0.059999), (2025, 1, 5))
        self.assertEqual(group_bins("2025-01-01", -1.0, 0.06), (2025, 7, 6))
        self.assertIsNone(group_bins("bad", 100, 0.07))
        self.assertIsNone(group_bins("2025-01-01", np.nan, 0.07))

    def test_robust_stack_has_amplitude_weight_diagnostics(self):
        times = np.arange(9)
        signal = np.sin(times)
        traces = np.array([signal, 2 * signal, 3 * signal])
        original = traces.copy()
        result = robust_stack(times, traces)
        self.assertTrue(result.converged)
        self.assertEqual(result.iterations, 3)
        self.assertAlmostEqual(result.effective_n, 3)
        np.testing.assert_allclose(result.raw_beam, 2 * signal)
        np.testing.assert_allclose(result.normalized_beam, signal / np.linalg.norm(signal))
        np.testing.assert_array_equal(traces, original)
        np.testing.assert_allclose(pearson(np.array([signal, -signal, signal + 5]), result.raw_beam), [1, -1, 1])

    def test_fit_cutoff_and_group_max_scaling(self):
        scores, scaled = rfqi([1, 0.5, 0.95, 0.3], [0.8, 0.4, -0.3, 0.2], [0.9, 0.45, 1, np.nan])
        np.testing.assert_allclose(scores, [0.9, 0.45, 0, np.nan])
        np.testing.assert_allclose(scaled, [1, 0.5, 0, np.nan])
        _, scaled = rfqi([1, 0], [1, -1], [0, 1])
        np.testing.assert_array_equal(scaled, [0, 0])


if __name__ == "__main__":
    unittest.main()
