"""Unit tests for the RF pipeline helpers (SNR, timing, deconvolution, normalization)."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import h5py
import numpy as np
from obspy import Stream, Trace, UTCDateTime

from gui4rfqc.pipeline.deconv_diagnostics import residual_diagnostics
from gui4rfqc.pipeline.normalize_accepted_rf import ALGORITHM, normalize
from gui4rfqc.pipeline.rf_utils import cal_snr
from gui4rfqc.pipeline.waveform_timing import resample_common_grid, sac_origin_headers


class PipelineUnitTests(unittest.TestCase):
    def test_cal_snr_uses_10_log10_rms_ratio(self):
        signal = np.full(100, 10.0)
        noise = np.full(100, 1.0)
        self.assertAlmostEqual(cal_snr(signal, noise), 10.0)
        self.assertTrue(np.isnan(cal_snr(signal, np.zeros(100))))

    def test_sac_origin_headers_and_common_grid(self):
        origin = UTCDateTime("2024-05-01T12:00:00.123456Z")
        headers = sac_origin_headers(origin)
        self.assertEqual(headers["nzmsec"], 123)
        self.assertAlmostEqual(headers["o"], 0.000456, places=6)

        t0 = origin + 10.0
        n = 400
        tr_z = Trace(np.sin(np.linspace(0, 8, n)), header={"starttime": t0, "sampling_rate": 40.0, "channel": "BHZ"})
        tr_n = Trace(
            np.cos(np.linspace(0, 8, n)),
            header={"starttime": t0 + 0.011, "sampling_rate": 40.0, "channel": "BHN"},
        )
        tr_e = Trace(
            np.sin(np.linspace(0, 8, n) + 0.5),
            header={"starttime": t0 + 0.004, "sampling_rate": 40.0, "channel": "BHE"},
        )
        aligned = resample_common_grid(Stream([tr_z, tr_n, tr_e]), 20.0, origin)
        starts = {tr.stats.starttime.ns for tr in aligned}
        npts = {tr.stats.npts for tr in aligned}
        self.assertEqual(len(starts), 1)
        self.assertEqual(len(npts), 1)
        self.assertEqual(aligned[0].stats.sampling_rate, 20.0)

    def test_residual_diagnostics_complementary_fit(self):
        history = [0.6, 0.35, 0.18, 0.0, 0.0]
        diag = residual_diagnostics(history, 3, 400)
        self.assertAlmostEqual(diag["epsilon"], 0.18)
        self.assertAlmostEqual(diag["F"], 0.82)
        self.assertFalse(diag["hit_iteration_limit"])

    def test_positive_peak_normalization_v2(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "accept_rf.h5"
            dst = root / "accept_rf_norm.h5"
            times = np.arange(-5.0, 85.05, 0.05)
            r_data = 2.5 * np.exp(-((times - 0.1) / 0.3) ** 2) - 4.0 * np.exp(-((times - 3.0) / 0.3) ** 2)
            with h5py.File(src, "w") as handle:
                handle.attrs["normalization"] = "none"
                for version in ("RF0.5", "RF1.0"):
                    scale = 1.0 if version == "RF0.5" else 2.0
                    for comp, mult in (("Z", 1.2), ("R", 1.0), ("T", 0.3)):
                        ds = handle.create_dataset(
                            f"{version}/waveforms/CN.ULM./EV1/BH{comp}_2024-01-01T00:00:00",
                            data=r_data * mult * scale,
                        )
                        ds.attrs.update(
                            network="CN",
                            station="ULM",
                            location="",
                            event_id="EV1",
                            channel=f"BH{comp}",
                            starttime="2023-12-31T23:59:55Z",
                            onset="2024-01-01T00:00:00Z",
                            delta=0.05,
                            rf_normalization="none",
                        )
            normalize(src, dst)
            with h5py.File(dst, "r") as handle:
                self.assertEqual(handle.attrs["normalization"], ALGORITHM)
                for version in ("RF0.5", "RF1.0"):
                    ds_r = handle[f"{version}/waveforms/CN.ULM./EV1/BHR_2024-01-01T00:00:00"]
                    mask = (times >= -0.5 - 1e-8) & (times <= 1.5 + 1e-8)
                    self.assertAlmostEqual(float(np.max(ds_r[:][mask])), 1.0, places=12)
                    self.assertAlmostEqual(
                        float(ds_r.attrs["normalization_factor"]),
                        2.5 * (1.0 if version == "RF0.5" else 2.0),
                        places=6,
                    )


if __name__ == "__main__":
    unittest.main()
