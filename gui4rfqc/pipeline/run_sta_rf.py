#!/usr/bin/env python3
"""Compute teleseismic P receiver functions for one or more stations from Z/N/E SAC manifests.

Each event-station group is detrended, 5% tapered, 4th-order zero-phase bandpass
filtered, rotated NE->RT, and deconvolved using Z as source via Ligorria & Ammon (1999)
time-domain iterative deconvolution (``rf.deconvolve.deconv_iterative``) without output
amplitude normalization. Pre-deconvolution SNR1/SNR2 and deconvolution residual diagnostics
(epsilon, F, iterations) are persisted to ``<output-dir>/rf.<STA>.h5`` and
``<output-dir>/info.<STA>.csv``.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from rf import IterMultipleComponents, RFStream, read_rf, rfstats
from rf.util import DEG2KM
from tqdm import tqdm

if __package__:
    from .deconv_diagnostics import EPSILON_DEFINITION, F_DEFINITION, iterative_rf
    from .rf_utils import (
        DEFAULT_EXAMPLE_ROOT,
        WAVEFORM_ROOT,
        cal_snr,
        read_zne_groups,
        resolve_waveform_path,
    )
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from gui4rfqc.pipeline.deconv_diagnostics import (
        EPSILON_DEFINITION,
        F_DEFINITION,
        iterative_rf,
    )
    from gui4rfqc.pipeline.rf_utils import (
        DEFAULT_EXAMPLE_ROOT,
        WAVEFORM_ROOT,
        cal_snr,
        read_zne_groups,
        resolve_waveform_path,
    )


DATA_DIR = DEFAULT_EXAMPLE_ROOT / "data"
DEFAULT_RF_DIR = DEFAULT_EXAMPLE_ROOT / "RF0.5"
DEFAULT_STATIONS = ["ULM"]

RF_SCHEMA_VERSION = "5.0"
SNR1_SIGNAL_WINDOW = (0, 50)
SNR1_NOISE_WINDOW = (-60, -10)
SNR2_SIGNAL_WINDOW = (0, 10)
SNR2_NOISE_WINDOW = (-11, -1)
SNR_DEFINITION = "10*log10(RMS(signal)/RMS(noise))"
DIAGNOSTIC_FIELDS = ("epsilon", "F", "iterations", "hit_iteration_limit")
CANONICAL_ORIGIN_TOLERANCE_S = 1e-5
DISTANCE_TOLERANCE = 0.5
DIST_RANGE = (30.0 - DISTANCE_TOLERANCE, 90.0 + DISTANCE_TOLERANCE)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stations",
        nargs="+",
        default=None,
        help="station codes to process (default: %(default)s)",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DATA_DIR,
        help="directory with waveform4rf_<STA>.dat path lists (default: %(default)s)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_RF_DIR,
        help="directory for rf.<STA>.h5 and info.<STA>.csv (default: %(default)s)",
    )
    parser.add_argument(
        "--freqmin",
        type=float,
        default=0.05,
        help="bandpass low corner in Hz (default: %(default)s)",
    )
    parser.add_argument(
        "--freqmax",
        type=float,
        default=1.0,
        help="bandpass high corner in Hz (default: %(default)s)",
    )
    parser.add_argument(
        "--gauss",
        type=float,
        default=0.5,
        help="Gaussian width parameter of the deconvolution (default: %(default)s)",
    )
    parser.add_argument(
        "--stime",
        type=float,
        default=-5.0,
        help="RF window start relative to the P onset in s (default: %(default)s)",
    )
    parser.add_argument(
        "--etime",
        type=float,
        default=85.0,
        help="RF window end relative to the P onset in s (default: %(default)s)",
    )
    parser.add_argument(
        "--win-len",
        type=float,
        default=50.0,
        help="SNR1 signal window length after the onset in s (default: %(default)s)",
    )
    parser.add_argument(
        "--snr-cut",
        type=float,
        help="deprecated; accepted for compatibility and ignored",
    )
    parser.add_argument("--manifest", type=Path, help="combined three-component SAC manifest")
    parser.add_argument("--events", nargs="+", help="optional event ID subset")
    parser.add_argument("--limit-events", type=int, help="maximum groups per station (smoke tests)")
    parser.add_argument(
        "--distance-tolerance",
        type=float,
        default=DISTANCE_TOLERANCE,
        help="expand the 30-90 degree P distance range at both ends (default: %(default)s)",
    )
    parser.add_argument(
        "--waveform-root",
        type=Path,
        default=WAVEFORM_ROOT,
        help="SAC waveform root directory (default: %(default)s)",
    )
    parser.add_argument(
        "--canonical",
        type=Path,
        help="optional canonical event-origin CSV used for origin verification",
    )
    parser.add_argument(
        "--input-provenance",
        type=Path,
        help="optional preprocessing provenance JSON report",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=100,
        help="report progress every N groups (0 disables)",
    )
    args = parser.parse_args(argv)
    if args.progress_every < 0:
        parser.error("--progress-every must be nonnegative")
    if not np.isfinite(args.distance_tolerance) or not 0 <= args.distance_tolerance < 30:
        parser.error("--distance-tolerance must be finite and in [0, 30)")
    if args.limit_events is not None and args.limit_events < 1:
        parser.error("--limit-events must be positive")
    if not all(
        np.isfinite(v)
        for v in (args.gauss, args.freqmin, args.freqmax, args.stime, args.etime, args.win_len)
    ):
        parser.error("numeric options must be finite")
    if args.gauss <= 0 or not 0 < args.freqmin < args.freqmax or args.stime >= args.etime or args.win_len <= 0:
        parser.error("require gauss>0, 0<freqmin<freqmax, stime<etime, win-len>0")
    return args


def read_selected_waveforms(path_list: Path, waveform_root: Path = WAVEFORM_ROOT) -> RFStream:
    """Read every SAC file listed for RF processing, tagging the event id."""
    paths = [line.strip() for line in path_list.read_text(encoding="utf-8").splitlines()]
    paths = [path for path in paths if path and not path.startswith("#")]
    stream = RFStream()
    for relative in tqdm(paths, desc="reading SAC"):
        relative_path = Path(relative)
        if len(relative_path.parts) < 2:
            raise ValueError(f"invalid waveform path: {relative}")
        event_id = relative_path.parts[0]
        path = resolve_waveform_path(relative, root=waveform_root)
        traces = read_rf(str(path), format="SAC")
        for trace in traces:
            trace.stats.event_id = event_id
        stream.extend(traces)
    return stream


CSV_COLUMNS = [
    "ID",
    "mag",
    "baz",
    "p_s_per_km",
    "SNR",
    "SNR1",
    "SNR2",
    "epsilon",
    "F",
    "time",
    "network",
    "station",
    "location",
    "band",
    "status",
    "reason",
    "gauss",
    "freqmin",
    "freqmax",
    "normalization",
    "normalization_start_s",
    "normalization_end_s",
    "normalization_peak",
    "alignment_shift_max_s",
    "station_latitude",
    "station_longitude",
    "event_latitude",
    "event_longitude",
    "event_depth",
    "trace_start",
    "trace_end",
    "onset",
    "distance_deg",
    "schema_version",
    "provenance_id",
    "input_provenance",
    "canonical_time",
    "canonical_origin_difference_s",
    "snr_windows_complete",
    "snr1_windows_complete",
    "snr2_windows_complete",
    "rf_window_complete",
] + [f"{name}_{component}" for name in DIAGNOSTIC_FIELDS for component in "ZRT"]


def file_sha256(path: Path) -> str:
    """Hash manifest or configuration files."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_canonical_origins(path: Path | None) -> dict[str, str]:
    if path is None:
        return {}
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    event_col = next((c for c in ("event", "event_id", "ID") if c in table), None)
    time_col = next(
        (
            c
            for c in (
                "time_utc",
                "canonical_time_utc",
                "origin_time_utc",
                "canonical_origin_time",
                "origin_time",
                "time",
            )
            if c in table
        ),
        None,
    )
    if not event_col or not time_col:
        raise ValueError(f"canonical CSV needs event and origin-time columns: {list(table.columns)}")
    from obspy import UTCDateTime

    origins = {}
    for _, row in table.iterrows():
        event_id, origin = row[event_col], str(UTCDateTime(row[time_col]))
        if event_id in origins and origins[event_id] != origin:
            raise ValueError(f"conflicting canonical origin for {event_id}")
        origins[event_id] = origin
    return origins


def provenance_identifier(config: dict) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()


def read_group(group: dict, waveform_root: Path | None = None) -> RFStream:
    """Read exactly the three files selected by the manifest, without substitutions."""
    st = RFStream()
    root = Path(waveform_root).resolve() if waveform_root is not None else WAVEFORM_ROOT
    for component in ("Z", "N", "E"):
        traces = read_rf(str(resolve_waveform_path(group["paths"][component], root=root)), format="SAC")
        if len(traces) != 1:
            raise ValueError("expected one trace per SAC")
        traces[0].stats.event_id = group["event_id"]
        st.extend(traces)
    return st


def align_components(stream3: RFStream) -> float:
    """Unify only sub-0.001-sample SAC header roundoff; reject real misalignment."""
    stats = stream3.select(component="Z")[0].stats
    reference_start = stats.starttime
    shift = max(abs(tr.stats.starttime - reference_start) for tr in stream3)
    if shift > stats.delta * 1e-3 or any(
        tr.stats.npts != stats.npts or tr.stats.sampling_rate != stats.sampling_rate for tr in stream3
    ):
        raise ValueError("unaligned component time axes")
    for key in ("event_time", "onset"):
        if key in stats and any(key in tr.stats and abs(tr.stats[key] - stats[key]) > 0.002 for tr in stream3):
            raise ValueError(f"inconsistent component {key}")
    for key in ("station_latitude", "station_longitude", "event_latitude", "event_longitude", "event_depth"):
        if key in stats and any(
            key in tr.stats and not np.isclose(tr.stats[key], stats[key], rtol=0, atol=1e-5) for tr in stream3
        ):
            raise ValueError(f"inconsistent component {key}")
    for tr in stream3:
        tr.stats.starttime = reference_start
        for key in ("event_time", "onset", "back_azimuth", "inclination", "slowness", "distance", "phase"):
            if key in stats:
                tr.stats[key] = stats[key]
    return shift


def onset_sample(trace):
    """Choose one P sample for RF windowing, with exact ties going later."""
    start = trace.stats.starttime
    onset = trace.stats.onset
    delta = trace.stats.delta
    index = int(np.floor((onset.ns - start.ns) / (delta * 1e9)))
    earlier = start + index * delta
    later = start + (index + 1) * delta
    return min((later, earlier), key=lambda t: abs(t.ns - onset.ns))


def _initialize_row(args, row):
    row.update(
        status="error",
        reason="",
        SNR=np.nan,
        SNR1=np.nan,
        SNR2=np.nan,
        normalization="none",
        normalization_start_s=None,
        normalization_end_s=None,
        normalization_peak=None,
        gauss=args.gauss,
        freqmin=args.freqmin,
        freqmax=args.freqmax,
        schema_version=RF_SCHEMA_VERSION,
        provenance_id=getattr(args, "provenance_id", ""),
        input_provenance=str(getattr(args, "input_provenance", "") or ""),
        snr_windows_complete=False,
        snr1_windows_complete=False,
        snr2_windows_complete=False,
        rf_window_complete=False,
    )


def radial_snr(radial, length, *, noise_gap=None):
    """Measure half-open signal/noise windows using truncated onset sample index."""
    delta = radial.stats.delta
    onset_index = int((radial.stats.onset - radial.stats.starttime) / delta)
    npts = int(length / delta)
    offset = int(npts / 5) if noise_gap is None else int(noise_gap / delta)
    noise_start = onset_index - npts - offset
    noise_stop = onset_index - offset
    signal_stop = onset_index + npts
    complete = npts > 0 and noise_start >= 0 and signal_stop <= radial.stats.npts
    if not complete:
        return np.nan, False
    with np.errstate(divide="ignore", invalid="ignore"):
        return cal_snr(radial.data[onset_index:signal_stop], radial.data[noise_start:noise_stop]), True


def compute_group(stream3: RFStream, args: argparse.Namespace, row: dict) -> RFStream:
    """Process one ZNE group, updating row for successes and every rejection."""
    _initialize_row(args, row)
    try:
        original_stats = stream3[0].stats
        row.update(
            trace_start=str(original_stats.starttime),
            trace_end=str(original_stats.endtime),
            time=str(original_stats.get("event_time", "")),
        )
        for key in ("station_latitude", "station_longitude", "event_latitude", "event_longitude", "event_depth"):
            row[key] = original_stats.get(key, np.nan)
        origins = getattr(args, "canonical_origins", {})
        if origins:
            event_id = str(row["ID"])
            if event_id not in origins:
                row.update(status="rejected", reason="event_absent_from_canonical")
                return RFStream()
            from obspy import UTCDateTime

            canonical = UTCDateTime(origins[event_id])
            difference = max(abs(tr.stats.event_time - canonical) for tr in stream3)
            row.update(canonical_time=str(canonical), canonical_origin_difference_s=difference)
            if difference > CANONICAL_ORIGIN_TOLERANCE_S:
                row.update(status="rejected", reason="canonical_origin_mismatch")
                return RFStream()
        tolerance = getattr(args, "distance_tolerance", DISTANCE_TOLERANCE)
        rfstats(
            stream3,
            phase="P",
            tt_model="iasp91",
            dist_range=(30.0 - tolerance, 90.0 + tolerance),
        )
        if not stream3:
            row.update(status="rejected", reason="outside_rfstats_distance_range")
            return RFStream()
        stats = stream3[0].stats
        row.update(mag=stats.event_magnitude, baz=stats.back_azimuth, time=str(stats.event_time))
        if len(stream3) != 3 or any(len(stream3.select(component=c)) != 1 for c in "ZNE"):
            raise ValueError("expected exactly one Z/N/E trace")
        reference_start = stream3.select(component="Z")[0].stats.starttime
        row["alignment_shift_max_s"] = max(abs(tr.stats.starttime - reference_start) for tr in stream3)
        align_components(stream3)
        p_s_per_km = float(stats.slowness) / DEG2KM
        for trace in stream3:
            trace.stats.p_s_per_km = p_s_per_km
        row.update(onset=str(stats.onset), distance_deg=stats.distance, p_s_per_km=p_s_per_km)
        if stats.onset < stats.starttime or stats.onset > stats.endtime:
            row.update(status="rejected", reason="onset_outside_trace")
            return RFStream()
        rf_onset = onset_sample(stream3.select(component="Z")[0])
        window_start, window_end = rf_onset + args.stime, rf_onset + args.etime
        row["rf_window_complete"] = all(
            tr.stats.starttime <= window_start + tr.stats.delta / 2
            and tr.stats.endtime >= window_end - tr.stats.delta / 2
            for tr in stream3
        )
        if not 0 < args.freqmin < args.freqmax < stats.sampling_rate / 2:
            raise ValueError("bandpass must lie strictly below Nyquist")
        if any(not np.all(np.isfinite(tr.data)) for tr in stream3):
            raise ValueError("nonfinite_input")
        stream3.detrend()
        stream3.taper(max_percentage=0.05)
        stream3.filter("bandpass", freqmin=args.freqmin, freqmax=args.freqmax, corners=4, zerophase=True)
        filtered_zne = stream3.copy()
        stream3.rotate("NE->RT", back_azimuth=stats.back_azimuth)
        radial = stream3.select(component="R")[0]
        snr1, complete1 = radial_snr(radial, args.win_len)
        snr2, complete2 = radial_snr(radial, SNR2_SIGNAL_WINDOW[1], noise_gap=-SNR2_NOISE_WINDOW[1])
        row.update(
            SNR=snr1,
            SNR1=snr1,
            SNR2=snr2,
            snr_windows_complete=complete1,
            snr1_windows_complete=complete1,
            snr2_windows_complete=complete2,
        )
        if not row["rf_window_complete"]:
            row.update(status="rejected", reason="incomplete_rf_window")
            return RFStream()
        check_window = filtered_zne.trim2(window_start, window_end)
        if len(check_window) != 3 or any(not len(tr.data) for tr in check_window):
            row.update(status="rejected", reason="incomplete_rf_window")
            return RFStream()
        rms = {c: np.sqrt(np.mean(check_window.select(component=c)[0].data ** 2)) for c in "ZNE"}
        horizontal = max(rms["N"], rms["E"])
        for trace in stream3:
            trace.stats.onset = rf_onset
        stream3.trim2(window_start, window_end)
        radial_rms = np.sqrt(np.mean(stream3.select(component="R")[0].data ** 2))
        if horizontal == 0 or rms["Z"] < 1e-6 * horizontal or rms["Z"] == 0 or radial_rms == 0:
            row.update(status="rejected", reason="invalid_source_or_radial_amplitude")
            return RFStream()
        iterative_rf(stream3, args.gauss)
        if any(not np.all(np.isfinite(tr.data)) for tr in stream3):
            raise ValueError("nonfinite_deconvolution")
        for tr in stream3:
            tr.stats.rf_normalization = "none"
            tr.stats.rf_gauss = args.gauss
            tr.stats.radial_snr = tr.stats.radial_snr1 = snr1
            tr.stats.radial_snr2 = snr2
            tr.stats.snr1_windows_complete = complete1
            tr.stats.snr2_windows_complete = complete2
            tr.stats.rf_schema_version = RF_SCHEMA_VERSION
            tr.stats.rf_provenance_id = row["provenance_id"]
            if row.get("canonical_time"):
                tr.stats.canonical_origin_time = row["canonical_time"]
            component = tr.stats.channel[-1]
            for name in DIAGNOSTIC_FIELDS:
                row[f"{name}_{component}"] = tr.stats[name]
        row.update(status="ok", reason="", epsilon=row["epsilon_R"], F=row["F_R"])
        return stream3
    except Exception as exc:
        row.update(status="error", reason=f"{type(exc).__name__}: {exc}")
        return RFStream()


def write_station(station, results, rows, output_dir):
    """Replace whole station files atomically."""
    output_dir.mkdir(parents=True, exist_ok=True)
    h5_path = output_dir / f"rf.{station}.h5"
    tmp_h5 = output_dir / f".rf.{station}.{os.getpid()}.h5"
    if results:
        import obspyh5

        previous_index = obspyh5._INDEX
        try:
            obspyh5.set_index(
                "waveforms/{network}.{station}.{location}/{event_id}/"
                "{channel}_{starttime.datetime:%Y-%m-%dT%H:%M:%S.%f}"
            )
            obspyh5.writeh5(results, str(tmp_h5), override="raise")
        finally:
            obspyh5.set_index(previous_index)
    else:
        import h5py

        with h5py.File(tmp_h5, "w") as h5:
            h5.attrs["empty_rf_stream"] = True
            h5.attrs["normalization"] = "none"
    import h5py

    with h5py.File(tmp_h5, "a") as h5:
        h5.attrs["normalization"] = "none"
        h5.attrs["rf_schema_version"] = RF_SCHEMA_VERSION
        h5.attrs["rf_provenance_id"] = str(rows[0].get("provenance_id", "")) if rows else ""
    os.replace(tmp_h5, h5_path)
    csv_path = output_dir / f"info.{station}.csv"
    tmp_csv = csv_path.with_suffix(f".{os.getpid()}.tmp")
    pd.DataFrame(rows, columns=CSV_COLUMNS).to_csv(tmp_csv, index=False)
    os.replace(tmp_csv, csv_path)
    return {
        "station": station,
        "groups": len(rows),
        "traces": len(results),
        "status": dict(Counter(row["status"] for row in rows)),
    }


def process_manifest_station(station, groups, args, output_dir):
    results = RFStream()
    rows = []
    started = time.monotonic()
    for index, group in enumerate(groups, 1):
        row = {"ID": group["event_id"], **{k: group[k] for k in ("network", "station", "location", "band")}}
        try:
            result = compute_group(read_group(group, getattr(args, "waveform_root", None)), args, row)
        except Exception as exc:
            _initialize_row(args, row)
            row.update(status="error", reason=f"{type(exc).__name__}: {exc}")
            result = RFStream()
        rows.append(row)
        results.extend(result)
        interval = getattr(args, "progress_every", 100)
        if interval and (index % interval == 0 or index == len(groups)):
            print(
                json.dumps(
                    {
                        "type": "progress",
                        "station": station,
                        "gauss": args.gauss,
                        "processed_groups": index,
                        "total_groups": len(groups),
                        "status": dict(Counter(r["status"] for r in rows)),
                        "seconds": round(time.monotonic() - started, 2),
                    }
                ),
                flush=True,
            )
    return write_station(station, results, rows, output_dir)


def process_station(station, stream, args, output_dir):
    """Compatibility entry point for scripts passing a loaded RFStream."""
    results = RFStream()
    rows = []
    for st in IterMultipleComponents(stream.select(station=station), "event_time", 3):
        stats = st[0].stats
        row = dict(
            ID=stats.event_id,
            network=stats.network,
            station=station,
            location=stats.location or "--",
            band=stats.channel[:2],
        )
        results.extend(compute_group(st, args, row))
        rows.append(row)
    return write_station(station, results, rows, output_dir)


def main(argv=None) -> None:
    args = parse_args(argv)
    output_dir = args.output_dir.resolve()
    args.canonical_origins = load_canonical_origins(args.canonical)
    args.provenance_id = provenance_identifier(
        {
            "schema_version": RF_SCHEMA_VERSION,
            "manifest_sha256": file_sha256(args.manifest) if args.manifest else "",
            "waveform_root": str(args.waveform_root.resolve()),
            "canonical_sha256": file_sha256(args.canonical) if args.canonical else "",
            "input_provenance_sha256": file_sha256(args.input_provenance) if args.input_provenance else "",
            "gauss": args.gauss,
            "freqmin": args.freqmin,
            "freqmax": args.freqmax,
            "snr_filter_enabled": False,
            "snr1_window_length": args.win_len,
            "rf_window_s": [args.stime, args.etime],
            "epsilon_definition": EPSILON_DEFINITION,
            "F_definition": F_DEFINITION,
            "distance_tolerance": args.distance_tolerance,
        }
    )
    if args.manifest:
        groups = read_zne_groups(args.manifest.resolve())
    else:
        groups = [
            g
            for station in (args.stations or DEFAULT_STATIONS)
            for g in read_zne_groups(args.data_dir.resolve() / f"waveform4rf_{station}.dat", station=station)
        ]
    if args.stations:
        missing = set(args.stations) - {g["station"] for g in groups}
        if missing:
            raise SystemExit(f"stations absent from manifest: {sorted(missing)}")
    if args.events:
        missing = set(args.events) - {g["event_id"] for g in groups}
        if missing:
            raise SystemExit(f"events absent from manifest: {sorted(missing)}")
        groups = [g for g in groups if g["event_id"] in args.events]
    if not groups:
        raise SystemExit("no manifest groups selected")
    stations = args.stations or sorted({g["station"] for g in groups})
    for station in stations:
        selected = [g for g in groups if g["station"] == station]
        if args.limit_events:
            selected = selected[: args.limit_events]
        print(json.dumps(process_manifest_station(station, selected, args, output_dir)), flush=True)


if __name__ == "__main__":
    main()
