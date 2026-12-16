#!/usr/bin/env python3
"""Station-parallel receiver-function computation at multiple Gaussian frequencies.

Example:
    python -m gui4rfqc.pipeline.run_rf_batch --workers 4
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import os
from pathlib import Path
import sys
import time

# Prevent each worker process from spawning an oversubscribed BLAS thread pool.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_var] = "1"

from rf import __version__ as RF_VERSION

if __package__:
    from .deconv_diagnostics import EPSILON_DEFINITION, F_DEFINITION, ITERATION_LIMIT, MINIMUM_ERROR_CHANGE
    from .rf_utils import DEFAULT_EXAMPLE_ROOT, WAVEFORM_ROOT, read_zne_groups, resolve_waveform_path
    from .run_sta_rf import (
        CANONICAL_ORIGIN_TOLERANCE_S,
        DATA_DIR,
        DISTANCE_TOLERANCE,
        RF_SCHEMA_VERSION,
        SNR1_NOISE_WINDOW,
        SNR1_SIGNAL_WINDOW,
        SNR2_NOISE_WINDOW,
        SNR2_SIGNAL_WINDOW,
        SNR_DEFINITION,
        file_sha256,
        load_canonical_origins,
        process_manifest_station,
        provenance_identifier,
    )
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from gui4rfqc.pipeline.deconv_diagnostics import (
        EPSILON_DEFINITION,
        F_DEFINITION,
        ITERATION_LIMIT,
        MINIMUM_ERROR_CHANGE,
    )
    from gui4rfqc.pipeline.rf_utils import (
        DEFAULT_EXAMPLE_ROOT,
        WAVEFORM_ROOT,
        read_zne_groups,
        resolve_waveform_path,
    )
    from gui4rfqc.pipeline.run_sta_rf import (
        CANONICAL_ORIGIN_TOLERANCE_S,
        DATA_DIR,
        DISTANCE_TOLERANCE,
        RF_SCHEMA_VERSION,
        SNR1_NOISE_WINDOW,
        SNR1_SIGNAL_WINDOW,
        SNR2_NOISE_WINDOW,
        SNR2_SIGNAL_WINDOW,
        SNR_DEFINITION,
        file_sha256,
        load_canonical_origins,
        process_manifest_station,
        provenance_identifier,
    )


SOURCE_FILES = ("run_sta_rf.py", "run_rf_batch.py", "rf_utils.py", "deconv_diagnostics.py")


def run_job(
    station,
    groups,
    gauss,
    output_root,
    distance_tolerance=DISTANCE_TOLERANCE,
    canonical_origins=None,
    provenance_id="",
    input_provenance="",
    progress_every=100,
    waveform_root=None,
):
    args = argparse.Namespace(
        gauss=gauss,
        freqmin=0.05,
        freqmax=2 * gauss,
        stime=-5.0,
        etime=85.0,
        win_len=SNR1_SIGNAL_WINDOW[1],
        distance_tolerance=distance_tolerance,
        canonical_origins=canonical_origins or {},
        provenance_id=provenance_id,
        input_provenance=input_provenance,
        progress_every=progress_every,
        waveform_root=waveform_root,
    )
    started = time.monotonic()
    summary = process_manifest_station(station, groups, args, Path(output_root) / f"RF{gauss:.1f}")
    return {"gauss": gauss, **summary, "seconds": round(time.monotonic() - started, 2)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DATA_DIR / "waveform4rf_ULM.dat")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_EXAMPLE_ROOT)
    parser.add_argument("--gauss", type=float, nargs="+", default=[0.5, 1.0])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--stations", nargs="+")
    parser.add_argument("--events", nargs="+")
    parser.add_argument("--limit-events", type=int)
    parser.add_argument(
        "--snr-cut",
        type=float,
        dest="ignored_snr_cut",
        help="deprecated; accepted for compatibility and ignored",
    )
    parser.add_argument(
        "--distance-tolerance",
        type=float,
        default=DISTANCE_TOLERANCE,
        help="expand the 30-90 degree P distance range at both ends",
    )
    parser.add_argument(
        "--waveform-root",
        type=Path,
        default=WAVEFORM_ROOT,
        help="SAC waveform input root directory",
    )
    parser.add_argument("--canonical", type=Path, help="optional canonical event-origin CSV")
    parser.add_argument("--input-provenance", type=Path, help="optional preprocessing provenance report")
    parser.add_argument("--progress-every", type=int, default=100)
    args = parser.parse_args(argv)
    if args.progress_every < 0:
        parser.error("--progress-every must be nonnegative")
    canonical_origins = load_canonical_origins(args.canonical)
    if not math.isfinite(args.distance_tolerance) or not 0 <= args.distance_tolerance < 30:
        parser.error("--distance-tolerance must be finite and in [0, 30)")
    if args.workers < 1 or any(not math.isfinite(g) or g <= 0 for g in args.gauss):
        parser.error("workers and gauss must be positive and finite")
    if any(g * 2 <= 0.05 for g in args.gauss):
        parser.error("2*gauss must exceed freqmin=0.05")
    if args.limit_events is not None and args.limit_events < 1:
        parser.error("--limit-events must be positive")
    if len({f"{g:.1f}" for g in args.gauss}) != len(args.gauss):
        parser.error("gauss values must have distinct one-decimal directory names")
    groups = read_zne_groups(args.manifest.resolve())
    if args.stations and (missing := set(args.stations) - {g["station"] for g in groups}):
        parser.error(f"stations absent from manifest: {sorted(missing)}")
    if args.events and (missing := set(args.events) - {g["event_id"] for g in groups}):
        parser.error(f"events absent from manifest: {sorted(missing)}")
    grouped = defaultdict(list)
    for group in groups:
        if args.stations and group["station"] not in args.stations:
            continue
        if args.events and group["event_id"] not in args.events:
            continue
        grouped[group["station"]].append(group)
    if args.limit_events:
        grouped = {sta: values[: args.limit_events] for sta, values in grouped.items()}
    if not grouped:
        parser.error("no manifest groups selected")
    from obspy import read

    sample = next(iter(grouped.values()))[0]
    sampling_rate = read(
        str(resolve_waveform_path(sample["paths"]["Z"], root=args.waveform_root.resolve())),
        format="SAC",
        headonly=True,
    )[0].stats.sampling_rate
    if max(args.gauss) * 2 >= sampling_rate / 2:
        parser.error(f"freqmax=2*gauss must be below the input Nyquist ({sampling_rate / 2:g} Hz)")
    selected_ids = {g["event_id"] for values in grouped.values() for g in values}
    if args.canonical and (missing := selected_ids - set(canonical_origins)):
        parser.error(f"events absent from canonical: {sorted(missing)}")
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    config = {
        **vars(args),
        "manifest": str(args.manifest.resolve()),
        "output_root": str(output_root),
        "manifest_sha256": file_sha256(args.manifest),
        "schema_version": RF_SCHEMA_VERSION,
        "waveform_root": str(args.waveform_root.resolve()),
        "canonical": str(args.canonical.resolve()) if args.canonical else None,
        "canonical_sha256": file_sha256(args.canonical) if args.canonical else None,
        "canonical_origin_tolerance_s": CANONICAL_ORIGIN_TOLERANCE_S,
        "input_provenance": str(args.input_provenance.resolve()) if args.input_provenance else None,
        "input_provenance_sha256": file_sha256(args.input_provenance) if args.input_provenance else None,
        "source_sha256": {name: file_sha256(Path(__file__).parent / name) for name in SOURCE_FILES},
        "rf_version": RF_VERSION,
        "snr_filter_enabled": False,
        "epsilon_definition": EPSILON_DEFINITION,
        "F_definition": F_DEFINITION,
        "processing": {
            "detrend": "simple",
            "taper_max_percentage": 0.05,
            "filter": "bandpass",
            "freqmin": 0.05,
            "freqmax_rule": "2*gauss",
            "corners": 4,
            "zerophase": True,
            "rf_window_s": [-5, 85],
            "snr_signal_window_s": list(SNR1_SIGNAL_WINDOW),
            "snr_noise_window_s": list(SNR1_NOISE_WINDOW),
            "snr_windows_s": {
                "SNR1": {"signal": list(SNR1_SIGNAL_WINDOW), "noise": list(SNR1_NOISE_WINDOW)},
                "SNR2": {"signal": list(SNR2_SIGNAL_WINDOW), "noise": list(SNR2_NOISE_WINDOW)},
            },
            "deconvolve": "iterative",
            "source_component": "Z",
            "source_window_s": [-5, 85],
            "source_taper_s": 0,
            "mute_shift": True,
            "itmax": ITERATION_LIMIT,
            "minderr": MINIMUM_ERROR_CHANGE,
        },
        "distance_range_deg": [30.0 - args.distance_tolerance, 90.0 + args.distance_tolerance],
        "normalization_window_s": None,
        "normalization": "none",
        "snr_definition": SNR_DEFINITION,
        "stations_groups": {sta: len(values) for sta, values in grouped.items()},
    }
    config["provenance_id"] = provenance_identifier(config)
    (output_root / "rf_batch_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    results = []
    failures = []
    with (output_root / "rf_batch_progress.jsonl").open("w", encoding="utf-8") as log:
        if args.workers == 1:
            for gauss in args.gauss:
                for sta, values in sorted(grouped.items()):
                    try:
                        result = run_job(
                            sta,
                            values,
                            gauss,
                            str(output_root),
                            args.distance_tolerance,
                            canonical_origins,
                            config["provenance_id"],
                            config["input_provenance"],
                            args.progress_every,
                            config["waveform_root"],
                        )
                        results.append(result)
                    except Exception as exc:
                        result = {"gauss": gauss, "station": sta, "fatal_error": f"{type(exc).__name__}: {exc}"}
                        failures.append(result)
                    line = json.dumps(result)
                    print(line, flush=True)
                    log.write(line + "\n")
                    log.flush()
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                jobs = {
                    pool.submit(
                        run_job,
                        sta,
                        values,
                        gauss,
                        str(output_root),
                        args.distance_tolerance,
                        canonical_origins,
                        config["provenance_id"],
                        config["input_provenance"],
                        args.progress_every,
                        config["waveform_root"],
                    ): (sta, gauss)
                    for gauss in args.gauss
                    for sta, values in sorted(grouped.items())
                }
                for future in as_completed(jobs):
                    sta, gauss = jobs[future]
                    try:
                        result = future.result()
                        results.append(result)
                    except Exception as exc:
                        result = {"gauss": gauss, "station": sta, "fatal_error": f"{type(exc).__name__}: {exc}"}
                        failures.append(result)
                    line = json.dumps(result)
                    print(line, flush=True)
                    log.write(line + "\n")
                    log.flush()
    summary = {
        "jobs": results,
        "failures": failures,
        "complete": not failures,
        "schema_version": RF_SCHEMA_VERSION,
        "provenance_id": config["provenance_id"],
    }
    (output_root / "rf_batch_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
