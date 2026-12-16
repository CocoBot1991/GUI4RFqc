#!/usr/bin/env python3
"""Normalize accepted HDF5 receiver-function exports without modifying source files.

Implements ``R_positive_peak_P_window_v2``: the signed radial maximum ``max(R)`` in the
closed onset-relative window [-0.5, +1.5] s provides one positive divisor shared across
each Z/R/T triplet. Supports both single-version H5 files (via ``--input``/``--output``
or ``--directory`` with ``accept_rf005.h5``/``accept_rf010.h5``) and combined multi-version
H5 exports written directly by the GUI ``Export accepted H5…`` command.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import shutil

import h5py
import numpy as np
from obspy import UTCDateTime

ALGORITHM = "R_positive_peak_P_window_v2"
PEAK_DEFINITION = "signed max(R) in the closed onset-relative window"
WINDOW_START_S = -0.5
WINDOW_END_S = 1.5
MINIMUM_FACTOR = 1e-12


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(4 * 1024 ** 2), b""):
            h.update(block)
    return h.hexdigest()


def _version_prefix(dataset_name: str) -> str:
    first = dataset_name.lstrip("/").split("/", 1)[0]
    return first if first.startswith("RF") else ""


def records(f: h5py.File) -> dict[tuple, dict[str, str]]:
    groups: dict[tuple, dict[str, str]] = defaultdict(dict)

    def visit(name, obj):
        if isinstance(obj, h5py.Dataset):
            a = obj.attrs
            version = _version_prefix(name)
            key = (
                version,
                str(a["network"]),
                str(a["station"]),
                str(a["location"]),
                str(a["event_id"]),
                str(a["channel"])[:-1],
            )
            comp = str(a["channel"])[-1]
            if comp in groups[key]:
                raise ValueError(f"duplicate component: {key} {comp}")
            groups[key][comp] = name

    f.visititems(visit)
    for key, components in groups.items():
        if set(components) != set("ZRT"):
            raise ValueError(f"incomplete triplet: {key}")
    return groups


def time_axis(ds: h5py.Dataset) -> np.ndarray:
    a = ds.attrs
    dt = float(a["delta"])
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError(f"invalid delta: {ds.name}")
    return float(UTCDateTime(a["starttime"]) - UTCDateTime(a["onset"])) + np.arange(len(ds)) * dt


def peak(ds: h5py.Dataset, window_start=WINDOW_START_S, window_end=WINDOW_END_S, minimum=MINIMUM_FACTOR):
    t, y = time_axis(ds), ds[:]
    if not len(t) or t[0] > window_start + 1e-8 or t[-1] < window_end - 1e-8:
        raise ValueError(f"incomplete normalization window: {ds.name}")
    indices = np.flatnonzero((t >= window_start - 1e-8) & (t <= window_end + 1e-8))
    if not len(indices) or not np.all(np.isfinite(y)):
        raise ValueError(f"empty window or nonfinite samples: {ds.name}")
    i = indices[np.argmax(y[indices])]
    factor = float(y[i])
    if factor <= 0:
        raise ValueError(f"no positive R peak in normalization window: {ds.name}: {factor}")
    threshold = max(minimum, np.finfo(float).eps * float(np.max(np.abs(y))))
    if factor <= threshold:
        raise ValueError(f"anomalously small positive R divisor: {ds.name}: {factor}")
    return factor, float(t[i]), len(indices)


def validate_parameters(window_start, window_end, minimum):
    if not np.isfinite([window_start, window_end]).all() or window_start >= window_end:
        raise ValueError("window-start and window-end must be finite and increasing")
    if not np.isfinite(minimum) or minimum < 0:
        raise ValueError("minimum-factor must be finite and nonnegative")


def validate_exclusions(identities):
    if not isinstance(identities, (list, tuple, set, frozenset)):
        raise ValueError("exclusions must be a collection of identities")
    normalized = []
    for identity in identities:
        if not isinstance(identity, (list, tuple)) or len(identity) not in (5, 6) or not all(
            isinstance(field, str) for field in identity
        ):
            raise ValueError("each exclusion must contain 5 fields (net,sta,loc,event,band) or 6 with version")
        normalized.append(tuple(identity))
    keys = set(normalized)
    if len(keys) != len(normalized):
        raise ValueError("duplicate exclusion identity")
    return keys


def normalize(
    source: Path,
    output: Path,
    window_start=WINDOW_START_S,
    window_end=WINDOW_END_S,
    minimum=MINIMUM_FACTOR,
    *,
    exclude_identities=(),
):
    source = Path(source)
    output = Path(output)
    validate_parameters(window_start, window_end, minimum)
    excluded = validate_exclusions(exclude_identities)
    if output.exists():
        raise FileExistsError(f"Output exists; inspect before reuse: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    fingerprint = sha256(source)
    temporary = output.with_suffix(".h5.tmp")
    if temporary.exists():
        raise FileExistsError(temporary)
    rows = []
    shutil.copyfile(source, temporary)
    try:
        with h5py.File(source, "r") as src, h5py.File(temporary, "r+") as dst:
            if src.attrs.get("normalization") != "none":
                raise ValueError("expected unnormalized input")
            source_records = records(src)
            matched_excluded = set()
            for ex in excluded:
                matches = [k for k in source_records if (k == ex if len(ex) == 6 else k[1:] == ex)]
                if not matches:
                    raise ValueError(f"exclusion identity absent from source: {ex}")
                matched_excluded.update(matches)
            selected = {key: paths for key, paths in source_records.items() if key not in matched_excluded}
            if not selected:
                raise ValueError("no Z/R/T records selected for normalization")
            for key in sorted(matched_excluded):
                for path in source_records[key].values():
                    event_path = path.rpartition("/")[0]
                    del dst[path]
                    if not len(dst[event_path]):
                        station_path = event_path.rpartition("/")[0]
                        del dst[event_path]
                        if not len(dst[station_path]):
                            del dst[station_path]
            for key, paths in sorted(selected.items()):
                radial = src[paths["R"]]
                factor, peak_time, samples = peak(radial, window_start, window_end, minimum)
                reference_time = time_axis(radial)
                for comp, path in paths.items():
                    original, target = src[path], dst[path]
                    if not np.array_equal(time_axis(original), reference_time):
                        raise ValueError(f"component time mismatch: {key}")
                    values = original[:]
                    if not np.all(np.isfinite(values)):
                        raise ValueError(f"nonfinite {key} {comp}")
                    target[:] = values / factor
                    target.attrs.update(
                        rf_normalization=ALGORITHM,
                        normalization=ALGORITHM,
                        normalization_factor=factor,
                        normalization_peak_time_s=peak_time,
                        normalization_peak_definition=PEAK_DEFINITION,
                        normalization_start_s=window_start,
                        normalization_end_s=window_end,
                        normalization_reference=paths["R"],
                        normalization_source_sha256=fingerprint,
                        diagnostic_amplitude_basis="original unnormalized RF; epsilon/F/SNR unchanged",
                    )
                    payload = json.loads(target.attrs.get("_json", "{}"))
                    payload.setdefault("processing", []).append(
                        f"{ALGORITHM}: Z/R/T divided by signed max(R)={factor:.17g} "
                        f"in [{window_start:g}, {window_end:+g}] s"
                    )
                    target.attrs["_json"] = json.dumps(payload)
                rows.append(
                    dict(
                        zip(("version", "network", "station", "location", "event_id", "band"), key),
                        factor=factor,
                        peak_time_s=peak_time,
                        window_samples=samples,
                        radial_path=paths["R"],
                    )
                )
            metadata = dict(
                normalization=ALGORITHM,
                normalization_source_sha256=fingerprint,
                normalization_source_path=str(source.resolve()),
                normalization_start_s=window_start,
                normalization_end_s=window_end,
                normalization_minimum_factor=minimum,
                normalization_peak_definition=PEAK_DEFINITION,
                normalization_diagnostic_basis="original unnormalized RF",
                accepted_records=len(rows),
                normalization_records=len(rows),
                normalization_source_records=len(source_records),
                normalization_excluded_records=len(matched_excluded),
                normalization_excluded_identities=json.dumps(sorted(matched_excluded)),
            )
            dst.attrs.update(metadata)
            for name in dst:
                if isinstance(dst[name], h5py.Group):
                    dst[name].attrs.update(metadata)
        # Independent readback of every array, identity, time axis, and preserved attribute.
        max_error = 0.0
        with h5py.File(source, "r") as src, h5py.File(temporary, "r") as dst:
            assert records(src) == source_records
            assert selected == records(dst)
            for row in rows:
                key = tuple(row[k] for k in ("version", "network", "station", "location", "event_id", "band"))
                for path in selected[key].values():
                    a, b = src[path], dst[path]
                    np.testing.assert_array_equal(b[:], a[:] / row["factor"])
                    np.testing.assert_array_equal(time_axis(a), time_axis(b))
                    for attr in a.attrs:
                        if attr not in ("_json", "rf_normalization", "normalization"):
                            np.testing.assert_equal(a.attrs[attr], b.attrs[attr])
                p_val, _, _ = peak(dst[row["radial_path"]], window_start, window_end, 0.0)
                max_error = max(max_error, abs(p_val - 1.0))
                assert abs(p_val - 1.0) < 1e-12
        assert sha256(source) == fingerprint, "source changed"
        temporary.replace(output)
    except BaseException:
        if temporary.exists():
            temporary.unlink()
        raise
    manifest = output.with_suffix(".manifest.csv")
    with manifest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    audit = dict(
        algorithm=ALGORITHM,
        source=str(source.resolve()),
        output=str(output.resolve()),
        source_sha256_before=fingerprint,
        source_sha256_after=sha256(source),
        output_sha256=sha256(output),
        window_s=[window_start, window_end],
        peak_definition=PEAK_DEFINITION,
        minimum_factor=minimum,
        records=len(rows),
        traces=len(rows) * 3,
        events=len({r["event_id"] for r in rows}),
        source_records=len(source_records),
        excluded_records=len(matched_excluded),
        excluded_identities=sorted(matched_excluded),
        stations=dict(Counter(r["network"] + "." + r["station"] for r in rows)),
        identities_sha256=hashlib.sha256(json.dumps(sorted(selected)).encode()).hexdigest(),
        all_arrays_exact_division=True,
        all_source_scientific_attributes_preserved=True,
        all_time_axes_equal=True,
        radial_peak_max_error=max_error,
        factor_min=min(r["factor"] for r in rows),
        factor_max=max(r["factor"] for r in rows),
        manifest=str(manifest.resolve()),
    )
    output.with_suffix(".validation.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit), flush=True)
    return {k[1:] for k in selected}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="single unnormalized accepted H5 file")
    parser.add_argument("--output", type=Path, help="output normalized H5 file (with --input)")
    parser.add_argument(
        "--directory",
        type=Path,
        help="directory containing accept_rf005.h5 and accept_rf010.h5",
    )
    parser.add_argument("--window-start", type=float, default=WINDOW_START_S)
    parser.add_argument("--window-end", type=float, default=WINDOW_END_S)
    parser.add_argument("--minimum-factor", type=float, default=MINIMUM_FACTOR)
    parser.add_argument(
        "--exclude-identities",
        type=json.loads,
        default=[],
        metavar="JSON",
        help="JSON array of [network, station, location, event_id, band] identities to exclude",
    )
    args = parser.parse_args(argv)
    try:
        validate_parameters(args.window_start, args.window_end, args.minimum_factor)
        validate_exclusions(args.exclude_identities)
    except ValueError as exc:
        parser.error(str(exc))
    if args.input is not None:
        if args.output is None:
            parser.error("--output is required when using --input")
        normalize(
            args.input,
            args.output,
            args.window_start,
            args.window_end,
            args.minimum_factor,
            exclude_identities=args.exclude_identities,
        )
        return
    if args.directory is None:
        parser.error("provide either --input/--output or --directory")
    selections = [
        normalize(
            args.directory / f"accept_rf{code}.h5",
            args.directory / f"accept_rf_norm_{code}.h5",
            args.window_start,
            args.window_end,
            args.minimum_factor,
            exclude_identities=args.exclude_identities,
        )
        for code in ("005", "010")
    ]
    assert selections[0] == selections[1], "Gaussian selections differ"


if __name__ == "__main__":
    main()
