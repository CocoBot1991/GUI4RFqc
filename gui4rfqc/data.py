"""Read station HDF5/CSV pairs without modifying the RF products."""

import csv
from dataclasses import dataclass, field
from datetime import datetime
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from .core import DEFAULT_PARAMS

VERSIONS = ("RF0.5", "RF1.0")
METADATA_FIELDS = ("mag", "baz", "p_s_per_km", "SNR1", "SNR2", "epsilon", "F", "iterations_R")
_ATTR_FIELDS = {
    "mag": "event_magnitude",
    "baz": "back_azimuth",
    "p_s_per_km": "p_s_per_km",
    "SNR1": "radial_snr1",
    "SNR2": "radial_snr2",
    "epsilon": "epsilon",
    "F": "F",
    "iterations_R": "iterations",
}
_NUMERIC_WINDOW_TOLERANCE = 1e-6


def _version_dirs(root):
    root = Path(root).expanduser().resolve()
    if root.name in VERSIONS and root.is_dir():
        return {root.name: root}
    return {version: root / version for version in VERSIONS if (root / version).is_dir()}


def discover(root):
    """Return the RF versions and their station tables."""
    return {
        version: tuple(path.name[5:-4] for path in sorted(folder.glob("info.*.csv")))
        for version, folder in _version_dirs(root).items()
    }


def _text(value):
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def _location(value):
    return "" if value in ("", "--") else _text(value)


def _number(value):
    try:
        number = float(value)
    except (ValueError, TypeError):
        return np.nan
    return number if np.isfinite(number) else np.nan


def _timestamp(value):
    return datetime.fromisoformat(_text(value).replace("Z", "+00:00"))


def _source_signature(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_ino


def _digest_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _axis(attrs, size, label):
    try:
        start = (_timestamp(attrs["starttime"]) - _timestamp(attrs["onset"])).total_seconds()
        if "delta" in attrs:
            delta = float(attrs["delta"])
        else:
            delta = 1.0 / float(attrs["sampling_rate"])
        if "sampling_rate" in attrs and not np.isclose(delta * float(attrs["sampling_rate"]), 1):
            raise ValueError("delta and sampling_rate disagree")
        if int(attrs.get("npts", size)) != size or size < 2 or not np.isfinite(delta) or delta <= 0:
            raise ValueError("invalid npts or sampling interval")
        lo, hi = DEFAULT_PARAMS["rf_window"]
        stop = start + (size - 1) * delta
        tolerance = delta / 2 + _NUMERIC_WINDOW_TOLERANCE
        if not (abs(start - lo) <= tolerance and abs(stop - hi) <= tolerance):
            raise ValueError(f"recorded range [{start}, {stop}] differs from [{lo}, {hi}] s")
    except (KeyError, ValueError, TypeError, ZeroDivisionError, OverflowError) as exc:
        raise ValueError(f"{label}: invalid relative time axis ({exc})") from exc
    return start, delta


@dataclass
class Component:
    source: Path
    h5_path: str
    attrs: dict
    start: float
    delta: float
    size: int
    signature: tuple
    _data: np.ndarray | None = field(default=None, repr=False)

    @property
    def times(self):
        return self.start + np.arange(self.size) * self.delta

    @property
    def data(self):
        if self._data is not None:
            return self._data
        self.check_source()
        with h5py.File(self.source, "r") as handle:
            data = handle[self.h5_path][:]
        data.setflags(write=False)
        return data

    def check_source(self):
        if self.signature != _source_signature(self.source):
            raise ValueError(f"RF file changed after loading: {self.source}")


@dataclass
class Record:
    id: str
    version: str
    network: str
    station: str
    location: str
    event_id: str
    band: str
    metadata: dict
    components: dict[str, Component]


@dataclass
class Dataset:
    root: Path
    records: dict[str, Record]
    fingerprint: str
    sources: list[dict]
    catalog: dict[str, tuple[str, ...]]
    failures: list[dict] = field(default_factory=list)
    signatures: dict[Path, tuple] = field(default_factory=dict)

    def check_sources(self):
        for path, signature in self.signatures.items():
            if _source_signature(path) != signature:
                raise ValueError(f"RF input changed after loading: {path}")


def _require_match(label, csv_value, h5_value, *, numerical=False):
    if csv_value is None or csv_value == "" or h5_value is None or h5_value == "":
        return
    if numerical:
        equal = np.isclose(_number(csv_value), _number(h5_value), rtol=1e-9, atol=1e-12, equal_nan=True)
    else:
        equal = _text(csv_value) == _text(h5_value)
    if not equal:
        raise ValueError(f"{label}: CSV/HDF5 mismatch ({csv_value!r} versus {h5_value!r})")


def _verify_provenance(version, row, attrs, root_attrs, label):
    for key, counterpart in (("schema_version", "rf_schema_version"), ("provenance_id", "rf_provenance_id")):
        numeric = key == "schema_version"
        root_value, trace_value = root_attrs.get(counterpart), attrs.get(counterpart)
        _require_match(f"{label}: {key}", row.get(key), root_value, numerical=numeric)
        _require_match(f"{label}: {key}", row.get(key), trace_value, numerical=numeric)
        _require_match(f"{label}: {key}", root_value, trace_value, numerical=numeric)
    gauss = float(version[2:])
    _require_match(f"{label}: CSV Gaussian", gauss, row.get("gauss"), numerical=True)
    _require_match(f"{label}: HDF5 Gaussian", gauss, attrs.get("rf_gauss"), numerical=True)


def _load_station(version, station, csv_path, h5_path, signature, failures):
    with csv_path.open(newline="", encoding="utf-8-sig") as infile:
        rows = []
        fields = ("ID", "network", "station", "location", "band", "status", "reason", "time")
        for row in csv.DictReader(infile):
            if row.get("status") == "ok":
                rows.append(row)
            else:
                failures.append({"version": version, **{key: row.get(key, "") for key in fields}})
    candidates = {}
    for row in rows:
        key = (row["network"], row["station"], _location(row["location"]), row["ID"], row["band"])
        if key in candidates:
            raise ValueError(f"{csv_path}: duplicate successful RF identity {key}")
        candidates[key] = row

    matched = {}
    with h5py.File(h5_path, "r") as handle:
        root_attrs = dict(handle.attrs)
        file_normalization = root_attrs.get("normalization", "")

        def visit(path, node):
            if not isinstance(node, h5py.Dataset) or not path.startswith("waveforms/"):
                return
            attrs = dict(node.attrs)
            channel = _text(attrs.get("channel", ""))
            if channel[-1:] not in ("Z", "R", "T"):
                raise ValueError(f"{h5_path}: unexpected component at {path}: {channel!r}")
            key = (
                _text(attrs.get("network", "")),
                _text(attrs.get("station", "")),
                _location(attrs.get("location", "")),
                _text(attrs.get("event_id", "")),
                channel[:-1],
            )
            if key not in candidates:
                raise ValueError(f"{h5_path}: HDF5 trace has no matching successful CSV row at {path}: {key}")
            normalization = _text(attrs.get("rf_normalization", file_normalization or candidates[key].get("normalization", "")))
            if normalization != "none" or candidates[key].get("normalization", "none") not in ("", "none"):
                raise ValueError(f"{h5_path}: QC requires raw, unnormalized RFs at {path}")
            if node.ndim != 1:
                raise ValueError(f"{h5_path}: expected a one-dimensional RF at {path}")
            label = f"{h5_path}:{path}"
            _verify_provenance(version, candidates[key], attrs, root_attrs, label)
            if channel[-1] == "R":
                for field in ("SNR1", "SNR2", "epsilon", "F", "iterations_R", "p_s_per_km"):
                    _require_match(
                        f"{label}: {field}",
                        candidates[key].get(field),
                        attrs.get(_ATTR_FIELDS[field]),
                        numerical=True,
                    )
            start, delta = _axis(attrs, len(node), label)
            components = matched.setdefault(key, {})
            component = channel[-1]
            if component in components:
                raise ValueError(f"{h5_path}: duplicate {component} trace for {key}")
            values = node[:] if component == "R" else None
            if values is not None:
                values.setflags(write=False)
            components[component] = Component(h5_path, node.name, attrs, start, delta, len(node), signature, values)

        if rows or "waveforms" in handle:
            handle.visititems(visit)

    for key, row in candidates.items():
        components = matched.get(key, {})
        if set(components) != set("ZRT"):
            raise ValueError(f"{h5_path}: incomplete Z/R/T for {key}: {sorted(components)}")
        radial = components["R"]
        for trace in components.values():
            if (
                trace.size != radial.size
                or abs(trace.start - radial.start) > _NUMERIC_WINDOW_TOLERANCE
                or not np.isclose(trace.delta, radial.delta, rtol=1e-7, atol=1e-10)
            ):
                raise ValueError(f"{h5_path}: inconsistent Z/R/T time grids for {key}")
        network, row_station, location, event_id, band = key
        if row_station != station:
            raise ValueError(f"{csv_path}: unexpected station {row_station!r}")
        metadata = dict(row)
        attrs = radial.attrs
        for name in METADATA_FIELDS:
            value = row.get(name, "") or attrs.get(_ATTR_FIELDS[name])
            if name == "SNR1" and (value is None or value == ""):
                value = row.get("SNR") or attrs.get("radial_snr")
            metadata[name] = _number(value)
        metadata["time"] = row.get("canonical_time") or row.get("time") or _text(attrs.get("event_time", ""))
        identity = json.dumps((version, *key), ensure_ascii=False, separators=(",", ":"))
        yield Record(identity, version, network, station, location, event_id, band, metadata, components)


def load_dataset(root, versions=None, stations=None):
    """Load successful triples, retaining provenance hashes of their source files."""
    root = Path(root).expanduser().resolve()
    folders = _version_dirs(root)
    catalog = discover(root)
    versions = set(folders) if versions is None else {versions} if isinstance(versions, str) else set(versions)
    stations = {stations} if isinstance(stations, str) else None if stations is None else set(stations)
    if not versions or versions - set(folders):
        raise ValueError(f"No matching RF version directories under {root}: {sorted(versions)}")
    records = {}
    sources = []
    failures = []
    source_signatures = {}
    selected = {}
    for version in sorted(versions):
        folder = folders[version]
        selected[version] = tuple(station for station in catalog[version] if stations is None or station in stations)
        for station in selected[version]:
            paths = folder / f"info.{station}.csv", folder / f"rf.{station}.h5"
            signatures = [_source_signature(path) for path in paths]
            for path, signature in zip(paths, signatures):
                source_signatures[path] = signature
                sources.append(
                    {
                        "version": version,
                        "station": station,
                        "file": path.name,
                        "path": str(path),
                        "size": signature[0],
                        "sha256": _digest_file(path),
                    }
                )
            for record in _load_station(version, station, *paths, signatures[1], failures):
                records[record.id] = record
            if signatures != [_source_signature(path) for path in paths]:
                raise ValueError(f"RF inputs changed while loading {version}/{station}")
    if not sources:
        raise ValueError(f"No matching RF station files under {root}")
    identities = [{key: value for key, value in source.items() if key != "path"} for source in sources]
    fingerprint = hashlib.sha256(json.dumps(identities, sort_keys=True).encode()).hexdigest()
    return Dataset(root, records, fingerprint, sources, selected, failures, source_signatures)
