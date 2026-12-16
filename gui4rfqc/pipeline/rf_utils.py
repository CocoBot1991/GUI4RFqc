#!/usr/bin/env python3
"""Shared helpers for GUI4RFqc receiver-function computation and waveform reading.

Provides the radial SNR formula, three-component Z/N/E manifest parsing, and
guarded SAC path resolution under a specified waveform root directory.
"""

from __future__ import annotations

from pathlib import Path, PurePosixPath

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EXAMPLE_ROOT = REPO_ROOT / "example_data"
WAVEFORM_ROOT = DEFAULT_EXAMPLE_ROOT / "waveform_rf"

INPUT_COMPONENTS = ("Z", "N", "E")
COMPONENTS = ("Z", "R", "T")
FREQMIN = 0.05
FREQMAX = 1.0
SNR_WINDOW = 50.0  # default SNR1 signal window length in seconds
SNR_CUT = 3.0  # legacy reference threshold (dB); pre-deconvolution filtering is disabled


def cal_snr(signal: np.ndarray, noise: np.ndarray) -> float:
    """Return the signal-to-noise ratio in dB as 10 * log10(RMS(signal) / RMS(noise))."""
    if len(signal) == 0 or len(noise) == 0:
        return np.nan
    spow = np.sqrt(np.mean(signal ** 2))
    npow = np.sqrt(np.mean(noise ** 2))
    if not np.isfinite(spow) or not np.isfinite(npow) or npow == 0:
        return np.nan
    return float(10.0 * np.log10(spow / npow))


def resolve_waveform_path(relative: str, root: Path = WAVEFORM_ROOT) -> Path:
    """Resolve a manifest path under ``root``, refusing directory traversal escapes."""
    base = Path(root).expanduser().resolve()
    path = (base / relative).resolve()
    if not path.is_relative_to(base):
        raise ValueError(f"path escapes waveform root: {relative}")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def read_zne_groups(
    path: Path, station: str | None = None, *, allow_numbered: bool = False
) -> list[dict]:
    """Parse a three-line-per-event Z/N/E SAC manifest.

    Each event occupies three consecutive lines holding the Z/N/E SAC paths
    relative to the waveform root directory, named as
    ``<event_id>/<event_id>.<network>.<station>.<location>.<channel>.sac``.
    """
    lines = [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines()]
    lines = [line for line in lines if line and not line.startswith("#")]
    if len(lines) % 3:
        raise ValueError(f"{path} does not contain complete three-line groups")

    component_sets = [set(INPUT_COMPONENTS)]
    if allow_numbered:
        component_sets.append({"Z", "1", "2"})
    groups: list[dict] = []
    for index in range(0, len(lines), 3):
        values = lines[index : index + 3]
        parsed = []
        for value in values:
            fields = PurePosixPath(value.replace("\\", "/")).name.split(".")
            if len(fields) != 6 or fields[-1].lower() != "sac":
                raise ValueError(f"invalid SAC path in {path}: {value}")
            event_id, network, file_station, location, channel, _ = fields
            parsed.append((event_id, network, file_station, location, channel))
        event_ids = {item[0] for item in parsed}
        networks = {item[1] for item in parsed}
        file_stations = {item[2] for item in parsed}
        locations = {item[3] for item in parsed}
        bands = {item[4][:2] for item in parsed}
        components = {item[4][-1] for item in parsed}
        if (
            len(event_ids) != 1
            or len(networks) != 1
            or (station is not None and file_stations != {station})
            or len(locations) != 1
            or len(bands) != 1
            or components not in component_sets
        ):
            raise ValueError(f"inconsistent three-component group in {path}: {values}")
        groups.append(
            {
                "event_id": next(iter(event_ids)),
                "network": next(iter(networks)),
                "station": next(iter(file_stations)),
                "location": next(iter(locations)),
                "band": next(iter(bands)),
                "paths": {
                    item[4][-1]: value for item, value in zip(parsed, values)
                },
            }
        )
    return groups


read_zrt_groups = read_zne_groups
