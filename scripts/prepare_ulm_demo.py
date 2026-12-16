#!/usr/bin/env python3
"""Download and preprocess a compact public CN.ULM teleseismic demo dataset for GUI4RFqc.

Fetches ~30–36 public teleseismic events (2023–2024, Mw >= 5.6, 30–90 deg) recorded at
Canadian National Seismograph Network station CN.ULM (Lac du Bonnet, Manitoba, Canada)
from EarthScope/IRIS FDSN, removes instrument response to velocity, resamples onto an
origin-aligned 20 Hz Z/N/E SAC grid, and computes unnormalized RF0.5 and RF1.0 products.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from math import floor
from pathlib import Path
import sys
import time

import numpy as np
from obspy import Stream, UTCDateTime
from obspy.clients.fdsn import Client
from obspy.clients.fdsn.header import FDSNNoDataException
from obspy.core import AttribDict
from obspy.geodetics.base import gps2dist_azimuth, kilometers2degrees
from obspy.taup import TauPyModel

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gui4rfqc.pipeline.run_rf_batch import main as run_rf_batch_main
from gui4rfqc.pipeline.waveform_timing import resample_common_grid, sac_origin_headers

NETWORK = "CN"
STATION = "ULM"
ULM_LAT = 50.2503
ULM_LON = -95.8750
SAMPLE_RATE = 20.0
TRACE_LENGTH_S = 1000.0
DEG2KM = 111.2
SAC_NULL = -12345.0


def connect_waveform_client() -> Client:
    last_error = None
    for provider in ("EARTHSCOPE", "IRIS"):
        try:
            client = Client(provider, timeout=45)
            if {"dataselect", "station"} <= set(client.services):
                return client
        except Exception as exc:  # noqa: BLE001
            last_error = exc
    raise RuntimeError(f"Unable to connect to EarthScope/IRIS waveform FDSN: {last_error}")


def connect_event_client() -> Client:
    last_error = None
    for provider in ("USGS", "IRIS", "ISC"):
        try:
            client = Client(provider, timeout=45)
            if "event" in client.services:
                return client
        except Exception as exc:  # noqa: BLE001
            last_error = exc
    raise RuntimeError(f"Unable to connect to USGS/IRIS event FDSN: {last_error}")


def event_code(origin: UTCDateTime, index: int) -> str:
    return f"ULM{origin.strftime('%Y%m%d%H%M%S')}"


def sac_header(station: dict, event: dict, origin: UTCDateTime, length: float) -> AttribDict:
    stla, stlo = station["latitude"], station["longitude"]
    distance_m, azimuth, back_azimuth = gps2dist_azimuth(
        float(event["latitude"]),
        float(event["longitude"]),
        stla,
        stlo,
    )
    return AttribDict(
        {
            "b": 0.0,
            "e": length,
            "evla": float(event["latitude"]),
            "evlo": float(event["longitude"]),
            "evdp": float(event["depth_km"]),
            "stla": float(stla),
            "stlo": float(stlo),
            "stel": float(station.get("elevation", SAC_NULL)),
            "lcalda": True,
            "mag": float(event["mw"]),
            "gcarc": float(kilometers2degrees(distance_m / 1000.0)),
            "az": float(azimuth),
            "baz": float(back_azimuth),
            **sac_origin_headers(origin),
        }
    )


def select_balanced_events(catalog, target_total: int = 34) -> list[dict]:
    """Select events so at least 1-2 (year, BAZ, p) groups have >= 8 traces plus secondary bins."""
    taup = TauPyModel(model="iasp91")
    by_bin: dict[tuple[int, int, int], list[dict]] = defaultdict(list)
    seen_ids = set()
    for ev in catalog:
        origin_obj = ev.preferred_origin() or (ev.origins[0] if ev.origins else None)
        mag_obj = ev.preferred_magnitude() or (ev.magnitudes[0] if ev.magnitudes else None)
        if origin_obj is None or mag_obj is None or origin_obj.depth is None:
            continue
        origin = UTCDateTime(origin_obj.time)
        eid = event_code(origin, len(seen_ids))
        if eid in seen_ids:
            continue
        depth_km = float(origin_obj.depth) / 1000.0
        if not (0.0 <= depth_km <= 700.0):
            continue
        dist_m, _, baz = gps2dist_azimuth(float(origin_obj.latitude), float(origin_obj.longitude), ULM_LAT, ULM_LON)
        dist_deg = kilometers2degrees(dist_m / 1000.0)
        if not (30.2 <= dist_deg <= 89.8):
            continue
        arrivals = taup.get_travel_times(source_depth_in_km=depth_km, distance_in_degree=dist_deg, phase_list=["P"])
        if not arrivals:
            continue
        p_s_per_km = float(arrivals[0].ray_param_sec_degree) / DEG2KM
        year = origin.year
        baz_bin = floor((baz % 360.0) / 45.0)
        p_bin = floor(p_s_per_km / 0.01)
        seen_ids.add(eid)
        by_bin[(year, baz_bin, p_bin)].append(
            {
                "event": eid,
                "time_utc": str(origin),
                "origin": origin,
                "latitude": float(origin_obj.latitude),
                "longitude": float(origin_obj.longitude),
                "depth_km": depth_km,
                "mw": float(mag_obj.mag),
                "distance_deg": dist_deg,
                "baz": baz,
                "p_s_per_km": p_s_per_km,
                "bin": (year, baz_bin, p_bin),
            }
        )

    ranked_bins = sorted(by_bin.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    selected: list[dict] = []
    # Pick top 2 dense bins (up to 12 events each, mixing strong and moderate Mw for QC demos)
    for _, items in ranked_bins[:2]:
        ordered = sorted(items, key=lambda r: -r["mw"])
        take = ordered[:8] + ordered[-4:] if len(ordered) > 12 else ordered
        # Deduplicate while preserving order
        unique = list({item["event"]: item for item in take}.values())
        selected.extend(unique[:12])
    # Pick 2-3 secondary bins (4-6 events each) to populate multiple Year/BAZ/p choices
    for _, items in ranked_bins[2:6]:
        if len(selected) >= target_total:
            break
        if len(items) < 3:
            continue
        ordered = sorted(items, key=lambda r: -r["mw"])
        selected.extend(ordered[: min(5, target_total - len(selected))])

    selected.sort(key=lambda r: r["origin"])
    return selected[:target_total]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=REPO_ROOT / "example_data")
    parser.add_argument("--start", default="2023-01-01T00:00:00")
    parser.add_argument("--end", default="2024-12-31T23:59:59")
    parser.add_argument("--min-magnitude", type=float, default=5.6)
    parser.add_argument("--channel-priority", default="HH?,BH?", help="Comma-separated channel patterns to try in order")
    parser.add_argument("--target-events", type=int, default=32)
    args = parser.parse_args(argv)

    out_root = args.output_root.expanduser().resolve()
    data_dir = out_root / "data"
    waveform_root = out_root / "waveform_rf"
    data_dir.mkdir(parents=True, exist_ok=True)
    waveform_root.mkdir(parents=True, exist_ok=True)

    event_client = connect_event_client()
    client = connect_waveform_client()
    print(f"Querying public teleseismic catalog around {NETWORK}.{STATION} ({args.start} to {args.end})...", flush=True)
    catalog = event_client.get_events(
        starttime=UTCDateTime(args.start),
        endtime=UTCDateTime(args.end),
        latitude=ULM_LAT,
        longitude=ULM_LON,
        minradius=30.0,
        maxradius=90.0,
        minmagnitude=args.min_magnitude,
    )
    print(f"Found {len(catalog)} candidate events.", flush=True)
    candidates = select_balanced_events(catalog, target_total=args.target_events)
    print(f"Selected {len(candidates)} balanced candidate events across bins.", flush=True)

    manifest_lines: list[str] = []
    catalog_rows: list[dict] = []
    ok_count = 0

    print(f"Fetching station response inventory for {NETWORK}.{STATION}...", flush=True)
    station_inv = client.get_stations(
        network=NETWORK,
        station=STATION,
        location="*",
        channel=args.channel_priority,
        starttime=UTCDateTime(args.start),
        endtime=UTCDateTime(args.end),
        level="response",
    )

    channel_patterns = [c.strip() for c in args.channel_priority.split(",") if c.strip()]
    for idx, ev in enumerate(candidates, 1):
        origin = ev["origin"]
        eid = ev["event"]
        ev_dir = waveform_root / eid
        existing = sorted(ev_dir.glob(f"{eid}.{NETWORK}.{STATION}.*.*H?.sac")) if ev_dir.is_dir() else []
        if len(existing) == 3:
            by_comp = {p.name.split(".")[-2][-1]: p for p in existing}
            if set(by_comp) == set("ZNE"):
                for comp in "ZNE":
                    manifest_lines.append(by_comp[comp].relative_to(waveform_root).as_posix())
                catalog_rows.append(
                    {
                        "event": eid,
                        "time_utc": ev["time_utc"],
                        "latitude": ev["latitude"],
                        "longitude": ev["longitude"],
                        "depth_km": ev["depth_km"],
                        "mw": ev["mw"],
                        "distance_deg": round(ev["distance_deg"], 4),
                        "baz": round(ev["baz"], 4),
                    }
                )
                ok_count += 1
                print(f"[{idx}/{len(candidates)}] skip existing {eid}", flush=True)
                continue

        st = None
        inv = station_inv
        last_exc = None
        for ch_pat in channel_patterns:
            try:
                st = client.get_waveforms(
                    network=NETWORK,
                    station=STATION,
                    location="*",
                    channel=ch_pat,
                    starttime=origin,
                    endtime=origin + TRACE_LENGTH_S,
                    attach_response=False,
                )
                break
            except FDSNNoDataException as exc:
                last_exc = exc
                continue
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                time.sleep(1.0)
                break
        if st is None or inv is None:
            if isinstance(last_exc, FDSNNoDataException):
                print(f"[{idx}/{len(candidates)}] no data for {eid}", flush=True)
            else:
                print(f"[{idx}/{len(candidates)}] download error for {eid}: {last_exc}", flush=True)
            continue

        # Pick one complete 3-component location (prefer empty/"--" or first sorted)
        locations = sorted({(tr.stats.location or "") for tr in st})
        chosen = None
        chosen_loc = ""
        for loc in locations:
            sub = Stream([tr for tr in st if (tr.stats.location or "") == loc])
            comps = [tr.stats.channel[-1] for tr in sub]
            if len(sub) == 3 and set(comps) in ({"Z", "N", "E"}, {"Z", "1", "2"}):
                chosen = sub
                chosen_loc = loc
                break
        if chosen is None:
            print(f"[{idx}/{len(candidates)}] incomplete 3-component group for {eid}", flush=True)
            continue

        try:
            coords = inv.get_coordinates(chosen[0].id, datetime=chosen[0].stats.starttime)
            chosen.detrend("demean")
            chosen.detrend("linear")
            chosen.taper(max_percentage=0.01, type="cosine")
            chosen.remove_response(
                inventory=inv,
                output="VEL",
                pre_filt=(0.005, 0.01, 8.0, 9.5),
                water_level=60.0,
            )
            resample_common_grid(chosen, SAMPLE_RATE, origin)
            if {tr.stats.channel[-1] for tr in chosen} & {"1", "2"}:
                chosen.rotate("->ZNE", inventory=inv)
            if {tr.stats.channel[-1] for tr in chosen} != {"Z", "N", "E"}:
                raise ValueError("cannot represent as Z/N/E")
            station_info = {
                "latitude": float(coords["latitude"]),
                "longitude": float(coords["longitude"]),
                "elevation": float(coords["elevation"]),
            }
            header = sac_header(station_info, ev, origin, TRACE_LENGTH_S)
            loc_tag = chosen_loc or "--"
            ev_dir.mkdir(parents=True, exist_ok=True)
            written = {}
            for tr in chosen:
                comp = tr.stats.channel[-1]
                tr.stats.sac = header.copy()
                tr.data = np.asarray(tr.data, dtype=np.float32)
                sac_path = ev_dir / f"{eid}.{NETWORK}.{STATION}.{loc_tag}.{tr.stats.channel}.sac"
                tr.write(str(sac_path), format="SAC")
                written[comp] = sac_path
            for comp in "ZNE":
                manifest_lines.append(written[comp].relative_to(waveform_root).as_posix())
            catalog_rows.append(
                {
                    "event": eid,
                    "time_utc": ev["time_utc"],
                    "latitude": ev["latitude"],
                    "longitude": ev["longitude"],
                    "depth_km": ev["depth_km"],
                    "mw": ev["mw"],
                    "distance_deg": round(ev["distance_deg"], 4),
                    "baz": round(ev["baz"], 4),
                }
            )
            ok_count += 1
            print(
                f"[{idx}/{len(candidates)}] ok {eid} Mw={ev['mw']:.1f} dist={ev['distance_deg']:.1f}° "
                f"baz={ev['baz']:.1f}° bin={ev['bin']}",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[{idx}/{len(candidates)}] preprocess error for {eid}: {exc}", flush=True)

    if ok_count < 6:
        raise SystemExit(f"Only {ok_count} valid events prepared; need at least 6.")

    manifest_path = data_dir / f"waveform4rf_{STATION}.dat"
    manifest_path.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
    catalog_path = data_dir / "catalog_ulm_demo.csv"
    with catalog_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(catalog_rows[0]))
        writer.writeheader()
        writer.writerows(catalog_rows)

    print(f"Prepared {ok_count} Z/N/E SAC groups. Computing RF0.5 and RF1.0...", flush=True)
    run_rf_batch_main(
        [
            "--manifest",
            str(manifest_path),
            "--waveform-root",
            str(waveform_root),
            "--canonical",
            str(catalog_path),
            "--output-root",
            str(out_root),
            "--gauss",
            "0.5",
            "1.0",
            "--workers",
            "2",
            "--progress-every",
            "10",
        ]
    )
    print(f"Done! Demo dataset ready under {out_root}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
