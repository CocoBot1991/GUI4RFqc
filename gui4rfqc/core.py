"""Amplitude, morphology and group statistics for radial receiver functions.

Implements the staged quality-control metrics adapted from Yang, Pavlis, & Wang (2016)
and the SEISPP RobustSNR iterative robust stacking formulation of Pavlis & Vernon (2010).
"""

from dataclasses import dataclass
from math import floor

import numpy as np
import pandas as pd

DEFAULT_PARAMS = {
    "rf_window": [-5.0, 85.0],
    "focus_window": [-2.0, 10.0],
    "type4_window": [-2.0, 5.0],
    "type5_reference_window": [0.0, 5.0],
    "type5_coda_window": [5.0, 10.0],
    "type6_window": [2.0, 10.0],
    "type6_duration_s": 5.0,
    "type6_relative_zero": 1e-12,
    "group_baz_width_deg": 45.0,
    "group_slowness_width_s_per_km": 0.01,
    "minimum_group_size": 3,
    "low_sample_group_maximum": 5,
    "stack_max_iterations": 50,
    "stack_tolerance": 1e-6,
    "stack_weight_floor": 1e-5,
    "rfqi_tiny": 1e-12,
}
EDITABLE_PARAMS = {
    "focus_window",
    "type4_window",
    "type5_reference_window",
    "type5_coda_window",
    "type6_window",
    "type6_duration_s",
    "group_baz_width_deg",
    "group_slowness_width_s_per_km",
}
SCALAR_PARAMS = {"type6_duration_s", "group_baz_width_deg", "group_slowness_width_s_per_km"}
TRACE_FLOATS = (
    "PKA",
    "AKA",
    "type4_peak",
    "type5_reference_peak",
    "type5_coda_peak",
    "type5_diff_raw",
    "type5_diff",
    "type5_growth",
    "type6_longest_s",
    "type6_windows",
)
TRACE_FLAGS = ("type4", "type5", "type6")
GROUP_METRICS = ("SW_raw", "SW", "COR", "RFQI_raw", "RFQI")


def validated_params(values, base=DEFAULT_PARAMS):
    unknown = set(values) - EDITABLE_PARAMS
    if unknown:
        raise ValueError(f"Fixed or unknown QC parameters: {sorted(unknown)}")
    params = {key: list(value) if isinstance(value, list) else value for key, value in base.items()}
    for key, value in values.items():
        params[key] = float(value) if key in SCALAR_PARAMS else list(map(float, value))
    lo, hi = params["rf_window"]
    for key in EDITABLE_PARAMS - SCALAR_PARAMS:
        start, end = params[key]
        if not lo <= start < end <= hi:
            raise ValueError(f"{key} must be increasing and inside [{lo}, {hi}] s")
    focus_start, focus_stop = params["focus_window"]
    for key in EDITABLE_PARAMS - SCALAR_PARAMS - {"focus_window"}:
        start, stop = params[key]
        if start < focus_start or stop > focus_stop:
            raise ValueError(f"{key} must lie inside the focus window")
    width = params["group_baz_width_deg"]
    if not np.isfinite(width) or width <= 0 or not np.isclose(360 / width, round(360 / width), atol=1e-9, rtol=0):
        raise ValueError("Back-azimuth bin width must divide 360 degrees")
    width = params["group_slowness_width_s_per_km"]
    if not np.isfinite(width) or width <= 0:
        raise ValueError("Slowness bin width must be positive and finite")
    if params["type5_reference_window"][1] > params["type5_coda_window"][0]:
        raise ValueError("Type 5 reference must end before or at the coda start")
    start, end = params["type6_window"]
    if not 0 < params["type6_duration_s"] <= end - start:
        raise ValueError("Type 6 duration must be positive and fit in its scan window")
    return params


def group_bins(event_time, baz, slowness, params=DEFAULT_PARAMS):
    stamp = pd.to_datetime(event_time, utc=True, errors="coerce")
    if pd.isna(stamp) or not np.isfinite(baz) or not np.isfinite(slowness) or slowness < 0:
        return None
    baz_bin = floor((baz % 360.0) / params["group_baz_width_deg"])
    quotient = slowness / params["group_slowness_width_s_per_km"]
    return int(stamp.year), baz_bin, floor(quotient + 4 * np.spacing(quotient))


def _indices(times, start, stop, right_closed=True):
    lower = np.searchsorted(times, start - 1e-9)
    upper = np.searchsorted(times, stop + 1e-9 if right_closed else stop - 1e-9)
    return slice(lower, upper)


def _coda_windows(times, data, start, stop, duration, zero):
    """Count full windows starting at native samples or exact scan endpoints.

    A zero or near-zero sample or a linearly interpolated sign reversal marks a
    crossing. Window endpoints count as part of the window.
    """
    inside = (times > start) & (times < stop)
    x = np.r_[start, times[inside], stop]
    y = np.interp(x, times, data)
    if np.max(np.abs(y)) <= zero:
        return np.nan, np.nan
    near = np.abs(y) <= zero
    sign_change = (np.signbit(y[1:]) != np.signbit(y[:-1])) & ~near[1:] & ~near[:-1]
    left = x[:-1][sign_change]
    crossing = left + np.diff(x)[sign_change] * (
        np.abs(y[:-1][sign_change]) / (np.abs(y[:-1][sign_change]) + np.abs(y[1:][sign_change]))
    )
    boundaries = np.sort(np.r_[x[near], crossing])
    starts = np.unique(np.r_[x[x < stop - duration - 1e-9], stop - duration])
    next_crossing = np.searchsorted(boundaries, starts - 1e-9)
    first_after = np.r_[boundaries, np.inf][next_crossing]
    count = int(np.count_nonzero(first_after > starts + duration + 1e-9))
    return float(np.diff(np.r_[start, boundaries, stop]).max()), count


def trace_metrics(times, data, params=DEFAULT_PARAMS):
    metrics = dict.fromkeys((*TRACE_FLOATS, *TRACE_FLAGS), np.nan)
    metrics["trace_status"] = "invalid_focus"
    start, stop = params["focus_window"]
    if len(times) < 2 or times.shape != data.shape:
        return metrics
    tolerance = (times[1] - times[0]) / 2 + 1e-6
    if times[0] > start + tolerance or times[-1] < stop - tolerance:
        return metrics
    focus = data[_indices(times, start, stop)]
    if len(focus) < 2 or not np.isfinite(focus).all():
        return metrics
    pka = float(np.max(np.abs(focus)))
    metrics.update(PKA=pka, AKA=float(np.mean(np.abs(focus))))
    metrics["trace_status"] = "valid" if pka > 0 else "no_focus_energy"

    type4 = data[_indices(times, *params["type4_window"])]
    if type4.size and np.isfinite(type4).all():
        metrics["type4_peak"] = float(type4.max())
        metrics["type4"] = bool(type4.max() <= 0)

    ref = data[_indices(times, *params["type5_reference_window"], right_closed=False)]
    coda = data[_indices(times, *params["type5_coda_window"])]
    if pka > 0 and ref.size and coda.size and np.isfinite(ref).all() and np.isfinite(coda).all():
        ref_peak = float(np.abs(ref).max())
        coda_peak = float(np.abs(coda).max())
        diff = (coda_peak - ref_peak) / pka
        metrics.update(
            type5_reference_peak=ref_peak,
            type5_coda_peak=coda_peak,
            type5_diff_raw=coda_peak - ref_peak,
            type5_diff=diff,
            type5_growth=diff,
            type5=bool(diff > 0),
        )

    start, stop = params["type6_window"]
    if times[0] <= start and stop <= times[-1]:
        coda_data = data[max(0, np.searchsorted(times, start) - 1) : np.searchsorted(times, stop) + 1]
        if np.isfinite(coda_data).all():
            longest, count = _coda_windows(
                times,
                data,
                start,
                stop,
                params["type6_duration_s"],
                pka * params["type6_relative_zero"],
            )
            metrics.update(
                type6_longest_s=longest,
                type6_windows=count,
                type6=bool(count) if np.isfinite(count) else np.nan,
            )
    return metrics


@dataclass
class StackResult:
    times: np.ndarray
    raw_beam: np.ndarray
    normalized_beam: np.ndarray
    weights: np.ndarray
    iterations: int
    converged: bool
    effective_n: float
    delta: float


def robust_stack(times, traces, params=DEFAULT_PARAMS):
    """Adapt Antelope SEISPP RobustSNR with power=1 on a common P-relative time gate."""
    traces = np.asarray(traces, dtype=float)
    norms = np.linalg.norm(traces, axis=1)
    beam = np.median(traces, axis=0)
    zero = 10 * np.finfo(float).eps * traces.shape[1]
    init_norm = np.linalg.norm(beam)
    if init_norm > zero:
        beam /= init_norm
    converged = False
    last_delta = np.nan
    for iteration in range(1, params["stack_max_iterations"] + 1):
        projections = np.abs(np.einsum("ij,j->i", traces, beam))
        residuals = traces - projections[:, None] * beam
        residual_norms = np.linalg.norm(residuals, axis=1)
        usable = (projections > zero) & (norms > zero) & (residual_norms > zero)
        weights = np.full(len(traces), params["stack_weight_floor"])
        weights[usable] = projections[usable] / (norms[usable] * residual_norms[usable])
        weighted_sum = np.einsum("i,ij->j", weights, traces)
        raw_beam = weighted_sum / weights.sum()
        norm = np.linalg.norm(weighted_sum)
        if norm <= zero:
            beam = np.zeros_like(raw_beam)
            break
        normalized = weighted_sum / norm
        last_delta = float(np.abs(normalized - beam).mean())
        beam = normalized
        if iteration >= 3 and last_delta <= params["stack_tolerance"]:
            converged = True
            break
    neff = float(weights.sum() ** 2 / np.dot(weights, weights))
    return StackResult(times, raw_beam, beam, weights, iteration, converged, neff, last_delta)


def pearson(traces, beam):
    centered = traces - traces.mean(axis=1, keepdims=True)
    center_beam = beam - beam.mean()
    denom = np.linalg.norm(centered, axis=1) * np.linalg.norm(center_beam)
    corr = np.full(len(traces), np.nan)
    np.divide(np.einsum("ij,j->i", centered, center_beam), denom, out=corr, where=denom > 0)
    return np.clip(corr, -1.0, 1.0)


def rfqi(sw, correlation, fit, tiny=DEFAULT_PARAMS["rfqi_tiny"]):
    terms = np.column_stack((sw, correlation, fit))
    known = np.isfinite(terms).all(axis=1)
    scores = np.full(len(sw), np.nan)
    scores[known] = np.where((terms[known] <= tiny).any(axis=1), 0.0, terms[known].mean(axis=1))
    scaled = scores.copy()
    if known.any():
        peak = scores[known].max()
        if peak > 0:
            scaled[known] /= peak
    return scores, scaled
