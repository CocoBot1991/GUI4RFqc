"""Explicit absolute-time handling for three-component RF waveform preprocessing."""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
from obspy import Stream, UTCDateTime
from obspy.signal.interpolation import lanczos_interpolation
from scipy.signal import resample_poly


def sac_origin_headers(origin: UTCDateTime) -> dict:
    """Write integer millisecond SAC nz fields and keep sub-ms origin offset in ``o``.

    ObsPy treats a float nzmsec as an invalid reference time and otherwise
    rebuilds the reference from trace.starttime. With b=0 that loses the
    event time whenever a waveform starts after the event origin.
    """
    origin = UTCDateTime(origin)
    reference = origin.replace(microsecond=(origin.microsecond // 1000) * 1000)
    return {
        "nzyear": int(reference.year),
        "nzjday": int(reference.julday),
        "nzhour": int(reference.hour),
        "nzmin": int(reference.minute),
        "nzsec": int(reference.second),
        "nzmsec": int(reference.microsecond // 1000),
        "o": float(origin - reference),
        "iztype": 11,
    }


def resample_common_grid(
    stream: Stream,
    sampling_rate: float,
    origin: UTCDateTime,
    lanczos_a: int = 20,
) -> Stream:
    """Anti-alias downsample, then sample common overlap onto a shared origin-referenced grid.

    A polyphase FIR filter keeps fixed sample spacing and suppresses aliases;
    Lanczos interpolation then removes fractional sub-sample start offsets
    without inventing data across gaps or extending outside shared coverage.
    """
    if not stream or not math.isfinite(sampling_rate) or sampling_rate <= 0:
        raise ValueError("nonempty stream and positive finite sampling rate required")
    origin = UTCDateTime(origin)
    original_end = min(tr.stats.endtime for tr in stream)
    for trace in stream:
        old_rate = trace.stats.sampling_rate
        if old_rate > sampling_rate:
            factor = Fraction(str(sampling_rate)) / Fraction(str(old_rate))
            factor = factor.limit_denominator(10000)
            if not math.isclose(float(factor), sampling_rate / old_rate, rel_tol=1e-10):
                raise ValueError("sample-rate ratio cannot be represented safely")
            trace.data = resample_poly(trace.data, factor.numerator, factor.denominator)
            trace.stats.sampling_rate = sampling_rate
            processing = list(trace.stats.get("processing", []))
            processing.append(
                f"common_grid: resample_poly(up={factor.numerator}, "
                f"down={factor.denominator}, window=('kaiser', 5.0))"
            )
            trace.stats.processing = processing
    first = max(tr.stats.starttime for tr in stream)
    last = min(original_end, min(tr.stats.endtime for tr in stream))
    start_index = math.ceil((first - origin) * sampling_rate - 1e-7)
    end_index = math.floor((last - origin) * sampling_rate + 1e-7)
    npts = end_index - start_index + 1
    if npts < 2:
        raise ValueError("components have insufficient common sample coverage")
    start = origin + start_index / sampling_rate
    while any(start.ns < tr.stats.starttime.ns for tr in stream):
        start_index += 1
        npts -= 1
        start = origin + start_index / sampling_rate
    offsets = [(start.ns - tr.stats.starttime.ns) / 1e9 for tr in stream]
    while npts > 1 and any(
        offset + (1.0 / sampling_rate) * (npts - 1) > tr.stats.delta * (len(tr.data) - 1)
        for tr, offset in zip(stream, offsets)
    ):
        npts -= 1
    if npts < 2:
        raise ValueError("components have insufficient common sample coverage")
    for trace, offset in zip(stream, offsets):
        trace.data = lanczos_interpolation(
            np.require(trace.data, dtype=np.float64),
            0.0,
            trace.stats.delta,
            offset,
            1.0 / sampling_rate,
            npts,
            a=lanczos_a,
        )
        trace.stats.starttime = start
        trace.stats.sampling_rate = sampling_rate
        processing = list(trace.stats.get("processing", []))
        processing.append(
            f"common_grid: lanczos(a={lanczos_a}, local_offset={offset}, "
            f"start={start}, npts={npts})"
        )
        trace.stats.processing = processing
    if any(tr.stats.starttime != start or tr.stats.npts != npts for tr in stream):
        raise ValueError("common-grid interpolation did not produce aligned components")
    return stream
