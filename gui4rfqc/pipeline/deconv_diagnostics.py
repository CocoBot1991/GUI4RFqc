"""Preserve rf's iterative deconvolution waveforms while recording residual energy."""

from __future__ import annotations

import numpy as np
from rf.deconvolve import deconv_iterative


ITERATION_LIMIT = 400
MINIMUM_ERROR_CHANGE = 0.001
EPSILON_DEFINITION = "deconv_iterative residual energy ratio at history[iterations - 1]"
F_DEFINITION = "1 - epsilon"


def residual_diagnostics(history, iterations, itmax):
    """Read the last populated entry of rf's preallocated residual history."""
    if not 1 <= iterations <= min(itmax, len(history)):
        raise ValueError("invalid_deconvolution_iteration_count")
    epsilon = float(history[iterations - 1])
    if not np.isfinite(epsilon) or not 0 <= epsilon <= 1 + 1e-12:
        raise ValueError("invalid_deconvolution_residual_energy")
    return {
        "epsilon": epsilon,
        "F": 1.0 - epsilon,
        "iterations": iterations,
        "hit_iteration_limit": iterations == itmax,
    }


def _deconvolve_with_diagnostics(responses, source, tshift, itmax, **kwargs):
    data, iterations, histories = deconv_iterative(
        [trace.data for trace in responses],
        source.data,
        source.stats.sampling_rate,
        tshift=tshift,
        itmax=itmax,
        **kwargs,
    )
    for trace, waveform, count, history in zip(responses, data, iterations, histories, strict=True):
        trace.data = waveform.real
        trace.stats.update(residual_diagnostics(history, count, itmax))
    return responses


def iterative_rf(stream, gauss):
    """Run Ligorria & Ammon (1999) time-domain iterative deconvolution with Z as source."""
    source = stream.select(component="Z")[0]
    times = source.times()
    onset = source.stats.onset - source.stats.starttime
    sample = int(np.searchsorted(times, onset))
    # Match rf's nearest-onset rule, which picks the later sample on ties.
    if sample == len(times) or (sample > 0 and onset - times[sample - 1] < times[sample] - onset):
        sample -= 1
    snapped_onset = source.stats.starttime + sample * source.stats.delta
    onset_offset = snapped_onset - source.stats.starttime
    duration = source.stats.endtime - source.stats.starttime
    # Pass the full, untapered trimmed source explicitly to match iterative deconvolution.
    windows = (-onset_offset, duration - onset_offset, 0)
    return stream.rf(
        method="P",
        deconvolve="func",
        func=_deconvolve_with_diagnostics,
        source_components="Z",
        rotate=None,
        winsrc=windows,
        gauss=gauss,
        mute_shift=True,
        normalize=None,
        itmax=ITERATION_LIMIT,
        minderr=MINIMUM_ERROR_CHANGE,
    )
