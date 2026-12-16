#!/bin/sh
set -eu

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
repo_root=$(CDPATH= cd -- "$script_dir/.." && pwd)
IMPORTS='import tkinter, matplotlib.backends.backend_tkagg, h5py, numpy, pandas, obspy, rf'

if [ -n "${GUI4RFQC_PYTHON:-}" ]; then
    python=$GUI4RFQC_PYTHON
    if ! "$python" -c "$IMPORTS" >/dev/null 2>&1; then
        printf 'GUI4RFQC_PYTHON=%s cannot import Tk, Matplotlib, h5py, NumPy, pandas, ObsPy, and rf.\n' "$python" >&2
        exit 1
    fi
else
    python=
    for candidate in \
        "$repo_root/.venv/bin/python" \
        "${VIRTUAL_ENV:-}/bin/python" \
        "${CONDA_PREFIX:-}/bin/python" \
        "$(command -v python3 || true)" \
        "$(command -v python || true)"
    do
        [ -n "$candidate" ] || continue
        [ -x "$candidate" ] || continue
        if "$candidate" -c "$IMPORTS" >/dev/null 2>&1; then
            python=$candidate
            break
        fi
    done
    if [ -z "$python" ]; then
        printf '%s\n' \
            'No Python interpreter with Tkinter, Matplotlib, h5py, NumPy, pandas, ObsPy, and rf was found.' \
            'Activate your virtual environment or set GUI4RFQC_PYTHON=/path/to/python.' >&2
        exit 1
    fi
    printf 'Using %s\n' "$python" >&2
fi

cd "$repo_root"
exec "$python" -m gui4rfqc.app "$@"
