# GUI4RFqc

**Interactive Quality Control and Staged Processing Pipeline for Teleseismic P-Wave Receiver Functions**

[![License: MIT](https://img.shields.io/badge/License-MIT-0d6e6e.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-1b3a4b.svg)](pyproject.toml)
[![Documentation](https://img.shields.io/badge/Manual-EN%20%7C%20ZH%20PDF-2166ac.svg)](docs/GUI4RFqc_User_Manual_EN.pdf)

English | [简体中文](README_ZH.md)

---

## Overview

**GUI4RFqc** is an open-source, cross-platform Python desktop application and supporting computation pipeline for staged quality control (QC) of teleseismic P-wave receiver functions (RFs). It provides an independent, clean-room Python implementation and extension of the staged RF quality-control methodology of **Yang, Pavlis, & Wang (2016)** (*BSSA*, 106(5), 1948–1962), the SEISPP `RobustSNR` iterative robust stacking formulation of **Pavlis & Vernon (2010)** (*Computers & Geosciences*, 36(7), 910–920), and **Ligorria & Ammon (1999)** iterative deconvolution via Python `rf` and `ObsPy`.

<p align="center">
  <img src="docs/figures/gather_r.png" alt="GUI4RFqc CN.ULM Gather Screenshot" width="94%">
  <br>
  <em>Live GUI4RFqc gather rendered from bundled public station CN.ULM (RF0.5 · 2023 · BAZ 135–180° · p 0.04–0.05 s/km), highlighting the Archean Moho Ps arrival (~4.1 s) and isolating a polarity-inverted noisy trace (Row 3).</em>
</p>

## Key Features

- **Read-Only, Reproducible QC Architecture:** Input RF HDF5 archives and metadata CSVs are SHA-256 fingerprinted and never altered in place. Sessions save to `session.json` outside input directories and export 9 audit tables/beams plus unnormalized `accepted-rf.h5`.
- **Unnormalized-Before-QC Workflow:** Computes and reviews unnormalized Z/R/T receiver functions (`RF0.5`, `RF1.0`) so amplitude metrics (`PKA`, `AKA`), deconvolution fit (`F = 1 − ε`), and raw-amplitude robust stacks stay physically unbiased; defers positive-peak normalization (`R_positive_peak_P_window_v2`) to a readback-verified post-QC step.
- **5-D Group Stratification:** Automatically bins traces by `(Gaussian, Station, UTC Year, BAZ bin, slowness p bin)` with editable bin widths and `too_few` / `low_sample` / `ready` readiness diagnostics.
- **Three-Stage Review & Auto-Preview:**
  - **Stage 1 (`Decon`):** Pre-deconvolution filtered radial `SNR1` (`[0,50)`/`[-60,-10)` s), `SNR2` (`[0,10)`/`[-11,-1)` s), residual energy ratio `epsilon`, complementary fit `F = 1 − epsilon`, `PKA`, and `AKA`.
  - **Stage 2 (`Trace`):** Digitized `Type 4` (negative first arrival), `Type 5` (excessive coda), and `Type 6` (long-period drift with linearly interpolated exact zero-crossing scan).
  - **Stage 3 (`Stat`):** SEISPP `RobustSNR` (`power=1`) iterative reference beam, normalized stack weight `SW`, signed Pearson `COR`, guarded `RFQI`, effective trace count `n_eff`, and one-click **`Iterate Stat`**.
  - Non-destructive yellow auto-preview highlights candidate rejections across both the waveform gather and trace table before explicit application (`A`).
- **Deep Provenance Popups:** Inspect full `[-5, 85] s` Z/R/T RFs with shaded `SNR1`/`SNR2` windows (`D`), compare `RF0.5` vs. `RF1.0` on a shared unnormalized scale (`C`), inspect pre-deconvolution corrected SAC Z/N/E vs. Z/R/T event waveforms (`E`), and compare Initial vs. Live group reference beams (*References*).
- **High-Throughput Review Controls:** Synchronized gather & sortable table, `RF R` / `RF ZRT` toggle, batch page checkboxes, visual **`Cutoff from selection…`** (`O`), full **Undo / Redo** (`J` / `U`), and single-key keyboard navigation.

<p align="center">
  <img src="docs/figures/details.png" alt="Details Popup" width="48%">
  <img src="docs/figures/compare.png" alt="RF0.5 vs RF1.0 Compare Popup" width="48%">
  <br>
  <em>Left: Full Z/R/T RF &amp; SNR1/SNR2 Details popup (<code>D</code>). Right: Unnormalized RF0.5 vs. RF1.0 Compare popup (<code>C</code>).</em>
</p>

## Documentation (Formal Bilingual PDF Manuals)

- **English User's Manual (PDF):** [docs/GUI4RFqc_User_Manual_EN.pdf](docs/GUI4RFqc_User_Manual_EN.pdf) (HTML source: [docs/manual_en.html](docs/manual_en.html))
- **中文使用手册 (PDF):** [docs/GUI4RFqc_User_Manual_ZH.pdf](docs/GUI4RFqc_User_Manual_ZH.pdf) (HTML 源码: [docs/manual_zh.html](docs/manual_zh.html))

Both manuals follow the IRIS SAC manual organization and include full mathematical definitions, data format specifications, annotated UI layouts, real `CN.ULM` screenshots, CLI reference cards, an end-to-end worked example, and troubleshooting tables.

## Installation

Requires **Python 3.10+** with **Tk/Tcl (`tkinter`)**.

```bash
git clone https://github.com/CocoBot1991/GUI4RFqc.git
cd GUI4RFqc

python3 -m venv .venv
source .venv/bin/activate

pip install -U pip
pip install -r requirements.txt
pip install -e .
```

> **Note on Tkinter:** On Debian/Ubuntu Linux, install `sudo apt-get install python3-tk` if needed. On macOS, use Conda/Miniforge (`conda install tk`), python.org Python, or Homebrew `python-tk`.

## Quick Start (Bundled Public `CN.ULM` Demo Data)

A compact (~11 MB), ready-to-run public test dataset from Canadian National Seismograph Network (CNSN) station **CN.ULM** (31 teleseismic events from 2023–2024, 20 Hz velocity SAC + `RF0.5` and `RF1.0` unnormalized HDF5 archives) is bundled under `example_data/`.

```bash
# 1. Run non-interactive GUI self-test
./scripts/run_gui.sh --selftest

# 2. Launch the interactive GUI on bundled CN.ULM data
gui4rfqc
# or: python -m gui4rfqc   /   ./scripts/run_gui.sh
```

## End-to-End CLI Pipeline on Custom Data

```bash
# 1. Compute unnormalized RF0.5 and RF1.0 archives from Z/N/E SAC manifests
gui4rfqc-batch \
  --manifest /path/to/project/data/waveform4rf_STA.dat \
  --waveform-root /path/to/project/waveform_rf \
  --output-root /path/to/project \
  --gauss 0.5 1.0 --workers 4

# 2. Run interactive QC (session file must live outside RF0.5/ and RF1.0/)
gui4rfqc --root /path/to/project --session /path/to/project/results/sta_qc.json

# 3. Export initial metrics/beams headlessly (optional, server-friendly)
gui4rfqc-cli --root /path/to/project --output /path/to/project/results/baseline

# 4. Apply post-QC positive-peak normalization ([-0.5, +1.5] s signed max R)
gui4rfqc-normalize \
  --input /path/to/project/results/accepted-rf.h5 \
  --output /path/to/project/results/accepted-rf-norm.h5
```

## Running Tests

```bash
python -m unittest discover -s tests -t . -v
```

## Repository Structure

```text
GUI4RFqc/
├── gui4rfqc/                  # Core QC GUI package & RF pipeline
│   ├── app.py                 # Main Tkinter + Matplotlib interactive QC application
│   ├── core.py                # Decon/Trace/Stat metrics, 5-D binning, SEISPP RobustSNR
│   ├── data.py                # Read-only HDF5/CSV loader with SHA-256 fingerprinting
│   ├── session.py             # Staged preview/apply, Undo/Redo, 9-file audit & H5 export
│   ├── event_waveforms.py     # Corrected SAC Z/N/E vs. pre-decon Z/R/T comparison popup
│   ├── shortcuts.py           # Safe single-key shortcut & popup close helpers
│   ├── cli.py                 # Headless baseline metrics/groups/beams exporter
│   └── pipeline/              # Supporting RF calculation & post-QC normalization
│       ├── rf_utils.py
│       ├── waveform_timing.py
│       ├── deconv_diagnostics.py
│       ├── run_sta_rf.py
│       ├── run_rf_batch.py
│       └── normalize_accepted_rf.py
├── example_data/              # Bundled public CN.ULM demo dataset (31 events, RF0.5 & RF1.0)
├── docs/                      # Bilingual formal User Manuals (EN/ZH PDF & HTML) + figures
├── scripts/                   # Helper launcher, ULM data builder, figure/PDF builders
├── tests/                     # 37 automated unit & Tk GUI integration tests
├── LICENSE                    # MIT License
└── pyproject.toml
```

## Scientific References & Attribution

GUI4RFqc is an independent, clean-room Python implementation inspired by published methods and contains zero source code copied from `xtyangpsp/RFeditor`. If you use GUI4RFqc in academic publications, please cite:

1. **Yang, X., Pavlis, G. L., & Wang, Y. (2016).** A Quality Control Method for Teleseismic P-Wave Receiver Functions. *Bulletin of the Seismological Society of America*, 106(5), 1948–1962. https://doi.org/10.1785/0120150347 (Reference prototype: https://github.com/xtyangpsp/RFeditor)
2. **Pavlis, G. L., & Vernon, F. L. (2010).** Array processing of teleseismic body waves with the USArray. *Computers & Geosciences*, 36(7), 910–920. https://doi.org/10.1016/j.cageo.2009.10.008
3. **Ligorria, J. P., & Ammon, C. J. (1999).** Iterative deconvolution and receiver-function estimation. *Bulletin of the Seismological Society of America*, 89(5), 1395–1400. https://doi.org/10.1785/BSSA0890051395
4. **Eulenfeld, T. (2020).** `rf`: Receiver function calculation in seismology. *Journal of Open Source Software*, 5(48), 1808. https://doi.org/10.21105/joss.01808

```bibtex
@software{gui4rfqc2026,
  author  = {CocoBot1991},
  title   = {GUI4RFqc: Interactive Quality Control and Processing Pipeline for Teleseismic P-Wave Receiver Functions},
  version = {1.0.0},
  year    = {2026},
  url     = {https://github.com/CocoBot1991/GUI4RFqc},
  license = {MIT}
}
```

**Public Demo Data Acknowledgment:** Bundled waveforms come from Canadian National Seismograph Network (CNSN, DOI `10.7914/SN/CN`) station `CN.ULM` accessed via EarthScope Consortium SAGE FDSN web services, paired with earthquake origins from USGS ComCat.

## License

Released under the [MIT License](LICENSE).
