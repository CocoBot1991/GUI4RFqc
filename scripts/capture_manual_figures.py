#!/usr/bin/env python3
"""Render real GUI4RFqc figures directly from the live Tk application using CN.ULM demo data.

Produces publication-grade PNG figures under ``docs/figures/``:
  - ``gather_r.png``          : RF R gather + Decon metrics + Live group reference
  - ``gather_zrt.png``        : RF ZRT gather + Decon metrics + Z/R/T group references
  - ``gather_preview.png``    : Decon stage with active rule auto-preview highlighting (yellow)
  - ``gather_stat.png``       : Stat stage gather with SW, COR, RFQI columns
  - ``references.png``        : Initial vs. Live Raw & Unit group reference comparison
  - ``details.png``           : Details popup (Z/R/T RF + Filtered R SNR1/SNR2 + Pre-decon Z/R/T)
  - ``compare.png``           : Compare popup (RF0.5 vs RF1.0 side-by-side unnormalized Z/R/T)
  - ``event_waveforms.png``   : Event waveforms popup (Corrected SAC ZNE vs Pre-decon ZRT)
"""

from __future__ import annotations

from argparse import ArgumentParser
import json
from pathlib import Path
from shutil import copyfile
import sys
from tempfile import TemporaryDirectory

from matplotlib.backends.backend_tkagg import NavigationToolbar2Tk

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gui4rfqc.app import QCApp, parse_args
from gui4rfqc.event_waveforms import draw_event_waveforms

FIGURES_DIR = REPO_ROOT / "docs" / "figures"
EXPECTED_FIGURES = (
    "gather_r.png",
    "gather_zrt.png",
    "gather_preview.png",
    "gather_stat.png",
    "references.png",
    "details.png",
    "compare.png",
    "event_waveforms.png",
)


class ManualCapture(QCApp):
    def __init__(self, args, output_dir: Path):
        self.capture_error = None
        self.embedded_name = ""
        self.output = output_dir
        self.summary_info = {}
        super().__init__(args)
        self.withdraw()
        self.captures = self._capture_figures()
        self.after(60, self._next_capture)
        self.after(120_000, self._capture_timeout)

    def _save(self, figure, name: str):
        figure.savefig(self.output / name, dpi=180, facecolor="white")

    def _next_capture(self):
        if self.future is not None:
            self.after(60, self._next_capture)
            return
        try:
            next(self.captures)
        except StopIteration:
            self.destroy()
        else:
            self.after(60, self._next_capture)

    def _capture_figures(self):
        rf05_groups = self.groups[
            (self.groups["version"] == "RF0.5") & (self.groups["reference_available"])
        ]
        if rf05_groups.empty:
            raise RuntimeError("No RF0.5 group with an available reference beam was found.")
        best_group = rf05_groups["n_total"].idxmax()
        self._show_group(best_group)
        yield

        # Pick a representative high-SNR trace in the richest group
        members = list(self.group_members[best_group])
        sub = self.session.metrics.loc[members]
        rep_id = sub["SNR1"].idxmax()
        rep_record = self.session.dataset.records[rep_id]
        row_info = self.groups.loc[best_group]
        self.summary_info = {
            "group": best_group,
            "station": str(row_info["station"]),
            "year": int(row_info["year"]),
            "baz_range": f"{row_info['baz_lo']:g}–{row_info['baz_hi']:g}°",
            "p_range": f"{row_info['p_lo']:.2f}–{row_info['p_hi']:.2f} s/km",
            "n_total": int(row_info["n_total"]),
            "n_active": int(row_info["n_active"]),
            "effective_n": float(row_info["effective_n"]),
            "representative_event": rep_record.event_id,
            "representative_snr1": float(sub.at[rep_id, "SNR1"]),
            "representative_snr2": float(sub.at[rep_id, "SNR2"]),
            "representative_f": float(sub.at[rep_id, "F"]),
            "representative_rfqi": float(sub.at[rep_id, "RFQI"]),
            "total_records": len(self.session.dataset.records),
            "total_groups": len(self.groups),
            "usable_groups": int(self.groups["reference_available"].sum()),
        }

        self._select(rep_id)
        self.figure.set_size_inches(11.8, 6.8)
        self._draw_gather()
        self._save(self.figure, "gather_r.png")

        # RF ZRT mode
        self.display.set("RF ZRT")
        self._display_change()
        yield
        self.figure.set_size_inches(12.2, 6.8)
        self._draw_gather()
        self._save(self.figure, "gather_zrt.png")

        # Back to RF R, enable a realistic Decon rule to demonstrate auto-preview highlight
        self.display.set("RF R")
        self._display_change()
        yield
        snr_median = float(sub["SNR1"].median())
        self._store_rules({"SNR1": (True, f"{snr_median:.2f}", "")})
        yield
        self.figure.set_size_inches(11.8, 6.8)
        self._draw_gather()
        self._save(self.figure, "gather_preview.png")
        # Clear rule after capture
        self._store_rules({"SNR1": (False, "", "")})
        yield

        # Stat stage (SW, COR, RFQI columns)
        self.stage.set("Stat")
        self._stage_change()
        yield
        self.figure.set_size_inches(11.4, 6.8)
        self._draw_gather()
        self._save(self.figure, "gather_stat.png")

        # Simulate rejecting lowest-RFQI trace so References shows distinct Initial vs Live curves
        lowest_id = sub["RFQI"].idxmin()
        self.session.set_state(lowest_id, "rejected", "demo low RFQI")
        self._refresh_index()
        self._render()
        yield
        self.embedded_name = "references.png"
        self._references()
        # Undo the demo rejection so Details/Compare show clean unreviewed state
        self.session.undo()
        self._refresh_index()
        self.stage.set("Decon")
        self._stage_change()
        yield

        self._select(rep_id)
        self.embedded_name = "details.png"
        self._details()
        yield
        self.embedded_name = "compare.png"
        self._details(compare=True)
        yield
        self._event_waveforms()
        yield

    def _display_event_waveforms(self, data):
        dialog = super()._display_event_waveforms(data)
        dialog.update_idletasks()
        toolbar = next(child for child in dialog.winfo_children() if isinstance(child, NavigationToolbar2Tk))
        figure = toolbar.canvas.figure
        figure.set_size_inches(11.4, 3.8)
        draw_event_waveforms(figure, data, layout="Comfortable", row_height=340)
        self._save(figure, "event_waveforms.png")
        dialog.destroy()

    def _embed_figure(self, parent, figure):
        self._save(figure, self.embedded_name)

    def _capture_timeout(self):
        raise TimeoutError(f"Manual capture timed out. GUI status: {self.status.get()}")

    def report_callback_exception(self, exc_type, exc, tb):
        self.capture_error = exc.with_traceback(tb)
        self.destroy()


def main(argv=None) -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPO_ROOT / "example_data")
    parser.add_argument("--output-dir", type=Path, default=FIGURES_DIR)
    options = parser.parse_args(argv)
    out_dir = options.output_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix="gui4rfqc-capture-") as tmp:
        tmp_path = Path(tmp)
        args = parse_args(
            [
                "--root",
                str(options.root.resolve()),
                "--page-size",
                "40",
                "--session",
                str(tmp_path / "session.json"),
            ]
        )
        app = ManualCapture(args, tmp_path)
        try:
            app.mainloop()
        finally:
            app.worker.shutdown()
        if app.capture_error is not None:
            raise app.capture_error
        missing = [name for name in EXPECTED_FIGURES if not (tmp_path / name).is_file()]
        if missing:
            raise RuntimeError(f"Missing rendered figures: {', '.join(missing)}")
        for name in EXPECTED_FIGURES:
            copyfile(tmp_path / name, out_dir / name)
        (out_dir / "capture_meta.json").write_text(
            json.dumps(app.summary_info, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(app.summary_info, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
