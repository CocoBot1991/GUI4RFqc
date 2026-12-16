"""Generate initial QC metrics, grouping tables, reference beams, and session JSON headlessly."""

from argparse import ArgumentParser
from pathlib import Path

from .data import load_dataset
from .session import Session


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Root directory containing RF0.5 and RF1.0")
    parser.add_argument("--output", type=Path, required=True, help="Output directory for QC tables, beams, and session")
    parser.add_argument("--versions", nargs="+", choices=("RF0.5", "RF1.0"))
    parser.add_argument("--stations", nargs="+")
    args = parser.parse_args(argv)
    dataset = load_dataset(args.root, versions=args.versions, stations=args.stations)
    session = Session(dataset)
    session.export(args.output)
    groups = session.current_groups
    print(
        f"{len(dataset.records)} RF records, {len(groups)} groups, "
        f"{int(groups['reference_available'].sum())} usable reference beams, "
        f"{int(groups['converged'].eq(False).sum())} nonconverged, "
        f"{int(groups['effective_n'].lt(2).sum())} effective n < 2"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
