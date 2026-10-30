"""Command line: edforecast verify | download | run [--quick] | figures."""
import argparse
import tomllib
from pathlib import Path

from . import data
from .pipeline import ROOT, quick_settings, run


def main() -> None:
    parser = argparse.ArgumentParser(prog="edforecast", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("verify", help="check the raw files against data/raw/SHA256SUMS")
    sub.add_parser("download", help="replace the data snapshot with the portal's current files")
    run_cmd = sub.add_parser("run", help="tune, forecast, score and explain; writes results/")
    run_cmd.add_argument("--quick", action="store_true", help="two months per year and two trials, into results-quick/")
    run_cmd.add_argument("--config", type=Path, default=ROOT / "config.toml")
    figures_cmd = sub.add_parser("figures", help="draw the figures from an existing results folder")
    figures_cmd.add_argument("--results", type=Path, default=ROOT / "results")
    args = parser.parse_args()

    if args.command == "verify":
        for name, digest in data.verify(ROOT / "data/raw").items():
            print(f"ok  {name}  {digest[:12]}")
    elif args.command == "download":
        data.download(ROOT / "data/raw")
    elif args.command == "run":
        cfg = tomllib.loads(args.config.read_text())
        out = ROOT / ("results-quick" if args.quick else "results")
        run(quick_settings(cfg) if args.quick else cfg, out)
        from .figures import draw
        draw(out)
    elif args.command == "figures":
        from .figures import draw
        draw(args.results)
