"""logpulse command line.

  logpulse build   [--source hdfs_v1]   build every contract table from the raw log (Task 1)
  logpulse detect  [--source hdfs_v1]   run the Anomaly Agent detectors and evaluate them (Task 2)
  logpulse signals [--source hdfs_v1]   compute the early-signal detectors and charts (Task 3)
  logpulse page    [--source hdfs_v1]   render the checkpoint page (Task 4)
"""
from __future__ import annotations

import argparse
import importlib


COMMANDS = {
    "build": ("logpulse.pipeline.build", "build"),
    "detect": ("logpulse.agents.anomaly", "main"),
    "signals": ("logpulse.signals.early", "main"),
    "page": ("logpulse.report.page", "main"),
}


CORE_COMMANDS = {"onboard", "query", "describe", "draft-profile"}   # generic detector (logpulse/core)


def main(argv=None):
    import sys
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in CORE_COMMANDS:
        from .core.cli import main as core_main
        return core_main(argv)
    ap = argparse.ArgumentParser(prog="logpulse")
    ap.add_argument("command", choices=sorted(COMMANDS))
    ap.add_argument("--source", default="hdfs_v1")
    args = ap.parse_args(argv)
    mod, fn = COMMANDS[args.command]
    getattr(importlib.import_module(mod), fn)(source=args.source)


if __name__ == "__main__":
    main()
