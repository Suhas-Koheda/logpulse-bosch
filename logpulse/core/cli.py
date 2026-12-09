"""Generic detector commands (no dataset names in here; everything comes from arguments and profiles).

logpulse onboard <raw_path> --profile <profile.json> [--force]
logpulse query   <profile.json> [--raw <raw_path>] (--entities ID[,ID...] | --from "YYYY-MM-DD HH:MM:SS" --to "...")
                 [--model NAME] [--now "YYYY-MM-DD HH:MM:SS"] [--no-llm] [--limit N] [--json]
logpulse describe <profile.json> [--raw <raw_path>]     LLM template descriptions for an existing bundle (no retraining)
logpulse draft-profile <raw_path> --dataset NAME [--label-file PATH] [--out profiles/drafts/NAME.json]
                 LLM drafts a profile for a new format once; deterministic validation on sampled lines
"""

from __future__ import annotations

import argparse
import json
import sys


def main(argv=None):
    ap = argparse.ArgumentParser(prog="logpulse")
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("onboard")
    o.add_argument("raw_path")
    o.add_argument("--profile", required=True)
    o.add_argument("--force", action="store_true")
    q = sub.add_parser("query")
    q.add_argument("profile")
    q.add_argument("--raw")
    q.add_argument("--entities")
    q.add_argument("--from", dest="t_from")
    q.add_argument("--to", dest="t_to")
    q.add_argument("--model")
    q.add_argument("--now")
    q.add_argument("--no-llm", action="store_true")
    q.add_argument("--limit", type=int, default=20)
    q.add_argument("--json", action="store_true")
    d = sub.add_parser("describe")
    d.add_argument("profile")
    d.add_argument("--raw")
    dp = sub.add_parser("draft-profile")
    dp.add_argument("raw_path")
    dp.add_argument("--dataset", required=True)
    dp.add_argument("--label-file")
    dp.add_argument("--out")
    dp.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if a.cmd == "onboard":
        from .onboard import onboard

        r = onboard(a.raw_path, a.profile, force=a.force)
        print(json.dumps({k: v for k, v in r.items() if k != "test"}, indent=1))
    elif a.cmd == "query":
        from .query import print_result, run_query

        r = run_query(
            a.profile,
            raw_path=a.raw,
            entities=a.entities,
            t_from=a.t_from,
            t_to=a.t_to,
            model=a.model,
            now=a.now,
            use_llm=not a.no_llm,
            limit=a.limit,
        )
        print(json.dumps(r, indent=1, default=str) if a.json else print_result(r))
    elif a.cmd == "draft-profile":
        from .profile_draft import draft_profile

        r = draft_profile(a.raw_path, a.dataset, label_file=a.label_file, out=a.out, seed=a.seed)
        v = r["validation"]
        print(
            json.dumps(
                {
                    "path": r["path"],
                    "status": r["profile"]["status"],
                    "parse_rate": v["parse_rate"],
                    "ts_rate": v["ts_rate"],
                    "ts_plausible_rate": v["ts_plausible_rate"],
                    "key_coverage": v["key_coverage"],
                    "drain_templates": v.get("drain_templates"),
                    "revisions": v["revisions"],
                    "onboardable": r["profile"]["draft_meta"]["onboardable_with_current_ingest"],
                },
                indent=1,
            )
        )
    elif a.cmd == "describe":
        from .describe import describe_templates
        from .query import load_bundle

        b = load_bundle(a.profile, a.raw)
        print(json.dumps(describe_templates(b["dir"] / "templates.json"), indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
