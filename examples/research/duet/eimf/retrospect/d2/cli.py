"""Search D2 histories or compare D2 rules from a cold start."""

import argparse
import json

from .discover import CONDITIONS, discover
from .machine import DOMAINS, compare, formula
from .replay import CASE


def configure(parser):
    commands = parser.add_subparsers(dest="d2_action", required=True)
    view = commands.add_parser("formula", help="show the canonical action graph")
    view.add_argument("word", help="legal decimal/hex word, tracker:0..3 or taster:0..1")
    diff = commands.add_parser("compare", help="prove equivalence or give a shortest disagreement")
    diff.add_argument("left")
    diff.add_argument("right")
    diff.add_argument("--budget", type=int, default=64)
    run = commands.add_parser("discover", help="mine all formula changes or one rule")
    run.add_argument("--pool", type=int, default=CASE)
    run.add_argument("--shifts", help="D2 shifts source directory with original ledger trees")
    run.add_argument("--rule", help="tracker, taster, a named start or any legal word")
    run.add_argument("--condition", choices=CONDITIONS, default="all")
    run.add_argument("--limit", type=int, default=5, help="cap examples and rule rows only")
    for sub in (view, diff, run):
        sub.add_argument("--domain", choices=DOMAINS, default="free")
    return parser


def dispatch(args):
    if args.d2_action == "formula":
        return formula(args.word, args.domain)
    if args.d2_action == "compare":
        return compare(args.left, args.right, args.domain, args.budget)
    return discover(args.pool, shifts=args.shifts, rule=args.rule, domain=args.domain,
                    condition=args.condition, limit=args.limit)


def main():
    parser = configure(argparse.ArgumentParser(description=__doc__))
    try:
        report = dispatch(parser.parse_args())
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, sort_keys=True))
    return int(report.get("status", report.get("verdict")) == "UNKNOWN")
