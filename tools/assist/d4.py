"""Lazy entry for the Duet W32 CPU ecology experiment."""
from pathlib import Path


def dispatch(args):
    if args.operation == "evidence":
        from examples.research.duet.d4 import assessments
        return assessments.evidence(args.study, args.full)
    from examples.research.duet.d4 import campaign
    return campaign.command(args)


def register(subparsers):
    guide = "See examples/research/duet/d4/commands.md for a short pilot replay and the request schema."
    parser = subparsers.add_parser("d4", help="plan, run or audit a reserved D4 CPU ecology campaign",
                                   epilog=guide)
    parser.set_defaults(handler=dispatch)
    commands = parser.add_subparsers(dest="operation", required=True)
    for name, help_text in (
        ("evidence", "audit shipped D4 tables and summarize matched outcomes without running a world"),
        ("validate", "check a duet.d4.cpu.v1 JSON request and reservations without writing"),
        ("plan", "show matched CPU assignments and maximum work without writing"),
        ("run", "start a new campaign in a private directory outside the checkout"),
        ("resume", "verify finished worlds, then retry incomplete assignments"),
        ("stop", "stop admitting worlds and let active worlds finish"),
        ("status", "count committed worlds without launching or auditing"),
        ("audit", "verify all native files, joins and optional Autopilot results"),
    ):
        sub = commands.add_parser(name, help=help_text, description=help_text, epilog=guide)
        if name == "evidence":
            sub.add_argument("--study", choices=("expansion", "feedback", "pressure"),
                             default="expansion", help="select one matched study (default expansion)")
        if name in ("validate", "plan", "run"):
            # Keep explicit paths such as ./b01 distinct from a block shorthand.
            sub.add_argument("request", help="duet.d4.cpu.v1 JSON file or a reserved block b01 to b16")
        if name not in ("validate", "plan", "evidence"):
            sub.add_argument("work", type=Path, help="private local D4 campaign directory")
        if name in ("validate", "plan", "run", "resume"):
            sub.add_argument("--registry", type=Path, help="Assist registry for a named custom experiment")
            sub.add_argument("--reserved", type=Path, help="additional excluded keys, one integer per line")
        if name in ("run", "resume"):
            sub.add_argument("--jobs", type=int, choices=range(1, 10), default=1,
                             help="maximum concurrent serial CPU worlds (default 1)")
            sub.add_argument("--limit", type=int, help="start at most this many worlds in this invocation")
