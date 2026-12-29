"""Lazy entry for the Duet W32 CPU ecology experiment."""
from pathlib import Path


def dispatch(args):
    from examples.research.duet.d4 import campaign
    return campaign.command(args)


def register(subparsers):
    parser = subparsers.add_parser("d4", help="plan, run or audit a reserved D4 CPU ecology campaign")
    parser.set_defaults(handler=dispatch)
    commands = parser.add_subparsers(dest="operation", required=True)
    for name, help_text in (
        ("validate", "check a duet.d4.cpu.v1 JSON request and reservations without writing"),
        ("plan", "show matched CPU assignments and maximum work without writing"),
        ("run", "start a new campaign in a private directory outside the checkout"),
        ("resume", "verify finished worlds, then retry incomplete assignments"),
        ("stop", "stop admitting worlds and let active worlds finish"),
        ("status", "count committed worlds without launching or auditing"),
        ("audit", "verify all native files, joins and optional Autopilot results"),
    ):
        sub = commands.add_parser(name, help=help_text, description=help_text)
        if name in ("validate", "plan", "run"):
            sub.add_argument("request", type=Path, help="versioned D4 JSON file")
        if name not in ("validate", "plan"):
            sub.add_argument("work", type=Path, help="private local D4 campaign directory")
        if name in ("validate", "plan", "run", "resume"):
            sub.add_argument("--registry", type=Path, help="Assist registry for a named custom experiment")
            sub.add_argument("--reserved", type=Path, help="additional excluded keys, one integer per line")
        if name in ("run", "resume"):
            sub.add_argument("--jobs", type=int, choices=range(1, 10), default=1,
                             help="maximum concurrent serial CPU worlds (default 1)")
            sub.add_argument("--limit", type=int, help="start at most this many worlds in this invocation")
