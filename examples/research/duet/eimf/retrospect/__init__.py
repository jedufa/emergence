"""Historical discovery and explanation, isolated from the reference worlds."""
from pathlib import Path
import subprocess

from ..records import encode, load, require, seal, unseal


def configure(parser):
    from .d2 import cli
    from .suffix import DEPTH, BUDGET
    commands = parser.add_subparsers(dest='reader', required=True)
    parser.add_argument('--verify', type=Path, help='recompute and compare with a saved JSON result')
    p = commands.add_parser('explain', help='explain the original Investigator draw using shared inputs')
    p.add_argument('--depth', type=int, default=DEPTH)
    p.add_argument('--budget', type=int, default=BUDGET)
    p.add_argument('--json', action='store_true', help='emit the sealed result instead of a brief')
    p = commands.add_parser('w32', help='rescan both W32 rosters and derive action formulas on CPU')
    p.add_argument('--catalog', action='store_true', help='include every witness and formula')
    p.add_argument('--native', action='store_true', help='also cross-check each probe step in a staged CPU actor')
    p = commands.add_parser('find', help='search a rebuilt W32 catalog without another compilation')
    p.add_argument('file', type=Path)
    p.add_argument('--case', nargs=2, type=int, metavar=('ORIGIN', 'UID'))
    p.add_argument('--formula', help='complete formula digest')
    p.add_argument('--dimension', type=int, choices=range(1, 5))
    p.add_argument('--residual', action='store_true', help='the 215 outside the original scalar template')
    p.add_argument('--limit', type=int, default=5)
    p = commands.add_parser('minimum', help='bound or prove the minimum width of W32 formulas')
    p.add_argument('file', type=Path, help='sealed catalog from w32 --catalog')
    p = commands.add_parser('census', help='reconstruct first appearances in the four-row archive')
    p.add_argument('--start', type=int)
    p.add_argument('--count', type=int)
    p.add_argument('--jobs', type=int, default=1)
    p.add_argument('--limit', type=int, default=5)
    p.add_argument('--work', type=Path, help='external checkpoint directory for census replay')
    p = commands.add_parser('expression', help='screen four-row edits against legal offer sequences')
    p.add_argument('--start', type=int)
    p.add_argument('--count', type=int)
    p.add_argument('--jobs', type=int, default=1)
    p.add_argument('--details', action='store_true')
    commands.add_parser('reentry', help='audit two appearances of the same tracker in 6000154')
    commands.add_parser('lost', help='derive and check the leading recurrent lost formula')
    p = commands.add_parser('opportunities', help='check the first different choice of eight-row gains')
    p.add_argument('--pool', type=int, help='one paired origin, default is both complete cohorts')
    p.add_argument('--jobs', type=int, default=1)
    p.add_argument('--events', action='store_true', help='include the record for each first entrant')
    p = commands.add_parser('eight', help='replay the eight-row study and search all 68 reference rules')
    p.add_argument('--pool', type=int, default=9300249)
    p.add_argument('--include-gains', action='store_true', help='include all gains and retained carriers')
    commands.add_parser('fork', help='reconstruct displacement, parent-copy and memory-swap controls')
    p = commands.add_parser('sweep', help='rank action graphs across a contiguous four-row cohort')
    p.add_argument('--start', type=int, required=True)
    p.add_argument('--count', type=int, required=True)
    p.add_argument('--rule', help='optional tracker, taster, specific start or decimal word')
    p.add_argument('--domain', choices=('free', 'block'), default='free')
    p.add_argument('--limit', type=int, default=5, help='maximum ranked formulas to display')
    cli.configure(commands.add_parser('d2', help='find, compare and trace four-row rules from birth'))
    parser.set_defaults(handler=run)


def _compute(args):
    if args.reader == 'explain':
        from . import explain
        return explain.build(args.depth, args.budget)
    if args.reader == 'd2':
        from .d2 import cli
        return cli.dispatch(args)
    if args.reader == 'sweep':
        from .d2 import sweep
        return sweep.build(args.start, args.count, args.rule, args.domain, args.limit)
    if args.reader == 'fork':
        from .d2 import fork
        return fork.build()
    if args.reader == 'minimum':
        from .w32 import minimum
        return minimum.build(args.file)
    if args.reader == 'census':
        from .d2 import census
        return census.build(args.start, args.count, jobs=args.jobs, limit=args.limit, work=args.work)
    if args.reader == 'expression':
        from .d2 import expression
        return expression.build(args.start, args.count, jobs=args.jobs, details=args.details)
    if args.reader == 'reentry':
        from .d2 import census_audit
        return census_audit.case()
    if args.reader == 'lost':
        from .d2 import lost_rule
        return lost_rule.build()
    if args.reader == 'opportunities':
        from .eight import opportunity
        return opportunity.build(args.pool, jobs=args.jobs, events=args.events)
    if args.reader == 'eight':
        from . import eight
        return eight.build(args.pool, include_gains=args.include_gains)
    from .w32 import discover
    if args.reader == 'find':
        source = unseal(load(args.file), 'retrospect.w32')
        return discover.find(source, args.case, args.formula, args.dimension, args.residual, args.limit)
    return discover.build('native' if args.native else 'dense', args.catalog)


def run(args):
    kind = 'retrospect.' + args.reader
    if args.reader == 'd2':
        kind += '.' + args.d2_action
    # Only explicit CLI arguments can cause work. A saved file never specifies
    # what to run, which paths to open, or how much CPU to consume.
    previous = unseal(load(args.verify), kind) if args.verify is not None else None
    try:
        payload = _compute(args)
    except subprocess.SubprocessError as exc:
        raise ValueError('historical CPU helper failed, check staging and compiler') from exc
    result = seal(kind, payload)
    if args.verify is not None:
        require(encode(payload) == encode(previous), 'historical replay mismatch')
        require(payload.get('status', payload.get('verdict')) != 'UNKNOWN', 'incomplete replay')
        return seal('retrospect.verified', dict(schema=result['schema'], replayed=result['sha256']))
    return result
