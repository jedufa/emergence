"""Local supervisor. There is deliberately no default provider or profile discovery."""
import argparse
import contextlib
import json
import os
from pathlib import Path
import signal
import sqlite3

from prospect.build import ROOT
from .ledger import get, writer
from .manager import audit, fingerprints, supervise
from .report import status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'status', 'audit'))
    parser.add_argument('root', type=Path)
    parser.add_argument('--review', type=Path, nargs=2, metavar=('SURVEY', 'MECHANISM'),
                        help='Audit an existing pair in place. Supply its --index.')
    parser.add_argument('--profile', type=Path, help='Opt in for this invocation only.')
    parser.add_argument('--timeout', type=float, default=1800, help='Seconds per consultation including retry')
    parser.add_argument('--after', type=int, default=0, help='Last event sequence seen')
    parser.add_argument('--days', type=int, default=7)
    for name in ('first', 'n', 'campaigns', 'index', 'max_founders', 'extra_ticks'):
        parser.add_argument('--'+name.replace('_', '-'), type=int)
    parser.add_argument('--jobs', type=int, default=2)
    parser.add_argument('--node-seconds', type=int, default=14400)
    parser.add_argument('--daily-seconds', type=int, default=86400)
    parser.add_argument('--min-free-mb', type=int, default=256)
    args = parser.parse_args()
    root = args.root.resolve()
    if root.is_relative_to(ROOT.parents[3]):
        parser.error('Choose an output root outside this checkout.')
    if args.action == 'status':
        with contextlib.closing(sqlite3.connect((root/'manager.sqlite').as_uri()+'?mode=ro', uri=True)) as db:
            db.row_factory = sqlite3.Row
            print(json.dumps(status(db, args.after, args.days), indent=2))
        return 0
    if not (1 <= args.jobs <= 16 and 1 <= args.node_seconds <= 86400 and
            args.daily_seconds >= args.node_seconds and args.min_free_mb >= 0):
        parser.error('Invalid job, time or disk bounds')
    os.umask(0o077)
    with writer(root) as (db, lock):
        if args.action == 'audit':
            audit(db, root)
            return 0
        cfg = get(db, 'config') or dict(first=7820, n=8, index=0, campaigns=1, review=None,
                                        max_founders=128, extra_ticks=20000000)
        for key in cfg.copy():
            if key != 'review' and getattr(args, key, None) is not None:
                cfg[key] = getattr(args, key)
        if args.review:
            if args.index is None:
                parser.error('--review needs the original --index')
            cfg['review'] = [str(x.resolve()) for x in args.review]
            spec = json.loads((args.review[0]/'plan.json').read_bytes())
            cfg.update(first=spec['first'], n=spec['n'])
        if not 0 <= cfg['max_founders'] <= 10000 or not 0 <= cfg['extra_ticks'] <= 10**12:
            parser.error('Invalid follow-up budget')
        cfg.update(fingerprints())

        def stop(*_):
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, stop)
        return supervise(db, lock, root, cfg, args)


if __name__ == '__main__':
    raise SystemExit(main())
