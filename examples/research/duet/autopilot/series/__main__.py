"""Plan, run, resume or audit a bounded series of paired local investigations."""
import argparse
import json
from pathlib import Path

from . import design, init, process, progress


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='command', required=True)
    for k in ('plan', 'run', 'status', 'audit'):
        cmd = modes.add_parser(k)
        cmd.add_argument('out', type=Path)
        if k == 'plan':
            for field in ('first','size','index','pairs'):
                cmd.add_argument('--'+field, type=int, required=True)
            cmd.add_argument('--extra-cap', type=int, default=994)
            cmd.add_argument('--max-ticks', type=int)
        if k == 'run':
            cmd.add_argument('--jobs', type=int, default=4)
            cmd.add_argument('--seconds', type=int)
            cmd.add_argument('--batch', type=int)
    a = parser.parse_args()
    if a.command == 'plan':
        result = design(a.first, a.size, a.index, a.pairs, a.extra_cap, a.max_ticks)
        init(a.out, result)
    elif a.command == 'status':
        result = progress(a.out)
    elif a.command == 'audit':
        result = process(a.out, audit=True)
    else:
        result = process(a.out, a.jobs, a.seconds, batch=a.batch)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
