"""Only these two studies can run. No executable, flag or path comes from an adviser."""
import argparse
from pathlib import Path

from mechanism.study import study
from prospect.survey import survey


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    parser.add_argument('first', type=int)
    parser.add_argument('n', type=int)
    parser.add_argument('jobs', type=int)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--index', type=int)
    parser.add_argument('--audit', action='store_true')
    a = parser.parse_args()
    if a.source is None:
        if not a.audit:
            survey(a.out, a.first, a.n, a.jobs)
        survey(a.out, a.first, a.n, a.jobs, audit=True)
    else:
        survey(a.source, a.first, a.n, a.jobs, audit=True)
        if not a.audit:
            study(a.source, a.out, a.index, a.jobs)
        study(a.source, a.out, a.index, a.jobs, audit=True)


if __name__ == '__main__':
    main()
