"""Audit equivalent measurements across one or more completed local Duet missions."""
import argparse
import json
import sys
import zlib
from pathlib import Path
from . import check, aggregate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths',nargs='+',type=Path)
    args = parser.parse_args()
    reports = [check(path) for path in args.paths]
    answer=dict(status='pass', aggregate=aggregate(reports), runs=reports,
                limits=['Founders are the distinct survey roots. Other branches share history.',
                        'Counts cover recorded executions, including control replays and overlapping pulses.',
                        'Tick totals include one development per founder, excluding reconstructions, failed attempts and I/O.',
                        'Agreement is on recorded windows and timing statistics, not all unrecorded state.'])
    print(json.dumps(answer,indent=2,sort_keys=True,allow_nan=False))

if __name__ == '__main__':
    try:
        main()
    except (ValueError,OSError,KeyError,TypeError,IndexError,zlib.error) as error:
        print('Cross-check failed.',error,file=sys.stderr)
        sys.exit(2)
