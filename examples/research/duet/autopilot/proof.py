"""Publish or compare the complete ranked output of an audited paired campaign."""
import argparse
import contextlib
import fcntl
import json
import os
from pathlib import Path
import zlib

from campaign import TAGS, finish
from coordinator.mission import read
from prospect.build import sha, ROOT
from prospect.sim import encode, require


def fingerprints(folder):
    """Fingerprint decoded measurement files by stage, independent of zlib version."""
    parts = {}
    for path in sorted(folder.rglob('*.z')):
        rel = path.relative_to(folder)
        stream = zlib.decompressobj()
        data = stream.decompress(path.read_bytes())
        require(stream.eof and not stream.unused_data and not stream.unconsumed_tail,
                'damaged measurement')
        parts.setdefault(rel.parts[0], []).append([rel.as_posix(), sha(data)])
    return {stage: dict(files=len(rows), sha256=sha(encode(rows))) for stage, rows in parts.items()}


def report(root):
    """No campaign creation or repair here. Require every control to pass again."""
    fd = os.open(root, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        plans = dict(schema='duet.pair/1', missions={k:read(root/k/'mission.json') for k in TAGS})
        if (root/'campaign.json').exists():
            require(plans == read(root/'campaign.json'), 'outer contract differs')
        with open(os.devnull, 'w') as silent, contextlib.redirect_stdout(silent):
            finish(root, plans, audit=True)
        review = root/'review'
        book = read(review/'book.json')
        test = read(root/'finder/evaluation.json')
        metrics = {k:{name:v for name,v in vals.items() if not isinstance(v, list)}
                   for k,vals in test['metrics'].items()}
        fields = 'id priority category title context lead observed counter verdict'.split()
        return dict(schema='duet.public-result/1', plans=plans,
                    measurements={k:fingerprints(root/k) for k in TAGS},
                    receipt=sha((review/'receipt.json').read_bytes()),
                    revision=book['revision'], totals=read(review/'audit.json')['aggregate'],
                    surveys={k:read(root/k/'samples/run/summary.json') for k in TAGS},
                    detector=dict(sha256=test['lock'],rule=test['rule'],metrics=metrics,
                                  identical=test['identical_decisions']),
                    cases=[{k:c[k] for k in fields} for c in book['book']['cases']])
    finally:
        os.close(fd)


def compare(current, expected):
    different = [k for k in sorted(set(current)|set(expected))
                 if k not in current or k not in expected or encode(current[k]) != encode(expected[k])]
    require(not different, 'published sections differ: '+', '.join(different))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('campaign', type=Path)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument('--compare', type=Path, default=ROOT/'blind/summary.json')
    actions.add_argument('--write', type=Path, help='Create a new summary without replacing an old one')
    args = parser.parse_args()
    found = report(args.campaign)
    if args.write:
        with args.write.open('x', encoding='utf-8') as file:
            json.dump(found, file, sort_keys=True, indent=2, allow_nan=False)
            file.write('\n')
        message = 'Created summary'
    else:
        compare(found, read(args.compare))
        message = 'Matches published summary'
    print(message, found['revision'], len(found['cases']), 'ranked cases')


if __name__ == '__main__':
    main()
