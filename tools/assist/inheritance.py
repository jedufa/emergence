"""Compact D5 actual-choice and fork audit on the selected historical survivor."""
import argparse
import csv
from io import StringIO
import json

from . import ROOT, encode
from .reversal import PILOT, digest, read

BASE = PILOT/'lifetime'
PIN = '8579cef90954f01f0dc3618b047d43c5912f02826c27b96a85fc3ef080a94da1'


def check(ok, label):
    if not ok:
        raise ValueError(f'controller transmission audit: {label}')


def inventory(root):
    """Match both public manifests and pin the complete two-study data and code."""
    source = json.loads(read(root/'SOURCE_MANIFEST.json', 2**24))['files']
    files = {r['path']: r for r in source}
    check(len(files) == len(source), 'duplicate source path')

    def validate(path):
        item = files.get(path.as_posix())
        check(item, 'missing source record')
        body = read(root/path)
        check(len(body) == item['bytes'] and digest(body) == item['sha256'], 'source drift '+path.name)
        return body

    lines = validate(PILOT/'RELEASE.sha256').decode().splitlines()
    release = {p: value for value, p in (s.split('  ', 1) for s in lines)}
    check(len(release) == len(lines), 'duplicate Autopilot path')
    hashes = {}
    for folder in ('inheritance', 'transmission'):
        study = BASE/folder
        check(not (root/study).is_symlink() and not (root/study/'data').is_symlink(), 'study symlink')
        for path in (root/study).rglob('*'):
            if not (path.is_file() and (path.suffix in ('.hpp', '.py') or path.parent.name == 'data')
                    and not path.name.startswith('test_')):
                continue
            name = path.relative_to(root)
            value = digest(validate(name))
            check(release.get(name.relative_to(PILOT).as_posix()) == value, 'Autopilot drift '+path.name)
            hashes[name.relative_to(BASE).as_posix()] = value
    check(digest(encode(hashes).encode()) == PIN, 'changed study inventory')
    return len(hashes)


def audit(args):
    count = inventory(ROOT)
    from examples.research.duet.autopilot.lifetime.inheritance import last, payoff, run
    from examples.research.duet.autopilot.lifetime.transmission import run as transmissions
    outcomes = run.verify(full=args.replay)
    cases = last.inspect()
    check(json.loads((run.DATA/'last.json').read_bytes()) == cases, 'last match records')
    impact = payoff.verify()
    exposure = outcomes['overall']
    check(len(cases) == exposure['unmatched'] == sum(impact[k] for k in ('gains', 'losses', 'ties')),
          'fork coverage')
    if args.replay:
        transmissions.verify()
        check(inventory(ROOT) == count, 'inventory changed during replay')
    result = dict(ok=True, backend='cpu', study='frozen-controller-transmission',
                  pinned_inputs=count, world=outcomes['seed'], entry=outcomes['entry'],
                  verification='scalar recount of all factual and silent choices plus ' +
                  ('every alternative and all transmission tables' if args.replay else
                   'all entry alternatives for the first unmatched case'),
                  scope='One selected survivor. Matched histories use fixed body inputs. '
                        'One-tick gains cannot establish fitness or learning.',
                  endpoint=exposure, immediate=impact)
    if args.case is not None:
        def rows(file):
            return csv.DictReader(StringIO((run.DATA/file).read_text()))
        row = next((r for r in rows('individuals.csv') if int(r['uid']) == args.case), None)
        check(row is not None, 'UID absent from the endpoint')
        result['case'] = {k: (int(v) if v else None) for k, v in row.items()}
        example = next((r for r in cases if r['uid'] == args.case), None)
        if example:
            result['case'].update(competitors=len(example['rivals']), choice_scores=example['scores'],
                                  rival_scores=example['rivals'][0]['scores'],
                                  physical=[{k: int(v) for k, v in vrow.items()}
                                            for vrow in rows('payoffs.csv') if int(vrow['uid']) == args.case])
    if args.full:
        result.update(present=outcomes['present'], absent=outcomes['absent'],
                      unmatched=[c['uid'] for c in cases], evidence=outcomes['hashes'])
    return result


def register(modes):
    cmd = modes.add_parser('inheritance', help='audit D5 controller transmission and endpoint choices')
    cmd.add_argument('--case', type=int, metavar='UID', help='show one endpoint UID and any paired outcomes')
    cmd.add_argument('--full', action='store_true', default=argparse.SUPPRESS)
    cmd.add_argument('--replay', action='store_true', help='slow independent scalar check of all alternatives')
    cmd.set_defaults(handler=audit)
