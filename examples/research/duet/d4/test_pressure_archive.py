"""Rebuild the four-block pressure report from public ledgers without running a world."""
from hashlib import sha256
from pathlib import Path
import tempfile
import unittest

from . import audit, pressure as p, run as r
from .expansion import archive

DATA = r.HERE/'data/pressure'
BLOCKS = ('b01', 'b02', 'b03', 'b04')


def duration(rows, left, right):
    """Matched challenge ticks, censored at 14,400. No entry counts as zero."""
    diff = [tests[left]['ticks']-tests[right]['ticks'] for _, _, tests in rows]
    return dict(pairs=len(diff), longer=sum(x > 0 for x in diff), shorter=sum(x < 0 for x in diff),
                equal=diff.count(0), delta=sum(diff),
                mean_delta=round(sum(diff)/len(diff), 6) if diff else None)


def describe(rows):
    """Supplementary comparisons. Keep conditional panels separate from all starts."""
    settled = [x for x in rows if x[0]['active']]
    shared = [x for x in rows if all(y['active'] for y in x[1].values())]
    result = dict(at2400=sum(bool(s['at2400']) for s, _, _ in rows),
                  at4800=sum(bool(s['at4800']) for s, _, _ in rows),
                  settled=len(settled), entered_all_histories=len(shared),
                  fixed_matches_varied=sum(s['bad_96']+s['bad_192'] == 2*s['bad_144'] for s, _, _ in rows),
                  after_fork={}, intact_challenge_ticks={}, latest_minus_intact_ticks={})
    for history in p.HISTORIES:
        counts = {k: sum(d[history][k]-s[k] for s, d, _ in rows) for k in p.TOTALS}
        counts['planned_site_ticks'] = len(settled)*1024*(p.ENTRY-p.SHARED)
        counts['planned_bad_site_ticks'] = sum(
            p.planned(s, d[history]['bands'])-p.SHARED*s['bad_144'] for s, d, _ in settled)
        result['after_fork'][history] = counts
        result['latest_minus_intact_ticks'][history] = {
            str(rate): duration(rows, (history, rate, 'latest'), (history, rate, 'intact'))
            for rate in (8, 16)}
    for a, b in [('permuted', 'ordered'), ('ordered', 'fixed'), ('permuted', 'fixed')]:
        by_rate = {}
        for rate in (8, 16):
            left, right = (a, rate, 'intact'), (b, rate, 'intact')
            by_rate[str(rate)] = dict(all=duration(rows, left, right),
                                      entered_all_histories=duration(shared, left, right))
        result['intact_challenge_ticks'][a+'_vs_'+b] = by_rate
    return result


def restore(root, directory=DATA):
    archive.unpack(r.HERE/'data/expansion/g1/worlds', root, 'g1', 'worlds')
    archive.check(root, BLOCKS, 'worlds')
    rows = []
    for block in BLOCKS:
        src, path = root/block, directory/block
        r.require(p.check(src, path, block) == r.assist.load(path/'audit.json'), 'block summary')
        data = p.records(src, path, block)
        # A separate Python decoder counted directional carriers on the original frames.
        counts = {(x['seed'], x['phase']): x for x in audit.rows(src/'circuits.csv')
                  if x['arm'] == 'rotating_scattered'}
        for s, d, q in data:
            for phase, x in [('entry', d['fixed']), ('normal', q['fixed', 8, 'intact'])]:
                r.require(all(x[k] == int(counts[s['seed'], phase][k]) for k in ('narrow', 'wide')),
                          'reference carriers')
            varied = (8448+2*2048)*s['bad_144'] + 11*2048*(s['bad_96']+s['bad_192'])
            for h in p.HISTORIES:
                target = 57600*s['bad_144'] if h == 'fixed' else varied
                r.require(p.planned(s, d[h]['bands']) == target, 'scheduled exposure')
        rows.extend(data)
    return rows


class PressureArchive(unittest.TestCase):
    def test_reference_and_pooled_ledgers(self):
        receipts = b''.join((DATA/b/'receipt.json').read_bytes() for b in BLOCKS)
        self.assertEqual(sha256(receipts).hexdigest(),
                         '37698b91c71e68212bc773c3a41841c4473d4ecfc49855d7af4830c368d5a8f7')
        with tempfile.TemporaryDirectory() as name:
            rows = restore(Path(name))
        self.assertEqual(len(rows), 512)
        self.assertEqual(p.summarize(rows), r.assist.load(DATA/'pooled.json'))
        self.assertEqual(describe(rows), r.assist.load(DATA/'analysis.json'))
