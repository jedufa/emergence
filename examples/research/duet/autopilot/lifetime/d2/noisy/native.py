"""Define the offers and tables for the shared historical CPU observer."""
import argparse
import json
from pathlib import Path

from ..bit.ledger import draws, below
from ..sampling import native as driver

HERE = Path(__file__).resolve().parent
e, check, base = driver.e, driver.check, driver.base
PLAN = 'bf38828c8ea19f5e1643dd1a80de51219dbd35fbc6938bf2a0dbebbaecf37ef0'
PIN = '43979a2a8e07b9f93160668195a2f5d0fea990082a7953cfca4bc1b396755398'
ARMS = ('k1', 'k2', 'k3', 'collapse', 'sham', 'coin')
NOISE = ('independent', 'burst')
TRIALS = [(name, index) for name in NOISE for index in range(8)]
DOMAIN = 'confidence-live-v1-'


def selection():
    raw = (base.ROOT/'confidence/selected.json').read_bytes()
    check(e.digest(raw) == PIN and e.digest((HERE/'PLAN.md').read_bytes()) == PLAN, 'selection or plan')
    tables = json.loads(raw)
    check(set(tables) == set(ARMS[:3]), 'three signed rules')
    for k in (1, 2, 3):
        table = tables[f'k{k}']
        check(len(table) == 2*k and all(type(x) is int and 1 <= abs(x) <= k for x in table),
              'malformed table')
    return tables


def schedule(name, index):
    check((name, index) in TRIALS, 'unknown panel')
    signs, noise, coins = [draws(DOMAIN+label, index) for label in ('cue', name, 'coin-'+name)]
    cues = []
    for _ in range(3):
        packet = [-1]*10+[1]*10
        for i in range(19, 0, -1):
            j = below(signs, i+1)
            packet[i], packet[j] = packet[j], packet[i]
        cues.extend(packet)
    width = 2 if name == 'burst' else 1
    mask = [int(below(noise, 8) == 0) for _ in range(60//width)]
    return [(cue, mask[t//width], below(coins, 2)) for t, cue in enumerate(cues)]


def message(archive):
    tables = selection()
    fields = [archive['seed'], int(archive['capture']['agent'])]
    fields.extend(x for key in ARMS[:3] for x in tables[key])
    for trial in TRIALS:
        for offer in schedule(*trial):
            fields.extend(offer)
    return (' '.join(map(str, fields))+'\n').encode()


PANEL = driver.Panel(HERE, PLAN, PIN, selection, message)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work', type=Path, required=True, help='fresh private folder outside the checkout')
    cli.add_argument('--workers', type=int, default=2)
    args = cli.parse_args()
    driver.observe(args.work, args.workers, PANEL)
