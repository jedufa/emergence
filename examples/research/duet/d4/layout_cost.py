"""One-worker D4 site cost with independent boundary probes. No population."""
import argparse
import csv
from functools import cache
from hashlib import sha256
import json
from pathlib import Path
import platform
from statistics import quantiles
import subprocess
from tempfile import TemporaryDirectory

from engine.tw_rngv2.philox import philox4x32_10
from . import run as r
from .garden_verify import draw, fold, rotate

SEED, FIELD = 3957669562, 0xd4ca1000
ARMS = {
    # slow renewal, hidden, season, structure geometry (-1 direct), rotation interval
    'baseline': (0, 0, 0, -1, 8), 'slow': (1, 0, 0, -1, 8),
    'hidden': (0, 1, 0, -1, 8), 'seasons': (0, 0, 64, -1, 8),
    'fixed': (1, 1, 0, -1, 8), 'seasonal_fixed': (1, 1, 64, -1, 8),
    'table_fixed': (1, 1, 0, 0, 8), 'scattered': (1, 1, 0, 1, 8),
    'rotating': (1, 1, 0, 2, 8), 'rotating_scattered': (1, 1, 0, 3, 8),
    'both17': (1, 1, 0, 3, 17), 'both17_seasonal': (1, 1, 64, 3, 17),
}
SIZES = ('native_row config habitat layout address_tables d4_header layout_extension').split()
TIMES = ('update_cpu', 'update_wall', 'quality_cpu', 'quality_wall')


@cache
def permutation(n, domain):
    p = list(range(n))
    for j in range(n, 1, -1):
        attempt = 0
        while True:
            x = fold(draw((FIELD, 1), domain, j-1, attempt))
            if x >= 2**32 % j:
                break
            attempt += 1
        p[j-1], p[x % j] = p[x % j], p[j-1]
    return p


def rank(i, t, hidden, epoch, geometry, rate):
    if not hidden:
        phase = t % 2
        offset = fold(draw((SEED, 1), 0x71d114, i, phase)) % 8
        block = (t//2 + offset)//8
        # The last Philox address coordinate (draw number) is phase.
        d = 0x71d115
        counter = (i ^ rotate(block, 17), rotate(d, 7) ^ rotate(phase, 29),
                   d ^ rotate(block, 23), rotate(i, 13) ^ rotate(phase, 5))
        return fold(philox4x32_10(counter, (SEED, 1))) % 1024
    if geometry in (1, 3):
        i = permutation(1024, 0xd4000003)[i]
    y, x = divmod(i, 32)
    patch = 16*(y//2)+x//2
    if geometry in (2, 3):
        ring = permutation(256, 0xd4000004)
        patch = ring[(ring.index(patch)+t//rate) % len(ring)]
    return fold(draw((FIELD, 1), 0xd4000001, patch, epoch)) % 1024


@cache
def probe(slow, hidden, period, geometry, rate):
    signature = 0
    for t in (0, 1, 7, 8, 16, 17, 63, 64, 2047, 2048, 4351, 4352, 57599, 57600, 71999):
        epoch = t//period if period else 0
        a = SEED ^ rotate(1, 13) ^ rotate(t, 3) ^ 0x9e3779b9 ^ 3
        b = rotate(SEED, 11) ^ rotate(1, 19) ^ rotate(t, 9) ^ 0xbb67ae85
        a = (a+rotate(b, 15)) % 2**32
        b ^= rotate(a, 21)
        a = (a+rotate(b, 9)) % 2**32
        for i in (0, 1, 2, 7, 8, 30, 31, 32, 63, 64, 143, 513, 701, 992, 1023):
            quality = rank(i, t, hidden, epoch, geometry, rate)
            stock, waste = (i+t) % 64, max(0, (i+t) % 128-1)
            g = 1+draw((a, b), 0x30, i, 0)[1] % 4+(i % 4 == 0)-waste//32
            if period:
                g += 1 if ((i+FIELD)//8+epoch) % 2 else -1
            # At terrain 0..3 the minimum carrying capacity (72) cannot bind here.
            food = stock+max(0, (g+1)//2 if slow and stock < 32 else g)
            signature = (1000003*signature + 128*quality + food) % 2**64
    return signature


def quartiles(values):
    return [round(x, 4) for x in quantiles(values, n=4, method='inclusive')]


def audit(work):
    rec = json.loads((work/'receipt.json').read_text())
    ticks = rec['ticks']
    sizes = rec['bytes']
    r.require(rec['mode'] in ('main', 'alt') and 128 <= ticks <= 4096 and ticks % 128 == 0
              and rec['trials'] == r.digest(work/'trials.csv')
              and [sizes[k] for k in SIZES] == [265472, 12, 4128, 10288, 6144, 24, 8],
              'timing receipt or W32 storage')
    with (work/'trials.csv').open() as f:
        rows = list(csv.DictReader(f, strict=True))
    groups = {k: [] for k in ARMS}
    counts, stocks, hazards = {}, {}, {}
    n = len(ARMS)
    r.require(len(rows) == n*n, 'incomplete square')
    for index, row in enumerate(rows):
        rep, pos = divmod(index, n)
        k = row.pop('arm')
        x = {name: int(v) for name, v in row.items()}
        order = (0, 1, 11, 2, 10, 3, 9, 4, 8, 5, 7, 6)
        r.require(k == list(ARMS)[(order[pos]+rep) % n] and (x['round'], x['position']) == (rep+1, pos)
                  and all(x[t] > 0 for t in TIMES), 'counterbalancing or duration')
        spec = tuple(x[name] for name in ('regen', 'hidden', 'period', 'geometry', 'rate'))
        slow, hidden, p, geometry, rate = spec
        r.require(spec == ARMS[k] and x['probe'] == probe(*spec)
                  and x['env_bytes'] == sizes['habitat' if geometry < 0 else 'layout']
                  and x['updates'] == 1024*ticks and x['queries'] == 256*ticks
                  and 0 < x['bad'] < x['queries'] and 0 < x['food'] <= 69*x['updates'],
                  'arm, probe, storage or work')
        key = (hidden, p if hidden else 0, max(geometry, 0), rate)
        r.require(stocks.setdefault((slow, p), x['food']) == x['food'] and
                  hazards.setdefault(key, x['bad']) == x['bad'], 'unrelated switch or replay drift')
        counts[k] = [x['food'], x['bad'], x['probe']]
        groups[k].append(x)
    results = {}
    for k, trials in groups.items():
        stats = {t: quartiles(x[t]/x['updates' if t.startswith('update') else 'queries']
                              for x in trials) for t in TIMES}
        for t in ('update_cpu', 'quality_cpu'):
            stats[t+'_over_fixed'] = quartiles(x[t]/ref[t] for x, ref in zip(trials, groups['fixed']))
        results[k] = stats
    cpu, wall = [sum(x[t] for trials in groups.values() for x in trials for t in TIMES
                     if t.endswith(suffix)) for suffix in ('cpu', 'wall')]
    return dict(trials=n*n, probe_pairs=n*225, cpu_ns=cpu, wall_ns=wall,
                wall_over_cpu=round(wall/cpu, 4), quartiles=results,
                checksum=sha256(json.dumps(counts, sort_keys=True).encode()).hexdigest())


def run(work, mode, ticks):
    r.require(not work.is_relative_to(r.REPO), 'external directory required')
    work.mkdir(parents=True)
    with TemporaryDirectory(dir=work) as tmp:
        exe = r.build(Path(tmp), mode, 'layout_cost.cpp')
        sizes, csv_text = subprocess.check_output([exe, str(ticks)], text=True).split('\n', 1)
        (work/'trials.csv').write_text(csv_text)
        r.emit(work/'receipt.json', dict(
            mode=mode, ticks=ticks, bytes=dict(zip(SIZES, map(int, sizes.split()), strict=True)),
            machine=platform.machine(), compiler=subprocess.check_output(
                ['g++', '-dumpfullversion'], text=True).strip(),
            binary=r.digest(exe), sources=r.digest(exe.with_suffix('.sources')),
            driver=r.digest(Path(__file__)), trials=r.digest(work/'trials.csv')))
    r.emit(work/'summary.json', audit(work))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('work', type=Path)
    cli.add_argument('--mode', choices=('main', 'alt'), default='main')
    cli.add_argument('--ticks', type=int, default=1024)
    cli.add_argument('--verify', action='store_true')
    a = cli.parse_args()
    folder = a.work.resolve()
    if not a.verify:
        if a.ticks % 128 or not 128 <= a.ticks <= 4096:
            cli.error('ticks must be a multiple of 128 in 128..4096')
        run(folder, a.mode, a.ticks)
    summary = audit(folder)
    r.require(summary == json.loads((folder/'summary.json').read_text()), 'summary drift')
    print(summary['checksum'], 'wall/cpu', summary['wall_over_cpu'])
