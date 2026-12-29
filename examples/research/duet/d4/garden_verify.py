"""Recompute garden costs and movement-free hazard exposure without C++."""
import csv
from functools import cache
from hashlib import sha256
from pathlib import Path

from engine.tw_rngv2.philox import philox4x32_10
from tools.assist.research import require


def rotate(x, n):
    return ((x << n) | (x >> (32-n))) & 0xffffffff


def draw(key, domain, subject, op):
    # W32 counter address, with zero high words and draw index zero.
    return philox4x32_10((subject ^ rotate(op, 17), rotate(domain, 7),
                          domain ^ rotate(op, 23), rotate(subject, 13)), key)


def fold(block):
    x, y, z, w = block
    return x ^ y ^ z ^ w


def fee_draw(seed, uid, t):
    # Fresh fixture has world UID one, native RNG epoch three, initial tick zero.
    a = seed ^ rotate(1, 13) ^ rotate(t, 3) ^ 0x9e3779b9 ^ 3
    b = rotate(seed, 11) ^ rotate(1, 19) ^ rotate(t, 9) ^ 0xbb67ae85
    a = (a+rotate(b, 15)) & 0xffffffff
    b ^= rotate(a, 21)
    a = (a+rotate(b, 9)) & 0xffffffff
    return fold(draw((a, b), 0x71d2c0, uid, 0)) & 127


def check(folder: Path):
    @cache
    def fees(seed, fixture):
        return [fee_draw(seed, fixture+5, t) for t in range(192)]

    @cache
    def sites(seed):
        return sorted(range(1024), key=lambda s: sha256(f'd4/garden/v1/{seed}/{s}'.encode()).digest())[:4]

    @cache
    def hazard(field, patch):
        return (fold(draw((field, 1), 0xd4000001, patch, 0)) & 1023) < 384

    @cache
    def risks(field, site, test):
        row, col = site//64, (site % 32)//2
        origin = 16*row+col
        patches = []
        for i in range(3):
            a, b, _, _ = draw((field, 1), 0xd4000002, 0, i)
            for phase in range(64):
                if test == 'front':
                    # One sweep per block. Each band advances at its own fourth tick.
                    p = 16*row+(col+i+(phase >= 4*(row+1))) % 16
                elif test == 'remap':
                    p = ((a | 1)*origin+b) % 256
                else:
                    p = origin
                patches.append(hazard(field, p))
        return patches

    counts = dict(rows=0, decisions=0, paid=0, stationary_rows=0,
                  stationary_decisions=0, stationary_risk=0)
    with (folder/'garden.csv').open() as src:
        for x in csv.DictReader(src, strict=True):
            seed, field, site, k, w, n, paid, moves, risk = (
                int(x[key]) for key in 'seed field site fixture width ticks paid moves risk'.split())
            require(0 <= k < 4 and 0 <= w <= 6 and 0 < n <= 192 and 0 <= moves <= n and
                    0 <= risk <= n and x['test'] in ('return', 'front', 'remap') and
                    site == sites(seed)[k], 'fixture')
            require(paid == sum(v < w for v in fees(seed, k)[:n]), 'width charge')
            counts['rows'] += 1
            counts['decisions'] += n
            counts['paid'] += paid
            if not moves:
                require(risk == sum(risks(field, site, x['test'])[:n]), 'stationary exposure')
                counts['stationary_rows'] += 1
                counts['stationary_decisions'] += n
                counts['stationary_risk'] += risk
    require(counts['rows'] > 0, 'empty garden')
    return counts
