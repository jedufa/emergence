"""Evaluate distinct parental controllers once per endpoint member on its own inputs."""
from dataclasses import dataclass
import csv
import json
from pathlib import Path

from .. import run as p

HERE = Path(__file__).resolve().parent
PINS = {
    'PLAN.md': '16ae92d36323ac3a3e9d0bc672693cec10086c29a1c7749000c931731b092e2e',
    '../results.json': '332c96f6c816da4737f26971cf92db563a698ad898f547a7229f4c76ed9c9543',
}


@dataclass(frozen=True)
class Birth:
    uid: int
    a: int
    b: int
    i: int
    j: int


def inventory():
    for path, digest in PINS.items():
        p.check(p.digest((HERE/path).read_bytes()) == digest, 'input drift '+path)
    p.verify()
    data = json.loads(p.choices.SOURCE.read_bytes())
    original = {uid: (a, b) for uid, a, b in data['entry']}
    for uid, (x, y) in enumerate(data['donors'], data['first_child']):
        original[uid] = (original[x//2][x%2], original[y//2][y%2])
    keys = sorted({p.pair_key(original[x//2]) for pair in data['donors'] for x in pair})
    index = {pair: i for i, pair in enumerate(keys)}
    by_uid = {uid: index[p.pair_key(pair)] for uid, pair in original.items() if p.pair_key(pair) in index}
    births = {}
    for uid, (x, y) in enumerate(data['donors'], data['first_child']):
        a, b = x//2, y//2
        births[uid] = Birth(uid, a, b, by_uid[a], by_uid[b])
    members = {int(r['uid']): {k: int(v) for k, v in r.items()}
               for r in csv.DictReader((p.HERE/'members.csv').read_text().splitlines()) if int(r['age'])}
    p.check(len(members) == 485 and len(births) == 43746, 'coverage')
    for uid, r in members.items():
        pair = births[uid]
        widths = tuple(len(p.decode(original[k])) for k in (uid, pair.a, pair.b))
        p.check((pair.a, pair.b) == (r['parent_a'], r['parent_b']) and
                widths == (r['width'], r['width_a'], r['width_b']), 'parent or width drift')
    return members, births, keys


def traces():
    for file in sorted(p.choices.DATA.glob('choices-*.txt')):
        for line in file.read_bytes().splitlines():
            uid, n, *values = map(int, line.split())
            if n:
                yield uid, [(values[i], values[i+1], values[i+2:i+9])
                            for i in range(0, len(values), 9)]


def compare(pair, trace):
    d = p.replay(pair, trace)
    p.check(d == p.choices.divergence(pair, trace), 'dense and sparse calculations disagree')
    return d


def calculate(members, births, keys, cached=None):
    """With a cache, recheck both actual parents and one rotating alternative per focal case."""
    w = (len(keys)+7)//8
    matches, table = {}, []
    for t, (uid, trace) in enumerate(traces()):
        left, right = births[uid].i, births[uid].j
        r = members[uid]
        p.check(uid not in matches and r['age'] == len(trace), 'unexpected exposure')
        if cached is None:
            values = [compare(key, trace) for key in keys]
            flags = [d == 0 for d in values]
            actual = (values[left], values[right])
        else:
            body = bytes.fromhex(cached[uid])
            mask = int.from_bytes(body, 'little')
            p.check(len(body) == w and mask < 1 << len(keys), 'noncanonical bitset')
            flags = [bool(mask & (1 << i)) for i in range(len(keys))]
            values = {i: compare(keys[i], trace) for i in {left, right, t % len(keys)}}
            p.check(all((d == 0) == flags[i] for i, d in values.items()), 'cached result drift')
            actual = (values[left], values[right])
        p.check(actual == (r['first_a'], r['first_b']), 'immediate departures')
        matches[uid] = flags
        packed = sum(int(hit) << i for i, hit in enumerate(flags)).to_bytes(w, 'little')
        table.append(dict(uid=uid, bits=packed.hex()))
    p.check(list(matches) == list(members), 'member coverage')
    return matches, p.choices.table(table)
