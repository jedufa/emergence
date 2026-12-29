"""Withhold inherited changes in detached descendants of a single introduced family."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from math import sqrt
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from ...records import digest, integer, load, require, unseal
from . import fresh, source

FRESH_SHA = '199230911e6de64b3a7c1a27b79ac33cd37d706513e47e764a8188bace610354'


def change(path, old, new):
    text = path.read_bytes().decode('utf-8')
    require(text.count(old) == 1, 'lineage source pattern differs')
    path.write_bytes(text.replace(old, new).encode('utf-8'))


def helper(folder):
    for name, digest in fresh.FRESH_INPUTS.items():
        root = source.BASE / 'fixtures' if name in ('sim.cpp', 'source.hpp', 'census.sha256') else source.HERE
        raw = (root/name).read_bytes()
        require(sha256(raw).hexdigest() == digest, 'input changed')
        if name.endswith(('.cpp', '.hpp')):
            (folder/name).write_bytes(raw)
    # Instrument the pinned copies only. Keep both mutation draws even when
    # discarding the proposed edit. No family marks exist in the recipients.
    trial, main = folder/'trial.cpp', folder/'fresh.cpp'
    change(trial, 'enum Mark', 'bool hold_family = false;\nenum Mark')
    change(trial, 'if (valid(candidate))',
           'if (valid(candidate) && !(hold_family && (p.marks[j]&kin)))')
    change(main, '    introduce(p,g.actual.slot,g,word);',
           '    assert(!hold_family);\n    hold_family=true;\n    introduce(p,g.actual.slot,g,word);')
    change(main, '    std::cout << p.measure();',
           '    std::cout << p.measure();\n    hold_family=false;')
    path = folder / 'lineage'
    subprocess.run(['c++', '-std=c++17', '-O3', str(main), '-o', str(path)], check=True, timeout=180, capture_output=True)
    return path, {p.name: sha256(p.read_bytes()).hexdigest() for p in (trial, main)}



def validate(pair, copy):
    for k in ('gain', 'populations', 'census_sha256', 'donor', 'recipient'):
        require(pair[k] == copy[k], 'history changed')
    require(len(copy['trials']) == len(pair['trials']) == 32, 'wrong pair size')
    for actual, held in zip(pair['trials'], copy['trials']):
        require(held[0] == held[1] and held[3] == held[4], 'tracker changed')
        require(held[6:12] == held[12:18], 'silent copy differs')
        require(actual[18] == held[18], 'undo control changed')
    return dict(donor=pair['donor'], recipient=pair['recipient'], raw=copy['raw_sha256'],
                trials=copy['trials'])


def estimate(scores, m):
    # All scores are integer numerators, one per pair. Derive uncertainty
    # across pairs, including for the interaction with the original policy.
    n, total = len(scores), sum(scores)
    require(n > 1 and m > 0, 'too few pairs or continuations')
    spread = n * sum(x*x for x in scores) - total*total
    se = sqrt(spread/(n-1))/(n*m)
    mean = total/(n*m)
    return dict(mean=mean, se=se, interval=[mean-1.96*se, mean+1.96*se],
                positive=sum(s > 0 for s in scores), negative=sum(s < 0 for s in scores),
                tied=scores.count(0))


def arm(rows, offset, part):
    flags = [[(int(bool(r[offset])), int(bool(r[offset+6]))) for r in p['trials'][part]]
             for p in rows]
    totals = dict(edited=sum(e for rr in flags for e, b in rr),
                  parent=sum(b for rr in flags for e, b in rr), matched=sum(map(len, flags)))
    return totals, [sum(e-b for e, b in rr) for rr in flags]


def compare(normal, held, k, part):
    require([p['donor'] for p in normal] == [p['donor'] for p in held], 'different assignments')
    n = len(range(32)[part])
    h, hs = arm(held, k, part)
    a, scores = arm(normal, k, part)
    require(a['matched'] == h['matched'] == n*len(held), 'unmatched trials')
    return dict(held=h, normal=a, held_effect=estimate(hs, n), normal_effect=estimate(scores, n),
                change=estimate([x-y for x, y in zip(hs, scores)], n))


def build(study, jobs=1, details=False):
    integer(jobs, 1, 8)
    doc = load(study)
    study_data = unseal(doc, 'retrospect.fresh')
    require(doc['sha256'] == FRESH_SHA, 'expected the pinned detailed fresh study')
    pairs = study_data['pairs']
    eligible = [(i, p) for i, p in enumerate(pairs) if p['trials']]
    require(len(eligible) == 245 and len(pairs) == 1024, 'wrong denominator')

    def test(item):
        i, pair = item
        copy = fresh.decode(fresh.capture(binary, i), i)
        return validate(pair, copy)

    with TemporaryDirectory() as name:
        binary, digests = helper(Path(name))
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            held = list(pool.map(test, eligible))

    normal = [p for _, p in eligible]
    parts = (('combined', slice(None)), ('young', slice(16)), ('mature', slice(16, None)))
    summary = {str(t): {age: compare(normal, held, k, part) for age, part in parts}
               for t, k in ((512, 0), (4096, 3))}
    report = dict(status='COMPLETE', design='exploratory paired reanalysis',
                  input_digest=doc['sha256'], source=digests, eligible=len(held), summary=summary,
                  pairs_sha256=digest(held))
    if details:
        report['pairs'] = held
    return report
