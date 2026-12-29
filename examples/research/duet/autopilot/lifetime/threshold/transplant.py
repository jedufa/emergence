"""Two selected donor circuits. Only their private updates run on a live fixture."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

from . import fixture as f, orientation as o

check, e, HERE = f.check, f.e, f.HERE
DONORS = (1793063122, 1793407731)


def customize(cu, header, directory, alternate):
    f.customize(cu, header, directory, alternate)
    src = directory.parent.parent/'autopilot/lifetime/ecology/probe.cpp'
    # Scent falls by one on the native site step. Allow all [-16,127].
    text = e.opening.replace(src, src.read_text(), '65+64*cue', '65+4*cue')
    src.write_text(e.opening.replace(src, text, 'features[8]==16*cue', 'features[8]==cue'))


def build(work, mode):
    source = HERE/'transplant.cpp'
    exe = e.opening.build(work, mode, source, customize=customize)
    files = f.census.stamp(exe, mode, source, (
        '../threshold/fixture.py', '../threshold/TRANSPLANT.md', '../threshold/transplant.py',
        '../ecology/run.py', '../living/native.py', 'census.py'))
    return exe, e.digest(files)


def observe(exe, item, cap, spot=None):
    p = item['person']
    strands, width, *_ = f.census.p.decode(cap)
    data = [p['energy'], *p['policy']]
    for side in strands:
        data.extend([f.census.p.OFFSETS.index(len(side)), *side])
    data.extend(p['hidden'])
    data.extend(spot if spot else (-1, 0))
    raw = subprocess.check_output([exe, exe.parent/'observer'], input=' '.join(map(str, data)),
                                  text=True, timeout=60)
    paths = {}
    for line in raw.splitlines():
        name, *v = line.split()
        if name in ('train', 'query'):
            key = name+v[0]
            check(key not in paths, 'duplicate transfer path')
            paths[key] = []
        else:
            check(name == 'step', 'missing step')
            paths[key].append(list(map(int, v)))
    return paths


def step(row, person, genes, t, cue, stock, energy, health, hidden, site, good, silent=False):
    d = e.unpack(row, len(hidden))
    check((d['uid'], d['age'], d['tick'], d['site'], d['cue'], d['before'],
           d['health'], d['hidden'], d['good']) == (1, t, t, site, cue, energy, health, hidden, good),
          'transplant identity or state')
    check(d['stock'] == stock if stock else d['stock'] > 64, 'stock availability')
    # Use the full scent value and compensate the native pre-selection energy debit.
    features = d['features'].copy()
    check(features[8] == cue and features[:4] == [32, e.clip((energy-d['fee'])//8-16),
          e.clip(health//4-16), e.clip(d['stock']//4-16)] and
          features[10:15] == [t//8-16, 16, 16, 16, 32*(t % 2)-16], 'input drift')
    features[1] = e.clip(energy//8-16)
    offset = [0 if silent else 96*sum(e.sign(h)*genes[i*(i+9)+2+k]
                                      for i, h in enumerate(hidden)) for k in range(7)]
    scores = o.s.source.dot(person['policy'], features, offset)
    action = scores.index(max(scores))
    check(scores == d['scores'] and action == d['action'], 'donor readout mismatch')
    dx, dy = {1:(0, -1), 2:(1, 0), 3:(0, 1), 4:(-1, 0)}.get(action, (0, 0))
    check(d['destination'] == (site%32+dx)%32 + 32*((site//32+dy)%32), 'movement destination')
    charge = (1+d['terrain'])*int(1 <= action <= 4)
    intake = 7*(1 if good else -1)*int(action == 5)
    check(d['fee'] in (0, 1) and d['move'] == charge and d['intake'] == intake and
          d['after'] == energy-d['fee']-int(action != 0)-charge+intake and
          d['remaining'] <= health and d['alive'] == int(d['after'] > 0 and d['remaining'] > 0),
          'physical ledger')
    check(d['updated'] == (e.next_hidden(genes, hidden, d['after']) if d['alive'] else hidden),
          'feedback mismatch')
    return d


def audit(paths, item, cap):
    p = item['person']
    m, _, _, genes, _, _ = o.s.resolution(cap, p['policy'])
    states, orders = [], []
    for i in (0, 1):
        energy, health, h, site = p['energy'], 96, p['hidden'], 0
        alive, history = True, []
        for t, row in enumerate(paths['train'+str(i)]):
            check(alive and t < 2, 'extra training step')
            d = step(row, p, genes, t, -16, 0, energy, health, h, site, int(i == t))
            energy, health, h, alive = d['after'], d['remaining'], d['updated'], d['alive']
            site = d['destination']
            history.append(d)
        check(len(history) == 2 or not alive, 'missing offer')
        states.append((energy, health, h, site))
        orders.append(history)
    exposed = all(len(path) == 2 and all(r['action'] == 5 and r['alive'] for r in path)
                  for path in orders)
    result = dict(seed=item['seed'], donor=p['uid'], exposed=exposed, switches=[], thresholds=[])
    if not all(path[-1]['alive'] for path in orders):
        check(set(paths) == {'train0', 'train1'}, 'revived subject')
        return result
    check(set(paths) == {'train0', 'train1', 'query0', 'query1'}, 'query coverage')
    n = len(paths['query0'])
    check(5 <= n == len(paths['query1']) and n in (5, 9), 'probe coverage')
    if exposed:
        check(states[0][:2] == states[1][:2], 'unmatched physiology')
    slopes = p['policy'][8::16]
    neutral = {}
    for j, stock in enumerate((8, 16, 32, 64, 0)):
        steps = [step(paths['query'+str(i)][j], p, genes, 2, 0, stock, *states[i], 1)
                 for i in (0, 1)]
        if not exposed:
            continue
        neutral[stock] = steps
        check(steps[0]['features'] == steps[1]['features'], 'different physical observations')
        tables = {}
        for i, d in enumerate(steps):
            tables[i] = [o.s.native.winner([q+m*c for q, m in zip(d['scores'], slopes, strict=True)])
                         for c in o.s.LEVELS]
        mids = [c for c, a, b in zip(o.s.LEVELS, *tables.values(), strict=True) if {a, b} == {0, 5}]
        if mids:
            result['switches'].append(dict(stock=stock, cue=mids[0], count=len(mids)))
        hit = o.shifted(tables, (0, 1), m)
        if hit:
            result['thresholds'].append(dict(stock=stock, **hit))
    if n == 9:
        case = result['switches'][0]
        real, muted = [], []
        for i in (0, 1):
            order = paths['query'+str(i)]
            probes = []
            for j in range(4):
                state = states[1-i if j == 2 else i]
                probes.append(step(order[5+j], p, genes, 2, case['cue'], case['stock'],
                                   *state, 1, silent=j == 3))
            original = neutral[case['stock']][i]
            expected = original['features'].copy()
            expected[8] = case['cue']
            check(all(d['features'] == expected for d in probes), 'unmatched physical inputs')
            check(probes[0]['scores'] == [x + case['cue']*w for x, w in
                  zip(original['scores'], slopes, strict=True)], 'scent fork mismatch')
            check(probes[0] == probes[1], 'sham changed action')
            real.append(probes)
            muted.append(probes[3]['scores'])
        check({side[0]['action'] for side in real} == {0, 5}, 'no native rest/gather shift')
        check(all(side[2] == real[1-i][0] for i, side in enumerate(real)), 'exchange mismatch')
        check(muted[0] == muted[1], 'silent mismatch')
        result['winners'] = [[d['action'] for d in side] for side in real]
    return result


def verify(folder=HERE, *, record=False, replay=False):
    original = json.loads((HERE/'order.json').read_bytes())
    check(tuple(dict.fromkeys(r['seed'] for r in original['cases'])) == DONORS, 'donor selection')
    donors = [(item, cap) for item, cap in o.entries() if item['seed'] in DONORS]
    check(len(donors) == 2, 'donor coverage')
    path = folder/'transfer.json'
    if replay or record:
        paths, stamps = {}, {}
        for mode in f.census.BUILDS:
            with tempfile.TemporaryDirectory() as work:
                exe, stamps[mode] = build(Path(work), mode)
                for item, cap in donors:
                    first = observe(exe, item, cap)
                    result = audit(first, item, cap)
                    if result['switches']:
                        case = result['switches'][0]
                        final = observe(exe, item, cap, (case['stock'], case['cue']))
                        check({k: v[:5] for k, v in final.items()} == first, 'nonrepeatable probe')
                    else:
                        final = first
                    key = str(item['seed'])
                    check(paths.setdefault(key, final) == final, 'native builds differ')
        receipt = dict(paths=paths, stamps=stamps)
    else:
        receipt = json.loads(path.read_bytes())
    summary = [audit(receipt['paths'][str(r['seed'])], r, cap) for r, cap in donors]
    check(all(bool(row['switches']) == ('winners' in row) for row in summary), 'missing replay')
    receipt['summary'] = summary
    body = (json.dumps(receipt, sort_keys=True, separators=(',', ':'))+'\n').encode()
    if record:
        e.late.save(path, body)
    check(path.read_bytes() == body, 'transfer drift')
    return summary


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument('--record', action='store_true')
    mode.add_argument('--replay', action='store_true')
    print(verify(**vars(cli.parse_args())))
