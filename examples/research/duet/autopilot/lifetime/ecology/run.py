"""Live W32 engineering probe. Reconstruct only the four frozen historical keys."""
import argparse
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import subprocess
import tempfile

from examples.research.duet.autopilot.lifetime.longitudinal import run as late

HERE = Path(__file__).resolve().parent
REPO = late.early.REPO
ARCHIVE = late.HERE / 'data/main.jsonl'
ARCHIVE_HASH = 'ecd38ca55b00234c865dc9ebacf3ebfd6ebf178d09fedb1493cb6c1013ebc7ff'
VERSION = 'duet.ecology.v1'
KEYS = (1728100371, 1728220235, 1728295150, 1728310133)
ARMS = ('switch', 'steady', 'scrambled', 'neutral', 'reset', 'sham')
ENTRY = 57600
PERSON = ('uid slot parent_a parent_b age site energy health lifespan uptake '
          'movement width removed').split()
FIELDS = ('tick uid age site destination cue good stock action before fee move '
          'intake after health remaining alive terrain').split()
opening = late.p.stress.driver.old.opening
check, emit = late.check, late.emit


def digest(b):
    return sha256(b).hexdigest()


def assignments():
    raw = ARCHIVE.read_bytes()
    check(digest(raw) == ARCHIVE_HASH, 'historical input drift')
    all_rows = [json.loads(line) for line in raw.splitlines()]
    check([r['seed'] for r in all_rows] == late.early.seeds(), 'historical order')
    selected = [r for r in all_rows if r['roster']][:4]
    check(tuple(r['seed'] for r in selected) == KEYS, 'assignment drift')
    for row in selected:
        late.audit(row, row['seed'])
    return selected


def schedule(seed):
    """No policy RNG or new founding keys. Two orthogonal signs per packet."""
    def draw(label, index):
        return sha256(f'{VERSION}/{seed}/{label}/{index}'.encode()).digest()

    def order(label, values):
        return sorted(values, key=lambda i: (draw(label, i), i))

    a, b = order('duration', (16, 24, 32, 40))[:2]
    first = 1 if draw('polarity', 0)[0] & 1 else -1
    pairs = []
    for packet in range((a + b + 16) // 8):
        for i in order(f'packet/{packet}', range(8)):
            pairs.append((1 if i & 1 else -1, 1 if i & 2 else -1))
    return a, b, first, pairs


def customize(cu, level, directory, alternate):
    # All edits here apply only to opening.build's temporary source tree.
    late.customize(cu, level, directory, alternate)
    src = directory.parent.parent / 'autopilot/lifetime/longitudinal/late.cpp'
    text = opening.replace(src, src.read_text(), 'int main(int argc,char** argv)',
                           'void living_probe(Arena&,const RosterSample&);\n'
                           'int main(int argc,char** argv)')
    anchor = 'keep_state(*z,std::string(argv[1])+".entry");'
    src.write_text(opening.replace(src, text, anchor, anchor + '\n    living_probe(*z,w);'))
    # Renaming the original unused main removes its implicit return.
    unused = src.parent.parent / 'unselected/sample.cpp'
    unused.write_text(opening.replace(unused, unused.read_text(), anchor, anchor + '\n    return 0;'))
    text = opening.replace(cu, cu.read_text(), 'int score_capture[7]{};', '''
struct {
    bool enabled{};
    int calls{},stock{},features[kFeatures]{},scores[kActions]{};
} live_score;
int score_capture[7]{};''')
    text = opening.replace(cu, text, '    int ties = 0;', '''
    if (live_score.enabled) {
        ++live_score.calls;
        live_score.stock=resource[site];
        for (int i=0;i<kFeatures;++i) live_score.features[i]=features[i];
    }
    int ties = 0;''')
    cu.write_text(opening.replace(cu, text, '        if (score > selected_score) {', '''
        if (live_score.enabled) live_score.scores[action]=score;
        if (score > selected_score) {'''))


def source_hash(exe):
    """Hash the actual translation-unit inputs in each disposable build."""
    root = exe.parent / (exe.name + '-source')
    src = HERE.relative_to(REPO) / 'probe.cpp'
    deps = subprocess.check_output(['g++', '-std=c++20', '-DDUET_UNITS=2', '-MM', src],
                                   cwd=root, text=True).replace('\\\n', ' ').split()[1:]
    names = {(root / name).resolve().relative_to(root) for name in deps}
    names.update(HERE.relative_to(REPO) / name for name in ('PLAN.md', 'run.py'))
    return digest(emit({str(name): digest((root / name).read_bytes()) for name in names}))


def exercise(exe, archive):
    seed = archive['seed']
    a, b, polarity, pairs = schedule(seed)
    uid = int(archive['capture']['agent'])
    task = f'{seed} {uid} {a} {b} {polarity}\n' + ''.join(f'{x} {y}\n' for x, y in pairs)
    with tempfile.TemporaryDirectory() as work:
        frame = Path(work) / 'world'
        raw = subprocess.check_output([exe, frame], input=task, text=True)
        meta, cap, roster, *lines = raw.splitlines()
        original = dict(zip(late.early.META, map(int, meta.split(',')), strict=True))
        original.update(capture=dict(zip(late.early.CAP, cap.split(','), strict=True)),
                        roster=[list(map(int, x.split(':'))) for x in roster.split()],
                        frame_sha256=digest(frame.with_suffix('.entry').read_bytes()),
                        prior_sha256=digest(frame.with_suffix('.entry.prior').read_bytes()))
        check(original == archive, f'archived development drift {seed}')
    receipt = dict(seed=seed, uid=uid, frame=original['frame_sha256'], prior=original['prior_sha256'],
                   raw_sha256=digest(raw.encode()), person=None, fixtures=[], paths=[], steps=[])
    if lines == [f'lost {uid}']:
        return receipt
    tag, *values = lines[0].split()
    check(tag == 'entry', 'missing subject')
    data = list(map(int, values))
    person = dict(zip(PERSON, data[:len(PERSON)], strict=True))
    start = len(PERSON)
    person.update(bridge=data[start:start+4], hidden=data[start+4:-112], policy=data[-112:])
    receipt['person'] = person
    index = {}
    paths, fixtures, steps = receipt['paths'], receipt['fixtures'], receipt['steps']
    for line in lines[1:]:
        tag, *values = line.split()
        record = tuple(map(int, values))
        if tag == 'fixture':
            check(not paths and record == (len(fixtures),), 'fixture order')
            fixtures.append([])
        elif tag == 'branch':
            sign, arm = record
            check(0 <= arm < len(ARMS), 'branch index')
            paths.append(dict(sign=sign, arm=ARMS[arm], route=[]))
        elif tag == 'step':
            if not paths:
                check(fixtures and not fixtures[-1], 'duplicate fixture')
                fixtures[-1] = list(record)
            else:
                # Storage deduplication never merges branch denominators.
                if record not in index:
                    index[record] = len(steps)
                    steps.append(list(record))
                paths[-1]['route'].append(index[record])
        else:
            raise ValueError(f'unknown native row {tag}')
    return receipt


def sign(x):
    return int(x > 0) - int(x < 0)


def clip(x):
    return max(-127, min(127, x))


def next_hidden(genes, h, energy):
    # Dense scalar recurrence from the two archived strands, including
    # simultaneous (old-state) reads of every incoming diagonal.
    out = []
    for i, start in enumerate(late.p.OFFSETS[:len(h)]):
        total = sign(genes[start]) * energy
        total += sum(sign(genes[start + 9 + 2*j]) * h[j] for j in range(i+1))
        out.append(max(-1023, min(1023, total)))
    return out


def unpack(row, width):
    k = len(FIELDS)
    check(len(row) == k + 2*width + 23 and all(type(x) is int for x in row), 'step shape')
    return dict(zip(FIELDS, row[:k], strict=True), hidden=row[k:k+width],
                updated=row[k+width:-23], features=row[-23:-7], scores=row[-7:])


def validate_step(d, person, genes, gain):
    action = d['action']
    before, after = d['before'], d['after']
    check(before > 0 and d['health'] > 0 and d['fee'] in (0, 1) and 0 <= action < 7,
          'invalid live choice')
    check(d['stock'] >= 7 and d['good'] in (0, 1) and d['cue'] in (-1, 0, 1), 'offer')
    check(d['intake'] == (2*d['good']-1) * person['uptake'] * (action == 5), 'signed harvest')
    x, y = d['site'] % 32, d['site'] // 32
    dx, dy = {1:(0, -1), 2:(1, 0), 3:(0, 1), 4:(-1, 0)}.get(action, (0, 0))
    check(d['destination'] == (x+dx)%32 + 32*((y+dy)%32), 'movement destination')
    check(d['move'] == (person['movement'] + d['terrain']) * (1 <= action <= 4), 'movement debit')
    check(before - d['fee'] - (action != 0) - d['move'] + d['intake'] == after, 'energy ledger')
    check(d['remaining'] <= d['health'], 'health increased')
    live = int(after > 0 and d['remaining'] > 0 and d['age'] + 1 <= person['lifespan'])
    check(d['alive'] == live, 'death or revival')

    f = d['features'].copy()
    check(all(-127 <= x <= 127 for x in f), 'feature range')
    check(f[:4] == [32, clip((before-d['fee'])//8-16), clip(d['health']//4-16),
                    clip(d['stock']//4-16)] and f[8] == 16*d['cue'], 'native input')
    check(f[10:15] == [clip(d['age']//8-16), 16, 16, 32*(d['uid']%2)-16,
                       32*(d['tick']%2)-16], 'age, occupancy or parity')
    # Native upkeep debits before scoring and compensates feature 1.
    # The independent dot product uses the original (unbilled) bin.
    f[1] = clip(before//8-16)
    scores = []
    for k in range(7):
        weights = person['policy'][16*k:16*k+16]
        memory = sum(sign(x)*genes[late.p.OFFSETS[i]+2+k] for i, x in enumerate(d['hidden']))
        scores.append(sum(x*w for x, w in zip(f, weights, strict=True)) + gain*memory)
    check(scores == d['scores'] and scores.index(max(scores)) == action, 'native score or action')
    updated = next_hidden(genes, d['hidden'], after) if live else d['hidden']
    check(d['updated'] == updated, 'private feedback timing')
    # Counterfactual at this exact choice, leaving all other current inputs
    # alone. Never fed back to the real branch.
    shadow = [v - 2*f[8]*person['policy'][16*k+8] for k, v in enumerate(scores)]
    d['cue_flip'] = shadow.index(max(shadow)) != action


def fixtures(rows, person):
    check(len(rows) == 10, 'calibration coverage')
    for i, row in enumerate(rows):
        d = unpack(row, 0)
        policy = [0]*112
        expected = (0, 0, 5, 5, 5, 1, 2, 3, 4, 6)[i]
        policy[5*16+8 if i < 5 else expected*16] = 1
        check(d['uid'] == person['uid'] and d['tick'] == ENTRY and d['site'] == person['site']
              and d['age'] == person['age'], 'fixture entry')
        check((d['before'], d['health'], d['cue'], d['good'], d['action'], d['alive']) ==
              (1 if i == 4 else 30, 100, -1 if i < 2 else 1, i%2, expected, int(i != 4)),
              'fixed-policy handshake')
        validate_step(d, dict(person, policy=policy), [], 0)
    for i in (0, 2):
        check(rows[i][-23:] == rows[i+1][-23:], 'payoff leaked into fixture inputs or scores')


def common_prefix(left, right):
    """Same delivered cues. Only differing intake can start a physical split."""
    for x, y in zip(left, right):
        exclude = {'good', 'intake', 'after', 'alive', 'updated'}
        check(all(x[k] == y[k] for k in x if k not in exclude), 'pre-feedback branch leak')
        if x['intake'] != y['intake']:
            return x['tick'] - ENTRY
        check(all(x[k] == y[k] for k in exclude - {'good'}), 'drift before different intake')
    check(len(left) == len(right), 'unexplained exposure split')
    return None


def audit(receipt, archive):
    seed = archive['seed']
    cap = archive['capture']
    uid = int(cap['agent'])
    check((receipt['seed'], receipt['uid'], receipt['frame'], receipt['prior']) ==
          (seed, uid, archive['frame_sha256'], archive['prior_sha256']), 'origin or frame')
    a, b, first, pairs = schedule(seed)
    arms = [(s, arm) for s in (first, -first) for arm in ARMS]
    p = receipt['person']
    paths, steps = receipt['paths'], receipt['steps']
    if p is None:
        check(not paths and not steps and not receipt['fixtures'], 'substitution after entry loss')
        return {key: [] for key in arms}
    check((p['uid'], p['slot'], p['age'], p['width'], p['removed']) ==
          (uid, int(cap['slot']), int(cap['age'])+4, int(cap['width']), archive['end_active']-1),
          'subject identity or isolation')
    check(0 < p['parent_a'] < uid and 0 < p['parent_b'] < uid and p['parent_a'] != p['parent_b']
          and 384 <= p['lifespan'] <= 511 and 4 <= p['uptake'] <= 7 and p['movement'] in (1, 2),
          'ancestry or physical traits')
    check(len(p['policy']) == 112 and all(-128 <= v <= 127 for v in p['policy']), 'policy size')
    strands, width, _, _, _, gain = late.p.decode(cap)
    genes = [sum(s[i] for s in strands if i < len(s)) for i in range(late.p.OFFSETS[width])]
    h = list(map(int, cap['factual_hidden'].split()))
    check(len(p['bridge']) == 4 and p['bridge'][-1] == p['energy'], 'entry bridge')
    for energy in p['bridge']:
        h = next_hidden(genes, h, energy)
    check(h == p['hidden'], 'entry hidden drift')
    fixtures(receipt['fixtures'], p)
    check([(path['sign'], path['arm']) for path in paths] == arms, 'matched branch coverage')
    check(len(set(map(tuple, steps))) == len(steps), 'duplicate step')
    expanded = [unpack(row, width) for row in steps]
    for d in expanded:
        validate_step(d, p, genes, gain)
    used = set()
    traces = {}
    for key, path in zip(arms, paths, strict=True):
        polarity, arm = key
        values = traces[key] = []
        site, energy, health, hidden = p['site'], p['energy'], p['health'], p['hidden']
        alive = True
        for t, index in enumerate(path['route']):
            check(alive and t < len(pairs) and type(index) is int and 0 <= index < len(steps),
                  'step after death, horizon or invalid reference')
            used.add(index)
            d = expanded[index]
            rule = -polarity if arm != 'steady' and a <= t < a+b else polarity
            cue, other = pairs[t]
            good = (other if arm == 'scrambled' else cue) == rule
            check(d['cue'] == (0 if arm == 'neutral' else cue) and d['good'] == good,
                  'schedule or hidden outcome')
            if arm == 'reset' and t in (a, a+b):
                hidden = [0]*width
            check((d['uid'], d['age'], d['tick'], d['site'], d['before'], d['health'], d['hidden']) ==
                  (uid, p['age']+t, ENTRY+t, site, energy, health, hidden), 'identity or state continuity')
            values.append(d)
            site, energy, health = d['destination'], d['after'], d['remaining']
            alive, hidden = d['alive'], d['updated']
        check(not alive or len(values) == len(pairs), 'truncated live branch')
    check(used == set(range(len(steps))), 'unreferenced step')
    for polarity in (first, -first):
        factual = traces[polarity, 'switch']
        check(factual == traces[polarity, 'sham'], 'sham drift')
        check(factual[:a] == traces[polarity, 'reset'][:a], 'early reset')
        common_prefix(factual, traces[polarity, 'steady'])
        common_prefix(factual, traces[polarity, 'scrambled'])
    for arm in ARMS:
        common_prefix(traces[first, arm], traces[-first, arm])
    return traces


def measure(seed, uid, polarity, arm, steps):
    a, b, _, pairs = schedule(seed)
    death = bool(steps) and not steps[-1]['alive']
    row = dict(seed=seed, uid=uid, polarity=polarity, arm=arm,
               first_switch=a, second_switch=a+b, horizon=len(pairs), ticks=len(steps),
               entry_loss=int(not steps), deaths=int(death),
               energy_deaths=int(death and steps[-1]['after'] <= 0),
               health_deaths=int(death and steps[-1]['remaining'] <= 0),
               nonzero_at_switch=sum(t < len(steps) and any(steps[t]['hidden']) for t in (a, a+b)),
               earned=sum(max(0, d['intake']) for d in steps),
               lost=sum(max(0, -d['intake']) for d in steps),
               upkeep=sum(d['fee'] for d in steps),
               activity=sum(d['action'] != 0 for d in steps),
               movement=sum(d['move'] for d in steps),
               net=sum(d['after']-d['before'] for d in steps),
               cue_flips=sum(d['cue_flip'] for d in steps))
    check(row['earned'] - row['lost'] - row['upkeep'] - row['activity'] - row['movement']
          == row['net'], 'whole-branch ledger')
    for action in range(7):
        row[f'action{action}'] = sum(d['action'] == action for d in steps)
    for i, t in enumerate((0, a, a+b)):
        window = steps[t:t+16]
        hits = [int(d['action'] == (5 if d['good'] else 0)) for d in window]
        criterion = next((k for k in range(8, len(hits)+1) if sum(hits[k-8:k]) >= 6), 0)
        row[f'exposed{i}'] = len(hits)
        row[f'correct{i}'] = sum(hits)
        row[f'first8_{i}'] = sum(hits[:8])
        row[f'last8_{i}'] = sum(hits[8:])
        row[f'six_of_eight{i}'] = criterion
    return row


def totals(rows):
    keys = ('ticks deaths entry_loss energy_deaths health_deaths nonzero_at_switch '
            'earned lost upkeep activity movement net cue_flips '
            'action0 action1 action2 action3 action4 action5 action6').split()
    out = {k: sum(r[k] for r in rows) for k in keys}
    out['complete'] = sum(r['ticks'] == r['horizon'] for r in rows)
    out['phases'] = []
    for i in range(3):
        data = {k: sum(r[f'{k}{i}'] for r in rows) for k in ('correct', 'exposed', 'first8_', 'last8_')}
        out['phases'].append(dict(scheduled=16*len(rows), exposed=data['exposed'],
                                  correct=data['correct'], first8=data['first8_'], last8=data['last8_'],
                                  never_six_of_eight=sum(not r[f'six_of_eight{i}'] for r in rows)))
    return out


def report(receipts, archived, sources):
    rows = []
    for receipt, archive in zip(receipts, archived, strict=True):
        for (polarity, arm), trace in audit(receipt, archive).items():
            rows.append(measure(receipt['seed'], receipt['uid'], polarity, arm, trace))
    table = StringIO(newline='')
    writer = csv.DictWriter(table, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    raw = b''.join(map(emit, receipts))
    csv_data = table.getvalue().encode()
    subjects = sum(r['person'] is not None for r in receipts)
    summary = dict(protocol=VERSION, scope='historical CPU engineering only',
                   archived_sha256=ARCHIVE_HASH, builds=sources, origins=len(receipts),
                   entrants=subjects, fixture_steps=10*subjects, branches=len(rows),
                   live_decisions=sum(r['ticks'] for r in rows),
                   receipts_sha256=digest(raw), branches_sha256=digest(csv_data),
                   arms={arm: totals([r for r in rows if r['arm'] == arm]) for arm in ARMS})
    return {'receipts.jsonl': raw, 'branches.csv': csv_data,
            'summary.json': (json.dumps(summary, indent=2, sort_keys=True)+'\n').encode()}


def repeat(archived):
    reference, sources = None, {}
    for mode in ('main', 'alt'):
        with tempfile.TemporaryDirectory() as work:
            exe = opening.build(Path(work), mode, HERE/'probe.cpp', customize=customize)
            sources[mode] = source_hash(exe)
            results = []
            for archive in archived:
                r = exercise(exe, archive)
                audit(r, archive)
                results.append(r)
                print(mode, archive['seed'], 'verified', flush=True)
            if reference is None:
                reference = results
            check(reference == results, 'native builds disagree')
    return reference, sources


def verify(folder, replay=False, record=False):
    archived = assignments()
    if replay or record:
        receipts, sources = repeat(archived)
    else:
        receipts = [json.loads(s) for s in (folder/'receipts.jsonl').read_bytes().splitlines()]
        sources = json.loads((folder/'summary.json').read_bytes())['builds']
    check(set(sources) == {'main', 'alt'} and all(len(s) == 64 for s in sources.values())
          and sources['main'] != sources['alt'], 'missing separate source identities')
    expected = report(receipts, archived, sources)
    if record:
        folder.mkdir(exist_ok=True, parents=True)
        for name, body in expected.items():
            late.save(folder/name, body)
    for name, body in expected.items():
        check((folder/name).read_bytes() == body, f'{name} drift')
    return json.loads(expected['summary.json'])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--folder', type=Path, default=HERE/'data')
    run_mode = cli.add_mutually_exclusive_group()
    run_mode.add_argument('--replay', action='store_true', help='also reconstruct both CPU builds')
    run_mode.add_argument('--record', action='store_true', help='reconstruct and save immutable receipts')
    args = cli.parse_args()
    result = verify(args.folder, args.replay, args.record)
    print(VERSION, result['origins'], 'origins,', result['branches'], 'branches,',
          result['live_decisions'], 'native choices,', result['fixture_steps'], 'fixture steps')
