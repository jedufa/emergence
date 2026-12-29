"""Disposable W32 CPU threshold copies and their offline evidence reader."""
import json
from pathlib import Path
import re
import subprocess
import tempfile

from ....eimf.records import digest, record as fields, require
from ..ecology import run as e, supply
from . import protocol


HERE = Path(__file__).resolve().parent
# Digest of the transformed translation unit under ecology.run.source_hash.
SOURCE = '8c140eec635c1b539d7fae449318be4cdf20f5ba1539aa2749ebd4bc8f593278'
ARMS = protocol.ARMS
SUPPLIED = ('fixed', 'adaptive')
STOCK = 32
FUTURE = (0, -1, 1, 0)
FRAMES = ('entry', 'parent', 'isolated', 'parent_after', 'isolated_after', 'after')
EXTRA = ('source_terrain', 'source_wdl', 'source_jungle', 'source_impact',
         'source_pending', 'source_waste', 'destination_wdl', 'destination_jungle',
         'wdl_resistance', 'jungle_resistance')


def _customize(cu, header, directory, alternate):
    """Reuse the audited decision and stock seams only in the private source copy."""
    supply.patch(STOCK)(cu, header, directory, alternate)
    root = directory.parent.parent/'autopilot/lifetime'
    replace = e.opening.replace
    late = root/'longitudinal/late.cpp'
    text = replace(late, late.read_text(), 'living_probe(Arena&,const RosterSample&);',
                   'living_probe(Arena&,const RosterSample&,const std::string&);')
    late.write_text(replace(late, text, 'living_probe(*z,w);', 'living_probe(*z,w,argv[1]);'))
    # Capture the actual local inputs before the action changes the site.
    text = replace(cu, cu.read_text(), 'int calls{},stock{},features[kFeatures]',
                   'int source[6]{},calls{},stock{},features[kFeatures]')
    anchor = 'live_score.stock=resource[site];'
    cu.write_text(replace(cu, text, anchor, anchor + '''
        int i=0;
        for (int v:{int(terrain[site]),int(wdl[site]),int(jungle[site]),
                   int(impact[site]),int(pending[site]),int(waste[site])})
            live_score.source[i++]=v;'''))
    src = root/'ecology/probe.cpp'
    heading = 'void living_probe(Arena& z,const RosterSample& parent) {'
    text = src.read_text()
    require(text.count(heading) == 1, 'ecology entry drift')
    text = text.split(heading)[0]
    anchor = "for (int x:live_score.scores) std::cout<<' '<<x;"
    src.write_text(replace(src, text, anchor, anchor + '''
    for (int x:live_score.source) std::cout<<' '<<x;
    std::cout<<' '<<int(field<std::uint8_t>(w.row,kWdlActiveOffset)[w.positions()[j]])
             <<' '<<int(field<std::uint8_t>(w.row,kJungleOffset)[w.positions()[j]])
             <<' '<<(trait(w,j,3)&3)<<' '<<(trait(w,j,4)&7);''')
                   + '#include "../threshold/probe.cpp"\n')


def _message(origin, schedule):
    fields(schedule, 'first second cues noise')
    a, b = schedule['first'], schedule['second']
    require(type(a) is type(b) is int and type(schedule['cues']) is type(schedule['noise']) is list,
            'invalid schedule types')
    require(all(type(x) is int for x in schedule['cues'])
            and all(type(x) is bool for x in schedule['noise']), 'invalid cue or payoff')
    protocol.check_schedule(schedule)
    require(schedule == protocol.schedule(origin['seed']), 'unregistered schedule')
    require(origin['capture'] is not None, 'expected a sampled historical origin')
    uid = int(origin['capture']['agent'])
    offers = zip(schedule['cues'], schedule['noise'], strict=True)
    return f"{origin['seed']} {uid} {a} {b}\n" + ''.join(f'{cue} {int(good)}\n' for cue, good in offers)


def _capture(root, origin, schedule):
    request = _message(origin, schedule)
    exe = e.opening.build(root, 'main', e.HERE/'probe.cpp', customize=_customize)
    source = e.source_hash(exe)
    require(source == SOURCE, 'unexpected CPU probe source')
    path = root/'world'
    raw = subprocess.check_output([exe, path], input=request.encode('ascii'), timeout=300,
                                  stderr=subprocess.PIPE)
    frames = {}
    for name in FRAMES:
        state = path.with_suffix('.'+name)
        if state.exists():
            frames[name] = [e.digest(p.read_bytes()) for p in (state, Path(str(state)+'.prior'))]
    result = dict(schema='duet.threshold.native.v1', seed=origin['seed'],
                  uid=int(origin['capture']['agent']), origin_sha256=digest(origin),
                  schedule_sha256=digest(schedule), source_sha256=source,
                  frames=frames, transcript=raw.decode('ascii'))
    return dict(result, sha256=digest(result))


def run(workdir: Path, origin: dict, schedule: dict):
    """Build and execute one historical CPU origin. Artifacts stay in private scratch."""
    workdir = Path(workdir).resolve(strict=True)
    require(workdir.is_dir() and not workdir.is_relative_to(e.REPO), 'private work directory required')
    with tempfile.TemporaryDirectory(dir=workdir) as stage:
        result = _capture(Path(stage), origin, schedule)
        audit(result, origin, schedule)
        return result


def _entry(origin):
    """Bind the physical UID, policy and physiology to the prior entry reader."""
    data = (HERE.parent/'needs/data/entries.jsonl').read_bytes()
    require(e.digest(data) == protocol.threshold.PINS['needs/data/entries.jsonl'],
            'archived entry digest')
    for line in data.splitlines():
        row = json.loads(line)
        if row['seed'] == origin['seed']:
            require(row['uid'] == int(origin['capture']['agent']), 'archived UID')
            return row['person']
    raise ValueError('origin missing from archived entries')


def _bind(receipt, origin, schedule):
    _message(origin, schedule)
    fields(receipt, 'schema seed uid origin_sha256 schedule_sha256 source_sha256 frames transcript sha256')
    require(receipt['source_sha256'] == SOURCE, 'unexpected CPU probe source')
    require(receipt['schema'] == 'duet.threshold.native.v1' and
            digest({k: v for k, v in receipt.items() if k != 'sha256'}) == receipt['sha256'],
            'native receipt seal')
    require(receipt['origin_sha256'] == digest(origin) and receipt['schedule_sha256'] == digest(schedule)
            and receipt['seed'] == origin['seed'] and receipt['uid'] == int(origin['capture']['agent']),
            'origin, UID or schedule drift')
    person = _entry(origin)
    frames = receipt['frames']
    fields(frames, ' '.join(FRAMES) if person else 'entry')
    for pair in frames.values():
        require(type(pair) is list and len(pair) == 2, 'missing private trace')
    hashes = [receipt['source_sha256'], *(item for pair in frames.values() for item in pair)]
    require(all(type(s) is str and re.fullmatch('[a-f0-9]{64}', s) for s in hashes),
            'invalid frame or source digest')
    if person:
        for tag in ('entry', 'parent', 'isolated'):
            key = 'after' if tag == 'entry' else tag+'_after'
            require(frames[tag] == frames[key], f'{tag} changed across investigation')
    wire = receipt['transcript']
    require(type(wire) is str and wire.isascii() and wire.endswith('\n'), 'missing native transcript')
    meta, cap, roster, *lines = wire.splitlines()
    original = dict(zip(e.late.early.META, map(int, meta.split(',')), strict=True))
    original.update(capture=dict(zip(e.late.early.CAP, cap.split(','), strict=True)),
                    roster=[list(map(int, x.split(':'))) for x in roster.split()],
                    frame_sha256=frames['entry'][0], prior_sha256=frames['entry'][1])
    require(original == origin, 'census, frame or private history drift')
    e.late.audit(original, origin['seed'])
    if person is None:
        require(lines == [f"lost {receipt['uid']}"], 'entry substitution')
        return None, []
    tag, *entry = lines[0].split()
    values = [person[k] for k in e.PERSON]+person['bridge']+person['hidden']+person['policy']
    require(tag == 'entry' and list(map(int, entry)) == values, 'person or expressed policy drift')
    return person, lines[1:]


def _controls(lines, origin):
    require(lines[:2] == lines[-2:], 'divergent no-op continuations')
    result = dict(parent_unchanged=True, parent_continuation_equal=True, isolation_continuation_equal=True,
                  fixed_policy_checks=10, sham_equal=True, ticks=1)
    for index, name in enumerate(('parent', 'isolated')):
        tag, kind, *items = lines[index].split()
        names = 'decisions active births gathers earned lost paid'.split()
        values = dict(zip(names, map(int, items), strict=True))
        require((tag, kind) == ('control', str(index)) and min(values.values()) >= 0,
                'control identity or range')
        n = 1 if index else origin['end_active']
        require(values['decisions'] == n and values['paid'] <= n and values['gathers'] <= n
                and values['active'] <= min(512, n+values['births'])
                and (not index or not values['births']), 'control counts')
        result[name] = values
    return result


def _fee(seed, tick, uid, width):
    """W32 world 1, semantic epoch 3, 32-bit inputs, direct (unpooled) upkeep."""
    # Same scalar counter arithmetic as the census draw, here addressed at
    # the tick key, cost domain and focal UID. No RNG state advances.
    rotate, mask = e.late.rotate, e.late.MASK
    a = seed ^ rotate(1, 13) ^ rotate(tick, 3) ^ 0x9e3779b9 ^ 3
    b = rotate(seed, 11) ^ rotate(1, 19) ^ rotate(tick, 9) ^ 0xbb67ae85
    a = (a + rotate(b, 15)) & mask
    b ^= rotate(a, 21)
    a = (a + rotate(b, 9)) & mask
    domain = 0x71d2c0
    x, y, z, w = uid, rotate(domain, 7), domain, rotate(uid, 13)
    for _ in range(10):
        hi, lo = divmod(0xd2511f53*x, 2**32)
        other_hi, other_lo = divmod(0xcd9e8d57*z, 2**32)
        x, y, z, w = other_hi ^ y ^ a, other_lo, hi ^ w ^ b, lo
        a = (a + 0x9e3779b9) & mask
        b = (b + 0xbb67ae85) & mask
    return int(((x ^ y ^ z ^ w) & 127) < width)


def _step(line, seed, width):
    tag, *tokens = line.split()
    require(tag == 'step', 'missing step')
    values = list(map(int, tokens))
    row = values[:-len(EXTRA)]
    d = e.unpack(row, width)
    d.update(zip(EXTRA, values[-len(EXTRA):], strict=True))
    require(d['stock'] == STOCK and d['fee'] == _fee(seed, d['tick'], d['uid'], width),
            'stock or private charge drift')
    # ecology.validate_step checks the other ten fields and the score
    # compensation for pre-payment energy. Source and destination differ
    # on movement. Only the destination determines movement and damage.
    f = d['features']
    clip = e.clip
    require(f[4:8] == [clip(8*d['source_wdl']-16), clip(d['source_jungle']-16),
                       clip(d['source_impact']//4-16), clip(d['source_pending']//4-16)]
            and f[9] == clip(d['source_waste']//4-16)
            and f[15] == clip(STOCK-d['source_impact']-8*d['source_terrain']),
            'local features drift')
    require(all(0 <= d[k] <= 255 for k in ('terrain', 'source_terrain', 'source_wdl',
                                          'source_jungle', 'destination_wdl', 'destination_jungle'))
            and all(0 <= d[k] <= 65535 for k in ('source_impact', 'source_pending', 'source_waste'))
            and 0 <= d['wdl_resistance'] <= 3 and 0 <= d['jungle_resistance'] <= 7,
            'terrain, hazard or resistance range')
    if d['site'] == d['destination']:
        require((d['terrain'], d['destination_wdl'], d['destination_jungle']) ==
                (d['source_terrain'], d['source_wdl'], d['source_jungle']), 'stationary site drift')
    wdl = d['destination_wdl']
    damage = max(1, wdl-d['wdl_resistance']) if wdl else 0
    damage += d['destination_jungle'] > 24+d['jungle_resistance']
    require(d['remaining'] == d['health']-damage, 'damage drift')
    return row, d


def _parse(lines, person, seed):
    fixtures, paths = [], {}
    resistances = set()

    def read(line, width):
        row, d = _step(line, seed, width)
        resistances.add((d['wdl_resistance'], d['jungle_resistance']))
        require(len(resistances) == 1, 'inherited resistance changed between copies')
        return row, d

    require(len(lines) >= 20, 'truncated fixed-policy fixtures')
    for i in range(10):
        require(lines[2*i] == f'fixture {i}', 'fixed-policy fixture coverage')
        row, _ = read(lines[2*i+1], 0)
        fixtures.append(row)
    e.fixtures(fixtures, person)
    current = None
    for line in lines[20:]:
        if line.startswith('path '):
            _, sign, arm, phase, label = line.split()
            key = (int(sign), arm, int(phase), label)
            require(key not in paths, 'duplicate path')
            current = paths[key] = []
        else:
            require(current is not None, 'orphan step')
            _, d = read(line, person['width'])
            current.append(d)
    labels = [(-1, 'trace')] + [(p, label) for p in range(3) for label in ('low', 'high', 'future')]
    require(list(paths) == [(s, arm, p, label) for s in protocol.SIGNS for arm in ARMS+SUPPLIED
                            for p, label in labels], 'missing, reordered or unknown branch')
    return paths


def _policy(waiting):
    """Audit the two supplied controls independently of native policy packing."""
    policy = [0]*112
    for action in range(1, 7):
        policy[16*action] = -1
    policy[80] = -1 if waiting else 1
    policy[88] = 4
    return policy


def _walk(trace, expected, person, genes, gain, arm, *, start=0, previous=None, wait=0, reset=-1):
    """Check one real trajectory from the entry or an exact surviving parent decision."""
    if start:
        require(previous and previous['alive'], 'fork after death')
        site, energy = previous['destination'], previous['after']
        health, hidden = previous['remaining'], previous['updated']
    else:
        site, energy = person['site'], person['energy']
        health, hidden = person['health'], person['hidden']
    alive = True
    timers = [wait]
    require(len(trace) <= len(expected), 'overlong native branch')
    for t, d in enumerate(trace, start):
        if t == reset:
            hidden = [0]*person['width']
        require(alive and (d['tick'], d['uid'], d['age']) ==
                (e.ENTRY+t, person['uid'], person['age']+t), 'identity, time or revival')
        require((d['site'], d['before'], d['health'], d['hidden']) == (site, energy, health, hidden),
                'branch state continuity')
        require((d['cue'], d['good']) == expected[t-start], 'incorrect offer or payoff')
        if arm in SUPPLIED:
            e.validate_step(d, dict(person, policy=_policy(wait)), genes, 0)
            gather = d['cue'] > 0 or (d['cue'] == 0 and not wait)
            require(d['action'] == (5 if gather else 0), 'supplied decision drift')
            if arm == 'adaptive' and d['alive'] and not d['cue']:
                # The supplied controller observes its action and falling
                # balance. Cross-check that with actual signed intake.
                wait = 3 if d['intake'] < 0 else max(0, wait-1)
        else:
            e.validate_step(d, person, genes, gain)
        timers.append(wait)
        site, energy = d['destination'], d['after']
        health, hidden, alive = d['remaining'], d['updated'], d['alive']
    require(not alive or len(trace) == len(expected), 'missing live decision')
    return timers


def _offers(schedule, sign, arm):
    a = schedule['first']
    b = a + schedule['second']
    offers = []
    for t, cue in enumerate(schedule['cues']):
        middle = (-sign if arm != 'steady' and a <= t < b else sign) > 0
        if arm == 'scrambled':
            middle = schedule['noise'][t]
        offers.append((cue, cue > 0 or (cue == 0 and middle)))
    return offers


def _same_decision(a, b, *, reset=False):
    keys = ('uid', 'tick', 'age', 'site', 'before', 'fee', 'health', 'stock', *EXTRA[:6])
    require(all(a[k] == b[k] for k in keys), 'different pre-decision state')
    if reset:
        require(a['features'] == b['features'], 'reset changed current features')
    else:
        require(a['hidden'] == b['hidden'] and
                all(x == y for i, (x, y) in enumerate(zip(a['features'], b['features'], strict=True))
                    if i != 8), 'cue fork changed another input')


def _compare(traces, futures, anchors, starts):
    for arm in ARMS+SUPPLIED:
        e.common_prefix(traces[1, arm], traces[-1, arm])
    require(traces[1, 'scrambled'] == traces[-1, 'scrambled'], 'scrambled payoff leaked polarity')
    for sign in protocol.SIGNS:
        live = traces[sign, 'switch']
        for arm in ('steady', 'scrambled'):
            e.common_prefix(live, traces[sign, arm])
        require(live == traces[sign, 'sham'], 'sham changed the live path')
        for table in (futures, anchors):
            for phase in range(3):
                require(table[sign, 'switch', phase] == table[sign, 'sham', phase],
                        'sham changed a detached probe')
        for arm, start in zip(('reset1', 'reset2'), starts[1:], strict=True):
            reset = traces[sign, arm]
            require(live[:start] == reset[:start], 'premature reset')
            for a, b in zip(live[start:], reset[start:]):
                _same_decision(a, b, reset=True)
                if a['action'] != b['action']:
                    break
                require(all(a[k] == b[k] for k in ('intake', 'destination', 'after', 'remaining', 'alive')),
                        'reset changed outcomes before choice split')
            else:
                require(len(live) == len(reset), 'reset changed exposure without choice split')


def _paths(paths, origin, schedule, person):
    a, b = schedule['first'], schedule['second']
    starts = (0, a, a+b)
    strands, width, _, _, _, gain = e.late.p.decode(origin['capture'])
    require(width == person['width'] and gain == 96, 'controller size or gain')
    genes = [sum(s[i] for s in strands if i < len(s)) for i in range(e.late.p.OFFSETS[width])]
    traces, futures, anchors = {}, {}, {}
    for sign in protocol.SIGNS:
        for arm in ARMS+SUPPLIED:
            trace = traces[sign, arm] = paths.pop((sign, arm, -1, 'trace'))
            change = {'reset1': a, 'reset2': a+b}.get(arm, -1)
            timers = _walk(trace, _offers(schedule, sign, arm), person, genes, gain, arm, reset=change)
            for phase, start in enumerate(starts):
                key = sign, arm, phase
                end = start+16
                low, high, future = [paths.pop((*key, label)) for label in ('low', 'high', 'future')]
                anchors[key], futures[key] = low+high, future
                if len(trace) < end or not trace[end-1]['alive']:
                    require(not low and not high and not future, 'probe without surviving exposure')
                    continue
                middle = (sign if phase != 1 else -sign) > 0
                for block, cues in ((low, [-1]), (high, [1]), (future, FUTURE)):
                    offers = [(x, x > 0 or (x == 0 and middle)) for x in cues]
                    _walk(block, offers, person, genes, gain, arm, start=end,
                          previous=trace[end-1], wait=timers[end])
                _same_decision(low[0], future[0])
                _same_decision(high[0], future[0])
    require(not paths, 'unregistered path')
    _compare(traces, futures, anchors, starts)
    return traces, futures, anchors


def audit(record, origin, schedule):
    """Offline reconstruction. The caller supplies the registered origin and schedule."""
    person, lines = _bind(record, origin, schedule)
    if person is not None:
        controls = _controls(lines, origin)
        paths = _parse(lines[2:-2], person, origin['seed'])
        traces, futures, anchors = _paths(paths, origin, schedule, person)
    else:
        controls = dict(fixed_policy_checks=0, entry_loss=True)
        traces = {(s, arm): [] for s in protocol.SIGNS for arm in ARMS+SUPPLIED}
        futures = {(*key, i): [] for key in traces for i in range(3)}
        anchors = {key: [] for key in futures}

    def select(table, arms):
        return {key: rows for key, rows in table.items() if key[1] in arms}

    return dict(person=person, controls=controls, traces=select(traces, ARMS),
                futures=select(futures, ARMS), anchors=select(anchors, ARMS),
                supplied=select(traces, SUPPLIED), supplied_futures=select(futures, SUPPLIED),
                supplied_anchors=select(anchors, SUPPLIED))
