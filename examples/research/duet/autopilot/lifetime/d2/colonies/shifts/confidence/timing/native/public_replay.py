"""Offline serial W32 diagnostic. Compare terminal states, not release identities."""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch


# Only these retained projections are inputs. Replay is always on the public CPU.
STUDY = Path(__file__).resolve().parent
PUBLIC = 'da8bea95a7261c8ccaf35a1dc5545664e4802c482fbae319c7fc36c6efbf83f4'
FILES = {
    'pcpu': 'e254f032653daa01e1a0877af7f95f4fe0f0aae3ca2c177cce61bb776ce227d4',
    'a1155': '5082a9a97e3d4859a19da0ec615cb9cce7a0d31236762ede9ecdfb8576ba8a69',
    'b1155': 'be9b61f5449061a42f3f80078b36f8102a1d0cc2e7039f7da71ac3b588042078',
    'x1155': '1299f4c40e0999e2c33f523d0040bbef2a6e74974a845228925bb10afba1e20e',
}


def require(ok, label):
    if not ok:
        raise ValueError(label)


def load(tag):
    data = (STUDY/'data'/(tag+'.json')).read_bytes()
    require(sha256(data).hexdigest() == FILES[tag], 'changed projection')
    record = json.loads(data)
    req = dict(record['proposal']['parameters'], backend='cpu', workers=1)
    return req, record['summary']


def focal(rows):
    # The outcome of an action is available only AFTER that action.
    counts = dict(lives=0, actions=0, changed=0, before_feedback=0, signed=0, blank_signed=0)
    for world in rows:
        counts['lives'] += 1
        seen = False
        for step in world['history']:
            counts['actions'] += 1
            if step['action'] != step['masked_action']:
                counts['changed'] += 1
                counts['before_feedback'] += not seen
            if step['feedback']:
                counts['signed'] += 1
                counts['blank_signed'] += step['cue'] == 0
                seen = True
    return counts


def verify(req, summary, rows):
    d = summary['d2']
    require([(r['origin'], r['arm']) for r in rows] == list(product(req['origins'], req['arms'])),
            'assignment or order')
    # shared/verify.py's terminal projection includes one final state digest per world.
    encoded = json.dumps([r['digest'] for r in rows], separators=(',', ':')).encode()
    terminal = sha256(encoded).hexdigest()
    require(terminal == d['outcomes_sha256'], 'terminal digest')
    totals = dict(births='births', deaths='deaths', mutations='mutations',
                  physical_ticks='physical_world_ticks', ticks='logical_world_ticks')
    for key, name in totals.items():
        require(sum(r[key] for r in rows) == d[name], name)
    require(sum(r['alive'] == 0 for r in rows) == d['extinctions'], 'extinctions')
    alive = {a: {r['origin'] for r in rows if r['arm'] == a and r['alive']}
             for a in req['arms']}
    require({a: len(ids) for a, ids in alive.items()} ==
            {a['arm_id']: a['survived_challenge'] for a in summary['arms']}, 'survivors')
    for pair in summary['contrasts']:
        x, y = alive[pair['treatment_arm']], alive[pair['control_arm']]
        require((len(x-y), len(y-x)) == (pair['positive_pairs'], pair['negative_pairs']),
                'paired survivor counts')
    out = dict(worlds=len(rows), terminal=terminal, physical_ticks=d['physical_world_ticks'])
    # Additional comparisons from local rows. ERG reported only contrasts against masked.
    x, y = alive['active'], alive['uninformative']
    out.update(active_only=len(x-y), uninformative_only=len(y-x), both=len(x & y))
    if req['trace']:
        out['local_uid1'] = {a: focal(r for r in rows if r['arm'] == a) for a in req['arms']}
    return out


def ordinary(tag, gcc14):
    from examples.research.duet.shared import runner, science

    req, summary = load(tag)
    require(science.semantic_sha256(req) == summary['d2']['semantic_sha256'],
            'changed scientific request')
    require(science.source_sha256() == PUBLIC, 'public source changed')
    compiler = 'g++-14' if gcc14 else runner.CXX
    with TemporaryDirectory() as work, patch.object(runner, 'CXX', compiler):
        result = runner.run(req, Path(work), timeout=req['wall_seconds'])
    require(result['source_sha256'] == PUBLIC, 'public build drift')
    return result['worlds']


def replay(tag, gcc14):
    return verify(*load(tag), ordinary(tag, gcc14))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--all-four', action='store_true', help='also replay three 384-world panels')
    parser.add_argument('--gcc14', action='store_true', help='use local g++-14 for this CPU diagnostic')
    args = parser.parse_args()
    for tag in FILES if args.all_four else ('pcpu',):
        print(json.dumps({tag: replay(tag, args.gcc14)}, sort_keys=True), flush=True)
