"""Reproduce the ranking from the full set of eligible origins and recorded births."""
from collections import Counter

from .records import count, expect, same, sha


def _rank(*parts):
    return sha(('birth-audit-v1/' + '/'.join(map(str, parts))).encode())


def select(survivors, limit):
    ordered = sorted(survivors, key=_rank)
    missed = next((s for s in ordered if not survivors[s]['pre_challenge']['forecast']), None)
    if missed is not None:
        ordered.insert(0, ordered.pop(ordered.index(missed)))
    return ordered[:limit]


def _trace(base, trace):
    same([trace[k] for k in ('op','until','target','suffix')], ['trace',3000,None,None],
         'trace request')
    same(trace['receipt'], dict(hit=0,committed=0,next_id=0,after_a=0,after_b=0),
         'unexpected treatment during trace')
    same(trace['branch'], base['branches'][0], 'trace changed intact survey branch')
    frames = trace['frames']
    expect(len(frames) == 3001, 'trace horizon')
    previous = base['start']['census']['living']
    for t,frame in enumerate(frames):
        expect(set(frame) == {'tick','living','energy','rich','births','deaths'}
               and all(type(x) is int and x >= 0 for x in frame.values()), 'invalid frame')
        alive, births, deaths = (frame[k] for k in ('living','births','deaths'))
        expect(t == frame['tick'] and 0 < alive <= 512 and alive == previous+births-deaths
               and 2*births <= previous-deaths and (t or not births and not deaths)
               and frame['rich'] <= alive and frame['energy'] >= 59*frame['rich']+alive,
               'inconsistent trace census')
        previous = alive
    counts = Counter()
    rows = trace['branch']['rows']
    previous = None
    fields = set('tick uid a b site energy_a energy_b copies copy0 copy1 pedigree '
                 'copies3600 pedigree3600'.split())
    for birth in trace['births']:
        expect(set(birth) == fields and all(type(x) is int and x >= 0 for x in birth.values()),
               'invalid event')
        t,uid = birth['tick'],birth['uid']
        expect(1 <= t <= 3000 and 0 < birth['a'] < birth['b'] < uid and birth['site'] < 1024
               and min(birth['energy_a'],birth['energy_b']) >= 60 and
               (previous is None or t >= previous['tick'] and uid == previous['uid']+1),
               'invalid birth order, parents or balances')
        expect(birth['copy0']+birth['copy1'] == birth['copies'] <=
               2*birth['pedigree'] <= 2*int(rows[-1]['active']) and
               birth['copies3600'] <= 2*birth['pedigree3600'] <= 2*int(rows[0]['active']),
               'impossible reported ancestry')
        counts[t] += 1
        previous = birth
    expect(all(counts[t] == f['births'] for t,f in enumerate(frames)), 'missing births')
    expect(sum(f['living'] for f in frames[:-1]) <= int(rows[0]['decisions'])
           and len(trace['births']) <= int(rows[0]['births']), 'trace exceeds first window')


def nominations(base, trace):
    _trace(base, trace)
    seed = base['start']['seed']
    size = {f['tick']:f['living'] for f in trace['frames']}
    pool = {b['uid']:b for b in trace['births'] if size[b['tick']] < 512}
    eligible = len(pool)
    chosen = {}

    def pick(label, candidates, key):
        uid = min(candidates, key=key, default=None)
        if uid is not None:
            chosen[label] = pool.pop(uid)

    def stress(u):
        return size[pool[u]['tick']], _rank(seed,u)

    pick('transmitted', (u for u,b in pool.items() if b['copies']),
         lambda u: (-pool[u]['copies'], *stress(u)))
    pick('untransmitted', (u for u,b in pool.items() if not b['copies']), stress)
    pick('coverage', pool, lambda u: _rank(seed,u))
    pick('pedigree', (u for u,b in pool.items() if b['pedigree'] == 0),
         lambda u: _rank('pedigree',seed,u))
    return eligible, chosen
