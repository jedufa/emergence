"""Audit rare count differences after two equivalent action graphs reproduce."""
from ...records import require
from ..d2.machine import canonical, compare, step, validate
from .source import _endpoint


def _candidate(word):
    try:
        validate(word)
    except ValueError:
        return None
    return word


def one_edit(left, right):
    """Exhaust all proposals at equal bit indices in the two original encodings."""
    rejected, different = [], []
    for bit in range(60):
        a, b = (_candidate(x ^ (1 << bit)) for x in (left, right))
        require((a is None) == (b is None), 'mutation admissibility differs')
        if a is None:
            rejected.append(bit)
        elif canonical(a) != canonical(b):
            different.append(bit)
    return dict(proposals=60, rejected=rejected, legal=60-len(rejected),
                different=different, equivalent=60-len(rejected)-len(different))


def _lineage(read, n, original, regime):
    path = []
    previous, parent = original, 0
    for i in range(n):
        serial, prior, tick, left, right, sign, rule = read(b'L')
        delta = previous[0] ^ left
        require(prior == parent and right ^ previous[1] == delta and delta.bit_count() <= 1,
                'inconsistent inheritance')
        if i:
            require(tick > path[-1]['tick'] and serial > parent, 'noncausal birth order')
        else:
            require((serial, tick, sign, rule, delta) == (-1, 25817, 1, regime, 0),
                    'wrong introduced table')
        same = canonical(left) == canonical(right)
        path.append(dict(serial=serial, parent=prior, tick=tick, words=[str(left), str(right)],
                         sign=sign, regime=rule, mutation=delta.bit_length()-1 if delta else None,
                         same_rule=same))
        previous, parent = (left, right), serial
    return path


def _decisions(read, n, actor):
    """Reconstruct the first diverging relative's full life up to that choice."""
    state = [0, 0]
    energy = 64
    last_sign = actor['sign']
    episode = []
    split = None
    for t in range(n):
        tick, slot, cue, sign, start, *values = read(b'U')
        require(tick == actor['tick'] + t + 1 and start == energy and values[:2] == state
                and (not episode or slot == episode[0]['slot']), 'broken decision sequence')
        require(cue in (-1, 0, 1) and sign in (-1, 1) and
                (cue == 0 or sign == last_sign) and (t or cue != 0), 'illegal offer')
        symbol = 'a.b'[cue+1]
        if sign == cue:
            symbol = symbol.upper()
        actions, nets, after = [], [], []
        for word, row in zip(actor['words'], state, strict=True):
            action, dest = step(int(word), row, symbol)
            net = -1-action+action*(8 if sign == cue else -8)
            actions.append(action)
            nets.append(net)
            after.append(dest if energy+net > 0 else -1)
        require(values[2:] == actions+nets+after and (actions[0] != actions[1]) == (t == n-1),
                'first different choice not reproduced')
        entry = dict(tick=tick, slot=slot, symbol=symbol, sign=sign, energy=energy,
                     before=state, actions=actions, net=nets, after=after)
        if state[0] == state[1] and after[0] != after[1]:
            split = entry
        episode.append(entry)
        state, last_sign = after, sign
        energy += nets[0]
        if energy >= 128:
            energy -= 64
    require(split and split['net'] == [6, 6], 'missing positive state split')
    return split, episode


def explain(read, births):
    original = [int(x['word']) for x in births]
    explanations = []
    for stream, regime in ((678, 0), (753, 1)):
        r, body, common, n, count, offset, *fields = read(b'X')
        require((r, body) == (stream, regime) and len(fields) == 12, 'unexpected exchange')
        measured = [_endpoint(fields[i:i+3]) for i in range(0, 12, 3)]
        require(measured[0] != measured[1] and measured[:2] == list(reversed(measured[2:])),
                'reciprocal endpoint exchange failed')
        path = _lineage(read, n, original, regime)
        split, episode = _decisions(read, count, path[-1])
        j = 3*split['before'][0] + (2 if split['symbol'] == 'B' else 0)
        require(offset == 14 + 4*j and all(not (x >> j & 1) for x in original),
                'field was not silent at birth')
        delta = (original[0] ^ original[1]) & (3 << offset)
        require(delta.bit_count() == 1 and all(canonical(x ^ delta) == canonical(x) for x in original),
                'exchange changes the original action graph')
        witness = compare(*path[-1]['words'])
        block = compare(*path[-1]['words'], domain='block')
        require(witness['verdict'] == block['verdict'] == 'DIFFERENT',
                'missing descendant distinction')
        explanations.append(dict(stream=r, body=[1, regime], common_decisions=common,
                                 lineage=path, switched_bit=delta.bit_length()-1,
                                 exposed_by_action_bit=j, split=split, first_difference=episode[-1],
                                 shortest_difference=witness['witness'],
                                 shortest_block_difference=block['witness'], observed=measured[:2],
                                 exchanged=measured[2:], episode=episode))
    return dict(one_edit=one_edit(*original), traces=explanations)
