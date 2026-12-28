"""Compact snapshots in the original slot order and an audit of every chosen UID."""
import gzip

from ..reversal_review import observer
from .capture import cache_file, check, check_frame, dev, digest, emit


def vector(word):
    return list(map(int, word.split()))


def pack(folder, row, proof):
    # All pre-decision ages, slots and UIDs are already in the archived
    # roster. Preserve each current private state, seven latest inputs and
    # the prefix required for the historical seven-lag replay as well.
    raw = gzip.decompress(cache_file(folder, row['seed']).read_bytes())
    check(check_frame(raw, row) == proof, 'cached observation drift')
    alleles, members, captures = {}, [], []

    def store(strand):
        key = tuple(strand)
        return alleles.setdefault(key, len(alleles))

    for line in raw.decode('ascii').splitlines()[:-1]:
        person = [list(map(int, cell.split())) for cell in line.split(',')]
        data, left, right, hidden, history = person
        uid, slot, born, age, site, actual, gain, *base = data
        if not 7 <= age <= 128:
            continue
        check([uid, slot, age] == row['roster'][len(members)][:3], 'slot order')
        # This independent reader replays the full history from birth,
        # checks the actual private vector and the native action.
        cap = dev.sample(person)
        captures.append(cap)
        members.append([site, actual, store(left), store(right), *base,
                        *hidden, *vector(cap['prefix']), *history[-7:]])
    check(len(members) == row['eligible'], 'missing captures')
    return dict(seed=row['seed'], proof=proof, strands=list(map(list, alleles)), members=members,
                capture_sha256=digest(emit(captures)))


def unpack(blob, row):
    seed = row['seed']
    check(blob['seed'] == seed and blob['proof']['seed'] == seed, 'wrong world')
    check(blob['proof']['census_sha256'] == digest(emit(row)) and
          all(blob['proof'][k] == row[k] for k in ('frame_sha256', 'prior_sha256')), 'frame identity')
    captures = []
    used = set()
    strands = blob['strands']
    check(len(set(map(tuple, strands))) == len(strands), 'duplicate strand table')

    def word(v):
        return ' '.join(map(str, v))

    for member, (uid, slot, age, draw) in zip(blob['members'], row['roster'], strict=True):
        site, action, l, r = member[:4]
        check(all(type(v) is int for v in member) and 0 <= site < 1024
              and min(l, r) >= 0 and max(l, r) < len(strands), 'snapshot fields')
        used.update((l, r))
        left, right = strands[l], strands[r]
        base = member[4:11]
        net = observer.Controller(left, right, base, 96)
        n = len(net.zero)
        check(len(member) == 18 + 2*n, 'snapshot shape')
        hidden, prefix, last = member[11:11+n], member[11+n:11+2*n], member[-7:]
        factual = net.advance(prefix, last)
        alternate = net.advance(prefix, [last[1], *last[1:]])
        check(factual == tuple(hidden) and net.choose(factual)[0] == action, 'snapshot replay')
        captures.append(dict(agent=str(uid), slot=str(slot), age=str(age), site=str(site),
                             gain='96', actual=str(action), alternative=str(net.choose(alternate)[0]),
                             width=str(n), native_scores=word(base), first_strand=word(left),
                             second_strand=word(right), factual_hidden=word(hidden),
                             altered_hidden=word(alternate), prefix=word(prefix), oldest_first=word(last)))
    check(used == set(range(len(strands))), 'unused strand')
    check(digest(emit(captures)) == blob['capture_sha256'], 'eligible captures differ')
    j = min(range(len(captures)), key=lambda i: (row['roster'][i][3], row['roster'][i][0]))
    check(captures[j] == row['capture'], 'ranked UID drift')
    return captures
