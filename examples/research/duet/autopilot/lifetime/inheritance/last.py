"""Post hoc inspection of final matching entry controllers in unmatched histories."""
import argparse
import json

from . import run as r


def at(pair, inputs):
    genes, starts = r.model(pair)
    h = [0]*len(starts)
    for x in inputs:
        h = r.e.next_hidden(genes, h, x)
    return [96*sum(r.e.sign(v)*genes[k+2+i] for k, v in zip(starts, h, strict=True))
            for i in range(7)]


def score(pair, inputs, base):
    scores = [x+y for x, y in zip(at(pair, inputs), base, strict=True)]
    winner = scores.index(max(scores))
    ordered = sorted(scores, reverse=True)
    return winner, ordered[0]-ordered[1], scores


def inspect(folder=r.DATA):
    data = json.loads(r.SOURCE.read_bytes())
    entry, final = r.members(data)
    ids = [row[0] for row in data['entry']]
    cases = []
    lines = (line for path in sorted(folder.glob('choices-*.txt')) for line in path.read_text().splitlines())
    matches = (folder/'matches.txt').read_text().splitlines()
    for (uid, pair), line, record in zip(final.items(), lines, matches, strict=True):
        identity, _, *differences = map(int, record.split())
        key, age, *values = map(int, line.split())
        r.check(identity == key == uid, 'ordering')
        if not all(differences):
            continue
        endpoint = max(differences)
        offset = 9*(endpoint-1)
        prior = values[1:offset:9]
        base = values[offset+2:offset+9]
        actual, margin, scores = score(pair, prior, base)
        r.check(actual == values[offset], 'wrong winner')
        alternatives = []
        for i, index in enumerate(differences):
            if index != endpoint:
                continue
            action, distance, rival = score(entry[i], prior, base)
            r.check(action != actual, 'matching competitor')
            alternatives.append(dict(uid=ids[i], action=action, margin=distance, scores=rival))
        cases.append(dict(uid=uid, age=age, sequence_pair=sorted(pair), choice=endpoint,
                          base=base, actual=actual, margin=margin, scores=scores, rivals=alternatives))
    return cases


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--record', action='store_true')
    args = cli.parse_args()
    cases = inspect()
    body = (json.dumps(cases, sort_keys=True, indent=2)+'\n').encode()
    file = r.DATA/'last.json'
    if args.record:
        r.n.a.save(file, body)
    r.check(file.read_bytes() == body, 'last-choice audit drift')
    print(len(cases), 'unmatched histories')
