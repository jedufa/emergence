"""One-decision interventions. History is restored before each measurement."""
from collections import Counter
import json
from pathlib import Path
from ..inheritance import run as source
from ..pairing.run import decode, sign

GAPS = (1, 2, 3, 5, 6, 8, 12, 16, 32, 64)
PROBES = ("reset", "replace", "unit")
HERE = Path(__file__).resolve().parent
check = source.check


def update(rows, state, value):
    return tuple(max(-1023, min(1023, value * receptor +
                 sum(state[j] * c for j, c in links)))
                 for receptor, links, _ in rows)


def score(rows, state, base):
    scores = list(base)
    for x, (_, _, weights) in zip(state, rows, strict=True):
        if x:
            scale = sign(x) * 96
            for i, w in enumerate(weights):
                scores[i] += scale * w
    win = scores.index(max(scores))
    return scores, win, scores.count(scores[win]) == 1


def direct(pair, values, start, base):
    """Dense second calculation with a cold or full prefix."""
    genes, offsets = source.model(pair)
    state = [0]*len(offsets)
    for value in values[start:]:
        state = source.e.next_hidden(genes, state, value)
    scores = [base[j] + 96*sum(source.e.sign(h)*genes[k+2+j]
                                for k,h in zip(offsets, state, strict=True))
              for j in range(7)]
    return tuple(state), scores


def variant(pair, values, gap, kind, base):
    """Independent specification with no cache or early termination."""
    i = len(values)-gap-1
    check(i >= 0, "missing older input")
    left = values[:]
    right = values[:]
    if kind == "unit":
        left[i] = max(1, values[i]-1)
        right[i] += 1
    elif kind == "replace":
        right[i] = values[i+1]
    elif kind != "reset":
        raise ValueError(kind)
    return direct(pair, left, 0, base), direct(pair, right, i+1 if kind=="reset" else 0, base)


def path(pair, trace):
    rows = decode(pair)
    zero = (0,)*len(rows)
    states = [zero]
    actual = []
    for action, energy, base in trace:
        actual.append(score(rows, states[-1], base))
        check(actual[-1][1] == action, "winner replay")
        states.append(update(rows, states[-1], energy))
    return rows, states, actual


def probe(rows, states, actual, values, base, t, gap):
    """Replay the common suffix until exact coalescence with the factual path."""
    check(0 < gap < t, "exposure")
    i = t-gap-1
    factual = states[t], actual[t]
    def finish(state):
        for j in range(i+1,t):
            if state == states[j]:
                return factual
            state = update(rows, state, values[j])
        if state == states[t]:
            return factual
        return state, score(rows, state, base)
    def replace(x):
        if x == values[i]:
            return factual
        return finish(update(rows, states[i], x))
    return dict(reset=(factual, finish(states[0])),
                replace=(factual, replace(values[i+1])),
                unit=(replace(max(1,values[i]-1)), replace(values[i]+1)))


def histories():
    summary = source.verify()
    _, final = source.members(json.loads(source.SOURCE.read_bytes()))
    files = sorted(source.DATA.glob("choices-*.txt"), key=lambda p:int(p.stem.split("-")[1]))
    raw = b"".join(f.read_bytes() for f in files)
    check(source.e.digest(raw) == summary["choices"], "archive digest")
    for (uid,pair), line in zip(final.items(), raw.splitlines(), strict=True):
        who, age, *xs = map(int,line.split())
        check(uid==who and len(xs)==9*age, "input row")
        yield uid, pair, [(xs[i],xs[i+1],xs[i+2:i+9]) for i in range(0,len(xs),9)]


def run():
    tally = {(g,k):Counter() for g in GAPS for k in PROBES}
    cases = {}
    members = decisions = 0
    for uid, pair, trace in histories():
        members += 1
        decisions += len(trace)
        values = [v for _,v,_ in trace]
        rows, states, actual = path(pair, trace)
        for g in GAPS:
            seen = set()
            for t in range(g+1,len(trace)):
                base = trace[t][2]
                for kind, ((a, left), (b, right)) in probe(rows, states, actual, values, base, t, g).items():
                    key = (g,kind)
                    c = tally[key]
                    if t == g+1:
                        c["people"] += 1
                    c["decisions"] += 1
                    c["input_ties"] += int(kind=="replace" and values[t-g-1]==values[t-g])
                    strict = left[1] != right[1] and left[2] and right[2]
                    flags = dict(hidden=a!=b, scores=left[0]!=right[0], winners=left[1]!=right[1],
                                 strict=strict)
                    for name, hit in flags.items():
                        c[name] += int(hit)
                        if hit and (name,kind) not in seen:
                            seen.add((name,kind))
                            c[name+"_people"] += 1
                    # Check all first strict witnesses per person plus a
                    # deterministic sample of comparisons, including negatives.
                    if (strict and ("first",kind) not in seen) or (uid*17+t*7+g)%4093==0:
                        expected = variant(pair,values[:t],g,kind,base)
                        check(expected==((a,left[0]),(b,right[0])), "independent replay")
                        c["checked"] += 1
                        if strict:
                            seen.add(("first",kind))
                            cases.setdefault(key,dict(uid=uid, choice=t+1, previous=values[t-g-1],
                                recent=values[t-g:t], base=base, left=left[0], right=right[0],
                                actions=[left[1], right[1]]))
    result = {"members":members, "decisions":decisions, "contrasts":[]}
    for (g,k),c in tally.items():
        check(c["decisions"] >= c["hidden"] >= c["scores"] >= c["winners"] >= c["strict"],
              "non-nested effects")
        for field in ("hidden","scores","winners","strict"):
            c.setdefault(field+"_people",0)
        result["contrasts"].append(dict(gap=g, probe=k, **c, first=cases.get((g,k))))
    return result


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, indent=2))
