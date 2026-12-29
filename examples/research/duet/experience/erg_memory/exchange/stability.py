"""Preservation of growth contrasts when challenge transmission changes."""
from itertools import combinations
from pathlib import Path
import json
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import analyze as a
else:
    from .. import analyze as a

RULES = a.BLANK, a.COPY, a.FRESH
X = {k: (k[0],2,0) for k in RULES}
SIX = RULES + tuple(X.values())
check = a.v.require


def load(panels):
    cohort = a.Cohort(8192)
    a.analyze(panels)  # includes the prefix checks
    for p,r in panels.values():
        if p['founders'] == cohort.size and r['state'] == 'completed':
            cohort.add(p,r)
    return cohort


def label(x, y):
    return a.label(x) + "_vs_" + a.label(y)


def flips(table):
    return table["losses"] + table["gains"]


def split(distances, n):
    d = sum(distances)
    check(d % 2 == 0 and 0 <= d <= 2*n, "invalid split count")
    return d//2


def measure(c, touched):
    """The sum of products is identified without linking individual rows."""
    check(0 <= touched <= c.size, "deletion budget")
    result = dict(assigned=c.size, touched=touched, paired={}, preservation={}, missing=[])
    for i,j in combinations(SIX,2):
        name = label(i,j)
        if i not in c.alive or j not in c.alive or c.intersection(i,j) is None:
            result["missing"].append(name)
            continue
        result["paired"][name] = c.pair(i,j)
    # Joint feasibility on each observed triple includes cross-law edges.
    for tri in combinations(SIX,3):
        if all(v in c.alive for v in tri):
            edges = [c.intersection(*edge) for edge in combinations(tri,2)]
            if None not in edges:
                a.joint_bounds(c.size, *(c.alive[v] for v in tri), *edges)
    for i,j in combinations(RULES,2):
        x,y = X[i],X[j]
        four = i,j,x,y
        if not all(k in c.alive for k in four) or any(
                c.intersection(s,t) is None for s,t in combinations(four,2)):
            continue
        signed = (c.intersection(i,x)+c.intersection(j,y)
                  -c.intersection(i,y)-c.intersection(j,x))
        ordinary, exchanged = flips(c.pair(i,j)), flips(c.pair(x,y))
        # Among the two sets of discordances, the intersection lies
        # between |signed| and the smaller size and has parity of signed.
        low = max(abs(signed), ordinary+exchanged-c.size)
        low += (signed-low) % 2
        high = min(ordinary,exchanged)
        high -= (high-signed) % 2
        check(low<=high, "inconsistent discordance")
        same = [(z+signed)//2 for z in (low,high)]
        reverse = [(z-signed)//2 for z in (low,high)]
        margin = 2*signed-ordinary
        result["preservation"][label(i,j)] = dict(
            ordinary=ordinary, exchanged=exchanged, signed=signed,
            signed_fraction=signed/ordinary if ordinary else None,
            same_outer_bounds=same, reversed_outer_bounds=reverse,
            margin=margin, minimum_margin_after_omissions=margin-min(touched,same[1]),
            passes=margin>0 if ordinary else None)
    if not result["missing"]:
        original, changed = [split([flips(c.pair(i,j)) for i,j in combinations(keys,2)], c.size)
                             for keys in (RULES, tuple(X.values()))]
        altered = sum(flips(c.pair(i,X[i])) for i in RULES)
        stable = max(0,original-altered)
        check(stable<=changed and abs(changed-original)<=altered, "impossible split change")
        result["split"] = dict(ordinary=original, exchanged=changed, summed_flips=altered,
                               unchanged_at_least=stable,
                               majority_guaranteed=2*stable>original if original else None)
        verdicts = [x["passes"] for x in result["preservation"].values()]
        result["joint"] = None if None in verdicts else all(verdicts)
    return result


def report():
    c = load(a.v.verify())
    return measure(c, a.key_check(0,c.size)["touched"])


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, indent=2))
