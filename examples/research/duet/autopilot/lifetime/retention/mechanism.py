"""Follow two selected impulses through every intermediate private update."""
from collections import Counter
import json
from . import run as r

# One-based edited balance and final decision number.
CASES = {216255:(138,276),216457:(3,87)}


def linear(values, width):
    """Independent closed form for these two circuits when clipping is inactive."""
    e = [0,0,0]+values
    states = [(0,)*width]
    for j in range(3,len(e)):
        a,b,c,d = e[j],e[j-1],e[j-2],e[j-3]
        f = states[-1][3]
        state = (a,a-b,a-2*b+c,-a-b+c-d-f)
        states.append(state if width == 4 else state+(f-a,))
    return states


def compare(pair, trace, edit, target, dose, clamp=None, restore=False):
    """Keep factual records after differences for the terminal sensitivity only."""
    rows, states, actual = r.path(pair,trace[:target])
    i = edit-1
    end = target-1
    e = [x[1] for x in trace[:end]]
    e[i] += dose
    r.check(e[i] > 0 and i<end,"ineligible edit")
    changed = states[:i+1]
    first = first_score = None
    for j in range(i,end):
        used = changed[-1]
        if clamp is not None and j==i+1+clamp:
            # Do not replace row four's contribution to row five.
            # Only replace row four's own diagonal, preserving other terms.
            out = list(r.update(rows,used,e[j]))
            edited = list(used)
            edited[3] = states[j][3]
            out[3] = r.update(rows,edited,e[j])[3]
            if restore:
                out[3] = r.update(rows,used,e[j])[3]
            nxt = tuple(out)
        else:
            nxt = r.update(rows,used,e[j])
        changed.append(nxt)
        scores,win,_ = r.score(rows,nxt,trace[j+1][2])
        if scores != actual[j+1][0] and first_score is None:
            first_score = j+2
        if win != actual[j+1][1] and first is None:
            first = j+2
    return dict(first=first, first_score=first_score, scores=scores,
                original=actual[-1][0], end=changed[-1],
                factual_end=states[end], states=changed, factual=states[:end+1])


def classify(first, target):
    return "earlier" if first and first<target else "at_target" if first else "same"


def margin(scores):
    ordered = sorted(scores,reverse=True)
    return ordered[0]-ordered[1]


def nuisance(x,k):
    def winner(scores, j, delta):
        z = list(scores)
        z[j] += delta
        return z.index(max(z)),margin(z)
    natural = [winner(x[key],0,0)[0] for key in ("original","scores")]
    summary = Counter()
    for j in range(7):
        for d in (-k,k):
            (a,u),(b,v) = (winner(x[key],j,d) for key in ("original","scores"))
            summary['same_pair' if [a,b]==natural else 'other_pair'] += 1
            summary['different'] += int(a!=b)
            summary['strict_difference'] += int(a!=b and u>0 and v>0)
    return summary


def describe(uid,pair,trace):
    edit,target = CASES[uid]
    gap = target-edit-1
    rows = r.decode(pair)
    witness = compare(pair,trace,edit,target,-8)
    r.check(witness["first"]==target, "first winner")
    data = [v for _,v,_ in trace[:target-1]]
    width = len(rows)
    r.check(width in (4,5), "wrong width")
    expected = [(1,[]),(1,[(0,-1)]),(1,[(0,-1),(1,-1)]),
                (-1,[(0,-1),(1,1),(2,-1),(3,-1)]),(-1,[(3,1)])]
    r.check([row[:2] for row in rows] == expected[:width], "unrecognized recurrence")
    linear_ok = []
    for key in ("factual","states"):
        adjusted = data.copy()
        if key=="states":
            adjusted[edit-1] -= 8
        calc = linear(adjusted,width)
        linear_ok.append(calc==witness[key])
    delta = [y[3]-x[3] for x,y in zip(witness["factual"][edit:],witness["states"][edit:],strict=True)]
    pattern = [8,0,-8]+[16 if k%2 else -16 for k in range(3,gap+1)]
    doses = {"earlier":[],"at_target":[],"same":[]}
    strict = []
    for d in range(-16,17):
        if not d or data[edit-1]+d<1:
            continue
        result = compare(pair, trace, edit, target, d)
        doses[classify(result['first'],target)].append(d)
        if result['first']==target and min(margin(result[k]) for k in ("scores","original"))>0:
            strict.append(d)
    timing = Counter()
    for position in range(1,target-6):
        group = "odd" if (target-position-1)%2 else "even"
        if data[position-1]<=8:
            timing[group+"_ineligible"] += 1
            continue
        result = compare(pair,trace,position,target,-8)
        timing[group+"_"+classify(result['first'],target)] += 1
    controls = {}
    for clamp,restore in ((0,False),(4,False),(4,True)):
        x = compare(pair,trace,edit,target,-8,clamp,restore)
        controls["restore" if restore else f"clamp_{clamp}"] = dict(
            first=x["first"], scores=x["scores"],terminal=x["end"],
            identical_factual_end=x["end"]==x["factual_end"],
            restored_path=x["states"]==witness["states"])
    return dict(uid=uid,edit=edit,target=target,common=gap,value=data[edit-1],
                linear_exact=linear_ok,impulse_exact=delta==pattern,
                maximum_absolute=max(abs(v) for key in ("factual","states")
                                     for h in witness[key] for v in h),
                first_score=witness["first_score"],first_action=witness["first"],
                factual_state=witness["factual_end"],changed_state=witness["end"],
                factual_scores=witness["original"],changed_scores=witness["scores"],
                factual_margin=margin(witness["original"]),changed_margin=margin(witness["scores"]),
                dose_sets=doses,strict_target=strict,position_counts=timing,
                one_point=nuisance(witness,1),eight_points=nuisance(witness,8),controls=controls)


def generate():
    out = [describe(uid,pair,trace) for uid,pair,trace in r.histories() if uid in CASES]
    r.check(len(out)==2,"missing case")
    return out


if __name__ == "__main__":
    print(json.dumps(generate(),indent=2,sort_keys=True))
