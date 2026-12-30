"""Find new action rules at parent edges, including zero-turn gains."""

from collections import Counter

from .machine import DOMAINS, STARTS, canonical, compare, identity
from .replay import CASE, Unavailable, replay


CONDITIONS = ("all", "lost", "gone", "kin_only", "retained", "birth")


def _validate(domain, condition, limit):
    if domain not in DOMAINS or condition not in CONDITIONS or type(limit) is not int or limit < 0:
        raise ValueError("invalid domain, condition or limit")


def _targets(rule, domain):
    if rule is None:
        return None
    if rule in STARTS:
        return {canonical(f"{rule}:{start}", domain) for start in STARTS[rule]}
    return {canonical(rule, domain)}


def search(lives, rule=None, *, domain="free", condition="all", limit=5, consume=None):
    """Analyze verified lives in proposal order, indexed from one.

    With no target, every change of canonical graph is a gain. With a target,
    count entries into its union of permitted graphs. A gain after an intervening
    nonmember starts a fresh continuous family, even if an ancestor matched.
    """
    _validate(domain, condition, limit)
    targets = _targets(rule, domain)
    words = {}
    graphs = {}
    labels = [None]
    counts = Counter()
    for x in lives[1:]:
        if x.word not in words:
            g = canonical(x.word, domain)
            words[x.word] = graphs.setdefault(g, g)
        g = words[x.word]
        label = g if targets is None else rule if g in targets else None
        labels.append(label)
        if label is not None:
            counts[g] += 1

    kin = [0] * len(lives)
    continuous = [0] * len(lives)
    children = [0] * len(lives)
    terminal = Counter()
    for i in range(len(lives) - 1, 0, -1):
        x = lives[i]
        p = x.parent
        if not x.end:
            kin[i] += 1
            if labels[i] is not None:
                continuous[i] += 1
                terminal[words[x.word]] += 1
        if p:
            children[p] += 1
            kin[p] += kin[i]
            if labels[i] == labels[p]:
                continuous[p] += continuous[i]

    gains = Counter()
    retained = Counter()
    founders = retained_founders = coverage = 0
    selected = []
    summary = dict(gains=0, retained=0, kin_only=0, gone=0, birth=0,
                   first_read=0, different_action=0, selected=0)
    for i in range(1, len(lives)):
        x = lives[i]
        p = x.parent
        if labels[i] is None or labels[p] == labels[i]:
            continue
        coverage += continuous[i]
        if not p:
            founders += 1
            retained_founders += int(continuous[i] > 0)
            continue
        g = words[x.word]
        gains[g] += 1
        fate = "retained" if continuous[i] else "kin_only" if kin[i] else "gone"
        if continuous[i]:
            retained[g] += 1
        birth = x.end == x.born
        summary["gains"] += 1
        summary[fate] += 1
        summary["birth"] += int(birth)
        summary["first_read"] += int(bool(x.first_read))
        summary["different_action"] += int(bool(x.first_difference))
        if not (condition in ("all", fate) or condition == "lost" and not continuous[i]
                or condition == "birth" and birth):
            continue
        summary["selected"] += 1
        if len(selected) >= limit:
            continue
        parent = lives[p].word
        diff = compare(parent, x.word, domain)
        selected.append(dict(
            serial=i, parent=p, tick=x.born, slot=x.slot, word=str(x.word),
            before=str(parent), edited_bit=(parent ^ x.word).bit_length() - 1,
            rule_id=identity(g, domain), shortest_difference=diff["witness"],
            end=x.end or None, cause=("censored", "energy", "displaced")[x.cause],
            first_read=x.first_read or None, first_difference=x.first_difference or None,
            children=children[i], kin=kin[i], continuous=continuous[i], fate=fate,
        ))

    if coverage != sum(terminal.values()):
        raise Unavailable("PARITY_FAILED", "terminal family accounting mismatch")
    summary["lost"] = summary["gone"] + summary["kin_only"]
    multiplicity = Counter(words.values())
    first_word = {}
    for word, g in words.items():
        first_word.setdefault(g, word)
    if consume is not None:
        consume((b"".join(g), first_word[g], counts[g], gains[g], retained[g], terminal[g])
                for g in counts)
    top = sorted(counts, key=lambda g: (-gains[g], -counts[g], g))[:limit]
    return dict(
        domain=domain, rule=str(rule) if rule is not None else None, condition=condition,
        distinct_words=len(words), distinct_rules=len(graphs), matching_rules=len(counts),
        founders=founders, retained_founders=retained_founders,
        terminal=sum(terminal.values()), terminal_rules=len(terminal), summary=summary, examples=selected,
        rules=[dict(rule_id=identity(g, domain), representative=str(first_word[g]),
                    words=multiplicity[g], individuals=counts[g], gains=gains[g],
                    retained=retained[g], terminal=terminal[g]) for g in top],
    )


def discover(pool=CASE, *, shifts=None, rule=None, domain="free", condition="all", limit=5):
    """Replay one pool. Never turn evidence or parity failures into zero counts."""
    _validate(domain, condition, limit)
    _targets(rule, domain)  # validate a user-supplied word before compiling
    try:
        lives, evidence = replay(pool, shifts)
        report = search(lives, rule, domain=domain, condition=condition, limit=limit)
        return dict(status="COMPLETE", evidence=evidence, **report)
    except Unavailable as exc:
        reason, detail = exc.args
        return dict(status="UNKNOWN", pool=pool, reason=reason, detail=detail)
