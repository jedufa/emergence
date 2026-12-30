"""Inspect the most recurrent vanished rule in the complete historical census."""

from ...records import digest, require
from .census import _check, _pools, _rows
from .census_audit import _records
from .machine import ALPHABET, DOMAINS, STARTS, canonical, compare, identity, step, validate

WORD = 361714333728719372
SHORT = 17597086105612       # B, A, skip once. Row 3 is unreachable.
SWITCH = 4363190284          # B, A. Switch on a harmful meal or a pause.
INDEX_SHA = "58705729b5aa1dd43f0741152b88887ecbcb2151987f072bbf00886622241aac"
WORDS_SHA = "fb5a72d928af6a96fe29c5f8f619f3cd40cd36d0fad94fcba7f812bc2e5c2ecf"


def index(work):
    """First occurrence and total changes by origin. Demand an exact full graph match."""
    graph = b"".join(canonical(WORD))
    rows = []
    for record in _records(work, _pools(None, None)):
        for key, pool, row in _rows(*record):
            if key != graph:
                continue
            word, _, gains, end, _, _, _, _, changed, founders, serial, tick, _ = row
            _check(gains and not founders and not end and
                   compare(WORD, word)["verdict"] == "MATCH", "lost rule mismatch")
            rows.append(dict(pool=pool, word=str(word), serial=serial, tick=tick,
                             gained=gains, changed=changed))
    _check(digest(rows) == INDEX_SHA, "lost rule first-gain index mismatch")
    return rows


def _prefix_proof():
    # All three prefixes end cold or after a blank. Both signed questions
    # are legal after each prefix under both grammars.
    result = []
    for prefix in ("", "A.", "b."):
        row = 0
        for symbol in prefix:
            _, row = step(SHORT, row, symbol)
        result.append(dict(prefix=prefix, row=row, A=step(SHORT, row, "A")[0],
                           B=step(SHORT, row, "B")[0]))
    require(len({(p["A"], p["B"]) for p in result}) == 3, "missing row lower bound")
    return result


def _proof(domain):
    equality = compare(WORD, SHORT, domain)
    require(equality["verdict"] == "MATCH" and {y for _, y, _ in equality["closure"]} == {0, 1, 2},
            "three-row realization failed")
    ancestor = compare(WORD ^ (1 << 29), SWITCH, domain)
    require(ancestor["verdict"] == "MATCH" and {y for _, y, _ in ancestor["closure"]} == {0, 1},
            "two-row parent realization failed")
    others = {f"{name}:{start}": compare(WORD, f"{name}:{start}", domain)
              for name in STARTS for start in STARTS[name]}
    others["switch"] = compare(WORD, SWITCH, domain)
    require(all(r["verdict"] == "DIFFERENT" for r in others.values()), "reference collision")
    graph = canonical(WORD, domain)
    return dict(graph_labels=len(graph), rule_id=identity(graph, domain), short=equality,
                first_parent=ancestor, differences=others)


def build():
    """Finite proofs for a selected rule. No historical outcomes are inferred here."""
    states = [{symbol: list(step(SHORT, row, symbol)) for symbol in ALPHABET
               if row != 2 or symbol != "."} for row in range(3)]
    return dict(status="COMPLETE", representative=str(WORD), short_word=str(SHORT),
                switch_word=str(SWITCH), first_parent_word=str(WORD ^ (1 << 29)),
                minimum_rows=3, start=0, row_names=["prefer_B", "prefer_A", "skip_once"],
                states=states, lower_bound=_prefix_proof(), index_sha256=INDEX_SHA,
                proofs={domain: _proof(domain) for domain in DOMAINS})


def _neighbors(word):
    for bit in range(60):
        candidate = word ^ (1 << bit)
        try:
            validate(candidate)
        except ValueError:
            continue
        yield bit, candidate


def _matches(word):
    return compare(word, SWITCH, "free")["verdict"] == "MATCH"


def _path(word):
    """Find a shortest legal path in either bit order. Verify the resulting behavior."""
    require(compare(word, WORD)["verdict"] == "MATCH", "wrong starting rule")
    neighbors = list(_neighbors(word))
    direct = [bit for bit, candidate in neighbors if _matches(candidate)]
    if direct:
        bits = [direct[0]]
    else:
        bits = next(([i, j] for i, middle in neighbors for j, candidate in _neighbors(middle)
                     if i != j and _matches(candidate)), None)
    require(bits, "no verified path of at most two bit edits")
    candidate = word
    for bit in bits:
        candidate ^= 1 << bit
        validate(candidate)
    require(all(compare(candidate, SWITCH, domain)["verdict"] == "MATCH" and
                canonical(candidate, domain) == canonical(SWITCH, domain) for domain in DOMAINS),
            "candidate failed product or canonical graph check")
    return dict(word=str(word), bits=bits, candidate=str(candidate), direct=direct)


def accessibility(words, *, details=False):
    """Shortest edit distances for the verified first gains in ascending pool order."""
    words = list(words)
    require(len(words) == 381 and all(type(x) in (str, int) for x in words)
            and digest([str(x) for x in words]) == WORDS_SHA, "wrong ordered first-gain words")
    paths = [_path(int(word)) for word in words]
    direct = sum(len(p["bits"]) == 1 for p in paths)
    result = dict(first_gains=len(paths), distinct_words=len({p["word"] for p in paths}),
                  switch_word=str(SWITCH), one_bit=direct, two_bits=len(paths)-direct,
                  via_bit_29=sum(29 in p["direct"] for p in paths),
                  words_sha256=WORDS_SHA, paths_sha256=digest(paths))
    if details:
        result["paths"] = paths
    return result
