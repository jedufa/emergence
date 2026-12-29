"""Follow factual birth edges to distinct people at the challenge endpoint."""
import json

from ...transmission import run as source

check = source.check
OUTCOMES = ("direct", "pedigree", "strand")


def trace(data, events):
    """Match the public transmission receipt to the corresponding D5 final census."""
    seed = data["seed"]
    report = json.loads((source.DATA / "results.json").read_bytes())
    check(type(seed) is int and source.digest(source.encode(data)) ==
          report["hashes"].get(f"{seed}.json"), "transmission receipt drift")
    raw = source.d5.RESULT.read_bytes()
    check(source.digest(raw) == report["d5_sha256"], "D5 census drift")
    rows = [r for r in json.loads(raw)["rows"] if r["seed"] == seed]
    check(len(rows) == 1, "D5 assignment")
    row = rows[0]
    check(data["first_child"] == 257 + row["births"] and
          len(data["donors"]) == row["normal_births"], "birth coverage")
    check(not row["normal_active"] or row["normal_ticks"] == 14400, "short survivor")
    return at_endpoint(data, events, row["normal_active"])


def at_endpoint(data, events, active):
    """Count descendants including self and follow each particular donated copy.

    Each set bit is one endpoint person. A birth passes pedigree bits to both
    parents, but each strand passes its bits only to the recorded donor side.
    Read the child's copy before merging into the donor, so another donation
    of the same physical strand cannot count for this branch.
    """
    check(isinstance(events, (set, frozenset)) and
          all(isinstance(pair, tuple) and len(pair) == 2 and
              all(type(uid) is int and uid > 0 for uid in pair) for pair in events),
          "expected a set of (parent, child) UID pairs")
    first = data["first_child"]
    donors = data["donors"]
    check(type(first) is int and first > 0, "birth index")
    entry = {uid for uid, _, _ in data["entry"]}
    check(len(entry) == len(data["entry"]) and
          all(type(uid) is int and 0 < uid < first for uid in entry), "entry identities")

    def known(uid, stop):
        return uid in entry or first <= uid < stop

    last = data["last"]
    check(len(set(last)) == len(last) and
          all(type(uid) is int and known(uid, first+len(donors)) for uid in last),
          "last living identities")
    # Lost worlds can have a nonempty last living snapshot before extinction.
    check(type(active) is int and active in (0, len(last)), "endpoint size")
    end = sorted(last) if active else []
    direct = {uid: 1 << i for i, uid in enumerate(end)}
    people = direct.copy()
    copies = {2*uid+side: bit for uid, bit in direct.items() for side in (0, 1)}
    unions = dict.fromkeys(OUTCOMES, 0)
    pairs = {}
    for i in reversed(range(len(donors))):
        child, sides = first+i, donors[i]
        check(len(sides) == 2 and all(type(x) is int and known(x//2, child) for x in sides)
              and sides[0]//2 != sides[1]//2, "invalid donors")
        pedigree = people.pop(child, 0)
        for side, code in enumerate(sides):
            parent, donor_side = divmod(code, 2)
            strand = copies.pop(2*child+side, 0)
            event = parent, child
            if event in events:
                bits = dict(direct=direct.get(child, 0), pedigree=pedigree, strand=strand)
                check((bits["direct"] | strand) == strand and (strand | pedigree) == pedigree,
                      "inconsistent descent")
                row = dict(parent=parent, child=child, donor_side=donor_side, child_side=side)
                for key, mask in bits.items():
                    row[key] = mask.bit_count()
                    unions[key] |= mask
                pairs[event] = row
            people[parent] = people.get(parent, 0) | pedigree
            copies[code] = copies.get(code, 0) | strand
    check(pairs.keys() == events, "event is not an actual parent donation")
    union = {key: [uid for i, uid in enumerate(end) if mask >> i & 1]
             for key, mask in unions.items()}
    summary = dict(events=len(events), parents=len({p for p, _ in events}),
                   children=len({c for _, c in events}))
    for key in OUTCOMES:
        summary[key+"_pairs"] = sum(row[key] > 0 for row in pairs.values())
        summary[key] = len(union[key])
    return dict(seed=data["seed"], endpoint=len(end), pairs=[pairs[k] for k in sorted(pairs)],
                union=union, summary=summary)
