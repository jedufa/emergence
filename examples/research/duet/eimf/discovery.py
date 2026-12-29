"""Explore repeated three-action sequences in archived, time-aligned CPU copies."""
from collections import Counter, defaultdict

from .realized import PINS, ecology
from .records import digest, loads, require


VERSION = "eimf.discovery.v1"
STOCKS = ("8", "16", "32", "64", "abundant")


def _read(path, expected):
    raw = (ecology.HERE / path).read_bytes()
    require(ecology.digest(raw) == expected, "discovery archive changed at " + path)
    return raw


def _sources():
    meta = {name: loads(_read(name, pin)) for name, pin in PINS.items()}
    stock = meta["stock/summary.json"]
    require(stock["reference_sha256"] == meta["data/summary.json"]["receipts_sha256"],
            "inconsistent ecological reference")
    return {"data/receipts.jsonl": stock["reference_sha256"],
            **{"stock/" + k: v for k, v in stock["sha256"].items() if k.endswith(".jsonl")}}


def _pairs(sources):
    origins = ecology.assignments()
    for stock in STOCKS:
        path = "data/receipts.jsonl" if stock == "abundant" else f"stock/stock{stock}.jsonl"
        for origin, line in zip(origins, _read(path, sources[path]).splitlines(), strict=True):
            receipt = loads(line)
            traces = ecology.audit(receipt, origin)
            seed = origin["seed"]
            start, span, _, _ = ecology.schedule(seed)
            for sign in (-1, 1):
                # The discovery rule sees only recorded action IDs and schedule coordinates.
                a, b = ("".join(str(d["action"]) for d in traces[sign, arm])
                        for arm in ("switch", "steady"))
                require(a[:start] == b[:start], "pre-switch actions disagree")
                a, b = a[start:start+span], b[start:start+span]
                common = min(len(a), len(b))
                differences = [ecology.ENTRY + start + i
                               for i, (x, y) in enumerate(zip(a, b)) if x != y]
                yield dict(origin=seed, uid=receipt["uid"], stock=stock, polarity=sign,
                           start_tick=ecology.ENTRY + start, scheduled=span,
                           switch_decisions=len(a), steady_decisions=len(b), shared=common,
                           switch=a[:common], steady=b[:common], differing_ticks=differences)


def _windows(pair):
    if pair["shared"] < 6:  # Require room for two disjoint triplets on both sides.
        return
    for offset in range(pair["shared"] - 2):
        key = {k: pair[k] for k in ("origin", "uid", "stock", "polarity")}
        key["tick"] = pair["start_tick"] + offset
        yield key, pair["switch"][offset:offset+3], pair["steady"][offset:offset+3]


def _origin(rows, catalog):
    seed = rows[0]["origin"]
    left, right = Counter(), Counter()
    repeated = set()
    changed = differing = 0
    for row in rows:
        windows = list(_windows(row))
        differing += sum(a != b for _, a, b in windows)
        changed += any(a != b for _, a, b in windows)
        for arm, totals in (("switch", left), ("steady", right)):
            text = row[arm] if windows else ""
            for i in range(len(windows)):
                word = text[i:i+3]
                totals[word] += 1
                catalog[word][arm].add(seed)
                if text.find(word) + 3 <= i:
                    repeated.add(word)
                    catalog[word]["repeated"].add(seed)
    supported = [r for r in rows if r["shared"] >= 6]
    return dict(origin=seed, uid=rows[0]["uid"], pairs=len(rows), supported=len(supported),
                decisions=sum(r["shared"] for r in supported),
                differing_decisions=sum(len(r["differing_ticks"]) for r in supported),
                windows=sum(left.values()), changed_pairs=changed, differing_windows=differing,
                switch=dict(left), steady=dict(right), repeated=sorted(repeated),
                both=sorted(left.keys() & right.keys()), union=sorted(left.keys() | right.keys()),
                equal_pooled_counts=left == right if left else None)


def _review(pairs, catalog):
    strata = defaultdict(list)
    for row in pairs:
        for identity, a, b in _windows(row):
            if a != b:
                reason = "changed"
            elif len(catalog[a]["switch"] | catalog[a]["steady"]) == 1:
                reason = "single_origin"
            else:
                reason = "shared"
            strata[row["origin"], reason].append(identity)
    draw, audit = [], []
    for (origin, reason), records in sorted(strata.items()):
        # Ordinary windows have a protected draw even in origins without a contrast.
        n = len(records) if reason == "changed" else (len(records)+9)//10
        chosen = sorted(records, key=lambda x: digest([VERSION, "sample", x]))[:n]
        draw.extend(chosen)
        audit.append(dict(origin=origin, reason=reason, population=len(records),
                          selected=n, cases=chosen))
    return dict(blind_draw=sorted(draw, key=lambda x: digest([VERSION, "mix", x])), strata=audit)


def build():
    sources = _sources()
    pairs = list(_pairs(sources))
    groups = defaultdict(list)
    for row in pairs:
        groups[row["origin"], row["stock"]].append(row)
    require(len(groups) == 20 and all(len(group) == 2 for group in groups.values()),
            "incomplete discovery panel")
    exchanges = []
    for (origin, stock), (a, b) in groups.items():
        if (a["shared"] >= 6 and a["switch"] != a["steady"]
                and a["switch"] == b["steady"] and a["steady"] == b["switch"]):
            exchanges.append(dict(origin=origin, stock=stock, shared_decisions=a["shared"]))
    catalog = defaultdict(lambda: {k: set() for k in ("switch", "steady", "repeated")})
    subjects = [_origin([r for r in pairs if r["origin"] == key], catalog) for key in ecology.KEYS]
    return dict(schema=VERSION, mode="discovery", execution_authority=False,
                source_sha256={**PINS, **sources, "longitudinal": ecology.ARCHIVE_HASH},
                scope="Four selected CPU subjects. Copies, overlapping windows and stock settings "
                      "share origins. Exposure depends on survival. No inference of learning or utility.",
                pairs=pairs, subjects=subjects, reciprocal_exchanges=exchanges,
                patterns={word: {k: sorted(ids) for k, ids in detail.items()}
                          for word, detail in sorted(catalog.items())},
                review=_review(pairs, catalog))


def markdown(result):
    lines = ["## Repeated action sequences", "", result["scope"], "",
             "Compare the switched and steady copies over their shared decisions in the changed "
             "interval. Each pair needs six shared decisions. A repeat requires two disjoint "
             "occurrences in a single trace.", "",
             "| Origin | Supported pairs | Changed pairs | Different actions | Different triplets | "
             "Shared patterns / union | Repeated patterns |", "|---:|---:|---:|---:|---:|---:|---|"]
    for row in result["subjects"]:
        lines.append(f"| {row['origin']} | {row['supported']}/{row['pairs']} | {row['changed_pairs']} "
                     f"| {row['differing_decisions']}/{row['decisions']} "
                     f"| {row['differing_windows']}/{row['windows']} | "
                     f"{len(row['both'])}/{len(row['union'])} | {', '.join(row['repeated']) or 'none'} |")
    lines.extend(["", "Each digit is one action ID. Repeated patterns include either arm. "
                  "A change at one decision can affect three overlapping windows.", ""])
    for row in result["reciprocal_exchanges"]:
        lines.append(f"- Origin {row['origin']} at stock {row['stock']} exchanges the two action "
                     f"sequences exactly across opposite starting polarities for "
                     f"{row['shared_decisions']} shared decisions.")
    repeated = [w for w, support in result["patterns"].items() if len(support["repeated"]) >= 2]
    equal = sum(row["equal_pooled_counts"] is True for row in result["subjects"])
    lines.extend(["", f"Pooling opposite polarities and stocks gives identical triplet counts "
                  f"in {equal} origins. Patterns repeating in at least two origins include "
                  f"{', '.join(repeated)}. Compare current "
                  "physiology and observation histories before proposing a mechanism.", "",
                  f"The mixed review draw contains {len(result['review']['blind_draw'])} windows, "
                  "including ordinary shared patterns."])
    return "\n".join(lines)
