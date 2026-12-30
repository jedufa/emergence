"""One-pool reconstruction of the archived eight-row paired food study."""

from collections import Counter
from functools import lru_cache
import subprocess

from .native import CASE, Unavailable, require, rules, run


GAIN = ("pool arm gain serial parent tick mask guess code prior end removal children decisions "
        "protected entrant first_loss terminal peak copies").split()
END = "pool arm gain serial mask guess code drawn".split()


def _match(word, table):
    """Check all reachable row pairs without the native mask or row-count screens."""
    pairs = [(0, -1)]
    for state, target in pairs:
        for i, (action, successor) in enumerate(table["rows"][target + 1]):
            offset = (0, 0, 2, 2, 1)[i]
            take = word[state] >> offset & 1
            if action != take:
                return False
            dest = word[8 + 6 * state + 2 * offset + (take & i)]
            if (dest, successor) not in pairs:
                pairs.append((dest, successor))
    return True


def _classifier(tables):
    @lru_cache(maxsize=None)
    def label(code):
        require(len(code) == 56 and set(code) <= set("01234567"))
        word = tuple(map(int, code))
        hits = [(t["mask"], t["guess"]) for t in tables if _match(word, t)]
        require(len(hits) <= 1)
        return hits[0] if hits else (None, None)
    return label


def _event(row, label):
    require(label(row["code"]) == (row["mask"], row["guess"]))
    prior, _ = label(row["prior"])
    require(prior != row["mask"] and row["terminal"] <= row["peak"] <= row["copies"])
    changes = [(i, int(a) ^ int(b)) for i, (a, b) in enumerate(zip(row["code"], row["prior"]))
               if a != b]
    require(len(changes) == 1 and changes[0][1].bit_count() == 1)
    i, delta = changes[0]
    if row["tick"] == row["end"]:
        require(row["removal"] == 2 and row["decisions"] == 0)
    return dict(row, prior_mask=prior, edited_bit=3 * i + delta.bit_length() - 1)


def _counts(events):
    kept = [x for x in events if x["terminal"]]
    return dict(gains=len(events), retained_families=len(kept), lost_families=len(events) - len(kept),
                terminal_carriers=sum(x["terminal"] for x in events),
                zero_turn_losses=sum(x["tick"] == x["end"] for x in events),
                exposed_entrants=sum(bool(x["entrant"]) for x in events))


def _arm(index, final, rows, label, include_gains):
    require(final[0] == "b" and int(final[2]) == index and int(final[4]) == 262144)
    events = [_event(x, label) for x in rows if x["arm"] == index and "prior" in x]
    end = [x for x in rows if x["arm"] == index and "drawn" in x]
    counts = Counter(x["gain"] for x in end)
    require([x["gain"] for x in events] == list(range(1, len(events) + 1)))
    require(all(x["terminal"] == counts[x["gain"]] for x in events))
    require(all(1 <= x["gain"] <= len(events) and events[x["gain"] - 1]["mask"] == x["mask"]
                and label(x["code"]) == (x["mask"], x["guess"]) for x in end))
    histogram = {word: int(n) for word, n in (p.split(",") for p in final[26:])}
    require(sum(histogram.values()) == int(final[7]))
    require(Counter(x["code"] for x in end) ==
            {w: n for w, n in histogram.items() if label(w)[0] is not None})
    draws = [x for x in end if x["drawn"]]
    expected = [final[25]] if final[25] in histogram and label(final[25])[0] is not None else []
    require([x["code"] for x in draws] == expected)
    masks = sorted({x["mask"] for x in events})
    groups = []
    changes = []
    for mask in masks:
        group = [x for x in events if x["mask"] == mask]
        groups.append(dict(mask=mask, first_serial=group[0]["serial"], **_counts(group)))
        for prior in masks:
            transition = [x for x in group if x["prior_mask"] == prior]
            if transition:
                changes.append(dict(prior_mask=prior, mask=mask, first=transition[0],
                                    **_counts(transition)))
    result = dict(arm=("clean", "unreliable")[index], births=int(final[10]),
                  edits=int(final[19]), decisions=int(final[13]), population=int(final[7]),
                  masks=groups, between_masks=changes, matched_draw=draws[0] if draws else None,
                  **_counts(events))
    if include_gains:
        result["events"] = events
        result["retained_carriers"] = end
    return result


def summarize(evidence, census, records, tables, include_gains=False):
    label = _classifier(tables)
    rows = []
    for tag, *values in records:
        fields = GAIN if tag == "G" else END
        require(tag in ("G", "H") and len(values) == len(fields))
        row = {k: v if k in ("prior", "code") else int(v) for k, v in zip(fields, values)}
        require(row["pool"] == evidence["pool"] and row["arm"] in (0, 1))
        rows.append(row)
    arms = [_arm(i, census[5 + 3*i], rows, label, include_gains) for i in (0, 1)]
    return dict(status="COMPLETE", scope="exploratory_paired_origin", evidence=evidence,
                reference_rules=len(tables), arms=arms)


def build(pool=CASE, *, include_gains=False):
    """Return one paired historical origin. Missing evidence never means zero gains."""
    try:
        tables = rules()
        evidence, census, records = run(pool, tables)
        return summarize(evidence, census, records, tables, include_gains)
    except Unavailable as exc:
        return dict(status="UNKNOWN", pool=pool, reason=str(exc))
    except (OSError, subprocess.SubprocessError):
        return dict(status="UNKNOWN", pool=pool, reason="UNAVAILABLE_INPUT_OR_CXX17")
