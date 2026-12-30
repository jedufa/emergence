"""K-way merge of the four-row free-language census, comparing full graph bytes."""

from bisect import insort
from heapq import merge
from itertools import groupby
from operator import itemgetter

from ...records import digest
from .machine import STARTS, canonical, formula
from .replay import Unavailable


class _Counts:
    """One observation per distinct graph in this panel or union of panels."""

    def __init__(self):
        self.matched_graphs = self.gained_graphs = self.graphs_at_cutoff = 0
        self.gained_in_multiple_origins = self.gained_but_absent_at_every_cutoff = 0
        self.recurrent_but_absent_at_every_cutoff = self.gained_only_by_zero_turn_children = 0
        self.gained_only_by_zero_turn_children_without_founders = 0
        self.different_action_graphs = self.different_action_absent_at_every_cutoff = 0
        self.different_action_in_multiple_origins = self.repeated_action_without_founders = 0
        self.repeated_action_without_founders_absent_at_every_cutoff = 0

    def add(self, changes, finals, acted, founders, only_zero):
        self.matched_graphs += 1
        self.graphs_at_cutoff += bool(finals)
        if changes:
            self.gained_graphs += 1
            self.gained_in_multiple_origins += changes > 1
            self.gained_but_absent_at_every_cutoff += not finals
            self.recurrent_but_absent_at_every_cutoff += changes > 1 and not finals
            self.gained_only_by_zero_turn_children += only_zero
            self.gained_only_by_zero_turn_children_without_founders += only_zero and not founders
        if acted:
            self.different_action_graphs += 1
            self.different_action_absent_at_every_cutoff += not finals
        if acted > 1:
            self.different_action_in_multiple_origins += 1
            if not founders:
                self.repeated_action_without_founders += 1
                self.repeated_action_without_founders_absent_at_every_cutoff += not finals


def _totals(origins):
    keys = ("births", "decisions", "edits", "terminal", "gains", "retained", "kin_only",
            "gone", "birth", "first_read", "different_action", "lost", "novel_rules",
            "novel_first_zero", "novel_first_zero_at_cutoff")
    return dict({key: sum(row[key] for row in origins) for key in keys},
                extinct=sum(not row["terminal"] for row in origins),
                origins_with_zero_turn=sum(bool(row["birth"]) for row in origins))


def _keep(best, limit, key, item):
    if limit and (len(best) < limit or key < best[-1][0]):
        insort(best, (key, item))
        del best[limit:]


def _formula(graph, word):
    if b"".join(canonical(word)) != graph:
        raise Unavailable("PARITY_FAILED", "representative rule mismatch")
    return dict(representative=str(word), formula=formula(word))


def _describe(rows):
    graph, pool, row = rows[0]
    totals = [sum(column) for column in zip(*(x[2][1:10] for x in rows))]
    people, gains, end, retained, kin_only, zero, read, acted, founders = totals
    return dict(**_formula(graph, row[0]), representative_pool=pool, members=people,
                gains=gains, retained=retained, terminal=end, kin_only=kin_only, birth=zero,
                first_read=read, different_action=acted, founders=founders, origins=len(rows),
                origins_with_gains=sum(bool(x[2][2]) for x in rows),
                origins_with_retention=sum(bool(x[2][4]) for x in rows),
                origins_at_cutoff=sum(bool(x[2][3]) for x in rows),
                origins_with_different_action=sum(bool(x[2][8]) for x in rows))


def _reentry(entry):
    graph, pool, row = entry
    word, _, gains, end, retained, _, zero, _, acted, _, serial, tick, _ = row
    return dict(**_formula(graph, word), pool=pool, serial=serial, tick=tick,
                gains=gains, terminal=end, retained=retained, birth=zero,
                different_action=acted)


def _tracker(evidence, hits):
    """Secondary endpoint check. A union of starts counts an origin only once."""
    available = at_cut = carriers = draws = zero = returned = 0
    for origin in evidence:
        entries = hits.get(origin["pool"], ())
        draw = origin["draw"]
        drawn = draw is not None and b"".join(canonical(int(draw, 16))) in TRACKER
        if not entries:
            if drawn:
                raise Unavailable("PARITY_FAILED", "tracker draw without a matching rule")
            continue
        first = min(entries, key=lambda x: x[2][10])[2]
        live = sum(row[3] for _, _, row in entries)
        if not first[10] or drawn and not live:
            raise Unavailable("PARITY_FAILED", "tracker founder or draw mismatch")
        available += 1
        at_cut += bool(live)
        carriers += live
        draws += drawn
        if first[12] & 4:
            zero += 1
            returned += bool(first[3])
    return dict(ever=available, origins_at_cutoff=at_cut, individuals_at_cutoff=carriers,
                final_draw_hits=draws, first_zero=zero, first_zero_same_graph_at_cutoff=returned)


TRACKER = {b"".join(canonical(f"tracker:{i}")) for i in STARTS["tracker"]}


def _panel(evidence, counts, hits):
    return dict(first=evidence[0]["pool"], last=evidence[-1]["pool"], assigned=len(evidence),
                totals=_totals(evidence), tracker=_tracker(evidence, hits), **vars(counts))


def summarize(streams, origins, limit):
    """Keep only one graph group and bounded rankings beyond the input streams."""
    complete, early, later = _Counts(), _Counts(), _Counts()
    shared = both = both_acted = both_vanished = both_acted_vanished = 0
    best, vanished, reentries = [], [], []
    tracker = {}
    for graph, items in groupby(merge(*streams), itemgetter(0)):
        rows = list(items)
        if graph in TRACKER:
            for entry in rows:
                tracker.setdefault(entry[1], []).append(entry)
        # Each stream is strictly ordered by rule. Within a group the merge
        # compares pool IDs, fixing both the representative and the tie order.
        left = None
        changes = finals = acted = founders = gains = zero = different = 0
        for entry in rows:
            _, pool, row = entry
            _, _, g, t, _, _, z, _, d, f, serial, _, flags = row
            if left is None and pool >= 7000000:
                left = changes, finals, acted, founders, gains, zero
            changes += bool(g)
            finals += bool(t)
            acted += bool(d)
            founders += f
            gains += g
            zero += z
            different += d
            if t and not f and flags & 4:
                _keep(reentries, limit, (pool, serial), entry)
        complete.add(changes, finals, acted, founders, gains == zero)
        if left is None:
            early.add(changes, finals, acted, founders, gains == zero)
        elif rows[0][1] >= 7000000:
            later.add(changes, finals, acted, founders, gains == zero)
        else:
            shared += 1
            c, t, d, f, g, z = left
            early.add(c, t, d, f, g == z)
            later.add(changes-c, finals-t, acted-d, founders-f, gains-g == zero-z)
            if 0 < c < changes:
                both += 1
                both_vanished += not finals
            if 0 < d < acted:
                both_acted += 1
                both_acted_vanished += not founders and not finals
        if changes:
            _keep(best, limit, (-changes, -gains, graph), rows)
        if acted > 1 and not founders and not finals:
            _keep(vanished, limit, (-acted, -different, graph), rows)

    panels = {}
    for key, counts, lower in (("discovery", early, True), ("confirmation", later, False)):
        evidence = [row for row in origins if (row["pool"] < 7000000) == lower]
        if evidence:
            panels[key] = _panel(evidence, counts, tracker)
    overlap = None if len(panels) < 2 else dict(
        present_in_both=shared, gained_in_both=both, different_action_in_both=both_acted,
        gained_in_both_absent_at_every_cutoff=both_vanished,
        different_action_in_both_without_founders_absent_at_every_cutoff=both_acted_vanished)
    arrivals = [min(tracker[pool], key=lambda x: x[2][10]) for pool in sorted(tracker)]
    recovered = [entry for entry in arrivals if entry[2][12] & 4 and entry[2][3]]
    return dict(**vars(complete), tracker=_tracker(origins, tracker),
                tracker_first_zero_reentries=[_reentry(row) for row in recovered[:limit]],
                totals=_totals(origins), panels=panels, overlap=overlap,
                origins_sha256=digest(origins), ranked=[_describe(rows) for _, rows in best],
                recurrent_lost=[_describe(rows) for _, rows in vanished],
                first_zero_reentries=[_reentry(row) for _, row in reentries])
