"""Reconcile the archived passages with inherited strands and an independent recurrence."""
from collections import namedtuple
from dataclasses import dataclass
import json

from ...activation import decisions as d
from ...activation.cohort import b, check, r
from ..measure import E
from .native import BORN, LAST, SEED, TARGETS

Ledger = namedtuple('Ledger', 'act margin intake ready alive parent balance births child a b mate post')
Choice = namedtuple('Choice', 'state base scores pay')
Edit = namedtuple('Edit', 'start ordinary stale state scores pay families')
Trial = namedtuple('Trial', 'result choice states scores')


@dataclass
class Circuit:
    uid: int
    pair: tuple

    def __post_init__(self):
        self.rows = r.decode(self.pair)
        self.model = r.source.model(self.pair)
        self.width = len(self.rows)
        self.units = []

    def response(self, delay, change):
        """Derive sensitivity from the inherited circuit using a single unit input."""
        while len(self.units) <= delay:
            old = self.units[-1] if self.units else (0,)*self.width
            self.units.append(self.advance(old, int(not self.units)))
        return tuple(v*change for v in self.units[delay])

    def advance(self, state, reading):
        out = r.update(self.rows, state, reading)
        check(out == tuple(r.source.e.next_hidden(self.model[0], state, reading)), 'inherited state')
        return out

    def read(self, state, base):
        scores, winner, strict = r.score(self.rows, state, base)
        check(tuple(scores) == d.dense_scores(self.model, state, base), 'inherited motors')
        check((winner, int(strict)) == (d.best(scores)[0], int(d.best(scores)[1] > 0)), 'tie rule')
        return tuple(scores)


def payment(uid, scores, before, pay):
    check(d.best(scores) == (pay.act, pay.margin) and pay.act in (0, 5), 'ledger winner')
    check(pay.alive and pay.balance > 0 and pay.parent == int(bool(pay.child)) and
          pay.balance == pay.ready-15*pay.parent, 'family payment')
    check(bool(pay.intake) == bool(pay.act) and abs(pay.intake) <= 7, 'gather accounting')
    fee = before+pay.intake-int(pay.act != 0)-pay.ready
    check(fee in (0, 1), 'unexplained physical expense')
    if pay.parent:
        check(pay.act == 0 and min(pay.ready, pay.mate) >= 60 and uid in (pay.a, pay.b)
              and pay.a != pay.b and pay.post == pay.mate-15, 'ineligible parents')
    else:
        check(not any(pay[-5:]), 'spurious family')
    return fee


def parse(raw):
    archive = json.loads(r.source.SOURCE.read_bytes())
    pairs, _ = b.f.ancestry(archive)
    check(archive['seed'] == SEED, 'wrong archive')
    circuits = {uid: Circuit(uid, pairs[uid]) for uid in BORN}
    traces, energies = {uid: [] for uid in BORN}, {uid: [] for uid in BORN}
    probes = {tick: {} for tick in TARGETS}
    states = {uid: (0,)*c.width for uid, c in circuits.items()}

    def parents(child):
        i = child-archive['first_child']
        check(0 <= i < len(archive['donors']), 'child outside archive')
        return tuple(x//2 for x in archive['donors'][i])

    *lines, footer = raw.decode('ascii').splitlines()
    check(footer.split() == ['T', str(len(archive['donors'])), *(['0']*5),
                            str(max(TARGETS)-min(BORN.values()))], 'coverage')
    for line in lines:
        tag, who, when, *fields = line.split()
        uid, tick = int(who), int(when)
        c, trace = circuits[uid], traces[uid]
        n = c.width
        if tag == 'D':
            age, width, *v = map(int, fields)
            state, base, scores = tuple(v[:n]), tuple(v[n:n+7]), tuple(v[n+7:n+14])
            pay = Ledger(*v[n+14:])
            check(age == len(trace)+1 == tick-BORN[uid] and width == n, 'age or width')
            check(state == states[uid] and c.read(state, base) == scores, 'private or full scores')
            payment(uid, scores, energies[uid][-1] if trace else 30, pay)
            if pay.child:
                check(parents(pay.child) == (pay.a, pay.b), 'factual parent donation')
            energies[uid].append(pay.balance)
            states[uid] = c.advance(state, pay.balance)
            check(max(map(abs, states[uid])) < 1023, 'clipped factual update')
            trace.append(Choice(state, base, scores, pay))
            continue
        start = int(fields[0])
        check(TARGETS[tick] == uid and len(trace) == tick-BORN[uid] and
              start not in probes[tick], 'invalid probe identity')
        if tag == 'X':
            _, code, stop = fields
            probes[tick][start] = (code, int(stop))
            continue
        check(tag == 'P', 'invalid observation')
        _, original, stale, *v = map(int, fields)
        state, scores = tuple(v[:n]), tuple(v[n:n+7])
        pay = Ledger(*v[n+7:n+20])
        fees = [payment(uid, s, trace[-2].pay.balance, p)
                for s, p in ((scores, pay), (trace[-1].scores, trace[-1].pay))]
        check(fees[0] == fees[1] and pay.act != trace[-1].pay.act, 'alternate action or fee')
        check(c.read(state, trace[-1].base) == scores, 'alternate scores')
        tail = v[n+20:]
        families = []
        for p in (trace[-1].pay, pay):
            births = [tuple(tail[j:j+3]) for j in range(0, 3*p.births, 3)]
            check(all(len(x) == 3 for x in births) and
                  [x for x in births if uid in x[1:]] == ([(p.child,p.a,p.b)] if p.parent else []),
                  'parent slots')
            families.append(births)
            tail = tail[3*p.births:]
        check(not tail and all(parents(child) == (a,b) for child,a,b in families[0]), 'family ledger')
        probes[tick][start] = Edit(start, original, stale, state, scores, pay, families)
    check(all(len(trace) == LAST[uid]-BORN[uid] for uid, trace in traces.items()),
          'truncated passage')
    return circuits, traces, probes
