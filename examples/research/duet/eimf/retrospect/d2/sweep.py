"""Find recurrent action graphs across earlier four-row origins in a fixed order."""
from collections import Counter
from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

from ...records import require
from .discover import _targets, _validate, search
from .machine import canonical, formula
from .replay import Unavailable, compiled, replay


class Index:
    """Compare graph bytes, keeping only one representative genome per graph."""

    def __init__(self, database):
        self.db = database
        self.db.execute("""CREATE TABLE rules (
            graph BLOB PRIMARY KEY, word INTEGER, individuals INTEGER, gains INTEGER,
            retained INTEGER, terminal INTEGER, origins INTEGER, gains_in INTEGER,
            retained_in INTEGER, terminal_in INTEGER
        ) WITHOUT ROWID""")

    def add(self, rows):
        def annotated():
            for graph, word, n, gains, retained, terminal in rows:
                yield (graph, word, n, gains, retained, terminal, 1, int(gains > 0),
                       int(retained > 0), int(terminal > 0))
        self.db.executemany("""INSERT INTO rules VALUES (?,?,?,?,?,?,?,?,?,?)
             ON CONFLICT(graph) DO UPDATE SET individuals=individuals+excluded.individuals,
             gains=gains+excluded.gains, retained=retained+excluded.retained,
             terminal=terminal+excluded.terminal, origins=origins+1,
             gains_in=gains_in+excluded.gains_in, retained_in=retained_in+excluded.retained_in,
             terminal_in=terminal_in+excluded.terminal_in""", annotated())

    def report(self, domain, limit):
        n, recurrent, vanished = self.db.execute("""SELECT count(*),
            count(*) FILTER (WHERE gains_in>1),
            count(*) FILTER (WHERE gains_in>0 AND terminal_in=0) FROM rules""").fetchone()
        ranked = []
        for graph, word, people, gains, retained, end, presence, changes, shared, final in self.db.execute(
                """SELECT * FROM rules WHERE gains_in>0
                ORDER BY gains_in DESC, gains DESC, graph LIMIT ?""", (limit,)):
            require(b''.join(canonical(word, domain)) == graph, 'canonical word mismatch')
            ranked.append(dict(representative=str(word), formula=formula(word, domain),
                               members=people, gains=gains, retained=retained, terminal=end,
                               origins=presence, origins_with_gains=changes,
                               origins_with_retention=shared, origins_at_cutoff=final))
        return dict(matched_graphs=n, gained_in_multiple_origins=recurrent,
                    gained_but_absent_at_every_cutoff=vanished, ranked=ranked)


def build(start, count, rule=None, domain='free', limit=5):
    """No prefix gets promoted to a complete result after any missing or mismatched replay."""
    require(type(start) is int and type(count) is int and count > 0 and
            any(lo <= start < start+count <= stop for lo, stop in
                ((6000000, 6000512), (7000000, 7001024))), 'select a nonempty interval in one panel')
    _validate(domain, 'all', limit)
    _targets(rule, domain)
    require(limit <= 2**63-1, 'invalid ranking limit')
    totals, origins = Counter(), []
    pool = start
    try:
        with TemporaryDirectory() as work, closing(sqlite3.connect(Path(work)/'index')) as db, compiled() as exe:
            index = Index(db)
            for pool in range(start, start+count):
                lives, evidence = replay(pool, binary=exe)
                with db:
                    report = search(lives, rule, domain=domain, limit=0, consume=index.add)
                del lives
                counts = report['summary']
                totals.update(counts)
                origins.append(dict(evidence=evidence, gains=counts['gains'], retained=counts['retained'],
                                    zero_turn=counts['birth'], terminal=report['terminal']))
            result = index.report(domain, limit)
    except Unavailable as exc:
        return dict(status='UNKNOWN', start=start, assigned=count, failed_pool=pool,
                    completed=len(origins), reason=exc.args[0], detail=exc.args[1])
    return dict(status='COMPLETE', domain=domain, rule=rule, start=start, assigned=count,
                totals=dict(totals), origins=origins, **result)
