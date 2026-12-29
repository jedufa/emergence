"""Sensitivity of the last-two comparator to unobserved table entries.

Recompute the original score digest before interpreting altered results.
The unaltered driver receives both the original and the alternative table.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import tempfile

from examples.research.duet.autopilot.lifetime.d2.colonies.shifts.trials import run, score, tapes


from . import scalar


def require(ok, message):
    if not ok:
        raise ValueError(message)


def cleaned(machine):
    """Replace only the unobserved rise transitions at rest or on a blank."""
    return tuple(tuple((eat,low,high if eat and i!=1 else low)
                       for i,(eat,low,high) in enumerate(row)) for row in machine)


def analyze(tables, groups, seed, original):
    results, adjusted, controls, frozen = {}, {}, {}, {}
    alternatives = {name:cleaned(m) for name,m in tables.items()}
    for key in list(alternatives):
        if alternatives[key]==tables[key]:
            del alternatives[key]
    with tempfile.TemporaryDirectory() as work:
        driver = score.build(Path(work))
        for schedule in tapes.SCHEDULES:
            cases = list(tapes.generate(schedule,seed,'change'))
            require(cases==scalar.generate(seed,schedule,'change'), 'independent tape discrepancy')
            signed=sum(c!=0 for path in cases for c,*_ in path)
            caps=scalar.recent_caps(cases)
            old,refs,digest = score.evaluate(driver,cases,tables)
            alt,refs2,digest2 = score.evaluate(driver,cases,alternatives)
            require(digest==digest2==original['hashes'][schedule],'tape drift')
            require(refs==refs2==original['controls'][schedule],'rival drift')
            for label,record in alt.items():
                for arm in ('full','false','clear','sham'):
                    require(record[arm]==old[label][arm], 'an observed transition changed')
            results[schedule] = old
            controls[schedule] = refs
            adjusted[schedule] = {k:alt.get(k,r) for k,r in old.items()}
            changed, net, returns, status = 0, 0, 0, 0
            for key, row in old.items():
                revision = adjusted[schedule][key]
                for treatment in (row,revision):
                    scalar.limits(treatment,signed,caps)
                    require(score.gates(treatment,refs)==scalar.threshold(treatment,refs),'threshold disagreement')
                x, y = row['recent'], revision['recent']
                changed += (x != y)
                net += x['net'] != y['net']
                returns += any(x[f'hit{i}'] != y[f'hit{i}'] for i in (1,2))
                status += score.gates(row,refs)['passed'] != score.gates(revision,refs)['passed']
            frozen[schedule] = dict(recent_caps=caps,changed=changed,energy=net,scored_returns=returns,gate=status,
                max_return_hits={a:max(r[a]['hit'+p] for r in old.values() for p in '012')
                                 for a in ('false','clear','recent')})
    digest = sha256(run.encode(results)).hexdigest()
    require(digest==original['outcomes_sha256'] and len(tables)==original['types'],'primary outcome mismatch')
    prev = score.winners(results,controls)
    curr = score.winners(adjusted,controls)
    summary={}
    for arm, cohort in groups.items():
        sampled = {i:g for i,(g,_) in cohort.items() if g is not None}
        before = {i for i,g in sampled.items() if g in prev}
        now = {i for i,g in sampled.items() if g in curr}
        primary = original['groups'][arm]
        require(before==set(map(int,primary['qualified'])) and
                len(cohort)==primary['assigned'] and len(sampled)==primary['occupied'], 'draw mismatch')
        earlier = {i for i,(_,group) in cohort.items() if any(g in prev for g in group)}
        latest = {i for i,(_,group) in cohort.items() if any(g in curr for g in group)}
        require(earlier==set(primary['qualified_in_paired_census']), 'whole-census mismatch')
        summary[arm] = dict(assigned=len(cohort), drawn=len(sampled),
            primary_hits=len(before), revised_hits=len(now), removed=sorted(before-now),
            added=sorted(now-before), paired_removed=sorted(earlier-latest),
            paired_added=sorted(latest-earlier))
    return dict(types=len(tables),altered_tables=len(alternatives),primary_sha256=digest,
                sensitivity_sha256=sha256(run.encode(adjusted)).hexdigest(),
                schedules=frozen, primary_hits=len(prev), revised_hits=len(curr),
                lost_types=len(prev-curr), new_types=len(curr-prev), groups=summary)


def report(confirmation=None, reference=None):
    if confirmation is None:
        rows,_ = run.c.read(run.c.HERE/'ledger')
        seed=tapes.TRAIN
        reference=reference or score.HERE/'discovery.json'
    else:
        from examples.research.duet.autopilot.lifetime.d2.colonies.shifts.confirmation import generate
        require(reference is not None, 'provide the original trial report')
        rows,_=run.c.read(confirmation,range(generate.START,generate.END),generate.CASES)
        seed=tapes.REPEAT
    tables,groups=run.collect(rows, confirmation is not None)
    return analyze(tables,groups,seed,json.loads(reference.read_bytes()))


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--confirmation',type=Path)
    parser.add_argument('--reference',type=Path)
    args=parser.parse_args()
    print(json.dumps(report(args.confirmation,args.reference),sort_keys=True,indent=2))
