"""When selection stops, and why a positive order score can mislead."""
from argparse import ArgumentParser
import csv
from statistics import median
from . import assay as a, report as r, ledger as l


def overview(repeat):
    base,ids,tapes = r.batch(repeat)
    warm,branches,_ = l.archive.read(base/'ledger',ids,l.CASES,signed_switches=True)
    stats = {'assigned':len(ids),'warm_alive':sum(warm[i,l.census.CUTS[-1]]['live']>0 for i in ids)}
    for arm,name in enumerate(r.ARMS):
        times = [branches[i,arm,1,524288]['tick'] for i in ids if branches[i,arm,1,524288]['start']]
        stats[name] = dict(occupied=[sum(branches[i,arm,1,cut]['live']>0 for i in ids)
                                     for cut in l.CUTS], latest=max(times), median=median(times))
    positives=[]
    with (base/'assessment.csv').open() as f:
        for row in csv.DictReader(f):
            if not int(row['pass']):
                continue
            t = l.archive.machine(row['draw'],True)
            u = branches[int(row['pool']),r.ARMS.index(row['arm']),1,524288]
            grade = []
            for n in range(1,10):
                z, e = a.prepare(t,2,False,2,'G'*n)
                grade.append(a.fork(t,z,2,e))
            pair = {}
            for h in (*a.PRIMARY,*a.CALIBRATED):
                z,e = a.prepare(t,2,False,2,h)
                pair[h] = dict(energy=e,state=z,answer=a.fork(t,z,2,e))
            positives.append(dict(pool=int(row['pool']),arm=row['arm'],cases=int(row['pass']),
                                  grade=grade,histories=pair,occupants=u['hist'][row['draw']],
                                  test=a.play(t,tapes)))
    stats['positive'] = positives
    return stats


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--write',action='store_true')
    stats = [overview(flag) for flag in (False,True)]
    r.save(r.g.HERE/'diagnosis.json',stats,cli.parse_args().write)
    print(stats)
