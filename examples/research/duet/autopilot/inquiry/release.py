"""Compact evidence for a checked study. Publication never dispatches work."""
import argparse
import fcntl
import json
import os
from pathlib import Path

from proof import fingerprints
from prospect.sim import encode, require
from .engine import read, run


def compact(case):
    event = case['event']
    row = {k:case[k] for k in ('seed','group','classification','hit','stable','ends')}
    row.update({k:event[k] for k in ('uid','tick','a','b','copies','pedigree')})
    if case['hit']:
        row.update({k:case[k] for k in ('probes','relays','repeats')})
    return row


def snapshot(root):
    """Call under a read lock after the study passed a complete audit."""
    audit = read(root/'audit.json')
    report = read(root/'report.json')
    receipt = read(root/'receipt.json')
    return dict(schema='duet.birth-inquiry/1',plan=read(root/'plan.json'),
                report_sha256=receipt['files']['report.json'],
                audit_sha256=receipt['files']['audit.json'],
                survey_sha256=receipt['survey'],
                measurements=fingerprints(root),
                summary=report['summary'], checks=audit['checks'],
                ranked=[compact(c) for c in report['cases']])


def record(root, jobs, compare=None, write=None):
    """Hold the same shared lock across replay, measurement hashing and comparison."""
    root = Path(root).resolve()
    fd = os.open(root,os.O_RDONLY)
    try:
        fcntl.flock(fd,fcntl.LOCK_SH|fcntl.LOCK_NB)
        result = run(root,jobs,audit=True)
        actual = snapshot(root)
        if compare is not None:
            require(encode(actual)==encode(read(compare)), 'study differs from published evidence')
            result['compared_to_release'] = True
        if write is not None:
            with Path(write).open('x') as out:
                json.dump(actual,out,indent=2,sort_keys=True,allow_nan=False)
                out.write('\n')
        return result
    finally:
        os.close(fd)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--jobs',type=int,default=4)
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument('--compare',type=Path)
    action.add_argument('--write',type=Path)
    a = cli.parse_args()
    print(json.dumps(record(a.root,a.jobs,a.compare,a.write),indent=2))


if __name__=='__main__':
    main()
