"""Investigate why a birth changes survival. CPU-only, bounded and resumable."""
import argparse
import json
from pathlib import Path

from inquiry.engine import checked_plan, import_survey, init, read, run
from inquiry.policy import PER_ORIGIN, plan
from prospect.build import ROOT
from prospect.sim import require

VERSION = '1.0.0'
PREVIOUS = ((0,4608),(7820,7828),(10000,11536))


def overlapping(first,starts):
    return any(first < b and first+starts > a for a,b in PREVIOUS)


def status(root):
    p = checked_plan(root)
    return dict(planned=p['starts'],surveyed=len(list((root/'survey/data').glob('*.z'))),
                completed_origins=len(list((root/'origins').glob('*/casebook.json'))),
                followup_arm_ceiling=p['limit']*PER_ORIGIN,
                receipt_present=(root/'receipt.json').is_file(),verified=False)


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--version',action='version',version=VERSION)
    cmd = cli.add_subparsers(dest='command',required=True)
    for k in ('start','from-survey','resume','status','audit','reproduce'):
        p=cmd.add_parser(k)
        p.add_argument('out',type=Path)
        if k=='start':
            p.add_argument('--first',type=int,required=True,help='First global founder index')
            p.add_argument('--starts',type=int,required=True)
        if k=='from-survey':
            p.add_argument('--survey',type=Path,required=True,help='Completed prospect survey directory')
        if k in ('start','from-survey'):
            p.add_argument('--index',type=int,required=True,help='Block of post-birth food sequences')
            p.add_argument('--limit',type=int,default=24,help=f'Maximum traced survivors, up to {PER_ORIGIN} measured follow-ups each')
        if k!='status':
            p.add_argument('--jobs',type=int,default=4)
        if k not in ('status','audit'):
            p.add_argument('--until',choices=['survey'])
    return cli


def main(args=None):
    a=parser().parse_args(args)
    out=a.out.resolve()
    if a.command=='status':
        print(json.dumps(status(out),indent=2))
        return
    require(1<=a.jobs<=16,'bad worker count')
    if a.command=='start':
        init(out,plan(a.first,a.starts,a.index,a.limit,overlapping(a.first,a.starts)))
    if a.command=='from-survey':
        import_survey(a.survey.resolve(),out,a.index,a.limit)
    if a.command=='reproduce':
        init(out,checked_plan(ROOT/'fieldwork/fresh'))
    result = run(out,a.jobs,a.command=='audit',getattr(a,'until',None)=='survey')
    if a.command=='reproduce' and 'revision' in result:
        reference=ROOT/'fieldwork/fresh/release.json'
        require(result['revision']==read(reference)['report_sha256'],'reproduction differs from released report')
        result['compared_to_release']=True
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
