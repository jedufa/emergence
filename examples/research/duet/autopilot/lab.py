"""Create, inspect, resume or audit a local Duet mission. No network or GPU commands."""
import argparse,json,sys
from contextlib import redirect_stdout
from pathlib import Path

def main():
    if sys.argv[1:3]==['investigate','lifetime']:
        # Individual assignments have their own census, timing and outcomes.
        sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
        from tools.assist import main as assist
        return assist(sys.argv[1:])
    if sys.argv[1:2]==['investigate']:
        from pilot import main as investigate
        return investigate(sys.argv[2:])
    from coordinator.mission import spec,run,status,read,ORDER
    parser=argparse.ArgumentParser(description=__doc__,epilog="For birth investigations use lab.py investigate --help. For food feedback use lab.py investigate lifetime --help.")
    cmd=parser.add_subparsers(dest='command',required=True)
    for name in ('run','resume','status','audit'):
        c=cmd.add_parser(name)
        c.add_argument('out',type=Path)
        if name=='run':
            c.add_argument('--objective',choices=ORDER,default='memory')
            c.add_argument('--first',type=int,required=True)
            c.add_argument('--starts',type=int,required=True)
            c.add_argument('--index',type=int,required=True)
            c.add_argument('--extra-cap',type=int,required=True)
            c.add_argument('--reference',action='store_true')
        if name!='status':
            c.add_argument('--jobs',type=int,default=3)
            c.add_argument('--until',help='Pause at a named stage or audit a completed prefix')
    a=parser.parse_args()
    if a.command=='status':
        print(json.dumps(status(a.out),indent=2))
        return
    plan=(spec(a.first,a.starts,a.index,a.objective,a.extra_cap,a.reference)
          if a.command=='run' else read(a.out/'mission.json'))
    with redirect_stdout(sys.stderr):
        result=run(a.out,plan,a.jobs,a.command=='audit',a.until)
    if 'cases' in result:
        brief={k:v for k,v in result.items() if k not in ('cases','decisions','comparisons')}
        brief.update(inbox=str(a.out/'inbox.json'),top=[dict(origin=c['origin'],finding=c['findings'][0]['title'],
                        question=c['findings'][0]['question']) for c in result['cases'][:3]])
        print(json.dumps(brief,indent=2))
    else: print(json.dumps(result,indent=2))

if __name__=='__main__': sys.exit(main())
