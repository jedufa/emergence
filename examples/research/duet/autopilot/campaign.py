"""One-command paired investigation. All simulation choices live in pinned lower-level policies."""
from __future__ import annotations
from pathlib import Path
import argparse, contextlib, fcntl, json, os, sys
from coordinator.mission import spec,run,status,read
from prospect.panel import fixed_file
from prospect.sim import require,encode
from prospect.build import sha
from finder.run import freeze,test
from desk.discover import assemble
from desk.render import render
from desk.contract import brief
import crosscheck

TAGS=('D','E')

def pair(first,size,index,cap):
    specs={k:spec(first+i*size,size,index+i,'memory',cap,True) for i,k in enumerate(TAGS)}
    return dict(schema='duet.pair/1',missions=specs)

def check_specs(plans):
    require(plans.get('schema')=='duet.pair/1','unknown campaign')
    a=plans['missions']['D']
    expected=pair(a['first'],a['starts'],a['index'],a['extra_cap'])
    require(encode(plans)==encode(expected),'paired mission drift')

def save(path,data,audit):
    fixed_file(path,data,audit)
    return dict(sha256=sha(data),bytes=len(data))

def summarize(book,totals):
    rows=['# Emergence Investigator','',
        'Automatic first-pass review of the completed paired missions. Each question is conditional on its selection rule.',
        '',f"Across {totals['distinct_founders']:,} distinct starts the recorder counted {totals['measured_ticks']:,} world ticks and {totals['measured_decisions']:,} agent decisions, including recorded control replays. Rebuilding source histories, failed attempts and I/O are excluded.",'',
        '| Block | Starts | Entrants | Intact survivors | Substitution survivors | False alarms | Misses |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for c in book['book']['cohorts']:
        rows.append('| '+' | '.join(str(c[k]) for k in ('cohort','starts','entrants','survived','restricted_survivors','false_alarms','misses'))+' |')
    rows+=['','## Questions for review','','These are generated from registered comparisons, sorted by the frozen reporting rules. Case counts do not represent independent origins.','']
    for i,c in enumerate(book['book']['cases'],1):
        rows.extend([f"### {i}. {c['title']}",'',c['context']+' · '+c['id'],'',c['lead'],'',c['observed'],'',c['counter'],'',c['verdict'],''])
    return ('\n'.join(rows)+'\n').encode()

def finish(root,plans,audit=False):
    """Both inboxes must exist before conclusions or held-out comparisons are exposed."""
    check_specs(plans)
    entries=[(tag,root/tag) for tag in TAGS]
    for k,out in entries:
        require(status(out)['complete'] and read(out/'mission.json')==plans['missions'][k],
                'both missions must be complete and match the original plans')
    m=root/'finder'
    digest=sha((m/'lock.json').read_bytes())
    marker=root/'LOCK.sha256'
    if marker.is_file(): require(marker.read_text().split()==[digest,'finder/lock.json'],'detector lock changed')
    print('Verifying both decision trails and shared measurements',file=sys.stderr,flush=True)
    reports=[crosscheck.check(out) for _,out in entries]
    total=crosscheck.aggregate(reports)
    snapshot=assemble(entries,m,verify=True)
    out=root/'review'
    if not audit: out.mkdir(exist_ok=True)
    docs={'book.json':encode(snapshot)+b'\n','Investigator.html':render(snapshot).encode(),
          'Review.md':summarize(snapshot,total),
          'audit.json':encode(dict(missions=reports,aggregate=total))+b'\n',
          'brief.json':encode(brief(snapshot))+b'\n'}
    manifest=dict(version=1,plans=plans,model_sha256=digest,book_revision=snapshot['revision'],
                  files={k:save(out/k,v,audit) for k,v in docs.items()})
    save(out/'receipt.json',encode(manifest)+b'\n',audit)
    return dict(status='verified',revision=snapshot['revision'],case_count=len(snapshot['book']['cases']),
                review=str(out/'Investigator.html'),brief=str(out/'brief.json'))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest='command',required=True)
    for k in ('start','resume','status','audit','collect'):
        c=commands.add_parser(k)
        c.add_argument('out',type=Path)
        if k=='start':
            c.add_argument('--first',type=int,required=True)
            c.add_argument('--size',type=int,required=True,help='Starts in each of two successive blocks')
            c.add_argument('--index',type=int,required=True)
            c.add_argument('--extra-cap',type=int,default=994)
        if k in ('start','resume'):
            c.add_argument('--jobs',type=int,default=4)
            c.add_argument('--until',choices=['first-survey','first-block','second-survey','both-blocks'])
    a=parser.parse_args()
    base=a.out
    if a.command=='status':
        print(json.dumps({tag:status(base/tag) if (base/tag/'mission.json').exists()
              else {'complete':False,'saved':0} for tag in TAGS},indent=2))
        return
    if a.command=='start': base.mkdir(exist_ok=True,parents=True)
    fd=os.open(base,os.O_RDONLY)
    try:
        fcntl.flock(fd,(fcntl.LOCK_SH if a.command=='audit' else fcntl.LOCK_EX)|fcntl.LOCK_NB)
        contract=base/'campaign.json'
        if a.command=='start':
            require(not any(base.iterdir()),'use a new folder or resume')
            plan=pair(a.first,a.size,a.index,a.extra_cap)
            save(contract,encode(plan)+b'\n',False)
        elif contract.is_file(): plan=read(contract)
        else:
            require(a.command in ('audit','collect'),'missing campaign plan')
            plan=dict(schema='duet.pair/1',missions={k:read(base/k/'mission.json') for k in TAGS})
        check_specs(plan)
        if a.command in ('start','resume'):
            require(1<=a.jobs<=16,'invalid worker count')
            for tag,checkpoint,boundary in [('D','first-survey','first-block'),('E','second-survey','both-blocks')]:
                # Suppress all score-bearing progress. Status reports counts only.
                print('Processing block '+tag,file=sys.stderr,flush=True)
                with open(os.devnull,'w') as silent,contextlib.redirect_stdout(silent):
                    run(base/tag,plan['missions'][tag],a.jobs,until='survey' if a.until==checkpoint else None)
                if tag=='D':
                    freeze(base/tag/'samples/run',base/'finder')
                    lock=sha((base/'finder/lock.json').read_bytes())
                    save(base/'LOCK.sha256',(lock+'  finder/lock.json\n').encode(),False)
                else:
                    test(base/tag/'samples/run',base/'finder')
                if a.until in (boundary,checkpoint):
                    print(json.dumps(dict(paused=a.until)))
                    return
        print(json.dumps(finish(base,plan,a.command=='audit'),indent=2))
    finally: os.close(fd)

if __name__=='__main__': main()
