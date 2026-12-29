"""Reconstruct the physical donor chains and test changes on the recipient's tape."""
import argparse
from collections import namedtuple
import csv
from functools import lru_cache
from hashlib import sha256
import io
from itertools import product
import json
from pathlib import Path
from ... import run as r
from . import native as n

HERE,check,UID = n.HERE,n.check,176011
Member = namedtuple('Member','tick donors pair twin code')


_tape = None


def tape():
    check(_tape is not None, 'verified external readings required')
    return _tape


def outcome(pair):
    """Cold-start scalar recurrence. Fail on the first wrong required decision."""
    rows=r.decode(pair)
    margins=[]
    for changed in (0,1):
        state=(0,)*len(rows)
        for k,(action,energy,base) in enumerate(tape(),1):
            points,win,unique=r.score(rows,state,base)
            expected=5 if k==305 and changed else action
            if win!=expected or (k==305 and not unique):
                return (-k if changed else k),[]
            if k==305:
                margins.append(points[win]-max(points[:win]+points[win+1:]))
            else:
                state=r.update(rows,state,78 if changed and k==9 else energy)
    return 0,margins


def canonical(pair):
    return tuple(sorted(pair))


@lru_cache(maxsize=50000)
def test(pair):
    return outcome(pair)


def evaluate(pair):
    return test(canonical(pair))[0]


def census(source,archive):
    first=archive['first_child']
    forms={}
    for line in source:
        number,tick,l,a,h,b,growth,code=line.split()
        uid,t=int(number),int(tick)
        check(uid==len(forms)+1 and 0<=t<=72000,'birth order')
        donors=(int(l),int(h))
        if uid<=256:
            check(t==0 and donors==(0,0),'initial population')
        else:
            check(forms[uid-1].tick<=t and all(forms[d//2].tick<t for d in donors),'parent order')
        item=Member(t,donors,(a,b),int(growth),int(code))
        if uid>=first:
            check(t>57600 and list(donors)==archive['donors'][uid-first] and
                  tuple(forms[d//2].pair[d%2] for d in donors)==item.pair,'frozen copy')
        else:
            check(t<=57600,'development')
        forms[uid]=item
    check(len(forms)==first-1+len(archive['donors']),'roster size')
    for u,a,b in archive['entry']:
        check(forms[u].pair==(a,b),'entry controller')
    return forms


def chain(forms,slot):
    path=[]
    while slot:
        uid,i=divmod(slot,2)
        member=forms[uid]
        path.append((uid,i,member.pair[i]))
        slot=member.donors[i]
    path.reverse()
    check(path[0][0]<=256,'founder')
    return path


def difference(left,right):
    shared=[i-1 for i,(a,b) in enumerate(zip(left,right)) if a!=b]
    widths=[next(i for i in range(7) if i*(i+9)==len(x)-1) for x in (left,right)]
    return dict(widths=widths,positions=shared)


def transition(forms,edited,earlier,partner):
    u,i,new=edited
    old=earlier[2]
    common=min(len(old),len(new))
    tests={name:evaluate((strand,partner)) for name,strand in (
        ('before',old),('after',new),('shared_only',new[:common]+old[common:]),
        ('width_only',old[:common]+new[common:]))}
    check(tests['before'] and not tests['after'],'toggle')
    return dict(uid=u,side=i,tick=forms[u].tick,twin=forms[u].twin,
                old=old,new=new,partner=partner,changes=difference(old,new),tests=tests)


def versions(forms,path,partner,axis,writer):
    versions=[]
    passed=[]
    gains=[]
    losses=[]
    motifs=[]
    for j,(u,i,x) in enumerate(path):
        status=evaluate((x,partner))
        if not j or path[j-1][2]!=x:
            versions.append(x)
            if j:
                if passed[-1] and not status:
                    gains.append(j)
                if not passed[-1] and status:
                    losses.append(u)
        passed.append(status)
        rows=r.decode((x,partner))
        if len(rows)>=5:
            _,links,weights=rows[4]
            motifs.append((dict(links).get(4,0),weights[0]))
        else:
            motifs.append((0,0))
        writer.writerow([axis,j,u,i,forms[u].tick,forms[u].twin,len(versions)-1,
                         *motifs[-1],status,x])
    check(not passed[-1],'final hit')
    last=gains[-1] if gains else None
    summary=dict(physical_steps=len(path)-1,origin=list(path[0][:2]),
                 changes=len(versions)-1,distinct=len(set(versions)),gains=[path[j][0] for j in gains],
                 losses=losses,first_joint=next(u for (u,_,_),v in zip(path,passed,strict=True) if not v),
                 first_feedback=next((path[j][0] for j,(a,b) in enumerate(motifs) if a),None),
                 first_rest=next((path[j][0] for j,(a,b) in enumerate(motifs) if b),None),
                 last_transition=transition(forms,path[last],path[last-1],partner)
                 if last is not None else None)
    return versions,summary


def report(work):
    global _tape
    _tape = n.tape(work)
    test.cache_clear()
    a,b=(work/(name+'.forms') for name in n.n.d5.MODES)
    digest=sha256(a.read_bytes()).hexdigest()
    check(digest==sha256(b.read_bytes()).hexdigest(),'build drift')
    archive=json.loads(n.m.first.native.old.SOURCE.read_bytes())
    with a.open() as stream:
        forms=census(stream,archive)
    focal=forms[UID]
    check(focal.tick==58550 and focal.code==0,'focal native')
    entry={u for u,l,h in archive['entry']}
    hits={u:v for u,v in forms.items() if not v.code}
    links=[chain(forms,2*UID+s) for s in (0,1)]
    path_tokens=[{2*u+i for u,i,x in path} for path in links]
    matches=[]
    for u,v in hits.items():
        code,margins=outcome(v.pair)
        check(code==0,'scalar and native disagree')
        matches.append(dict(uid=u,tick=v.tick,entry=u in entry,
                            exact=canonical(v.pair)==canonical(focal.pair),
                            margins=margins,parents=[d//2 for d in v.donors],
                            inherited=[any(d in z for z in path_tokens) for d in v.donors],
                            on_path=[any(2*u+i in z for z in path_tokens) for i in (0,1)],
                            strands=v.pair))
    parents=[d//2 for d in focal.donors]
    alternate=[]
    for i,j in product(range(2),repeat=2):
        pair=tuple(forms[u].pair[s] for u,s in zip(parents,(i,j),strict=True))
        alternate.append(dict(sides=[i,j],code=evaluate(pair),pair=pair))
    for u in parents+list(entry):
        check(forms[u].code==evaluate(forms[u].pair),'parent or entry check')
    output=io.StringIO()
    writer=csv.writer(output,lineterminator='\n')
    writer.writerow('path step uid side tick twin version feedback rest code token'.split())
    axes=[versions(forms,path,focal.pair[1-i],i,writer) for i,path in enumerate(links)]
    grid=io.StringIO()
    tab=csv.writer(grid,lineterminator='\n')
    tab.writerow(['version']+list(range(len(axes[1][0]))))
    passing=[]
    for i,x in enumerate(axes[0][0]):
        cells=[evaluate((x,y)) for y in axes[1][0]]
        tab.writerow([i,*cells])
        passing.extend((i,j) for j,code in enumerate(cells) if not code)
    inter=path_tokens[0]&path_tokens[1]
    result=dict(sha256=digest,sources={mode:(work/(mode+'.source')).read_text().strip()
                                      for mode in n.n.d5.MODES},
                people=len(forms),entry=len(entry),first_frozen=archive['first_child'],
                hits=matches,parents=[dict(uid=u,code=forms[u].code) for u in parents],
                possible=alternate,single=[evaluate((x,'s')) for x in focal.pair],
                links=[x[1] for x in axes],latest_common_slot=max(inter,default=None),
                grid=dict(shape=[len(x[0]) for x in axes],passing=len(passing),
                          distinct_passing=len({canonical((axes[0][0][i],axes[1][0][j]))
                                                for i,j in passing})))
    # Detailed lineage sequences and grid cells remain in memory.
    result['path_digest']=sha256(output.getvalue().encode()).hexdigest()
    result['grid_digest']=sha256(grid.getvalue().encode()).hexdigest()
    return result,forms


def aggregate(data):
    names=('sha256','sources','people','entry','first_frozen','single','grid',
           'path_digest','grid_digest')
    out={k:data[k] for k in names}
    hits=data['hits']
    out.update(hits=len(hits),first=hits[0]['tick'],entry_hits=sum(x['entry'] for x in hits),
               earlier_frozen=sum(data['first_frozen']<=x['uid']<UID for x in hits),
               exact=sum(x['exact'] for x in hits),
               distinct=len({canonical(x['strands']) for x in hits}),
               parent_decisions=[x['code'] for x in data['parents']],
               donor_choices=[x['code'] for x in data['possible']],
               distinct_choices=len({canonical(x['pair']) for x in data['possible']}),
               passing_pairs=len({canonical(x['pair']) for x in data['possible'] if x['code']==0}))
    out['paths']=[]
    for link in data['links']:
        entry={k:link[k] for k in ('physical_steps','changes','distinct','first_joint')}
        entry.update(gains=len(link['gains']),losses=len(link['losses']))
        t=link['last_transition']
        if t:
            entry['transition']={k:t[k] for k in ('tick','changes','tests')}
        out['paths'].append(entry)
    return out


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work',type=Path,required=True)
    data,_=report(cli.parse_args().work)
    check(aggregate(data)==json.loads((HERE/'summary.json').read_bytes()),'summary drift')
    print("Both histories and all ancestral tests match the aggregate results.")
