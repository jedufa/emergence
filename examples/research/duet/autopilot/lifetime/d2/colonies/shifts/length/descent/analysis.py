"""Cross-check the ledger and reconstruct entries, histories and edit contrasts."""
from collections import Counter
import csv
from hashlib import sha256
from io import StringIO
import json

from . import descendants,precursors,prior,trials
from .observe import (LAST,contrast,observe,read_entries,read_events,read_nodes,reference,
                      length,check)
from .run import HERE,POOLS,archive


def path(nodes,i):
    result=[]
    while i:
        result.append(i)
        i=nodes[i].parent
    return result[::-1]


def verify(work,ledger,pool):
    data=(work/f'{pool}.ledger').read_bytes()
    check(data==archive(ledger,pool),'archive drift')
    summary=length.d.branch(data.splitlines()[-1].decode(),LAST)
    residents=[]
    hist=Counter()
    for raw in (work/f'{pool}.residents').read_text().splitlines():
        ident,slot,code,root,label=raw.split()
        check(length.exact(code)==bool(int(root)) and
              reference(code,None)==int(label),'terminal classification')
        hist[code]+=1
        if int(root):
            residents.append(dict(pool=pool,id=int(ident),slot=int(slot),
                                  code=code,root=int(root),label=int(label)))
    check(hist==summary['hist'] and len(residents)==dict(zip(POOLS,(13,55)))[pool],
          'terminal histogram')
    fields=list(map(int,(work/f'{pool}.totals').read_text().split()))
    births,entries,carriers,acted,exits,*boundaries,peak,final=fields
    check(births==summary['born'] and final==len(residents),'population totals')
    check(len(boundaries)%2==1 and boundaries==sorted(boundaries),'residence intervals')
    episodes=list(zip(boundaries[::2],boundaries[1::2]+[None],strict=True))
    return dict(pool=pool,ledger_sha256=sha256(data).hexdigest(),
                branch_births=births,entries=entries,carriers=carriers,with_turn=acted,
                exits=exits,episodes=episodes,peak=peak,terminal=final),residents


def lineage(pool,nodes,roots,residents):
    """Retain the union of paths, without duplicate rows for shared ancestors."""
    nearest={}
    edits=[]
    counts=Counter(j for x in residents for j in path(nodes,x['id']))
    scopes={i:path(nodes,i) for i in roots}
    for node in nodes.values():
        n=node.id
        check(reference(node.code,None)==node.label,'path label')
        if not node.parent:
            check(n<=256 and node.born==0,'branch founder')
            previous=0
            info=dict.fromkeys(('bit','state','cue','kind','before','after','signed',
                                'single','any_length'))
        else:
            p=nodes[node.parent]
            check(p.born<node.born<=p.end,'ancestral birth timing')
            previous=nearest[node.parent]
            if p.code==node.code:
                nearest[n]=previous
                continue
            info=contrast(p.code,node.code)
        nearest[n]=n
        edits.append(dict(pool=pool,id=n,prior_edit=previous,born=node.born,code=node.code,
                          short_label=reference(node.code,1),full_label=node.label,
                          terminal_descendants=counts[n],**info,**prior.status(node.code)))
    details=[]
    for i,ids in scopes.items():
        births=[nodes[j] for j in ids]
        first_short=next(x for x in births if reference(x.code,1)>=0)
        first_full=next(x for x in births if x.label>=0)
        observed=[x for x in births if x.id==x.root]
        details.append(dict(id=i,initial_slot=ids[0]-1,generation=len(ids)-1,
                            first_short=first_short.born,first_full=first_full.born,
                            entries=[x.id for x in observed],terminal_descendants=counts[i],
                            **prior.history(births)))
    return edits,details


def pool_result(work,ledger,pool):
    stats,residents=verify(work,ledger,pool)
    entries=read_entries(work/f'{pool}.entries')
    nodes=read_nodes(work/f'{pool}.path')
    groups=read_events(work/f'{pool}.events')
    check(len(entries)==stats['entries'] and sum(x.members for x in entries)==stats['carriers']
          and sum(x.exits for x in entries)==stats['exits'],'branch accounting')
    final=Counter(r['root'] for r in residents)
    check(final==Counter({x.id:x.final for x in entries if x.final}), 'terminal branches')
    check(all(nodes[r['id']].code==r['code'] for r in residents),'resident path')
    check(set(groups)<={x.id for x in entries},'unexpected observed life')
    focus=[x.id for x in entries if x.id in nodes]
    edits,routes=lineage(pool,nodes,focus,residents)
    assessor=trials.assessor(pool)
    evidence,ticks,utility=[],[],[]
    for x in entries:
        metrics,events=observe(x,groups[x.id],x.id in nodes)
        tests=contrast(x.original,x.child)
        visible=descendants.compressed(x,groups[x.id],metrics['first'])
        evidence.append(dict(pool=pool,**x._asdict(),**tests,
                             short_parent=reference(x.original,1),compressed=visible,**metrics))
        for row in events:
            ticks.append(dict(pool=pool,**row))
        if x==entries[0] or x.final:
            utility.extend(assessor(x))
        proof=precursors.shortest(x.original,x.child) if x.id in focus else {}
        evidence[-1].update(bound=proof.get('bound'),physical=proof.get('physical'))
    stats.update(first=entries[0].id,first_tick=entries[0].born,
                 new_on_path=sum(not x.previous for x in entries),
                 restore_word=sum(x.prior_word==x.child for x in entries),
                 repeated_required=sum(not v['single'] for v in evidence),
                 short_parent=sum(v['short_parent']>=0 for v in evidence),
                 entry_lives=descendants.summary([dict(r,root=r['id']) for r in evidence]),
                 paths=routes)
    copies,stats['descendants']=descendants.examine(work,pool,entries,nodes)
    prior_effects=prior.assess(routes,nodes,assessor)
    before,more=precursors.trace(work,pool,nodes,{r['id'] for r in prior_effects})
    ticks.extend(more)
    return stats,dict(entries=evidence,descent=edits,terminal=residents,ticks=ticks,
                      utility=utility,descendants=copies,earlier=prior_effects,precursors=before)


def tsv(rows):
    out=StringIO()
    writer=csv.DictWriter(out,fieldnames=tuple(rows[0]),delimiter='\t',
                          quoting=csv.QUOTE_ALL,lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode()


def report(work,ledger,write):
    stats=[]
    combined={}
    for pool in POOLS:
        result,tables=pool_result(work,ledger,pool)
        stats.append(result)
        for key,rows in tables.items():
            combined.setdefault(key,[]).extend(rows)
    files={'results.json':(json.dumps(stats,indent=2)+'\n').encode()}
    files.update({f'{k}.tsv':tsv(v) for k,v in combined.items() if v})
    for filename,payload in files.items():
        path=HERE/filename
        if write:
            path.write_bytes(payload)
        else:
            check(path.read_bytes()==payload, f'{filename} differs')
        print(filename,len(payload),sha256(payload).hexdigest())
