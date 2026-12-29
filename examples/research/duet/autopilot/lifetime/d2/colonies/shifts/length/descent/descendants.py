"""Observed exact descendants, with one inherited bit restored in a matched copy."""
from collections import defaultdict

from .observe import Entry,change,machine,observe,read_events,payment,check


def revert(code,ancestor):
    """Preserve every other edit in the current genome."""
    edit=change(ancestor.original,ancestor.child)
    k,j=divmod(edit['bit'],3)
    word=list(map(int,code))
    if (word[k]^int(ancestor.child[k]))&(1<<j):
        return None
    word[k]^=1<<j
    if k<8 and word[k] in (2,5):
        return None
    return ''.join(map(str,word))


def compressed(entry,events,first):
    """Coalesce blanks. Preserve actual signs and offers, follow each copy's actions."""
    if first is None:
        return ''
    tables=(machine(entry.child),machine(entry.original))
    states=[0,0]
    energy=[64,64]
    blank=False
    for e in events:
        if e.tick==first and e.cue==0:
            return 'blank_query'
        if blank and e.cue==0:
            continue
        blank=not e.cue
        actions=[]
        for j,table in enumerate(tables):
            take,fail,gain=table[states[j]][1+e.cue]
            actions.append(take)
            net=payment(take,e.cue,e.sign)
            energy[j]+=net
            if energy[j]>=128:
                energy[j]-=64
            states[j]=gain if net>0 else fail
        if e.tick==first:
            return 'preserved' if actions==[e.eat,1-e.eat] else 'changed'
        if not blank and actions!=[e.eat,e.eat]:
            return 'changed'
        if min(energy)<=0:
            return 'died'
    raise ValueError('missing divergence')


def summary(rows):
    observed=[r for r in rows if r['first'] is not None]
    good=[r for r in observed if r['advantage']>0]
    def earliest(part):
        if not part:
            return None
        r=min(part,key=lambda v:(v['first'],v['id']))
        return {k:r[k] for k in ('id','root','first','advantage','at_return',
                                  'length','repeated_seen','compressed')}
    return dict(individuals=len(rows),with_turn=sum(r['turns']>0 for r in rows),
                used=sum(bool(r['edge_uses']) for r in rows),diverged=len(observed),
                positive=len(good),negative=len(observed)-len(good),
                before_any_repeat=sum(not r['repeated_seen'] for r in observed),
                compressed_same=sum(r['compressed']=='preserved' for r in observed),
                compressed_positive=sum(r['compressed']=='preserved' for r in good),
                first=earliest(observed),first_positive=earliest(good))


def examine(work,i,entries,nodes):
    histories=read_events(work/f'{i}.extra')
    children=defaultdict(list)
    for node in nodes.values():
        children[node.parent].append(node.born)
    by_id={x.id:x for x in entries}
    paths={x.id for x in nodes.values() if x.label>=0 and x.root!=x.id}
    seen=set()
    results=[]
    omitted=[]
    data=(work/f'{i}.copies').read_text().splitlines()
    for line in data:
        raw=line.split()
        info=[v if k in (4,9) else int(v) for k,v in enumerate(raw)]
        j=info[0]
        code,root,copy=info[9:]
        ancestor=by_id[root]
        check(j>root and (copy or j in paths) and j not in seen,'unexpected descendant')
        seen.add(j)
        check(not copy or code==ancestor.child,'broken copy')
        if j in paths:
            check(nodes[j].root==root and nodes[j].code==code,'wrong ancestry')
        control=revert(code,ancestor)
        if control is None:
            omitted.append(j)
            continue
        proxy=Entry(*info[:10],control,0,'-',0,0,0,0)
        record,_=observe(proxy,histories[j],descendant=True)
        first=record['first']
        collapsed=compressed(proxy,histories[j],first)
        # When branches split, "before" covers the birth of at least one
        # continuing child. The earlier-child count is also retained.
        before=earliest=None
        if children[j]:
            before=int(first is not None and first<=max(children[j]))
            earliest=int(first is not None and first<=min(children[j]))
        results.append(dict(pool=i,root=root,id=j,born=proxy.born,copy=copy,path=int(j in paths),
                            before_child=before,before_earliest=earliest,compressed=collapsed,**record))
    check(paths<=seen and set(histories)<=seen,'missing or extra descendants')
    copies=[r for r in results if r['copy']]
    direct=[r for r in results if r['path']]
    totals=dict(rows=len(data),excluded=omitted,unmutated=summary(copies),path=summary(direct),
                both=sum(r['copy'] for r in direct),
                before_child=sum(r['before_child']==1 for r in direct),
                before_earliest=sum(r['before_earliest']==1 for r in direct),
                positive_before_child=sum(r['before_child']==1 and r['advantage']>0 for r in direct),
                continuing=sum(r['before_child'] is not None for r in direct))
    return results,totals
