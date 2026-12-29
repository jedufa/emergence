"""Minimize the observed transducers and compare complete action languages."""
from collections import Counter
import json
from itertools import product
from ...length import certify as cert
from .. import assay, ledger
from ..generate import IDS, REPEAT, HERE

CASES = {9300204:(6,0,7),9300249:(7,3,0)}
SIGNS = (-1, 1)


def policy(mask, extend=False):
    """Bits 0..3 mean hold negative/positive, switch negative/positive."""
    def transition(state,cue,good):
        sign,rev,gap = state
        k = 2*int(rev)+int(sign>0)
        if extend and gap and rev and sign==-1 and cue==1:
            return 0,state
        if gap and cue and (mask >> k)&1:
            return int(cue==sign),(sign,rev,False)
        return cert.target(state,cue,good)
    return transition


def labels():
    table = {}
    for mask, sign, mode in product(range(16),SIGNS,(False,True)):
        key,n = cert.canonical(policy(mask),(sign,mode,False))
        ledger.check(key not in table and len(key)-1==6+(mask&3).bit_count(),
                     'context collision')
        table[key] = (mask,sign,mode)
    # Post hoc variant after a counterexample in 9300249. Keep a negative
    # switching expectation marked as pending across refused positive cues.
    for sign,mode in product(SIGNS,(False,True)):
        key,n = cert.canonical(policy(8,True),(sign,mode,False))
        ledger.check(key not in table, 'variant collision')
        table[key] = (24,sign,mode)
    return table


def matched(code,table):
    key,reachable = cert.canonical(cert.organism(code),0)
    if key not in table:
        return None
    mask,sign,mode = table[key]
    return dict(mask=mask,initial_sign=sign,initial_reverse=mode,reachable=reachable,
                minimal=len(key)-1)


def study():
    table = labels()
    result = {}
    for tag,ids,folder in [('first',IDS,HERE),('repeat',REPEAT,HERE/'repeat')]:
        rows = ledger.read(folder/'ledger',ids)
        for arm in (0,1):
            residents = 0
            scanned = 0
            hits = []
            for i in ids:
                r = rows[i,arm]
                for code,n in sorted(r['hist'].items()):
                    scanned += 1
                    residents += n
                    hit = matched(code,table)
                    if hit:
                        hits.append(dict(pool=i,copies=n,code=code,draw=code==r['code'],**hit))
            result[tag+str(arm)] = dict(residents=residents,tables_by_pool=scanned,
                populations=len(set(x['pool'] for x in hits)),
                pools_by_mask=dict(Counter(k for i,k in set((x['pool'],x['mask']) for x in hits))),
                draws=sum(x['draw'] for x in hits),hits=hits)
    return result


def selected():
    rows = ledger.read(HERE/'repeat'/'ledger',REPEAT)
    table = labels()
    for i,(before,kept,switched) in CASES.items():
        code = rows[i,1]['code']
        m = assay.archive.machine(code,1)
        key = matched(code,table)
        ledger.check(key and key['mask']==(8 if i==9300204 else 24) and m[before][2]==(1,kept,kept), 'unknown strategy')
        theory = policy(8,i==9300249)
        # Compare these submachines with an already signed history. Include blanks.
        expected = {before:(1,True,True),kept:(1,True,False),switched:(-1,False,False)}
        for start,target in expected.items():
            todo = [(start,target)]
            visited = set()
            while todo:
                u,v = todo.pop()
                if (u,v) in visited:
                    continue
                visited.add((u,v))
                for cue,ok in cert.FULL:
                    take,dest = cert.organism(code)(u,cue,ok)
                    want,nxt = theory(v,cue,ok)
                    ledger.check(take==want, 'wrong intervention state')
                    todo.append((dest,nxt))
        yield i,code,before,kept,switched


if __name__ == '__main__':
    print(json.dumps(study(),sort_keys=True,indent=2))
