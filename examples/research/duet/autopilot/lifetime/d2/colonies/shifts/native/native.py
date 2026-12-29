"""Transfer one discovery draw to the four historical stock-eight entries."""
from functools import lru_cache
from itertools import permutations, product
from pathlib import Path
import sys
from examples.research.duet.autopilot.lifetime.d2.colonies import native as n
from examples.research.duet.autopilot.lifetime.d2.colonies.shifts import census

HERE=Path(__file__).parent
DRAW=878175086299854945
SHARD='53ac8f433d7825913851a33351ae93a6cc2dad2799e8a81f47e5933f7e3bce94'
CONDITIONS=tuple(product((-1,1),(0,1)))
SCHEDULES=('fixed','variable')
ARMS=('full','two','clear','sham','hold_neg','hold_pos','switch_neg','switch_pos','scrambled','exact')
check,digest=n.check,n.e.digest


def orientations(g):
    """All bijections from the canonical (mode, preferred sign) states onto g."""
    valid=[]
    for p in permutations(range(4)):
        if any((g>>(3*p[i]))&7 != (1,4)[i%2] for i in range(4)):
            continue
        def matches(i,cue,paid):
            take=cue==2*(i%2)-1
            rise=int(take and paid)
            target=i^(i//2 if cue==0 else 3 if take and not paid else 0)
            return (g>>(12+4*(3*p[i]+1+cue)+2*rise))&3 == p[target]
        if all(matches(*row) for row in product(range(4),(-1,0,1),(0,1))):
            valid.append(p)
    return valid


@lru_cache(maxsize=1)
def selection():
    raw=(census.HERE/'ledger/6000000.txt').read_bytes()
    check(digest(raw)==SHARD,'discovery source drift')
    rows=[census.decode(line) for line in raw.decode('ascii').splitlines()]
    source=[r for r in rows if (r['rate'],r['active'],r['cut'])==(1,1,65536) and r['id']<=6000001]
    first,r=sorted(source,key=lambda x:x['id'])
    check((first['id'],r['id'])==(census.START,6000001) and first['draw'] and
          not orientations(first['draw']),'earlier selection')
    check(r['draw']==DRAW and orientations(DRAW)==[(0,1,2,3)],'rule or draw changed')
    return dict(shard=SHARD,id=r['id'],genome=str(DRAW),live=r['live'],copies=r['hist'][DRAW],
                rank=r['rank'],preceding_draw=str(first['draw']))


def tape(seed,schedule,sign,mode):
    """(gap index or 0, offset or -1 on blank, cue, paying sign, rule, decoy sign)."""
    false_sign,false_mode=CONDITIONS[n.e.KEYS.index(seed)]
    def key(*args):
        return digest('/'.join(map(str,('d2-w32-shifts-v1',seed,schedule,*args))).encode())
    lengths=[6]
    for phase in range(3):
        order=sorted(range(4),key=lambda j:key('length',phase,j))
        lengths.extend((2,4,4,6)[j] if schedule=='variable' else 4 for j in order)
    for gap,length in enumerate(lengths):
        switch=int(5<=gap<=8)
        now=mode^switch
        if gap:
            yield gap,-1,0,sign,now,false_sign
            if now:
                sign=-sign
            if false_mode^switch:
                false_sign=-false_sign
        for pair in range(length//2):
            first=1 if int(key('pair',gap,pair),16)%2 else -1
            for j,cue in enumerate((first,-first)):
                yield gap,2*pair+j,cue,sign,now,false_sign


def request(archive):
    selection()
    seed=archive['seed']
    words=[seed,int(archive['capture']['agent']),DRAW]
    for schedule in SCHEDULES:
        for sign,mode in CONDITIONS:
            rows=list(tape(seed,schedule,sign,mode))
            check(len(rows)==66,'bad horizon')
            for _,_,cue,paying,_,false in rows:
                words.extend((cue,int(cue==paying),int(cue==false)))
    return (' '.join(map(str,words))+'\n').encode()


def receipt(sources,archives,hashes):
    check(len(hashes)==4 and len(set(sources.values()))==len(sources)==2,'build count')
    return dict(sources=sources,traces=hashes,selection=selection(),
                plan=digest((HERE/'PLAN.md').read_bytes()),
                schedule=digest(b''.join(map(request,archives))))


if __name__=='__main__':
    n.observe(Path(sys.argv[1]),request,HERE/'transfer.cpp',receipt)
