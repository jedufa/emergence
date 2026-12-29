"""Recompute the fork from supplied anchors, paired outcomes and public records."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from math import comb, isclose, sqrt
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

HERE=Path(__file__).resolve().parent
ORIGINS=range(7000000,7001024)
Q=(1,8,0,16)
FIELDS='births death displaced alive family turns returned right payment birth_on_return'.split()


def require(ok,why):
    if not ok:
        raise ValueError(why)


def build(tmp,name):
    exe=Path(tmp)/name
    subprocess.run(['g++','-std=c++17','-Wall','-Wextra','-Werror','-O3',HERE/f'{name}.cpp',
                    '-o',exe],check=True)
    return exe


def parse(frames,fork):
    selected={}
    digest=sha256()
    checked=0
    for start in ORIGINS[::8]:
        name=f'{start}.txt'
        raw=(frames/name).read_bytes()
        digest.update(raw)
        saved=(fork.parent/'confirmation/ledger'/name).read_bytes().splitlines()
        slow=[line for line in saved if line.split(None,3)[1:3] in ([b'1',b'1'],[b'1',b'2'])]
        actual=[]
        seen=Counter()
        for line in raw.splitlines():
            if line.startswith(b'p '):
                i,arm,tick,actor,slot,first,old=map(int,line.split()[1:8])
                require((i,arm) not in selected and 0<=tick<65536 and actor>256 and
                        0<=first<4 and 0<=old<4 and first!=old and -1<=slot<256,'anchor header')
                require(len(line.split())==8+(1536 if slot>=0 else 0),'anchor payload')
                selected[i,arm]=line[2:]+b'\n'
            elif line.startswith(b'c '):
                i=int(line.split()[1])
                seen[i]+=1
                arm=seen[i]
                require(bool(int(line.split()[10]))==((i,arm) in selected),'acquisition mismatch')
            else:
                actual.append(line)
        require(seen=={i:2 for i in range(start,start+8)},'assignment loss')
        require(actual==slow and len(actual)==48,'snapshot mismatch')
        checked+=len(actual)
    return selected,digest.hexdigest(),checked


def replays(exe,anchors,paired):
    expected={f'{i}_{arm}.txt' for i,arm in anchors}
    require(expected=={p.name for p in paired.glob('*.txt')},'paired file set')
    keys=sorted(anchors)
    digest=sha256()
    for lo in range(0,len(keys),8):
        chunk=keys[lo:lo+8]
        data=b''.join(anchors[k] for k in chunk)
        fresh=subprocess.check_output([exe],input=data)
        old=b''.join((paired/f'{i}_{arm}.txt').read_bytes() for i,arm in chunk)
        require(fresh==old,f'paired transcript difference in {chunk}')
        digest.update(fresh)
    return digest.hexdigest()


def sample(anchors):
    """Fixed hash selection without access to the outcomes of any continuation."""
    result={}
    for arm in (1,2):
        def rank(i):
            return sha256(f'd2-fork-audit-v1/{arm}/{i}'.encode()).digest()
        present={i:list(map(int,row.split()[:7])) for (i,b),row in anchors.items() if b==arm}
        kept=[i for i,v in present.items() if v[4]>=0]
        active=set(sorted(kept,key=rank)[:16])
        for fn in (min,max):
            active.add(fn(kept,key=lambda i:(present[i][2],i)))
        absent=sorted(set(ORIGINS)-present.keys(),key=rank)[:8]
        lost=[i for i,v in present.items() if v[4]<0]
        result[arm]=dict(active=sorted(active),absent=sorted(absent),lost=sorted(lost))
    return result


def selection(exe,anchors):
    cohort=sample(anchors)
    requests=sorted((i,b) for b,groups in cohort.items() for batch in groups.values() for i in batch)
    inputs=''.join(f'{i} {b}\n' for i,b in requests)
    output=subprocess.check_output([exe],input=inputs.encode())
    for key,line in zip(requests,output.splitlines(keepends=True),strict=True):
        expected=anchors.get(key,('%d %d none\n'%key).encode())
        require(line==expected,f'selection or post-placement world mismatch at {key}')
    return cohort


def verify_contrast(values,saved):
    n=len(values)
    w=sum(v>0 for v in values)
    l=sum(v<0 for v in values)
    m=w+l
    total=sum(values)
    sign_p=1. if w==l else sum(comb(m,k) for k in range(min(w,l)+1))/2**(m-1)
    se=sqrt((n*sum(v*v for v in values)-total**2)/(n*n*(n-1)))/32
    require((w,l,n-m,total)==tuple(saved[k] for k in ('wins','losses','ties','total')),
            'incorrect pool contrasts')
    for key,x in [('p',sign_p),('mean',total/(32*n)),('assigned',total/32768),('se_across_pools',se)]:
        require(isclose(saved[key],x,rel_tol=1e-12),key)
    return w>l and total>0 and sign_p<.025


def public(fork):
    """Cross-check the CSV and every aggregate field without needing private traces."""
    saved=json.loads((fork/'results.json').read_bytes())
    totals={}
    with (fork/'counts.csv').open() as stream:
        for record in csv.DictReader(stream):
            r={k:int(v) for k,v in record.items()}
            key=r['pool'],r['arm'],r['q']
            require(key not in totals and key[0] in ORIGINS and key[1] in (1,2)
                    and key[2] in Q,'assignment error')
            totals[key]=r
    checks={}
    for arm in (1,2):
        selected=sorted(set(i for i,b,q in totals if b==arm))
        relevant=saved['arms'][str(arm)]
        lost=sum(totals[i,arm,1]['slot']<0 for i in selected)
        expected=[1024,len(selected),1024-len(selected),lost,32*len(selected)]
        keys=['assigned','eligible','missing','same_tick_loss','paired_tapes_per_rate']
        require(expected==[relevant[k] for k in keys],'wrong denominator')
        effects={}
        diagnostics={}
        for q in Q:
            table=relevant['rates'][str(q)]
            rows=[totals[i,arm,q] for i in selected]
            for field in FIELDS:
                expected_stat=table[field]
                for leg in ('intact','old'):
                    require(sum(r[leg+'_'+field] for r in rows)==expected_stat[leg],'aggregate total')
                diff=[r['intact_'+field]-r['old_'+field] for r in rows]
                passed=verify_contrast(diff,expected_stat['effect'])
                if field=='births':
                    effects[q]=diff
                    if q==1:
                        require(passed==relevant['passed'],'wrong pass marker')
            instant=[r['intact_birth_on_return']-r['old_birth_on_return'] for r in rows]
            diagnostics[q]=dict(direct=sum(effects[q]),at_return=sum(instant),
                                later=sum(effects[q])-sum(instant))
        verify_contrast([x-y for x,y in zip(effects[1],effects[8],strict=True)],
                        relevant['slow_less_fair'])
        checks[arm]=diagnostics
    return totals,saved,checks


def observed(totals,anchors,paired):
    """Each common-tape outcome contributes to exactly one published pool-rate sum."""
    require(set(totals)=={(i,b,q) for i,b in anchors for q in Q},'missing pool')
    diagnostics={arm:Counter() for arm in (1,2)}
    for (i,b),anchor in anchors.items():
        stats=diagnostics[b]
        data=(paired/f'{i}_{b}.txt').read_text().splitlines()
        require(len(data)==128,'missing tape')
        counter=Counter()
        for k in range(32):
            decisions=[]
            for j,q in enumerate(Q):
                values=list(map(int,data[4*k+j].split()))
                require(values[:4]==[i,b,k,q] and len(values)==24,'unexpected outcome order')
                for leg,vector in zip(('intact','old'),(values[4:14],values[14:]),strict=True):
                    for key,v in zip(FIELDS,vector,strict=True):
                        counter[q,leg+'_'+key]+=v
                left,right=values[4:14],values[14:]
                require(left[6]==right[6],'one-sided first return')
                if left[6]:
                    require(left[7]+right[7]==1 and abs(left[8]-right[8]) in (7,9),'first return')
                else:
                    require(left==right,'effect before a gap')
                if q==1:
                    stats['exposed']+=left[6]
                    stats['overlap_ticks']+=min(left[5],right[5])
                decisions.append((left[6],left[7]))
            ((r1,a1),(r8,a8),(r0,a0),(r16,a16))=decisions
            require(r1==r8==r0==r16 and r0==a0>=a1>=a8>=a16==0,'unpaired first return')
        header=list(map(int,anchor.split()[:7]))
        for q in Q:
            row=totals[i,b,q]
            require(header==[row[k] for k in ('pool','arm','tick','actor','slot','first','alt')],
                    'capture alignment')
            for (p,name),value in counter.items():
                if p==q:
                    require(row[name]==value,'CSV row sum')
    return diagnostics


def review(frames,paired,fork):
    anchors,frame_hash,checked=parse(frames,fork)
    totals,saved,checks=public(fork)
    require(checked==saved['verified_rows'] and frame_hash==saved['anchors_sha256'],'source hash')
    overlap=observed(totals,anchors,paired)
    with TemporaryDirectory() as tmp:
        cohort=selection(build(tmp,'origin'),anchors)
        fingerprint=replays(build(tmp,'replay'),anchors,paired)
    require(fingerprint==saved['replay_sha256'],'pair hash')
    return dict(anchors_sha256=frame_hash,replay_sha256=fingerprint,census_rows=checked,
                assignments=2*len(ORIGINS),selection_sample=cohort,
                verified_pool_rate_rows=len(totals),pair_rows=32*len(totals),
                slow=overlap,birth_difference=checks)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('frames',type=Path)
    parser.add_argument('paired',type=Path)
    parser.add_argument('--fork',type=Path,default=HERE.parent)
    args=parser.parse_args()
    print(json.dumps(review(args.frames,args.paired,args.fork),sort_keys=True,indent=2))
