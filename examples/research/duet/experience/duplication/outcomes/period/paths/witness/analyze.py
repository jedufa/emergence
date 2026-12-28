"""Decode physical coefficients and recompute each observed and substituted decision."""
import argparse
from pathlib import Path
import sys
if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[9]))
from examples.research.duet.experience.duplication.outcomes.period.paths.witness import study as w
read,check=w.read,w.check


def sign(x):
    return int(x>0)-int(x<0)


def replay(row):
    def vec(k):
        return list(map(int,row[k].split()))
    d=int(row['period'])
    strands=[vec(k+'_strand') for k in ('first','second')]
    offsets=[i*(i+9) for i in range(7)]
    check(all(len(s) in offsets and all(-3<=v<=3 for v in s) for s in strands),'physical strand')
    n=offsets.index(max(map(len,strands)))
    def allele(k):
        return sum(s[k] for s in strands if k<len(s))
    def fmt(values):
        return ' '.join(map(str,values))
    energy,food,native=vec('energy'),vec('harvest'),vec('native_scores')
    check(len(energy)==len(food)==6 and food[-d]!=food[-1] and len(native)==7,'observation')
    check(50400<int(row['decision'])<=57600 and (int(row['decision'])-1)%19==7 and
          0<=int(row['slot'])<512 and int(row['agent'])>0 and int(row['age'])>=6,'selection')
    inputs=[sign(allele(offsets[i])) for i in range(n)]
    extra=[sign(allele(offsets[i]+1)) for i in range(n)]
    links=[[sign(allele(offsets[i]+9+2*j)) for j in range(i)] for i in range(n)]
    motor=[[allele(offsets[i]+2+k) for k in range(7)] for i in range(n)]
    gain=int(row['gain'])
    check(n>=d and gain>0,'circuit dimensions')
    def calculate(end,harvest):
        states=[0]*n
        for e,q in zip(end,harvest,strict=True):
            states=[min(1023,max(-1023,inputs[i]*e+extra[i]*q+
                        sum(x*states[j] for j,x in enumerate(links[i])))) for i in range(n)]
        return states
    outputs=[]
    for scenario,winner in [('factual','actual'),('altered','alternative')]:
        h=food.copy()
        if scenario=='altered':
            h[-d]=h[-1]
        states=calculate(energy,h)
        votes=[gain*sum(sign(v)*motor[i][k] for i,v in enumerate(states)) for k in range(7)]
        check(states==vec(scenario+'_hidden') and votes==vec(scenario+'_adjustments'),'states or votes')
        scores=[x+y for x,y in zip(native,votes,strict=True)]
        check(scores.index(max(scores))==int(row[winner]),'winner')
        outputs.append(scores)
    check({int(row['actual']),int(row['alternative'])}=={0,5},'wrong action pair')
    zero=[0]*6
    impulses=[[int(i==6-k) for i in range(6)] for k in range(1,7)]
    ec=[calculate(z,zero) for z in impulses]
    fc=[calculate(zero,z) for z in impulses]
    result=[]
    for i,(before,after) in enumerate(zip(vec('factual_hidden'),vec('altered_hidden'),strict=True)):
        contrast=motor[i][5]-motor[i][0]
        result.append(dict(period=d,seed=row['seed'],agent=row['agent'],unit=i,
            energy_coefficients=fmt(x[i] for x in ec),harvest_coefficients=fmt(x[i] for x in fc),
            factual=before,altered=after,rest=motor[i][0],gather=motor[i][5],
            factual_contrast=sign(before)*gain*contrast,altered_contrast=sign(after)*gain*contrast))
    for k,index in [('factual',0),('altered',1)]:
        check(outputs[index][5]-outputs[index][0]==native[5]-native[0]+sum(z[k+'_contrast'] for z in result),
              'gather/rest decomposition')
    summary={k:row[k] for k in ('period','seed','agent','decision','age','actual','alternative')}
    summary.update(original=food[-d],replacement=food[-1],native_margin=native[5]-native[0],
                   factual_margin=outputs[0][5]-outputs[0][0],altered_margin=outputs[1][5]-outputs[1][0],
                   factual_scores=fmt(outputs[0]),altered_scores=fmt(outputs[1]))
    return summary,result


def verify(folder,record):
    check((folder/'identity.txt').read_text()==w.identity(),'driver identity')
    roster=read(folder/'main-roster.csv')
    check(roster==read(folder/'alt-roster.csv') and
          [(int(x['period']),x['seed']) for x in roster]==[(p,r['seed']) for p,r in w.selected()] and
          all(x['example'] in ('0','1') for x in roster),'inventory')
    rows=read(folder/'main.csv')
    check(rows==read(folder/'alt.csv') and [(x['period'],x['seed']) for x in rows]==[
        (x['period'],x['seed']) for x in roster if x['example']=='1'],'example coverage')
    actions,units=[],[]
    for x in rows:
        decision,parts=replay(x)
        actions.append(decision)
        units.extend(parts)
    for name,data in [('decisions.csv',actions),('units.csv',units)]:
        check(record or (folder/name).is_file(),'summary missing')
        w.t.a.table(folder,name,data)
    print('Verified',len(roster),'histories,',len(rows),'paired choices and',len(units),'individual rows.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=w.HERE/'data')
    p.add_argument('--record',action='store_true')
    args=p.parse_args()
    verify(args.data,args.record)
