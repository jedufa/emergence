"""Cross-check five CPU panels without simulating a world or reading caches."""
from pathlib import Path
from fractions import Fraction
from hashlib import sha256
import argparse
import sys
HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[4]))
from examples.research.duet.experience.duplication.relative import analyze as a
from examples.research.duet.experience.duplication.feedback import analyze as b
from examples.research.duet.experience.duplication.recurrence import analyze as c
from examples.research.duet.experience.duplication.outcomes import analyze as d
from examples.research.duet.experience.duplication.readings import analyze as e
check,read=a.check,a.read
ORDER=('relative','feedback','recurrence','outcomes','readings')


def identity(study):
    inputs={
        'relative': ('experiment.cpp','expression.hpp','seeds.txt','PROTOCOL.md'),
        'feedback': ('experiment.cpp','sensor.hpp','driver.py','PROTOCOL.md','../relative/seeds.txt'),
        'recurrence': ('experiment.cpp','driver.py','PROTOCOL.md','../relative/seeds.txt')
    }
    if study in inputs:
        return sha256(b''.join((HERE/study/f).read_bytes() for f in inputs[study])).hexdigest()
    return (d if study=='outcomes' else e).r.fingerprint()


def binomial_tail(w,l):
    # Compute the two-sided probability directly from dyadic probabilities.
    # No normal approximation. Tied founders do not enter the binomial count.
    n=w+l
    t=Fraction(1,2**n)
    p=Fraction(0)
    for k in range(n+1):
        if k<=min(w,l) or k>=max(w,l):
            p+=t
        t=t*(n-k)/(k+1)
    return p


def compare(rows1,rows2,measure1,measure2):
    def measure(row,k):
        if k=='response':
            n=int(row['probes'])
            return Fraction(int(row['changes']),n) if n else 0
        return int(row[k+'_active'])>0
    check(list(rows1)==list(rows2),'different keys or key order')
    result=[(measure(row,measure1),measure(rows2[k],measure2)) for k,row in rows1.items()]
    return sum(x>y for x,y in result),sum(x<y for x,y in result)


def run(record):
    dirs={name:HERE/name/'data' for name in ORDER}
    for name,p in dirs.items():
        check((p/'identity.txt').read_text()==identity(name)+'\n','changed source for '+name)
    rel,feedback,loop,fresh,raw=[dirs[k] for k in ORDER]
    for name,(summary,tests) in zip(ORDER,(a.analyze(rel),b.analyze(feedback,rel),c.analyze(loop,rel),
                                            d.analyze(fresh,feedback),e.analyze(raw,fresh,feedback))):
        for file,rows in [('summary.csv',summary),('tests.csv',tests)]:
            check((dirs[name]/file).is_file(),'missing '+file)
            a.table(dirs[name],file,rows)
    summaries={name:read(p/'summary.csv') for name,p in dirs.items()}
    panels={name:read(p/'panel.csv') for name,p in dirs.items()}
    groups={}
    census=[]
    for name,rows in panels.items():
        for arm in dict.fromkeys(x['arm'] for x in rows):
            key='new_intake' if name=='outcomes' and arm=='intake' else arm
            check(key not in groups,'overlapping arm name')
            group=groups[key]={x['seed']:x for x in rows if x['arm']==arm}
            values=list(group.values())
            def count(key):
                return sum(int(x[key])>0 for x in values)
            def total(key):
                return sum(int(x[key] or 0) for x in values)
            branches=[k for k in values[0] if k.endswith('_ticks') and values[0][k]!=''
                      and k[:-6]+'_active' in values[0] and k[:-6]+'_sha256' in values[0]]
            expected=({'relative':3 if arm=='transfer' else 2,'recurrence':5}).get(name,4)
            check(len(branches)==expected,'wrong number of branches '+arm)
            item,=[r for r in summaries[name] if r.get('arm',arm)==arm]
            check(total('ticks')+sum(total(k) for k in branches)==int(item['ticks']),'duration '+arm)
            check(all(bool(x[k]) for x in values for k in branches),'branch missing')
            inhabitants=total('active')
            census.append(dict(study=name,arm=arm,founders=len(values),at2400=count('at2400'),
                at4800=count('at4800'),at57600=count('active'),at72000=count('normal_active'),
                occupants=inhabitants,at_cap=total('cap'),fraction_at_cap=format(total('cap')/inhabitants,'.8g'),
                active_at_earliest=total('at2400'),develop_ticks=total('ticks'),
                challenge_ticks=sum(total(k) for k in branches),branches_per_fork=len(branches)))
    check(not set(groups['energy']).intersection(groups['copy']),'cross-panel overlap')
    check(sum(len(rows) for rows in panels.values())==3648,'assignment total')
    early=[key for key,v in groups['copy'].items() if not int(v['at2400'])]
    check(len(early)==181,'early cohort')
    for arm in ('random','template','transfer'):
        check(early==[k for k,x in groups[arm].items() if not int(x['at2400'])],'early keys')
        for k in early:
            for field in ('ticks','decisions','births','paid','growths','points','entry_sha256','prefix_sha256'):
                check(groups[arm][k][field]==groups['copy'][k][field],'different early failure')
    contrasts=[]
    for arm in ('template','copy','random'):
        for endpoint in ('response','survival'):
            m='normal' if endpoint=='survival' else endpoint
            contrasts.append(('transfer_vs_'+arm+'_'+endpoint,'transfer',arm,m,m))
    for arm in ('copy','effort','amount','shuffle'):
        contrasts.append(('intake_vs_'+('energy' if arm=='copy' else arm),'intake',arm,'normal','normal'))
    for cut in ('third','silence','recent'):
        contrasts.append(('intake_vs_intake_'+cut,'intake','intake','normal',cut))
    contrasts.append(('self_vs_copy','self','copy','normal','normal'))
    for cut in ('third','seventh','reset','off'):
        contrasts.append(('self_vs_'+cut,'self','self','normal',cut))
    # Resolve the shared "intake" label explicitly in the fresh panel.
    for left,right in [('balance','energy'),('polarity','energy'),('intake','energy'),('direction','energy'),
                       ('intake','polarity'),('intake','balance'),('polarity','direction'),('balance','direction')]:
        contrasts.append((left+'_vs_'+right,'new_intake' if left=='intake' else left,right,'normal','normal'))
    for arm in ('duplicate','energy','balance'):
        contrasts.append(('pair_vs_'+arm,'pair',arm,'normal','normal'))
    for cut in ('all','opposed','other'):
        contrasts.append(('pair_vs_repeat_'+cut,'pair','pair','normal',cut))
    stored=[(study,row) for study,p in dirs.items() for row in read(p/'tests.csv')]
    check(len(stored)==len(contrasts)==32,'tests')
    audit=[]
    for (study,row),(label,left,right,m,n) in zip(stored,contrasts,strict=True):
        check(row['comparison']==label,'incorrect label '+label)
        w,l=compare(groups[left],groups[right],m,n)
        check((w,l,len(groups[left])-w-l)==tuple(int(row[k]) for k in ('wins','losses','ties')),'pairs')
        p=binomial_tail(w,l)
        check(row['raw']==format(float(p),'.12g'),'tail probability')
        audit.append(dict(study=study,comparison=label,assigned=len(groups[left]),wins=w,losses=l,
            ties=len(groups[left])-w-l,difference_pp='' if m=='response' else format(100*(w-l)/len(groups[left]),'.4f'),
            within_study=row['adjusted'],across_32=format(float(min(1,p*len(stored))),'.12g')))
    for name,rows in [('population.csv',census),('paired.csv',audit)]:
        check(record or (HERE/name).is_file(),'missing cross-study table')
        a.table(HERE,name,rows)
    print('Executed panel ticks:',sum(x['develop_ticks']+x['challenge_ticks'] for x in census))
    print('All 3648 assigned histories, 448 keys, 32 paired contrasts and retained alternate rows verified.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--record',action='store_true')
    run(p.parse_args().record)
