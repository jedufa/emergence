"""Check the small public tables without running any simulation."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[6]))
from examples.research.duet.experience.duplication.lineage.assembly import analyze as a
from examples.research.duet.experience.duplication.lineage.assembly import direction,twin

DATA=HERE/'data'
PRIOR=HERE.parent/'data'


def table(name):
    return a.read(DATA/(name+'.csv'))


def nums(s):
    return tuple(map(int,s.split()))


def stages(summary):
    births=summary['births']
    routes={r['route']:r for r in table('routes')}
    assert sum(int(r['total']) for r in routes.values())==births['second_difference']==5571
    assert sum(int(r['marked_births']) for r in routes.values())==births['marked_second_difference']==5295
    assert [int(r['total']) for r in routes.values()]==[207,1987,3357,17,3]
    assert births['births']==169248 and births['marked_births']==9961
    marks=[r for r in a.read(PRIOR/'frame.marks.csv') if r['site']=='31']
    assert len(marks)==summary['fork']['root_marks']==308
    assert len({r['agent'] for r in marks})==summary['fork']['marked_agents']==207
    assert summary['fork']['marked_formula_agents']==161 and summary['fork']['formula_agents']==162
    src={(int(r['site']),int(r['writer'])):int(r['unchanged_alleles_in_formula_agents'])
         for r in table('sources')}
    assert src[0,144429]==221 and src[31,114612]==253
    phases={(int(r['child']),int(r['strand'])):r for r in table('stages')}
    for (u,s),r in phases.items():
        x,y=nums(r['final']),nums(phases[u,1-s]['final'])
        signs=tuple(a.decoder.sign(v+w) for v,w in zip(x,y))
        assert signs[:6]==nums(r['final_input_signs'])
        i,j,k,l,m,n=signs[:6]
        assert (l,i*m+j*n,i*k*n)==nums(r['final_formula'])
        assert bool(int(r['direct_contrast']))==(len({v+w for v,w in zip(x[6:],y[6:])})>1)
        if u in (108217,122725,127625,137468):
            assert not int(r['transmitted_to_fork'])
    root=phases[114612,1]
    assert [nums(root[k])[2:5] for k in ('pre','point','width','final')]==[
        (0,0,0),(-1,0,0),(-1,0,0),(-1,0,-1)]
    assert root['transmitted_to_fork']==phases[144429,0]['transmitted_to_fork']=='381'
    assert phases[127625,0]['final_formula']=='0 1 0'
    assert phases[144429,0]['final_input_signs']=='-1 -1 -1 -1 -1 -1'
    for u,s in ((108217,0),(137468,1),(144429,0)):
        assert nums(phases[u,s]['pre_formula'])!=a.DD==nums(phases[u,s]['point_formula'])

    paths=defaultdict(list)
    for r in table('strands'):
        p=paths[int(r['endpoint']),int(r['end_side'])]
        assert int(r['transmissions'])==len(p) and nums(r['alleles'])[4]==-1
        if p:
            assert (r['donor'],r['chosen'])==(p[-1]['child'],p[-1]['side'])
            assert int(r['birth'])>int(p[-1]['birth'])
        else:
            assert (r['child'],r['side'])==('114612','1')
        p.append(r)
    assert {k:len(v)-1 for k,v in paths.items()}=={
        (127625,0):28,(127625,1):28,(137468,0):49,(137468,1):50,(144429,0):61}
    for r in a.read(PRIOR/'witness-factual.csv'):
        if r['field']=='lineage':
            path=paths[127625,int(r['index'])]
            assert r['values']==' '.join(':'.join((p['child'],p['birth'],p['side'])) for p in reversed(path))
    late={(r['child'],r['side']) for r in paths[144429,0]}
    for u,ancestor in ((127625,'122473'),(137468,'136535')):
        for s in (0,1):
            common=[r['child'] for r in paths[u,s] if (r['child'],r['side']) in late]
            assert common[-1]==ancestor
    events={(r['cohort'],r['criterion']):r for r in table('first')}
    for k,r in events.items():
        assert r[k[1]]=='1'
        assert int(r['decision'])==int(phases[int(r['agent']),0]['tick'])+int(r['age'])+1
    assert [events['marked','first_'+k]['decision'] for k in ('hidden','sign','contrast','choice',
            'harvest_specific','C_specific')]==['41751']*3+['43403','45121','45122']
    assert events['marked_DD','first_choice']['decision']=='46764'
    witness=events['marked','first_choice']
    assert (witness['agent'],witness['factual'],witness['other'])==('127625','5','0')
    assert [witness[k] for k in ('good_live','bad_live','good_edited','bad_edited')]==['5','5','0','0']
    assert [witness[k] for k in ('live_h','edited_h')]==['-18 12 12','-18 12 0']


def development():
    ref={r['arm']:r for r in a.read(PRIOR/'prevention.csv')}
    hashes={r['file']:r['sha256'] for r in table('receipt')}
    for suffix,k in zip(('', '.entry','.0','.1','.2'),('prefix','entry','normal','third','remove')):
        assert hashes['frame'+suffix]==ref['factual'][k+'_sha256']
    birth={r['arm']:r for r in table('interventions')}
    assert len(birth)==14 and sum(int(r['active'])==0 for r in birth.values())==11
    for name in ('restart','copy','sham'):
        prior=ref['prevent' if name=='copy' else 'factual']
        assert birth[name]['entry_sha256']==prior['entry_sha256']
        assert birth[name]['end_sha256']==prior['normal_sha256']
        for k in twin.w.r.MEASURES:
            assert birth[name][k]==prior['normal_'+k]
    assert birth['source']['active']=='512' and birth['source']['root_marks']=='0'
    assert birth['copy']['first_agent']=='127625' and birth['copy']['first_decision']=='43403'
    assert all(r['at_fork']=='512' for r in birth.values())
    choices={r['arm']:r for r in table('choices')}
    assert len(choices)==10 and sum(r['active']=='0' for r in choices.values())==9
    for key,r in choices.items():
        assert r['nearby_candidates']=='92' and r['at_fork']=='512'
        if key in birth:
            assert all(r[k]==birth[key][k] for k in (*twin.METRICS[:-1],'entry_sha256','end_sha256'))
        else:
            assert int(r['before'])+int(r['after'])==5
            assert int(r['rest_delta'])==(96 if r['after']=='0' else -96)
    assert [choices[k]['next_difference'] for k in ('factual_rest_once','copy_gather_once',
            'motor_gather_once','first_choice_rest')]==['43404','43408','43408','44199']
    return sum(21600+int(r['ticks']) for r in [*birth.values(),*choices.values()])


def paired(summary):
    counts=summary['marked_decisions']
    directions=table('directions')
    assert all(r['first_tick']=='49083' and r['first_agent']=='144429' for r in directions)
    assert all(int(r['eligible'])==sum(int(r[k]) for k in ('same','gather_good_only',
               'gather_bad_only','other_split')) for r in directions)
    early=[r for r in directions if r['from_49083']=='0']
    assert [sum(int(r[k]) for r in early) for k in ('eligible','gather_good_only',
            'gather_bad_only','other_split')]==[46222,0,14,0]
    lost=[r for r in directions if r['cleared_same']=='1']
    assert sum(int(r['eligible'])-int(r['same']) for r in lost)==counts['harvest_specific']==98731
    assert sum(int(r['gather_good_only']) for r in lost)==counts['good_only_gather']==95219
    assert sum(int(r['gather_bad_only']) for r in lost)==counts['bad_only_gather']==814
    observed=direction.recompute(DATA)
    select={m:{tick for tick,pair in rows.items() if pair[0]!=pair[1]}
            for m,rows in observed.items()}
    for m,rows in observed.items():
        assert len(rows)==45
        assert all(g==b or (g,b)==(5,0) for g,b in rows.values())
    assert {m:len(s) for m,s in select.items() if s}=={
        103:8,117:8,127:6,167:8,181:8,191:6,231:20,245:20,255:17}
    assert select[255]<select[231]==select[245]
    assert select[231]-select[255]=={49082,49148,49167}
    sample=next(r for r in table('contexts') if r['decision']=='49083')
    assert nums(sample['history'])==(48,48,42,36)
    assert nums(sample['good_prior']+' '+sample['bad_prior'])==(42,56)
    for m in (231,245,255):
        slots=[a.decode(sample['strand'+str(b)]) for b in (0,1)]
        for i,k in enumerate(direction.SITES):
            if not m&(1<<i):
                for _,s in slots:
                    if k<len(s):
                        s[k]=0
        circuit=a.decoder.express(*slots)
        assert tuple(a.decoder.coefficients(circuit)[2][:3])==(a.DD if m==255 else (0,1,-1))
        if m==255:
            for prior,expected in [(42,(753,968)),(56,(945,776))]:
                h,_=a.decoder.evaluate(circuit,(48,48,prior,36))
                base=nums(sample['base_scores'])
                score=tuple(base[k]+96*sum(a.decoder.sign(v)*r[2][k] for v,r in zip(h,circuit))
                            for k in (0,5))
                assert score==expected


def later():
    birth={r['cohort']:r for r in table('twin_origins')}
    assert [int(birth[k]['at_fork']) for k in ('any','all_three_on_one_strand','also_old',
            'direct','fourth_DD','both_DD')]==[221,28,189,209,51,42]
    assert [int(birth[k]['births']) for k in ('any','both_DD')]==[8266,2721]
    examples={r['agent']:r for r in table('twin_genomes')}
    for r in examples.values():
        net=a.decoder.express(*(a.decode(r[k]) for k in ('final0','final1')))
        p=a.decoder.coefficients(net)
        assert tuple(p[2])==nums(r['third']) and tuple(p[3])==nums(r['fourth'])
        assert tuple(net[3][2])==nums(r['motor4'])
    start=examples['139957']
    assert len(start['pre0'])==36 and len(start['final0'])==52
    assert [i for i,(v,w) in enumerate(zip(start['width0'],start['final0'])) if v!=w]==[36,45,47]
    assert start['third']==start['fourth']=='-1 1 0 0'
    assert examples['144429']['third']==examples['144429']['fourth']=='-1 2 -1 0'
    assert not any(nums(examples['144429']['motor4']))
    late=[r for r in table('strands') if r['endpoint']=='144429']
    assert late[-9]['child']=='139957'
    for e in table('twin_first'):
        r=examples[e['agent']]
        assert int(e['decision'])==int(r['birth'])+int(e['age'])+1
        sides=[a.decode(r['final'+str(i)]) for i in (0,1)]
        for label in ('live_h','removed_h'):
            if label=='removed_h':
                for i,(_,s) in enumerate(sides):
                    mask=int(e['marks'+str(i)])
                    for j,k in enumerate(twin.SITES):
                        if (mask&14)&(1<<j):
                            assert s[k]==-1
                            s[k]=0
            h,_=a.decoder.evaluate(a.decoder.express(*sides),nums(e['history']))
            assert tuple(h)==nums(e[label])
    patterns=table('twin_patterns')
    assert len(patterns)==16 and sum(int(r['changed_action']) for r in patterns)==1372875
    for k,n in [('changed_action',76653),('discrimination_lost',6155)]:
        assert sum(int(r[k]) for r in patterns if int(r['mask'])&2)==n
    assert sum(int(r['changed_action']) for r in patterns if r['mask']=='4')==444
    assert sum(int(r['changed_action']) for r in patterns if r['mask']=='2')==33068
    fields=table('twin_fields')
    twin.controls(fields)
    for mask,entries,agents,final in [
        (0,0,0,[480,512,512,505,512]),(1,308,207,[0]*5),
        (2,250,173,[496,512,0,487,468]),(4,269,179,[511,512,454,512,509]),
        (8,122,100,[512,512,506,512,512]),(14,641,221,[512]*5),(15,949,239,[0]*5)]:
        group=[r for r in fields if int(r['mask'])==mask]
        assert all(int(r['entries'])==entries and int(r['agents'])==agents for r in group)
        assert [int(r['active']) for r in group]==final
    return sum(int(r['ticks']) for r in fields)


def terminal():
    fates=table('twin_fates')
    endpoints=table('twin_terminal')
    observed={(r['field'],r['mask']):int(r['active']) for r in table('twin_fields')}
    intact=set()
    dd=0
    assert len(fates)==12
    for r in fates:
        field,mask=r['field'],r['clear']
        if field=='fork':
            assert int(r['later_certain'])==339 and int(r['old_certain'])==308
            assert int(r['distinct'])==(345 if mask=='0' else 342)
            continue
        n=observed[field,mask]
        assert int(r['alive'])==n and int(r['strands'])==2*n and int(r['ambiguous'])==0
        assert int(r['old_certain'])==2*n and int(r['full_later_possible'])==0
        subset=[q for q in endpoints if q['field']==field and q['clear']==mask]
        assert sum(int(q['agents']) for q in subset)==n
        labels={}
        later_count=fourth_dd=0
        for q in subset:
            pair=[]
            for j in ('0','1'):
                s=q['strand'+j]
                label=int(q['labels'+j])
                assert labels.setdefault(s,label)==label
                assert label&1 and a.site(s,31)==-1
                assert not (label&14)==14
                later_count+=bool(label&14)*int(q['agents'])
                for i,k in enumerate(twin.SITES[1:],1):
                    if label&(1<<i):
                        assert a.site(s,k)==(-1 if mask=='0' else 0)
                strand=a.decode(s)
                mono=a.decoder.coefficients(a.decoder.express(strand,(0,[])))
                assert nums(q['alone'+j])==(tuple(mono[3][:4]) if len(mono)>=4 else ())
                pair.append(strand)
            net=a.decoder.express(*pair)
            p=a.decoder.coefficients(net)
            assert tuple(p[2][:3])==nums(q['third'])==a.DD
            assert tuple(net[2][2])==nums(q['motor3'])
            assert nums(q['fourth'])==(tuple(p[3][:4]) if len(net)>=4 else ())
            assert nums(q['motor4'])==(tuple(net[3][2]) if len(net)>=4 else ())
            if q['fourth']=='-1 2 -1 0':
                assert mask=='0'
                fourth_dd+=int(q['agents'])
                assert any(q['alone'+j]==q['fourth'] and
                           [a.site(q['strand'+j],k) for k in (36,45,47)]==[-1,-1,-2] for j in ('0','1'))
        assert later_count==int(r['later_certain'])==int(r['later_possible'])
        assert fourth_dd==int(r['row3_DD']) and len(labels)==int(r['distinct'])
        if mask=='0':
            intact.update(labels)
            dd+=fourth_dd
    # Compare independent whole-strand labels when the parallel study is present.
    retained=HERE.parent/'function/data/retained.csv'
    if retained.exists():
        tagged=a.read(retained)
        assert len({(r['id'],r['side']) for r in tagged})==9
        assert len({r['haplotype'] for r in tagged})==7
        for field in map(str,twin.ORDER):
            direct=Counter()
            for r in tagged:
                if r['field']==field:
                    direct[r['haplotype']]+=int(r['copies_14400'])
            physical=Counter()
            for r in endpoints:
                if r['field']==field and r['clear']=='0':
                    for site in ('strand0','strand1'):
                        physical[r[site]]+=int(r['agents'])
            assert sorted(direct.values())==sorted(physical.values())
    assert len(intact)==7 and dd==510
    assert sum(int(r['old_certain']) for r in fates if r['clear']=='0' and r['field']!='fork')==5042


def main():
    if not __debug__:
        raise RuntimeError('Checks require Python assertions.')
    summary=json.loads((DATA/'summary.json').read_text())
    stages(summary)
    branches=development()
    paired(summary)
    fields=later()
    terminal()
    repetitions=5*(57600+14400+823+966)
    print('Assembly, trajectory, circuit and endpoint controls passed.')
    print('World ticks per completed CPU build:',repetitions+branches+fields)


if __name__=='__main__':
    main()
