"""Read-only, mechanically ranked reports on completed Duet missions. No model or job dispatch."""
from __future__ import annotations
from pathlib import Path
import json,csv,argparse
from collections import Counter
from .contract import digest,demand
from prospect.build import sha
from prospect.sim import encode
from coordinator.mission import run
from contextlib import redirect_stdout
import io

def read(p): return json.loads(p.read_bytes())
def rows(p):
    with p.open() as f: return list(csv.DictReader(f))

def proposal(operation,question,arms,change,stop,reps=4,scope='matched contexts'):
    return dict(operation=operation,question=question,arms=arms,change=change,stop=stop,
                groups=reps,scope=scope,upper_ticks_per_arm=14400)
def facts(items,measure,hint):
    return dict(type='facts',rows=[dict(label=k,value=str(v)) for k,v in items],measure=measure,hint=hint)

def build(root,label,verify=True):
    mission=read(root/'mission.json')
    inbox=read(root/'inbox.json')
    demand(inbox['plan_sha256']==sha(encode(mission)),'plan mismatch')
    if verify:
        with redirect_stdout(io.StringIO()):
            demand(inbox==run(root,mission,jobs=4,audit=True),'mission audit mismatch')
    survey=inbox['survey']
    attention=read(root/'attention.json')
    choices={k:{g:[v['found'],v['n']] for g,v in x.items()} for k,x in attention.items() if isinstance(x,dict)}
    summary=dict(cohort=label,**survey,attention=choices)
    origins=rows(root/'samples/run/origins.csv')
    population={int(x['seed']):x for x in origins if int(x['living'])}
    completed={x['stage'] for x in inbox['decisions'] if x['action']=='run'}
    cards=[]
    def add(rank,kind,seed,tag,title,lead,observed,counter,verdict,selection,rivals,plan,chart,sources):
        ident=label.lower()+'-'+kind+('-'+str(seed) if seed is not None else '')
        refs=['mission.json','inbox.json',*sources]
        where=f'Origin {seed}' if seed is not None else f"{survey['starts']:,} founder populations"
        cards.append(dict(priority=rank,id=ident,category=tag,title=title,lead=lead,
            context=f'Cohort {label} · {where}',selection=selection,observed=observed,counter=counter,
            verdict=verdict,rivals=rivals,proposal=plan,chart=chart,related=None,
            sources=[dict(path=label+'/'+p,sha256=sha((root/p).read_bytes())) for p in refs]))
    screen=proposal('field_pair','Can this contrast survive a different food field?',
        ['Intact','Sustained substitution'],'Repeated disagreement would justify examining the response mechanism.',
        'Keep all intact failures. Treat switches as sensitivity to the field, not independent founders.')
    for s,x in population.items():
        structure=bool(int(x['forecast']))
        intact=int(x['end']);hidden=int(x['restricted']);size=int(x['living']);known=int(x['carriers'])
        if hidden or (intact and not structure):
            kind='Survived the intervention' if hidden else 'Forecast miss'
            add(0 if hidden else 3,'forecast',s,kind,
                'Who survived losing access?' if hidden else 'Which survivor escaped the structural flag?',
                f'{known} of {size} agents carried a recognized response at entry. The intact branch ended with {intact}.',
                f'The matched substitution branch ended with {hidden} agents. The intervention altered scores {int(x["changed"]):,} times.',
                f'This is one of {len(population)} challenge entrants. Many founder populations never reached this point.',
                'Keep the contrast local and check the response under additional environments.',
                'All living populations received both challenges regardless of either forecast.',
                ['The structural flag overlooks a useful computation.','The field supports an exceptional trajectory.'],
                screen,facts([('Carriers at entry',f'{known} / {size}'),('Structural flag',int(structure)),
                  ('Behavioral flag',x['behavioral']),('Intact endpoint',intact),('Substitution endpoint',hidden)],
                  'Entry and endpoint','Flags use only observations before the challenge.'),
                ['samples/run/origins.csv'])
    if 'births' in completed:
        report=read(root/'births/run/report.json')
        for sid,record in report['review'].items():
            for kind,t in record['selected'].items():
                e=record['ends'][kind]; r=record['results'][kind]; orig=r['original']
                old=orig['any_change']
                idrisk=orig['allocation_sensitive'] or orig['extra_change']
                clean=old and not idrisk and orig['reserved_change'] and orig['cancel_change']
                severe=clean and t['copies']==0
                scope='no final memory copies' if not t['copies'] else str(t['copies'])+' final memory copies'
                lead=f"Birth {t['uid']} at tick {t['tick']:,} left {scope}. "+orig['interpretation']
                counter=(f"{r['sham_survived']} of {r['suffixes']} new suffixes had surviving shams. "
                    f"{r['complete_pattern_repeats']} of these reproduced the complete binary pattern.") if r['suffixes'] else (
                    'No additional suffix tests were selected for this birth. Its role could differ in other environments.')
                if idrisk: verdict='The interpretation is confounded by numbering. Do not isolate a child effect.'
                elif clean: verdict='The survival change withstood both cancellation variants here. Parent energy and later interactions remain coupled.'
                else: verdict='No binary survival contrast in this bundle. Population size or ancestry could still differ.'
                add(0 if severe else 1 if old else 4,'birth-'+kind,sid,
                    'ID sensitive' if idrisk else 'Birth effect' if old else 'Null comparison',
                    ('Can a zero-copy birth matter?' if not t['copies'] else 'Did a transmitted birth change survival?'),
                    lead,f"Keep {e['sham']}, cancel {e['cancel']}, cancel with ID reserved {e['reserve']}, keep with an extra ID skipped {e['extra']}. Counts are final living agents.",
                    counter,verdict,
                    f"Policy group · {kind}. The trace contained {record['births_logged']:,} births, of which {record['eligible_births']:,} met the capacity rule. Only the opening 3,000 ticks were searched.",
                    ['The birth and parental transfers matter even after matching the next ID.',
                     'Numerical allocation or later context changes the outcome.'],
                    proposal('birth_bundle','Does the complete contrast persist under a new food suffix?',
                      ['Sham','Cancel','Cancel and reserve ID','Keep and skip an extra ID'],
                      'Look for a repeated loss under both cancellations with a stable ID-only control.',
                      'Stop on any prehistory or ID mismatch. Retain failed sham outcomes.',4,'new food suffixes'),
                    dict(type='arms',measure='Living agents by intervention',columns=['Sham','Cancel','Cancel + reserve ID','Keep + skip ID'],
                        groups=[dict(label=key,values=[end[k] for k in ('sham','cancel','reserve','extra')],
                        note='Counts at the common endpoint. A zero is extinction.')
                        for key,end in [('Original',e),*(('Suffix '+f,v) for f,v in record['suffix_ends'].items()
                          if kind==record['suffix_target'])]],
                        hint=f"Memory copies and pedigree differ. {t['pedigree']} final agents descend through this birth. Only the immediately following ID is aligned."),
                    ['births/run/report.json'])
    if 'masks' in completed:
        study=read(root/'masks/run/report.json')
        for sid,m in study['review'].items():
            for g,p in m['probes'].items():
                if g!='other' and m['fourth'] and not any(
                   bool(v['remove'])!=bool(p['removal']) or bool(v['keep'])!=bool(p['retention']) for v in p['checks']): continue
                new=g=='other'
                title='Which response was outside the detector?' if new else 'How specific was the selected response?'
                c=sum(v['pair_supported'] for v in p['checks']);n=len(p['checks'])
                valid=sum(bool(v['intact']) and not v['full'] for v in p['checks'])
                data=[dict(label='Original',values=[m['control'],int(population[int(sid)]['restricted']),p['removal'],p['retention']],
                               note=f"Neighboring lag control ended at {m['fourth']}.")]
                for v in p['checks']:
                    data.append(dict(label='Field '+str(v['field']),values=[v[k] for k in ('intact','full','remove','keep')],
                         note='Matched.' if v['intact'] and not v['full'] else 'Unmatched controls.'))
                add(1 if new else 3,'signal-'+g,sid,'Unexpected response' if new else 'Specificity',title,
                    f"Removing access at the selected response left {p['removal']} agents. Keeping access only there left {p['retention']}.",
                    f"The selected impulse is {p['signature']}. The first value records orientation. Hiding the older reading in recognized outputs left {m['known']} agents and in the remaining outputs left {m['other']}.",
                    f'{c} of {valid} matched checks supported both a loss on removal and survival with isolated access. {n-valid} additional fields were unmatched.' if n else 'No extra field passed the rule for dispatch.',
                    'The response is a localized candidate. The test changes scoring access and cannot establish the unique cause of an action.',
                    'The investigator counted affected unit contributions in the intact branch and selected the most frequent response in a sensitive group.',
                    ['A specific response supports the phenotype.','The result reflects general sensitivity to perturbation or a particular field.'],
                    proposal('signature_bundle','Does the same contrast recur on independently founded populations?',
                      ['Intact','Hide at all outputs','Remove at signature','Keep only at signature'],
                      'Agreement across independent founders would strengthen transfer.',
                      'Keep every failed control and record how often the intervention changes no score.'),
                    dict(type='arms',columns=['Intact','Hide all','Remove','Keep only'],measure='Agents at the endpoint',
                         groups=data,hint='All extra fields use the same origin. A score change need not change an action.'),
                    ['masks/run/report.json'])
    if 'recovery' in completed:
        from reversals.policy import select
        p=root/'release/run/responses.csv'
        primary=[r for r in rows(p) if r['field']==r['origin']]
        grids={}
        for r in primary: grids.setdefault(int(r['origin']),{})[int(r['duration'])]=int(r['end'])
        candidates,_=select(grids)
        reps=root/'retry/run/fields.csv'
        repeats=rows(reps) if 'repeat' in completed and reps.exists() else []
        for hit in candidates:
            s=hit['origin']; t=hit['short']; u=hit['long']
            detail=[{k:(v if k in ('control','order') else int(v)) for k,v in x.items()} for x in repeats if int(x['origin'])==s]
            matched=[x for x in detail if x['control']=='matched']
            n=len(matched)
            yes=sum(v['order']=='reversal' for v in matched)
            no=sum(v['order']=='short_only' for v in matched)
            grid=[{k:int(x[k]) for k in ('duration','living','end')} for x in primary if int(x['origin'])==s]
            more=[('Field '+str(x['field']),f"{x['short_end']} → {x['long_end']}") for x in matched if x['order']=='reversal']
            text=(f'{yes} of {n} matched new fields repeated the reversal, {no} favored the shorter loss and {n-yes-no} tied on survival. '
                  f'{len(detail)-n} failed control matching.') if detail else 'The plan did not buy a second field for this pair.'
            chart=(dict(type='duration',grid=grid,rows=detail,measure='Agents at restoration and at the endpoint',
                hint='Separate replays share the pre-challenge state. An extinct branch never restarts.') if detail else
                facts([(str(r['duration'])+' ticks',r['end']) for r in grid],'Final living agents by duration','Original field only.'))
            title=f'Why did {u} ticks of disruption outlast {t}?'
            add(0 if yes else 2,'reversal',s,'Repeated reversal' if yes else 'Duration reversal',title,
                f"Restoring after {t} ticks led to extinction. Restoring after {u} left {hit['original_long_end']} agents at the endpoint.",
                text,('A reversed order also occurred on '+', '.join(a+' ('+b+')' for a,b in more)+
                     '. These share one origin.') if yes else 'The initial reversal has no matched positive replication here.',
                'Look for a difference between the trajectories before generalizing the effect of duration.',
                'The controller selected the closest reversed pair from five restoration times, with the earlier pair winning ties.',
                ['The extra interval changes a consequential action.','The effect depends heavily on subsequent food draws.'],
                proposal('timing_bundle','Which decision separates the two outcomes?',
                    ['Intact','Sustained substitution',f'Restore at {t}',f'Restore at {u}'],
                    'A similar first divergence in independent histories would support a shared mechanism.',
                    'Check the shorter common prefix. Keep every failure of the control comparison.'),
                chart,['release/run/responses.csv']+(['retry/run/fields.csv'] if detail else []))
    if 'reference' in completed:
        ref=read(root/'panels/run/comparison.json')
        a,b,v=[ref[k] for k in ('adaptive','fixed','full')]
        add(4,'allocation',None,'Coverage','What did the search miss?',
            f"The adaptive screen found {a['field_sensitive']} of {v['field_sensitive']} field-sensitive histories in this finite grid.",
            f"{a['pairs']} adaptive pairs cost {a['ticks']:,} challenge ticks. Fixed visits to every origin cost {b['ticks']:,} and found {b['field_sensitive']} field changes.",
            f"Of {v['repeated_loss']} histories with repeated losses, the adaptive policy found {a['repeated_loss']}. Of {v['replicated_error']} persistent errors, it found {a['replicated_error']}.",
            'Compare costs per query and per tick separately. The selected panel cannot estimate prevalence across all founders.',
            'The original 32 decisions were recorded before the remaining 96 pairs were requested.',
            ['The policy finds more exceptions per tick.','Two visits per origin offer comparable coverage at lower cost.'],
            proposal('field_pair','How does the policy perform under a fixed tick allowance?',
                ['Intact','Sustained substitution'],'More exceptions at equal cost could justify adaptive visits.',
                'Evaluate the withheld panel only after the policy is frozen.',16,'matched pairs'),
            facts([(nm,f"{r['pairs']} pairs · {r['field_sensitive']} shifts · {r['ticks']:,} ticks")
                   for nm,r in [('Adaptive',a),('Fixed',b),('Full grid',v)]],
                   'Allocation and coverage','Individual criteria can overlap.'),
            ['panels/run/comparison.json'])
    add(5,'cohort',None,'Census','What happened to the whole cohort?',
        f"{survey['entrants']} of {survey['starts']} starts entered the challenge. {survey['survived']} survived intact.",
        f"{survey['restricted_survivors']} survived substitution. The structural forecast missed {survey['misses']} and raised {survey['false_alarms']} false alarms.",
        f"{survey['extinct_before_challenge']} starts died before the challenge. They are outside the conditional forecast denominator.",
        'Generalization is limited to this CPU design and origin block.',
        'All predeclared starts were kept. The review queue did not select the challenge population.',
        ['The result repeats in a new block.','Shared conditions explain the apparent pattern.'],
        screen,facts([(k.replace('_',' ').capitalize(),f'{v:,}') for k,v in survey.items()],
                      'Original survey','Additional field and intervention arms are separate.'),
        ['samples/run/summary.json','attention.json'])
    return summary,cards

def learned(folder,labels):
    lock=read(folder/'lock.json'); result=read(folder/'evaluation.json')
    demand(result['lock']==sha((folder/'lock.json').read_bytes()),'changed holdout lock')
    if not lock['selected']: return None
    r=lock['selected'];m=result['metrics']; test=m['locked']
    sign='≥' if r['direction']=='ge' else '<'
    expr=f"{r['feature']} {sign} {r['cutoff']}"
    return dict(id='learned-detector',category='Holdout',priority=2,title='What did the software learn to predict?',
       lead=f"Selected in {labels[0]}, the locked rule caught {test['tp']} of {test['positive']} survivors in {labels[1]}, with {test['fp']} false alarms.",
       context='Exploratory search · disjoint founder populations',
       selection=f"Five-fold screening ranked {len(lock['cross_validation'])} features in a separate block. The test set did not enter fitting.",
       observed='Locked rule · '+expr+'. Decision matches on the test set · '+(', '.join(result['identical_decisions']) or 'none of the comparison rules')+'.',
       counter=f"The original structural flag caught {m['structural']['tp']} with {m['structural']['fp']} false alarms. The behavioral flag caught {m['behavioral']['tp']} with {m['behavioral']['fp']} false alarms.",
       verdict='A single small positive class can favor an unstable predictor. Keep testing without promoting it or calling it a cause.',
       rivals=['The feature transfers across founder populations.','It is a proxy for a local correlation.'],
       proposal=proposal('field_pair','Does the fixed flag transfer to unseen fields?',
            ['Intact','Sustained substitution'],'Improved detection with fewer false alarms across new blocks would support use.',
            'Freeze the rule before testing the next block.'),
       sources=[dict(path='finder/'+p,sha256=sha((folder/p).read_bytes())) for p in ('lock.json','evaluation.json')],
       chart=facts([(k.capitalize(),f"{v['tp']} caught · {v['fp']} false alarms · {v['fn']} missed") for k,v in m.items()],
            'Held-out forecast outcomes','Only entrants are scored. A forecast does not determine survival.'),related=None)

def assemble(entries,detector=None,verify=True):
    cohorts=[];cases=[];seen=set()
    for label,root in entries:
        demand(label.isascii() and label.isalnum() and len(label)<=20,'invalid cohort ID')
        require_new=read(root/'mission.json')
        indices=set(range(require_new['first'],require_new['first']+require_new['starts']))
        demand(not seen.intersection(indices),'reused founder indices')
        seen.update(indices)
        cohort,items=build(root,label,verify)
        cohorts.append(cohort);cases.extend(items)
    if detector is not None:
        demand(len(entries)==2,'detector needs a calibration and test pair')
        m=read(detector/'lock.json');r=read(detector/'evaluation.json')
        demand([sha((base/'samples/run/origins.csv').read_bytes()) for label,base in entries]==[m['calibration'],r['test']],
               'model and cohorts do not match')
        if verify:
            from finder.run import freeze,test
            freeze(entries[0][1]/'samples/run',detector,True)
            test(entries[1][1]/'samples/run',detector,True)
        item=learned(detector,[label for label,root in entries])
        if item: cases.append(item)
    demand(len({c['id'] for c in cases})==len(cases),'duplicate case names')
    cases.sort(key=lambda c:(c['priority'],c['id']))
    book=dict(version='emergence.casebook/1',title='Emergence Investigator',entry=57600,horizon=14400,
              cohorts=cohorts,cases=cases)
    return dict(book=book,revision=digest(book))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('missions',type=Path,nargs='+')
    p.add_argument('--detector',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--audit',action='store_true')
    a=p.parse_args()
    obj=assemble([(r.name,r) for r in a.missions],a.detector)
    raw=(json.dumps(obj,indent=2,ensure_ascii=False)+'\n').encode()
    if a.audit or a.out.exists(): demand(a.out.read_bytes()==raw,'casebook changed')
    else:
        from baseline.engine import atomic
        atomic(a.out,raw)
    print(obj['revision'])

if __name__=='__main__': main()
