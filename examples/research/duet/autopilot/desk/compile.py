"""Generate a small, reviewed, replayable casebook. Requires the private CPU receipts."""
import csv, json, hashlib, argparse
from pathlib import Path
from collections import Counter
from prospect.build import ROOT,sha
from prospect.panel import inputs
from prospect.sim import require,encode
from coordinator.attention import evaluate

def load(p): return json.loads((ROOT/p).read_bytes())
def table(p):
    with (ROOT/p).open() as f: return list(csv.DictReader(f))

def proposal(operation,question,arms,change,stop,reps=4,scope='matched contexts'):
    return dict(operation=operation,question=question,arms=arms,change=change,stop=stop,
                groups=reps,scope=scope,upper_ticks_per_arm=14400)

def case(key,category,title,lead,context,history,observed,counter,verdict,competition,plan,sources,
         chart,relation=None):
    return dict(id=key,category=category,title=title,lead=lead,context=context,selection=history,
                observed=observed,counter=counter,verdict=verdict,rivals=competition,proposal=plan,
                sources=[dict(path=x,sha256=sha((ROOT/x).read_bytes())) for x in sources],
                chart=chart,related=relation)

def group(title,values,notes):
    return dict(label=title,values=list(values),note=notes)

def generate():
    surveys=[]
    for c in 'ABC':
        rows=inputs(ROOT/'samples'/c)
        r=load('samples/'+c+'/summary.json')
        a=evaluate(rows)
        surveys.append(dict(cohort=c,**r,attention={k:{g:[v['found'],v['n']] for g,v in x.items()}
                              for k,x in a.items() if isinstance(x,dict)}))
    require(sum(s['starts'] for s in surveys)==2560 and sum(s['survived'] for s in surveys)==31,'cohort changed')
    tr=load('trace/RESULTS.json')
    cards=[]
    idr=tr['id_controls']
    def birth_row(k,label,note):
        x=idr[k]
        return group(label,(x[n] for n in ('ordinary','cancel','reserve','extra')),note)
    matrix=[birth_row('short650','Short strand · 650','Canceling the birth while reserving its ID restores survival.'),
            birth_row('full650','Full strand · 650','An ID change on its own also eliminates survival in this background.'),
            birth_row('short546','Short strand · 546','A birth in the observed ancestry could be canceled with survival under ordinary numbering.')]
    require([i['values'] for i in matrix]==[[440,0,269,388],[439,0,0,0],[440,265,0,0]],'new birth data')
    cards.append(case('birth-650','Correction','Did this birth save the population?',
        'The answer depends on how the simulator assigns the next agent number.',
        'Historical origin 4082144908 · food 3720628385 · one shared history',
        'Guided investigation. The software ranked a transmitted copy. The investigator chose the specific births and the identifier check.',
        'At elapsed tick 650, child 172051 left no memory copies at the endpoint. Keeping the birth yielded 440 living agents. Canceling it and the parental transfers left zero.',
        'Cancellation also freed the child’s ID. Reserving it left 269 agents. A separate change to the numbering alone also mattered with the full strand.',
        'Withdraw the necessity claim. The ordinary cancellation effect is real in this particular history. The effect of losing the child alone remains unresolved.',
        ['Child or parent energy matters even when the immediate next ID is matched.',
         'The result moves with numerical allocation, including its effect on future keyed draws.'],
        proposal('birth_bundle','Does the survival contrast persist when the immediately following ID is matched?',
            ['Keep birth','Cancel birth and transfers','Cancel and reserve ID','Keep and skip an extra ID'],
            'A consistent effect in the reserved-ID arm, while the ID-only control stays stable, would strengthen the birth explanation.',
            'Stop on any receipt or pre-event mismatch. Label an ID-only survival change as unresolved.',4,'new food suffixes'),
        ['trace/RESULTS.json','trace/serials/observations.json.gz','trace/cancel/observations.json.gz'],
        dict(type='arms',measure='Agents alive at the endpoint',columns=['Keep birth','Cancel','Cancel + reserve ID','Keep + skip ID'],groups=matrix,
             hint='A reserved ID fixes the next allocation. Later interactions and IDs can still diverge.'),
        'delayed-link'))
    b=next(r for r in table('samples/B/origins.csv') if r['seed']=='2258686657')
    m=load('masks/B/report.json')['review'][b['seed']]
    probe=m['probes']['other']
    require((int(b['carriers']),int(b['living']),m['control'],m['known'],m['other'])==(21,512,309,231,0),'detector example drift')
    g=[group('Original field',[m['control'],int(b['restricted']),probe['removal'],probe['retention']],
        'Removing the selected response was fatal. Keeping access only there also failed.')]
    for j in probe['checks']:
        g.append(group('Field '+str(j['field']),[j[k] for k in ('intact','full','remove','keep')],
            'Isolated access sufficed in this field. This is the same founding population.'))
    cards.append(case('blind-spot','Detector miss','What did the detector overlook?',
        'Only 21 of 512 agents carried a recognized pattern. The population still survived.',
        'Origin 2258686657 · cohort B · three fields',
        'Rule-selected. Survival contradicted the one-third threshold. The controller split known and other responses, then ranked the affected signals.',
        'Hiding the older reading at known outputs left 231 agents. Hiding it at other outputs left zero. The selected response had oriented coefficients [1, −2, 1, −1, 1, 0].',
        'Keeping access only at that response failed in the original field and succeeded in both alternatives. These repeats share one origin.',
        'Keep the threshold as a hint. Preserve a route for unexpected responses and measure misses on unseen founders before revising the detector.',
        ['An unrecognized computation supports survival in multiple independent origins.',
         'The response needs a field-specific combination with other outputs.'],
        proposal('signature_bundle','Does the same response carry the effect outside this family?',
            ['Intact','Hide at every output','Hide at selected outputs','Keep only selected outputs'],
            'The same removal and isolated-access outcome across new founders would support generalization.',
            'Keep intact failures separate. Do not select only the successful fields.',6,'new matched founder histories'),
        ['samples/B/origins.csv','masks/B/report.json','masks/B/probes.csv'],
        dict(type='arms',measure='Agents alive at the endpoint',columns=['Intact','Hide all','Remove response','Keep only response'],groups=g,
            hint='Only access to the third reading changes in scoring. The memory itself stays intact.'),'delayed-link'))
    rows=table('release/B/responses.csv')
    pulse=[x for x in rows if x['origin']==x['field']=='2258911852']
    grid=[{k:int(x[k]) for k in ('duration','living','end')} for x in pulse]
    rep=[x for k in 'AB' for x in table('retry/'+k+'/fields.csv')]
    matched=[x for x in rep if x['control']=='matched']
    counts=Counter(x['order'] for x in matched)
    require((len(matched),len(rep),counts['reversal'],counts['short_only'])==(31,32,1,6),'repeat results changed')
    require([x['end'] for x in grid]==[0,435,0,0,0],'duration result changed')
    detail=[{k:(v if k in ('order','control') else int(v)) for k,v in x.items()} for x in rep if x['origin']=='2258911852']
    cards.append(case('longer-loss','Conditional','Can a longer disruption end better?',
        'Four reversals triggered follow-ups. Only one of 31 matched field comparisons repeated the reversal.',
        'Origin 2258911852 in focus · four selected origins across A and B',
        'The first recovery search exposed this possibility. A later rule selected a pair per origin and repeated the controls on eight new fields.',
        'In the original field, restoring the third reading at 256 ticks left 143 agents alive at restoration and none at the endpoint. At 320 ticks, 87 were alive at restoration and 435 at the endpoint.',
        'Of 32 follow-ups, one intact control failed. Of the 31 matched comparisons, six favored shorter exposure, 24 tied on survival and one favored longer exposure.',
        'Keep the exception and narrow its scope. It merits a search for the first differing event. It does not show that longer disruption is generally protective.',
        ['An encounter during the extra 64 ticks redirects the trajectory.',
         'A fragile outcome depends on food layout and the particular founder history.'],
        proposal('timing_bundle','Which event first separates the two trajectories?',
            ['Intact','Sustained substitution','Restore at 256','Restore at 320'],
            'A similar first divergence in independently chosen histories would support a shared mechanism.',
            'Keep failed intact or surviving sustained controls separate. Stop if pre-intervention traces disagree.',4,'matched contexts'),
        ['release/B/responses.csv','retry/A/fields.csv','retry/B/fields.csv'],
        dict(type='duration',grid=grid,rows=detail,measure='Agents at restoration and at the endpoint',
             hint='Each duration starts from a separate copy. These are final populations, not a population reviving after extinction.'),'blind-spot'))
    late=tr['cases']['sample_B']; v=late['latency']
    require(v['first_score'][0]-v['birth']==2513 and v['first_effect']['end_energy']==[20,28],'timing drift')
    cards.append(case('delayed-link','Mechanism','How long can an inherited change stay silent?',
        'A changed link first affected a decision 2,513 ticks after birth.',
        'Origin 2258686657 · one family · two surviving branches',
        'A program chose the altered copy by transmission. Follow-up tracing was guided. The comparison covered 365,578 decisions.',
        'The link changed at birth. The first different expressed connection appeared later in a descendant. Five ticks after that, its first different choice appeared.',
        'Restoring the parental copy left 455 agents versus 309 in the observed branch. Both survived. A changed trajectory is not proof of survival dependence.',
        'Separate the time of inheritance, expression, action and population consequence. A short observation window can hide the delay.',
        ['Some inherited changes have delayed expression in descendants.',
         'The observed delay depends on this particular chain of descent.'],
        proposal('inheritance_pair','Where does the first behavioral divergence occur in other families?',
            ['Observed copy','Sham re-expression','Restore parental copy'],
            'Repeated long delays would justify retaining longer lineage traces.',
            'Report no divergence by the horizon as censored. Do not treat it as proof of no effect.',4,'matched families'),
        ['trace/RESULTS.json','trace/latency_B/run.json'],
        dict(type='time',measure='Elapsed ticks after the shock',points=[
            [1022,'Inheritance','A link on one copy changes from −1 to −2. Both versions initially express a negative link.'],
            [3530,'Expression','A descendant expresses a different connection.'],
            [3535,'Action','One branch gathers and ends at energy 20. The restored branch rests and ends at 28.'],
            [14400,'Endpoint','309 versus 455 agents. Both branches survive.']],
            hint='The five-tick gap is real. Timeline labels are spaced for readability.'),'birth-650'))
    a,b=[load('panels/'+k+'/comparison.json') for k in 'AB']
    require(b['adaptive']['field_sensitive']==4 and b['full']['field_sensitive']==6,'comparison drift')
    cards.append(case('field-search','Coverage','What did the search pass over?',
        'The 32-pair search caught four of six field-sensitive cases in the second panel.',
        'Two selected panels · 16 origins and eight alternative fields per panel',
        'The controller committed its initial results before requesting the other 96 pairs. Only this finite panel defines the comparison.',
        'On B, two fixed visits per origin found three of the six cases. The adaptive search found four. Both found six of eight repeated losses.',
        'Adaptive search used 291,713 challenge ticks and fixed visits used 244,553. Under the same capped tick allowance they found the same counts, at lower cost for fixed visits.',
        'Keep a simple comparator. Explore new policies on reserved panels and measure actual work alongside the number of questions asked.',
        ['An adaptive visit provides more distinguishing evidence per unit of cost.',
         'Its advantage disappears when both methods face the same tick ceiling.'],
        proposal('field_pair','How many field changes can equal-cost searches recover?',
            ['Intact','Sustained substitution'],
            'A gain on unseen origins at equal cost and with the same controls would justify more adaptive visits.',
            'Lock each policy before unsealing full reference outcomes.',16,'origin and field pairs'),
        ['panels/A/comparison.json','panels/B/comparison.json','routing/B.json'],
        dict(type='budget',measure='Coverage and actual work',panels=[a,b],
            hint='Rows count origins. The same origin may contribute to more than one finding.'),'blind-spot'))
    return dict(version='emergence.casebook/1',title='Emergence Investigator',
            horizon=14400,entry=57600,cohorts=surveys,cases=cards)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit',action='store_true')
    a=parser.parse_args()
    book=generate()
    envelope=dict(revision=sha(encode(book)),book=book)
    path=ROOT/'desk/example.json'
    b=(json.dumps(envelope,indent=2,ensure_ascii=False)+'\n').encode()
    if a.audit: require(path.read_bytes()==b,'casebook changed')
    else: path.write_bytes(b)
    print(len(book['cases']),envelope['revision'])

if __name__=='__main__': main()
