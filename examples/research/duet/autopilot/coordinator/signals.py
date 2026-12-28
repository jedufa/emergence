"""One case per independent origin. Keep the contrary results and the missing assays."""
from prospect.policy import blind

def review(rows,data):
    cards={}
    def flag(origin,priority,k,title,observation,question):
        item=cards.setdefault(str(origin),dict(origin=int(origin),priority=priority,findings=[]))
        item['priority']=min(item['priority'],priority)
        item['findings'].append(dict(priority=priority,study=k,title=title,evidence=observation,question=question))
    for x in rows:
        s=x['seed']
        if not x['living']: continue
        if x['restricted']:
            flag(s,0,'survey','Survival despite sustained substitution',
                 dict(intact=x['end'],substitution=x['restricted'],altered=x['changed']),
                 'Did the substitution change scoring, and does this survive a matched field?')
        if bool(x['end'])!=bool(x['forecast']) or bool(x['end'])!=bool(x['behavioral']):
            flag(s,1 if x['end'] else 3,'survey','A survival forecast was wrong',
                 {k:x[k] for k in ('carriers','living','forecast','behavioral','end','restricted')},
                 'Does the error repeat, or does the food field change the result?')
    for s,x in data.get('fields',{}).get('decisions',{}).items():
        if x['benefit'] or x['replicated_error'] or x['field_sensitive']:
            flag(s,0 if x['benefit'] else 2,'fields','Matched fields changed the interpretation',
                 x,'Check repeated disagreements and shared controls before pooling fields.')
    for s,x in data.get('masks',{}).get('review',{}).items():
        if 'other' in x['probes'] or not x['fourth'] or not x['probes']:
            flag(s,1 if 'other' in x['probes'] else 2,'masks','The mechanism needs a specificity check',
                 {k:x[k] for k in ('known','other','fourth','probes')},' '.join(dict.fromkeys(x['questions'])))
    for s,x in data.get('timing',{}).get('review',{}).items():
        if x['timing_changed'] or x['longer_rescues'] or x['fourth_failed']:
            flag(s,2,'timing','A simple duration account is incomplete',
                 {k:v for k,v in x.items() if k!='questions'},' '.join(x['questions']))
    for s,x in data.get('repeat',{}).get('per_origin',{}).items():
        matched=x['by_control']['matched']
        flag(s,1 if matched['reversal'] else 2,'repeat','A shorter failure preceded a longer survival',
             dict(matched=matched,total=x['all']['n']),
             'Did the ordering repeat across fields, and where did controls or ordering fail?')
    for s,x in data.get('births',{}).get('review',{}).items():
        for k,r in x['results'].items():
            v=r['original']
            if v['any_change']:
                flag(s,0 if v['allocation_sensitive'] or v['extra_change'] else 1,'births',v['interpretation'],
                     dict(group=k,target=x['selected'][k],outcomes=x['ends'][k],repeats=r,
                          suffix_ends=x.get('suffix_ends',{}) if x.get('suffix_target')==k else {}),
                     'What remains after matching the next identifier and changing the later field?')
    comparisons={}
    if 'reference' in data:
        ref=data['reference']
        comparisons['coverage']={k:ref[k] for k in ('adaptive','fixed','full')}
    if 'recovery' in data:
        rec=data['recovery']
        comparisons['recovery']=dict(rule=rec['selected_rule'],
            original=rec['original']['evaluation'][rec['selected_rule']],
            additional=rec['additional']['evaluation'][rec['selected_rule']])
    for c in cards.values(): c['findings'].sort(key=lambda x:x['priority'])
    candidates=sorted(cards.values(),key=lambda x:(x['priority'],-len(x['findings']),x['origin']))
    negative=sorted((r for r in rows if r['living'] and str(r['seed']) not in cards),key=blind)
    return dict(comparisons=comparisons,decision_first=[c['origin'] for c in candidates[:3]],cases=candidates,
                coverage=[{k:x[k] for k in ('seed','living','forecast','behavioral','end','restricted')}
                          for x in negative[:2]],
                scope='One case per founding population. A missing comparison is unobserved.')
