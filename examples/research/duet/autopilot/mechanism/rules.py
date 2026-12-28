"""A small decision tree over structural signatures, isolated contributions and replication."""
from fractions import Fraction
KNOWN={(1,0,-1,1,0,0,0),(1,1,-2,1,0,0,0),(1,-1,0,1,0,0,0)}
ZERO=[0]*7
def select(rows,n=8):
    eligible=[r for r in rows if r['end'] and not r['restricted']]
    return [r['seed'] for r in sorted(eligible,key=lambda x:(bool(x['forecast']),Fraction(x['carriers'],x['living']),x['seed']))[:n]]
def control(seed):
    return {op:(seed,op,ZERO) for op in ('intact','full','all')}
def groups(seed):
    return {op:(seed,op,ZERO) for op in ('known','other','fourth')}
def candidates(obs):
    chosen={}
    for group in ('known','other'):
        if obs[group]['end']: continue
        profiles=[r for r in obs['intact']['interactions'] if (tuple(r[:-1]) in KNOWN)==(group=='known')]
        if profiles: chosen[group]=min(profiles,key=lambda r:(-r[-1],r[:-1]))[:-1]
    return chosen
def split(seed,obs):
    return {op+'_'+g:(seed,op,sig) for g,sig in candidates(obs).items() for op in ('remove','keep')}
def qualify(obs):
    return {g:sig for g,sig in candidates(obs).items() if not obs['remove_'+g]['end'] or obs['keep_'+g]['end']}
def repeat(obs,fields):
    tests={}
    targets=qualify(obs)
    if not targets: return tests
    for i,field in enumerate(fields):
        group=list(targets)[i%len(targets)]
        for op in ('intact','full','remove','keep'):
            tests[f'check_{i}_{op}']=(field,op,targets[group] if op in ('remove','keep') else ZERO)
    return tests
def report(seed,obs,fields):
    chosen=candidates(obs)
    probes={}
    questions=[]
    for group,sig in chosen.items():
        drop,keep=obs['remove_'+group],obs['keep_'+group]
        probes[group]=dict(signature=sig,removal=drop['end'],retention=keep['end'],checks=[])
        if not drop['altered'] or not keep['altered']: questions.append('One selective test changed no scores. Check whether a complementary path was present.')
        if group=='other': questions.append('The recognized classes missed a sensitive output. Which history does this signature use?')
    targets=qualify(obs)
    if targets:
        for i,field in enumerate(fields):
            group=list(targets)[i%len(targets)]
            entry={o:obs[f'check_{i}_{o}']['end'] for o in ('intact','full','remove','keep')}
            entry.update(field=field,pair_supported=bool(entry['intact'] and not entry['full'] and not entry['remove'] and entry['keep']))
            probes[group]['checks'].append(entry)
            if not entry['intact']:
                questions.append('The intact field failed. This field cannot test a survival loss.')
            elif entry['full']:
                questions.append('The full restriction survived. Does this branch use another cue?')
            elif bool(entry['remove'])!=bool(probes[group]['removal']) or bool(entry['keep'])!=bool(probes[group]['retention']):
                questions.append('Dependence changed across fields. Which state or encounter explains the difference?')
    if not chosen: questions.append('No lethal group with an exposed signature. Check redundant routes or unseen effects.')
    if not obs['fourth']['end']: questions.append('The neighboring lag control also failed. How specific is this effect?')
    if len(chosen)>1: questions.append('Both complementary groups were sensitive. Separate interaction from general perturbation sensitivity.')
    if not questions: questions.append('Which inherited change established the candidate response?')
    return dict(seed=seed,control=obs['intact']['end'],known=obs['known']['end'],other=obs['other']['end'],
                fourth=obs['fourth']['end'],probes=probes,questions=sorted(set(questions)))
