"""Generate testable, scoped causal descriptions. Never infer a route from a trace alone."""
from .policy import ROUTES
from . import relay

# Axes are child present, A pays, B pays. The next identifier is aligned.
CUBE = {(1,1,1):'sham', (0,1,1):'escrow', (0,0,0):'reserve', (1,0,0):'refund',
        (1,0,1):'refund_a', (1,1,0):'refund_b', (0,1,0):'pay_a', (0,0,1):'pay_b'}
LABELS = ('child presence','A paying','B paying')
PATHS = dict(no_mating='excluding the newborn from mating',rest='making the newborn rest',
             no_mating_a='excluding parent A from mating',no_mating_b='excluding parent B from mating')


def edges(ends):
    """The twelve same-background pairs. Orient each from absent to present."""
    result = []
    for axis,label in enumerate(LABELS):
        for state,op in CUBE.items():
            if state[axis]:
                continue
            other = CUBE[state[:axis]+(1,)+state[axis+1:]]
            before, after = ends[op], ends[other]
            result.append(dict(factor=label, off=op, on=other, end_off=before, end_on=after,
                               effect=int(bool(after))-int(bool(before))))
    return result


def reasoning(e):
    fixed = edges(e)
    effects = {k:[v['effect'] for v in fixed if v['factor']==k] for k in LABELS}
    child, a, b = [any(effects[k]) for k in LABELS]
    if not e['extra'] or bool(e['cancel']) != bool(e['reserve']):
        title = 'Numbering sensitive'
        line = 'The immediate ID policy changes the survival verdict in this history.'
    elif not e['escrow'] and e['refund']:
        title = 'Child presence'
        line = 'Survival followed the child with both parents charged and also with neither charged.'
    elif e['escrow'] and not e['refund']:
        title = 'Parent payments'
        line = 'Both parents paying preserved survival with or without the child. Waiving both payments led to extinction in both cases.'
    elif e['escrow'] and e['refund']:
        title = 'Alternative routes'
        line = 'Keeping the child with both fees waived preserved survival. So did charging both parents without a child. Removing the child and both charges led to extinction.'
    else:
        title = 'Joint dependence'
        line = 'With both fees held fixed, the child mattered. With the child present, removing both fees also caused extinction.'
    if title!='Numbering sensitive':
        line += ' Single-parent payments are separate tests.'
    return title,line,fixed,effects


def trace_rows(event, raw, changes):
    t = event['tick']
    text = [dict(tick=t,text=f"Birth {event['uid']} at site {event['site']}. The parents paid 15 each. Their balances fell from {event['energy_a']} and {event['energy_b']} to {event['energy_a']-15} and {event['energy_b']-15}.")]
    for role, name in (('child','Newborn'),('a','Parent A'),('b','Parent B')):
        fate = raw['sham']['family'][role]
        m = fate['first_mating']
        if m:
            text.append(dict(tick=m['tick'],text=f"{name} first reproduced after the intervention with {m['mate']}, producing {m['child']} in the unedited replay."))
        if fate['death_tick']:
            text.append(dict(tick=fate['death_tick'],text=f"{name} died in the unedited replay."))
    # Select a child-only or fee-only edit when there is one. Preserve both when informative.
    for role,desc in (('escrow','Removing the child while charging both parents'),
                      ('refund','Refunding both parents while keeping the child'),
                      ('reserve','Canceling with the next ID held fixed')):
        if role not in raw or int(raw[role]['branch']['rows'][-1]['active']):
            continue
        diff = changes.get(role,{})
        options = [(v['tick'],k,v) for k,v in diff.items()
                   if k in ('first_action','first_life','first_reproduction','first_state') and v]
        if options:
            when,k,v = min(options)
            word = dict(first_action='action',first_life='survival',first_reproduction='reproduction',
                        first_state='state')[k]
            if k=='first_reproduction' and v['sham']['mate']==v['arm']['mate']:
                word='offspring identifier'
            text.append(dict(tick=when,text=f"{desc} first showed a difference in a tracked bystander's {word} at agent {v['uid']}."))
        first = next((f['tick'] for f in raw[role]['frames'][t:] if not f['living']),None)
        if first:
            text.append(dict(tick=first,text=f'{desc} left no living agents by this tick.'))
        if role!='reserve':
            break
    return sorted(text,key=lambda x:x['tick'])


def explain(case, raw, changes):
    e, event = case['ends'],case['event']
    timeline = trace_rows(event,raw,changes)
    n = event['pedigree']
    c = event['copies']
    facts = [f"The unedited replay ended with {e['sham']} agents. The newborn had {n} living descendants at the endpoint and transmitted {c} tracked memory copies to that population."]
    warnings = []
    if not case['hit']:
        return dict(classification='No endpoint flip',headline='All four screens retained a living population.',
                    evidence=facts, limits=['Population size and the path to survival may still have changed. No deeper intervention was triggered.'],
                    next='Would the population respond differently to another food sequence?',
                    timeline=timeline,contrasts=[],divergences=changes)
    title,headline,cube,effects = reasoning(e)
    facts.append(f"With the same next ID, the intact population ended at {e['sham']}. Removing only the child left {e['escrow']}. Waiving both charges while keeping the child left {e['refund']}. Removing both child and charges left {e['reserve']}.")
    if title=='Numbering sensitive':
        facts.append(f"Canceling with immediate ID reuse left {e['cancel']}. Reserving the number left {e['reserve']}. Keeping the child but skipping one number left {e['extra']}.")
        warnings.append('A change in numbering can switch survival. Ordinary cancellation cannot isolate this child.')
    for factor,vector in effects.items():
        wins,loss = vector.count(1),vector.count(-1)
        if wins or loss:
            facts.append(f"Across four matched backgrounds, switching on {factor} changed extinction to survival in {wins} and survival to extinction in {loss}.")
    for parent in ('a','b'):
        if not e['refund_'+parent]:
            facts.append(f"Refunding only parent {parent.upper()} while keeping the newborn was sufficient to change survival to extinction.")
    single_losses = []
    for key in ROUTES:
        if e[key]:
            continue
        exact = next((p for p in e if p.startswith(key+'_at_')),None)
        action = PATHS[key]
        facts.append(f"In the intact history, {action} from the next tick led to extinction.")
        if exact:
            when = int(exact.split('_')[-1])
            timeline.append(dict(tick=when,text=f"The replay tested {action} for just this tick. It ended with {e[exact]} agents."))
            if not e[exact]:
                single_losses.append(exact)
                facts.append(f"At tick {when:,}, {action} for a single tick also led to extinction.")
            else:
                facts.append(f"Limiting that intervention to tick {when:,} left {e[exact]} agents. The single test did not reproduce the loss.")
    relays = case['relays']
    explanations, milestones = relay.evidence(relays,e)
    facts.extend(explanations)
    timeline.extend(milestones)
    future = case['repeats']
    if relays['repeat']:
        op = relays['repeat'][-1]
        base = op.split('_bar_')[0].split('_sense_')[0]
        ready = [r for r in future if r['ends']['sham'] and not r['ends'][base]]
        restores = sum(bool(r['ends'][op]) for r in ready)
        if ready:
            facts.append(f"The additional intervention on {base} restored survival in {restores} of {len(ready)} new fields with a surviving intact branch and a failed {base} control.")
        else:
            facts.append(f"No new field kept the intact branch alive while the {base} control failed. The rescue could not be assessed again.")
        if '_bar_' in op:
            warnings.append('Only the targeted exclusion and its base were repeated in new fields. Timing specificity was tested in the original field alone.')
    if relays['matings']:
        warnings.append('Excluding a parent from mating can change the partner choices of other agents. Retesting the tick in another food sequence need not suppress the same pair.')
    if relays['sensors']:
        warnings.append('Each swapped reading lasts for the birth update only. The physical balance can affect later readings and eligibility to reproduce.')
    matched = sum(r['match'] for r in future)
    survived = [r for r in future if r['ends']['sham']]
    flips = sum(not r['ends']['reserve'] for r in survived)
    facts.append(f"Of {len(future)} alternate food sequences, {len(survived)} kept an intact population alive. Of those, {flips} ended in extinction after cancellation with ID reserved. {matched} repeated the complete six-control survival pattern.")
    for p in case['probes']:
        baseline = 'escrow' if p.startswith('pay_') else 'sham'
        contexts = [r['ends'] for r in survived if bool(r['ends'][baseline])==bool(e[baseline])]
        count = sum(bool(v[p])==bool(e[p]) for v in contexts)
        key = p.split('_at_')[0]
        label = PATHS.get(key,{'pay_a':'only A paying without the child','pay_b':'only B paying without the child',
                      'refund_a':'refunding only A','refund_b':'refunding only B'}.get(key,key))
        if '_at_' in p:
            label += ' at tick '+p.split('_at_')[1]
        if contexts:
            facts.append(f"The contrast for {label} repeated in {count} of {len(contexts)} further fields with the same baseline status and a surviving sham.")
        else:
            facts.append(f"No further field had both a surviving sham and the required baseline status to assess {label}.")
    if not matched:
        warnings.append('None of the four future fields repeated all six survival statuses.')
    if single_losses:
        warnings.append('A one-tick intervention can change other pairings, later identities and the remaining history. Reusing the tick in a new field does not require the same later mating.')
    warnings.append('The two payment controls move energy into or out of the system. They isolate a modeled intervention, including its effect on memory and subsequent interactions.')
    warnings.append('The next identifier is matched only at the target. Bystander differences over 96 ticks are observations. All fields share one founding history.')
    if title=='Numbering sensitive':
        question='Can the comparison be repeated with future random draws attached to matched lineages instead of numerical IDs?'
    elif single_losses:
        question='Does restoring that exact interaction rescue the disrupted branch without changing later ID allocation?'
    elif relays['matings']:
        question='Does replaying the alternative mating without changing other pairings also switch survival?'
    elif not e['escrow']:
        question='Can a replacement that occupies the same site but has a different action history restore survival?'
    else:
        question='Which later decisions respond to the physical change in parental balances?'
    return dict(classification=title,headline=headline,evidence=facts,limits=warnings,
                timeline=sorted(timeline,key=lambda x:x['tick']),next=question,
                contrasts=cube,divergences=changes)
