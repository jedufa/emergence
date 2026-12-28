"""Render a frozen causal report to a standalone, offline notebook."""
from __future__ import annotations

import argparse
import base64
import hashlib
from html import escape
from itertools import zip_longest
import json
from pathlib import Path
import re
from .theme import CSS
from .ui import JS

HORIZON = 14_400
PRIMARY = ('sham', 'reserve', 'cancel', 'extra')
FACTORIAL = ('sham', 'refund', 'escrow', 'reserve')
MATCH = PRIMARY + ('escrow', 'refund')
LABELS = {
    'sham': 'Keep birth',
    'reserve': 'Remove, reserve ID',
    'cancel': 'Remove, reuse ID',
    'extra': 'Keep, skip next ID',
    'escrow': 'Remove, both pay',
    'refund': 'Keep, refund both',
    'pay_a': 'Remove, only A pays',
    'pay_b': 'Remove, only B pays',
    'refund_a': 'Keep, refund A',
    'refund_b': 'Keep, refund B',
    'no_mating': 'Newborn cannot mate',
    'no_mating_a': 'Parent A cannot mate',
    'no_mating_b': 'Parent B cannot mate',
    'rest': 'Newborn must rest',
}
COMPARATOR = {
    'pay_a': 'escrow', 'pay_b': 'escrow',
    'refund_a': 'sham', 'refund_b': 'sham',
    'no_mating': 'sham', 'no_mating_a': 'sham', 'no_mating_b': 'sham', 'rest': 'sham',
}


def esc(value):
    return escape(str(value), quote=True)


def num(value):
    return f'{value:,}' if type(value) is int else '—'


def require(valid, message):
    if not valid:
        raise ValueError(message)


def relay(key):
    """Return the branch name and intervention, distinct from intact one-tick probes."""
    m=re.fullmatch(r'(.+)_sense_([ab])',key)
    if m:
        return m[1],f'Swap {m[2].upper()}’s reading at birth'
    m=re.fullmatch(r'(.+)_bar_([ab])_at_([0-9]+)',key)
    if m:
        return m[1],f'Bar {m[2].upper()} from mating at t+{int(m[3]):,} only'
    return None


def label(key):
    probe=relay(key)
    if probe:
        branch,action=probe
        return f'{esc(LABELS.get(branch,branch))} · {esc(action)}'
    base, _, tick = key.partition('_at_')
    if tick.isdigit() and base in LABELS:
        return esc(f'{LABELS[base]} · tick {int(tick):,} only')
    return esc(LABELS.get(key, key.replace('_', ' ')))


def ordered(keys):
    return [k for k in LABELS if k in keys] + sorted(set(keys).difference(LABELS))


def art_id(i):
    return f'case-{i+1}'


def summary(report):
    s = report['summary']
    fields = [('Fresh starts' if not report['historical'] else 'Founding starts', 'starts'),
              ('Challenge entrants', 'entrants'), ('Intact survivors', 'survivors'),
              ('Traced origins', 'origins'), ('Births logged', 'logged'),
              ('Eligible births', 'eligible'), ('Births screened', 'screened'),
              ('Survival contrasts', 'hits'), ('Follow-up branches', 'followups'),
              ('Recorded world ticks', 'ticks'), ('Recorded agent decisions', 'decisions')]
    cards = ''.join(f'<div><dt>{esc(k)}</dt><dd>{num(s.get(v))}</dd></div>' for k, v in fields)
    counts = ''.join(f'<span><strong>{num(s.get(k))}</strong> {name}</span>' for k,name in
                     [('starts','starts'),('origins','traced origins'),('screened','births screened'),('hits','contrasts')])
    phase = ('These histories are regression examples. Replaying a known world adds no independent history.'
             if report['historical'] else
             'These histories come from the fresh survey. Screened events form a selected subset.')
    losses = s['starts'] - s['entrants']
    return f'''<details id="overview"><summary><span class="sr">Study scope</span>{counts}</summary>
        <dl class="metrics">{cards}</dl>
        <p>{phase} Of the {num(s["starts"])} starting populations, {num(losses)} died before the challenge.
        A new field or intervention branches from an existing origin. Counts of distinct origins come from founding populations. Counts of contrasts refer to the events chosen for testing.</p>
        <p>Every endpoint counts agents alive after {num(HORIZON)} challenge ticks. Zero means extinction.
        Early deaths remain in the denominator of starts. A missing measurement appears as a dash.</p></details>'''


def marker(c):
    if c['stable']:
        return '<span class="marker strong">Both removals led to extinction</span>'
    if c['hit']:
        return '<span class="marker hit">Survival changed</span>'
    return '<span class="marker">No survival change</span>'


def provenance(report):
    cls = 'archive' if report['historical'] else 'fresh'
    return f'<span class="badge {cls}">{esc(report["label"])}</span>'


def case_link(c, i):
    e = c['event']
    kind = 'stable' if c['stable'] else 'other' if c['hit'] else 'null'
    key = esc(f"{c['seed']} {e['uid']} {e['a']} {e['b']} {e['tick']} {c['group']} "
              f"{c['classification']} {c['headline']} {c['next']}").lower()
    return f'''<a href="#{art_id(i)}" class="case-link" data-index="{i}" data-kind="{kind}" data-search="{key}">
       <span class="serial">{i+1:02d} / {esc(c["seed"])}</span>
       <strong>Newborn {esc(e["uid"])} · t+{num(e["tick"])}</strong>
       {marker(c)}<span class="serial" style="margin-top:7px">{esc(str(c["group"]).replace("_"," "))}</span>
       </a>'''


def sidebar(cases):
    links = ''.join(case_link(c,i) for i,c in enumerate(cases))
    return f'''<aside id="rail" aria-label="Screened births">
      <div class="caption"><h2>Casebook</h2><span class="count" id="count" aria-live="polite">{len(cases)} cases</span></div>
      <div class="actions js controls">
        <label class="sr" for="find">Search newborn, origin, parent, tick or text</label>
        <input id="find" type="search" placeholder="Origin, newborn or parent" autocomplete="off">
        <label class="sr" for="kind">Filter observed contrasts</label>
        <select id="kind"><option value="all">All screened births</option><option value="hit">Survival changed</option>
          <option value="stable">Both removals led to extinction</option><option value="other">Other contrasts</option>
          <option value="null">No survival change</option></select>
        <button class="btn" id="clear" hidden>Clear filters</button>
      </div>
      <div id="items">{links}</div>
      <small>Each case is one tested birth. An origin can appear more than once.
      Use the arrow buttons to read through the selected cases.</small>
      </aside>'''


def bullets(lines, fallback):
    if not lines:
        return f'<p>{esc(fallback)}</p>'
    return '<ul class="list">'+''.join(f'<li>{esc(x)}</li>' for x in lines)+'</ul>'


def survival(x):
    return 'Extinct' if x == 0 else 'Survived'


def change(n, other):
    if n is None or other is None:
        return '—'
    if bool(n)==bool(other):
        return 'Unchanged'
    return 'Gained survival' if n else 'Lost survival'


def cell(ends,key,caption=None):
    if key not in ends:
        return '<td><div class="cell">—<small>Untested</small></div></td>'
    n = ends[key]
    return (f'<td class="{"alive" if n else "dead"}"><div class="cell">'
            f'<strong>{num(n)}</strong><span>{survival(n)}</span><small>{esc(caption or key)}</small></div></td>')


def factorial(ends):
    if not any(k in ends for k in ('escrow','refund')):
        return ''
    comparisons=[]
    for a,b,name in [('sham','escrow','Remove the child while charging both parents'),
                     ('sham','refund','Refund both parents while keeping the child'),
                     ('escrow','reserve','Refund both after removing the child'),
                     ('refund','reserve','Remove the child after refunding both')]:
        if a in ends and b in ends and bool(ends[a]) != bool(ends[b]):
            comparisons.append(f'{name}. The endpoint changes from {num(ends[a])} to {num(ends[b])}.')
    notes=bullets(comparisons,'No measured one-step contrast in this grid changed binary survival.')
    return f'''<section class="box">
      <div class="eyebrow">Primary comparison</div><h2>Child present or parents charged?</h2>
      <p>Compare across a row to change the payment rule. Compare down a column to change the child’s presence.</p>
      <table class="matrix">
       <caption class="sr">Agents alive at the endpoint with and without the child, crossed with parent payment</caption>
       <thead><tr><th scope="col">Child</th><th scope="col">Both pay</th><th scope="col">Neither pays</th></tr></thead>
       <tbody><tr><th scope="row">Kept</th>{cell(ends,'sham')}{cell(ends,'refund')}</tr>
       <tr><th scope="row">Removed</th>{cell(ends,'escrow')}{cell(ends,'reserve')}</tr></tbody>
      </table>
      <small class="hint">With escrow, the charge leaves the parents and no child receives it.
      With a refund, the child stays and both payments are returned. The interventions can change total energy.</small>
      <div class="controls-block"><h3>Which step changed survival?</h3>{notes}</div>
      </section>'''


def controls(ends):
    scale = max([512,*(ends[k] for k in PRIMARY if k in ends)])
    bars=[]
    for key in PRIMARY:
        if key in ends:
            n=ends[key]
            width = f'{100*n/scale:.3f}%' if n else '3px'
            cls = 'alive' if n else 'dead'
            track=f'<i class="{cls}" style="width:{width}"></i>'
        else:
            n,cls,track=None,'',''
        bars.append(f'''<div class="armbar"><span>{label(key)}</span><div class="track" aria-hidden="true">{track}</div>
            <b class="{cls}">{num(n)}</b></div>''')
    # Compare both treatments against the same observed birth. Use the actual pair,
    # even when a numerical intervention changes the ending size alone.
    signal=''
    if all(key in ends for key in PRIMARY):
        same_cancel=bool(ends['cancel'])==bool(ends['reserve'])
        same_keep=bool(ends['sham'])==bool(ends['extra'])
        if not same_cancel:
            signal='Survival switches between reusing and reserving the canceled child’s number.'
        if not same_keep:
            signal+=(' ' if signal else '')+'Keeping the birth but changing the next ID switches survival.'
        if same_cancel and same_keep:
            signal=('Both removals change survival. Neither tested numbering contrast does.'
                    if bool(ends['sham'])!=bool(ends['reserve']) else
                    'All four arms agree on survival in this history.')
    return f'''<section class="box"><div class="eyebrow">Identifier controls</div><h2>Does numbering change the result?</h2><p>{esc(signal)}</p>
       <div style="margin-top:16px">{"".join(bars)}</div>
       <small class="hint">Agents alive at the endpoint, on a scale from 0 to {num(scale)}. Both removals cancel
       the parent payments. Reserving the unused number matches the next ID to the intact birth.
       Later choices and random draws can still diverge.</small>
       <details class="disclosure"><summary>Read the four controls</summary>
       <p>Keep birth is the sham. Removing and reusing the ID is ordinary cancellation. Removing and reserving
       the ID cancels the birth but consumes its number. Keeping the birth and skipping the next ID
       tests whether changing allocation alone can alter survival.</p></details></section>'''


def sensor(c,pair):
    p=pair['parent']
    role=p.upper()
    paid,free=pair['paid'],pair['free']
    swap_paid,swap_free=(f'{base}_sense_{p}' for base in (paid,free))
    ends=c['ends']
    panel=f'''<section class="box relay">
      <div class="eyebrow">At birth · Parent {role} · ID {esc(c["event"][p])}</div>
      <h2>Does the reading or the fee matter?</h2>
      <p>Across a row, only {role}’s reading at birth changes. Down a column, the actual fee changes while the reading stays fixed.</p>
      <table class="matrix">
       <caption class="sr">Final population by actual charge and reading for parent {role}</caption>
       <thead><tr><th scope="col">Actual fee</th><th scope="col">Reads paid</th><th scope="col">Reads no fee</th></tr></thead>
       <tbody><tr><th scope="row">{role} pays<small>{label(paid)}</small></th>
        {cell(ends,paid,'Original')}{cell(ends,swap_paid,'Swapped')}</tr>
       <tr><th scope="row">No fee for {role}<small>{label(free)}</small></th>
        {cell(ends,swap_free,'Swapped')}{cell(ends,free,'Original')}</tr></tbody>
      </table>
      <small class="hint">Each swapped reading comes from the opposite fee condition. Counts show agents alive at the endpoint.</small>
     </section>'''
    return panel,{swap_paid,swap_free}


def timing(c,event):
    p=event['parent']
    role=p.upper()
    base=event['base']
    tick,control=event['tick'],event['control']
    target,adjacent=(f'{base}_bar_{p}_at_{t}' for t in (tick,control))
    ends=c['ends']
    rows=[]
    for key,name,when in [(base,'Original branch','No exclusion'),
                          (target,'Mating tick',f't+{num(tick)}'),
                          (adjacent,'Adjacent control',f't+{num(control)}')]:
        n=ends.get(key)
        outcome='Baseline' if key==base else change(n,ends.get(base))
        css='dead' if n==0 else 'alive' if n else ''
        rows.append(f'''<tr><th scope="row">{name}<small>{when}</small></th>
          <td class="{css}"><strong>{num(n)}</strong></td><td>{outcome}</td></tr>''')
    panel=f'''<section class="box relay">
      <div class="eyebrow">Later mating · Parent {role} · ID {esc(c["event"][p])}</div>
      <h2>Does the exact mating tick matter?</h2>
      <p>On the <strong>{label(base)}</strong> branch, {role} mated with {esc(event["mate"])} at t+{num(tick)}.
      Their child was {esc(event["child"])}.</p>
      <table class="timing">
       <caption class="sr">One-tick mating exclusion for parent {role} compared with {label(base)}</caption>
       <thead><tr><th scope="col">Exclude {role}</th><th scope="col">Alive</th><th scope="col">Survival</th></tr></thead>
       <tbody>{"".join(rows)}</tbody>
      </table>
      <small class="hint">Each test bars {role} from mating for one tick. Both comparisons use this branch’s original outcome.</small>
     </section>'''
    return panel,{target,adjacent}


def followups(c):
    plan=c.get('relays') or {}
    panels=[]
    unshown={key for key in c['ends'] if relay(key)}
    for pair,event in zip_longest(plan.get('sensors') or [],plan.get('matings') or []):
        for item,build in ((pair,sensor),(event,timing)):
            if item:
                require(item['parent'] in ('a','b'),'unknown parent role')
                panel,keys=build(c,item)
                panels.append(panel)
                unshown.difference_update(keys)
    if unshown:
        rows=''.join(f'<li>{label(k)} · {num(c["ends"][k])} alive</li>' for k in sorted(unshown))
        panels.append(f'<section class="box"><h2>Other targeted tests</h2><ul class="list">{rows}</ul></section>')
    return '<div class="relays">'+''.join(panels)+'</div>' if panels else ''


def secondary(ends):
    probes=[k for k in ordered(ends) if k not in MATCH and not relay(k)]
    if not probes:
        return ''
    rows=[]
    for key in probes:
        ref=COMPARATOR.get(key.partition('_at_')[0])
        diff=change(ends[key],ends.get(ref))
        css='problem' if diff=='Lost survival' else ('emphasize' if diff=='Gained survival' else '')
        rows.append(f'''<tr class="{css}"><th scope="row">{label(key)}</th>
            <td>{num(ends[key])}</td><td>{label(ref) if ref else '—'}</td>
            <td>{num(ends.get(ref))}</td><td>{diff}</td></tr>''')
    diagnostic=[]
    for op in probes:
        if '_at_' in op and ends.get('sham',0)>0:
            end=ends[op]
            text=('The population survived.' if end else 'The population went extinct in this branch.')
            diagnostic.append(f'<p><strong>{label(op)}.</strong> {text}</p>')
    detail=('<div class="slim">'+''.join(diagnostic)+'</div>') if diagnostic else ''
    return f'''<section class="box"><div class="eyebrow">Additional interventions</div><h2>Which part of the change matters?</h2>{detail}
        <div class="scroll" tabindex="0" role="region" aria-label="Outcomes of extra probes">
         <table><thead><tr><th scope="col">Intervention</th><th scope="col">Alive</th>
          <th scope="col">Compared with</th><th scope="col">Alive</th><th scope="col">Survival</th>
         </tr></thead><tbody>{"".join(rows)}</tbody></table>
        </div>
        <small class="hint">Survival compares zero versus any agents alive. Single-parent payments without a child are compared to escrow.
        Refunding one parent while keeping the child is compared to the ordinary birth.
        A change in count alone leaves the survival category unchanged. Sustained mating restrictions start on the tick after birth. A labeled one-tick probe applies only at that tick. A and B label the two parents.</small>
        </section>'''


def repeat_table(c):
    records=c.get('repeats') or []
    if not records:
        return '<section class="box"><h2>Other food fields</h2><p>No other food fields were tested for this event. Its behavior elsewhere is unknown.</p></section>'
    keys=ordered(set().union(*(row['ends'].keys() for row in records)))
    targeted=[k for k in keys if relay(k)]
    heads=[k for k in keys if k not in targeted]
    matches=sum(row['match'] for row in records)
    failed=sum(row['ends'].get('sham')==0 for row in records)
    headers=''.join(f'<th scope="col" title="{label(k)}">{esc(k)}</th>' for k in heads)
    if targeted:
        headers+='<th scope="col" class="paired">Same field · original → test</th>'
    body=[]
    for row in records:
        ends=row['ends']
        alive=ends.get('sham')
        mark='failed' if alive==0 else 'match' if row['match'] else 'different'
        flag='Sham extinct' if alive==0 else 'Matches' if row['match'] else 'Differs'
        cells=''.join(f'<td class="{"zero" if ends.get(k)==0 else ""}">{num(ends.get(k))}</td>' for k in heads)
        if targeted:
            pairs=[]
            for k in targeted:
                if k in ends:
                    base=relay(k)[0]
                    pairs.append(f'<div>{label(k)} <b>{num(ends.get(base))} → {num(ends[k])}</b></div>')
            cells+='<td class="paired">'+(''.join(pairs) or '—')+'</td>'
        body.append(f'''<tr data-field="{mark}" class="{"problem" if mark=="failed" else "emphasize" if mark=="match" else ""}">
            <th scope="row">{esc(row["field"])}</th><td>{flag}</td>{cells}</tr>''')
    return f'''<section class="box repeats">
       <div class="eyebrow">Shared history · different food after the event</div>
       <h2>{matches} of {len(records)} repeated the six survival outcomes</h2>
       <p>Every repeat starts from the same origin. The intact comparison died in {failed} of these fields.
       Each number below is a final population.</p>
       <div class="js actions no-print" role="group" aria-label="Filter food fields">
         <button class="btn" data-mode="all" aria-pressed="true">All {len(records)}</button>
         <button class="btn" data-mode="adverse" aria-pressed="false">Nonmatches {len(records)-matches}</button>
         <button class="btn" data-mode="failed" aria-pressed="false">Sham extinct {failed}</button>
       </div>
       <div class="scroll" tabindex="0" role="region" aria-label="Results on different food fields">
        <table class="field-table"><thead><tr><th scope="col">Field</th><th scope="col">Result</th>{headers}</tr></thead>
          <tbody>{"".join(body)}</tbody></table>
       </div>
       <small data-empty hidden role="status">No repeat meets that filter.</small>
       <small class="hint">A match requires the same survival status for keep (sham), remove and reuse (cancel),
       remove and reserve (reserve), keep and skip (extra), escrow and refund. Counts may differ.
       Secondary probes do not affect this test.</small>
       <details class="disclosure"><summary>Intervention key</summary>
          <dl class="facts">{"".join(f"<div><dt>{esc(k)}</dt><dd>{label(k)}</dd></div>" for k in keys)}</dl>
       </details></section>'''


def timeline(c):
    points=c.get('timeline') or []
    if not points:
        return ''
    rows=''.join(f'<li><b>t+{num(item["tick"])}</b>{esc(item["text"])}</li>' for item in points)
    return f'''<section class="box"><div class="eyebrow">Local history</div><h2>What happened around the birth?</h2>
       <ol class="timeline">{rows}</ol><small class="hint">Elapsed challenge ticks. Entries are spaced for readability.</small></section>'''


def family(c):
    e=c['event']
    facts=[('Founding seed',c['seed']),('Child ID',e['uid']),('Site',e.get('site','—')),
           ('Parent A',f"{e['a']} · energy {e['energy_a']}"),
           ('Parent B',f"{e['b']} · energy {e['energy_b']}"),
           ('Memory copies',num(e.get('copies'))),('Living descendants',num(e.get('pedigree')))]
    content=''.join(f'<div><dt>{esc(k)}</dt><dd class="mono">{esc(v)}</dd></div>' for k,v in facts)
    return f'''<section class="box"><h2>Family record</h2>
        <dl class="facts">{content}</dl>
        <small class="hint">Parent energy is measured before payment. Memory copies count final strands passing
        through the child. Descendants count final agents in its family tree. Neither count establishes causation.</small>
        </section>'''


def detail(c,i,report):
    e=c['event']
    ends=c['ends']
    stage=factorial(ends)
    main=stage or controls(ends)
    later=controls(ends) if stage else ''
    evidence=bullets(c.get('evidence'), 'No further observations were reported.')
    limits=bullets(c.get('limits'),'These are local counterfactuals in a single history.')
    key=esc(str(c['group']).replace('_',' '))
    ref=esc(c.get('ref','No archive reference provided'))
    raw=esc(json.dumps(c,ensure_ascii=False,indent=2,allow_nan=False))
    return f'''<article id="{art_id(i)}" aria-labelledby="name-{i}" tabindex="-1">
      <div class="caption"><div class="actions">{provenance(report)}{marker(c)}</div>
       <span class="count">Case {i+1:02d} / {len(report["cases"])}</span></div>
      <section class="hero"><h1 id="name-{i}">Newborn {esc(e["uid"])} at tick {num(e["tick"])}</h1>
       <p class="lead">{esc(c["headline"])}</p>
       <p class="meta">Origin {esc(c["seed"])} · {key} · {esc(str(c["classification"]).replace("_"," "))}</p></section>
      <div class="stack">
       <div class="split">
        <div class="stack">{main}{later}</div>
        <div class="stack">
         <section class="box statement"><div class="eyebrow">Next question</div>
           <p>{esc(c.get("next") or "No further comparison was nominated.")}</p></section>
         <section class="box"><h2>What the investigator found</h2>{evidence}</section>
         <section class="counter"><div class="eyebrow">What else could explain it?</div>{limits}</section>
        </div>
       </div>
       {followups(c)}
       {secondary(ends)}
       {repeat_table(c)}
       <div class="split">{timeline(c)}{family(c)}</div>
       <details class="box inspector no-print"><summary>Inspect this case as JSON</summary>
         <pre>{raw}</pre></details>
      </div>
      <footer class="foot">
        <div class="caption"><small>Evidence reference &nbsp; <code class="reference">{ref}</code></small>
        <a href="#top" class="btn no-print">Back to top ↑</a></div>
      </footer></article>'''


def validate(report):
    require(report.get('version')==1,'unsupported causal report')
    require(type(report.get('historical')) is bool,'missing provenance flag')
    records=report['cases']
    require(isinstance(records,list),'cases must be an array')
    for c in records:
        require(type(c.get('stable')) is bool and type(c.get('hit')) is bool,'invalid screen flags')
        for r in [c,*(c.get('repeats') or [])]:
            require(isinstance(r['ends'],dict) and all(type(n) is int and n>=0 for n in r['ends'].values()),
                    'invalid endpoint')
        for r in c.get('repeats') or []:
            require(type(r.get('match')) is bool,'invalid repeat match')
    return records


def render(report):
    """Build a single HTML document. Data are rendered as text and never used as JS."""
    cases=validate(report)
    canonical=json.dumps(report,ensure_ascii=True,sort_keys=True,separators=(',',':'),allow_nan=False)
    ident=hashlib.sha256(canonical.encode()).hexdigest()
    sri=base64.b64encode(hashlib.sha256(JS.encode()).digest()).decode('ascii')
    header=esc(report['label'])
    null=''
    if not any(c['hit'] for c in cases):
        contrast=('None of these screened births changed survival in the tested controls.' if cases else
                  'There are no screened births to interpret in this report.')
        null=f'''<section id="all-note"><h2>No survival contrast was flagged</h2>
          <p>{contrast} An untested birth, field or mechanism may still matter.
          No causal explanation follows from this screen alone.</p></section>'''
    cards=''.join(detail(c,i,report) for i,c in enumerate(cases))
    return f'''<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'sha256-{sri}'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'; connect-src 'none'">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light">
<title>Emergence · Birth investigations · {header}</title>
<style>{CSS}</style>
</head>
<body id="top">
<a href="#pages" class="skip">Skip to evidence</a>
<header><div class="head"><div class="brand">
 <svg viewBox="0 0 34 34" width="34" height="34" fill="none" stroke="currentColor" stroke-width="1.7" aria-hidden="true">
   <path d="M5 26H12C19 26 15 8 22 8H29M11 26C18 26 17 20 23 20H29M7 10C14 10 13.5 15 17 16"/>
   <g fill="#102f2c"><circle cx="5" cy="26" r="3"/><circle cx="6" cy="10" r="3"/><circle cx="29" cy="8" r="3"/></g>
   <circle cx="29" cy="20" r="3" fill="currentColor"/>
 </svg><span>Emergence</span><b>Birth investigations</b></div>
 <div class="status">Offline <span>casebook</span></div></div></header>
{summary(report)}
<main class="layout" id="layout">
 {sidebar(cases)}
 <div id="pages" tabindex="-1">
   <div class="js caption no-print" id="toolbar" style="margin-bottom:20px">
     <div class="actions"><button id="list" aria-expanded="false" aria-controls="rail" class="btn">Cases</button>
     <button id="print" class="btn">Print all</button></div>
     <div class="pager"><span class="count" id="position" aria-live="polite"></span>
       <button id="prev" class="btn" aria-label="Previous selected case">←</button>
       <button id="next" class="btn" aria-label="Next selected case">→</button></div>
   </div>
   {null}
   <section id="none" hidden class="box"><h2>No cases match your filters</h2>
     <div class="actions"><button id="reset" class="btn">Show every case</button></div></section>
   {cards}
   <footer class="foot"><small>{header} · {len(cases)} case records · endpoint at {num(HORIZON)} challenge ticks</small>
     <small class="hint">The report reads saved measurements. It cannot launch experiments.
     An automatic question is a proposal. A result in one history leaves its wider scope open.</small>
     <small class="hint">Canonical report SHA-256 · <code>{ident}</code></small>
   </footer>
 </div>
</main><script>{JS}</script></body></html>
'''


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report',type=Path)
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args()
    if args.out.suffix.lower() not in {'.html','.htm'} or args.out.resolve()==args.report.resolve():
        parser.error('Choose an HTML output distinct from the report')
    page=render(json.loads(args.report.read_bytes()))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_bytes(page.encode('utf-8'))


if __name__=='__main__':
    main()
