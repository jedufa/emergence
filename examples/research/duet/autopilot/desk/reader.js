/* Offline review only. The schema and cost bound come from the Python reviewer. */
(() => {
  'use strict';
  const byId = id => document.getElementById(id);
  const {snapshot, config} = JSON.parse(byId('data').textContent);
  const book = snapshot.book;
  const cases = book.cases;
  const cohorts = book.cohorts || [];
  const screen = byId('mainview');
  const layout = byId('layout');
  const labels = {propose:'Propose a comparison', narrow:'Narrow the claim', park:'Park this case', instrument:'Request a measurement'};
  const guidance = {
    propose:'What observation would discriminate between the two explanations?',
    narrow:'What limited conclusion survives the counterexample?',
    park:'Why pause, and what new evidence should reopen the case?',
    instrument:'What is missing from the trace? Describe the measurement you need.'
  };
  const sections = {evidence:'Evidence', test:'Next test', review:'Review', sources:'Sources'};
  const indexFor = id => cases.findIndex(c => c.id === id);
  const txt = value => String(value ?? '').replace(/[&<>"']/g, c =>
    ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'})[c]);
  const fmt = value => Number.isFinite(value) ? value.toLocaleString('en-US') : '—';
  const seq = n => String(n).padStart(2, '0');
  const pct = (n,d) => d > 0 ? (n * 100 / d).toFixed(1) + '%' : '—';
  const matchKey = value => String(value).toLocaleLowerCase().trim();
  const searchText = cases.map(c => matchKey(JSON.stringify([c.id,c.title,c.lead,c.category,c.context,
    c.counter,c.verdict,c.rivals,c.observed,c.chart,c.selection,c.proposal])));
  const categories = [...new Set(cases.map(c => c.category))];
  const drafts = new Map(), scene = new Map();
  let selected = 0, page = 'cases', tab = 'evidence', open = false;
  let focusCohort = 0, timer;
  const current = () => cases[selected];
  const hashName = () => page==='cases' && current() ? `case/${current().id}/${tab}` : page;
  const button = (action, label, clazz='btn', extra='') =>
    `<button type="button" class="${clazz}" data-action="${action}" ${extra}>${label}</button>`;
  const row = (label,value,extra='') => `<div><dt>${txt(label)}</dt><dd class="${extra}">${txt(value)}</dd></div>`;
  const chip = (action,i,label,chosen) =>
    button(action,txt(label),'switch',`aria-pressed="${chosen}" data-number="${i}"`);
  const notice = message => {
    byId('notice').textContent=message;
    byId('notice').hidden=false;
    clearTimeout(timer);
    timer=setTimeout(()=>{byId('notice').hidden=true;},4200);
  };
  const table = (headers,rows,labels='Evidence',classes=[]) =>
    `<div tabindex="0" role="region" aria-label="${txt(labels)}" class="scroll"><table>
      <thead><tr>${headers.map(x=>`<th scope="col">${txt(x)}</th>`).join('')}</tr></thead>
      <tbody>${rows.map((r,i)=>`<tr class="${classes[i]||''}"><th scope="row">${txt(r[0])}</th>${r.slice(1).map(x=>`<td>${txt(x)}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
  const available = () => {
    let q=matchKey(byId('search').value||''), f=byId('filter').value;
    return cases.map((c,i)=>i).filter(i=>(!f || categories[Number(f)]===cases[i].category)
      && (!q || searchText[i].includes(q)));
  };
  function resetFilter() {byId('search').value=''; byId('filter').value='';}
  function updateList() {
    const ids=available();
    byId('count').textContent=`${ids.length} of ${cases.length}`;
    byId('items').innerHTML=ids.length ? ids.map(i=>{
      const c=cases[i], draft=drafts.get(c.id);
      const marked=!!(draft && draft.note.trim());
      return `<button type="button" data-action="case" data-number="${i}" class="case-link" ${i===selected?'aria-current="true"':''}>
        <span class="eyebrow">${seq(i+1)} &nbsp; ${txt(c.category)}</span><strong>${txt(c.title)}</strong>
        <span class="serial">${txt(c.id)}</span>${marked?'<span class="draft-mark">• Draft</span>':''}
        </button>`;
    }).join('') : cases.length ? `<p class="small">No matching cases.</p>${button('clear','Clear filters','textbtn')}`
      : '<p class="small">No case was selected for review.</p>';
  }
  function progressiveList() {
    updateList();
    const ids=available();
    if(ids.length && !ids.includes(selected)){
      selected=ids[0]; tab='evidence';
    }
    show(false,false);
  }
  function parseRoute() {
    const segments=location.hash.slice(1).split('/');
    if(segments[0]==='case') {
      const i=indexFor(segments[1]);
      if(i<0) return false;
      selected=i;
      page='cases';
      tab=Object.hasOwn(sections,segments[2])?segments[2]:'evidence';
    } else if(['coverage','handoff','cases'].includes(segments[0])) {
      page=segments[0];
    } else return false;
    return true;
  }
  function reflectRoute() {
    try {
      if(location.hash!=='#'+hashName()) history.replaceState(null,'','#'+hashName());
    } catch { /* Some local previews disallow modifications to the URL. */ }
  }
  function visit(i,section='evidence'){
    if(!Number.isInteger(i) || i<0 || i>=cases.length) return;
    if(!available().includes(i)) resetFilter();
    selected=i; page='cases';tab=section;open=false;
    show();
  }
  function draftFor(c){
    if(!drafts.has(c.id)){
      const p=c.proposal;
      const limit=Math.min(config.max_groups,Math.floor(config.ceiling/(p.arms.length*p.upper_ticks_per_arm)));
      drafts.set(c.id,{action:limit>0?'propose':'park',groups:Math.max(1,Math.min(limit,p.groups||1)),
        note:'',previous:'',limit});
    }
    return drafts.get(c.id);
  }
  function makeReview(c,d) {
    const proposing=d.action==='propose';
    return {schema:config.version,revision:snapshot.revision,case:c.id,previous:d.previous.trim()||null,
      action:d.action,note:d.note,groups:proposing?d.groups:0,operation:proposing?c.proposal.operation:null};
  }
  const estimate=(p,n)=>({branches:n*p.arms.length,ticks:n*p.arms.length*p.upper_ticks_per_arm});
  function invalid(c,d){
    if(!config.actions.includes(d.action))return 'Select a decision.';
    if(d.action==='propose' && (!Number.isInteger(d.groups) || d.groups<1 || d.groups>d.limit ||
        estimate(c.proposal,d.groups).ticks>config.ceiling))
      return d.limit>0?`Choose a whole number between 1 and ${d.limit}.`:'This comparison exceeds the preview budget.';
    if(d.previous.trim() && !/^[0-9a-f]{64}$/.test(d.previous.trim())) return 'The previous decision ID must be 64 lowercase hexadecimal characters.';
    if(!d.note.trim()) return 'Add your reasoning before exporting.';
    if(d.note.length>1200 || /[\u0000-\u0008\u000b\u000c\u000e-\u001f]/.test(d.note))return 'Use up to 1,200 characters without control codes.';
    return '';
  }
  function download(name,documentData) {
    const obj = new Blob([JSON.stringify(documentData,null,2)+'\n'],{type:'application/json;charset=utf-8'});
    const url = URL.createObjectURL(obj);
    const a=document.createElement('a');
    a.href=url; a.download=name; document.body.appendChild(a); a.click(); a.remove();
    setTimeout(()=>URL.revokeObjectURL(url),20000);
    notice(`Prepared ${name}. No experiments were launched.`);
  }
  function drawBar(value,maximum=512,pale=false){
    const percent=Number.isFinite(value)&&maximum>0?Math.min(100,Math.max(0,value*100/maximum)):0;
    return `<div class="track" aria-hidden="true"><i class="bar${pale?' pale':''}${!percent?' zero':''}" style="width:${percent?percent.toFixed(5)+'%':'3px'}"></i></div>`;
  }
  function drawArms(c){
    const chart=c.chart,i=scene.get(c.id)||0,g=chart.groups[i];
    return `<div class="chips" role="group" aria-label="Change the context">
      ${chart.groups.map((g,j)=>chip('scene',j,g.label,i===j)).join('')}</div>
      <div class="chart">${g.values.map((n,j)=>`<div class="row"><span>${txt(chart.columns[j])}</span>
        ${drawBar(n)}<b class="${n===0?'warn':''}">${fmt(n)}</b></div>`).join('')}</div>
      <div class="chart-foot">Common scale of 0 to 512 agents. The orange marker means extinction.</div>
      <p class="chart-note">${txt(g.note)}</p>
      <details class="note"><summary>Compare every context</summary>
      ${table(['Context',...chart.columns], chart.groups.map(g=>[g.label,...g.values.map(fmt)]),'All arms by context')}</details>`;
  }
  function drawDuration(c){
    const chart=c.chart;
    const records=chart.rows;
    const outcome={reversal:'Longer wins',short_only:'Shorter wins',both_die:'Both die',both_survive:'Both live'};
    return `<div class="legend"><span><i class="key pale"></i>At restoration</span><span><i class="key"></i>At endpoint</span></div>
      <div class="chart">${chart.grid.map(g=>`<div class="row"><span>${fmt(g.duration)} ticks</span>
      <div class="pair">${drawBar(g.living,512,true)}${drawBar(g.end)}</div>
      <span class="values"><b class="subtle"><span class="sr">At restoration </span>${fmt(g.living)}</b><b class="${!g.end?'warn':''}"><span class="sr">At endpoint </span>${fmt(g.end)}</b></span></div>`).join('')}</div>
      <div class="chart-foot">Common scale of 0 to 512 agents. The orange marker means extinction.</div>
      <details class="note"><summary>Inspect ${records.length} additional fields for this origin</summary>
        <p>Each cell shows the number alive at the same endpoint. The last column checks survival order only when the intact and sustained controls matched.</p>
        ${table(['Field','Intact','Sustained',records[0]?.short+' ticks',records[0]?.long+' ticks','Order'],
         records.map(r=>[r.field,r.intact,r.sustained,r.short_end,r.long_end,r.control==='matched'?outcome[r.order]:r.control.replaceAll('_',' ')]),
         'Additional field observations',records.map(r=>r.control!=='matched'?'problem':r.order==='reversal'?'emphasize':''))}
      </details>`;
  }
  function drawBudget(c){
    const chart=c.chart,i=scene.get(c.id)??chart.panels.length-1;
    const data=chart.panels[i];
    const names={adaptive:'Adaptive',fixed:'Fixed',high_share:'High share',full:'Full grid'};
    return `<div class="chips" role="group" aria-label="Choose a panel">
      ${chart.panels.map((p,j)=>chip('scene',j,'Panel '+(chart.labels?.[j]??p.cohort??cohorts[j]?.cohort??(j+1)),i===j)).join('')}</div>
      ${table(['Policy','Pairs','Field shifts','Errors','Losses','Ticks'],
        Object.entries(names).map(([k,name])=>[name,data[k].pairs,data[k].field_sensitive,data[k].replicated_error,
          data[k].repeated_loss,fmt(data[k].ticks)]),'Selected visits and outcomes',['emphasize'])}
      <p class="small chart-note">Errors count repeated structural forecast errors. Losses count repeated failures when the older reading is hidden.</p>`;
  }
  function drawChart(c){
    const chart=c.chart||{};
    let body;
    if(chart.type==='arms') body=drawArms(c);
    else if(chart.type==='duration') body=drawDuration(c);
    else if(chart.type==='time') body=`<ol class="timeline">${chart.points.map(([t,label,detail])=>
        `<li><b>${fmt(t)}</b><strong>${txt(label)}</strong><p>${txt(detail)}</p></li>`).join('')}</ol>`;
    else if(chart.type==='budget') body=drawBudget(c);
    else if(chart.type==='facts') body=`<dl class="facts">${chart.rows.map(x=>row(x.label,x.value)).join('')}</dl>`;
    else return '';
    return `<section class="box" id="chart"><h2>${txt(chart.measure||'Recorded evidence')}</h2>
      ${body}${chart.hint?`<small class="hint">${txt(chart.hint)}</small>`:''}</section>`;
  }
  function why(c){
    return `<details class="box selection"><summary>Why was this case selected?</summary>
      <p>${txt(c.selection)}</p>${button('sources','Inspect measurement sources','textbtn')}</details>`;
  }
  function related(c){
    const i=indexFor(c.related);
    if(i<0) return '';
    return `<section class="box"><div class="eyebrow">Related case</div>
      ${button('case',txt(cases[i].title)+' ↗','textbtn',`data-number="${i}"`)}</section>`;
  }
  const observation = c => `<section class="box">
    <div class="eyebrow">Observation</div><p>${txt(c.observed)}</p></section>`;
  const counter = c => `<section class="counter"><div class="eyebrow">Evidence against</div>
    <p>${txt(c.counter)}</p></section>`;
  const rivals = c => `<section class="box">
    <h2>Competing explanations</h2>
    <div class="rivals">${c.rivals.map((r,i)=>`<div class="rival"><b>${String.fromCharCode(i+65)}</b><p>${txt(r)}</p></div>`).join('')}</div>
    <div class="chart-note"><div class="eyebrow">What would change the conclusion?</div><p>${txt(c.proposal.change)}</p></div>
    </section>`;
  const arms = c => `<section class="box"><div class="eyebrow">Required comparisons</div>
      <h2>${txt(c.proposal.question)}</h2><ol class="experiment">
      ${c.proposal.arms.map(a=>`<li>${txt(a)}</li>`).join('')}</ol>
      <p class="chart-note"><strong>Stop rule</strong></p><p>${txt(c.proposal.stop)}</p></section>`;
  function evidence(c){
    return `<div class="content">
      <div class="stack">${drawChart(c)}${observation(c)}${why(c)}</div>
      <div class="stack side">${counter(c)}
        <section class="box statement"><div class="eyebrow">Current interpretation</div>
        <p>${txt(c.verdict)}</p>${button('test','Compare explanations →')}</section>
        ${related(c)}</div>
      </div>`;
  }
  const costInfo = (p,n) => {
    const {branches,ticks}=estimate(p,n);
    return `<div class="totals"><span><b>${fmt(branches)}</b>Challenge runs</span><span><b>${fmt(ticks)}</b>Maximum challenge ticks</span></div>`;
  };
  function test(c){
    const p=c.proposal;
    return `<div class="content"><div class="stack">${rivals(c)}${arms(c)}</div>
      <div class="stack side">
        <section class="box"><div class="eyebrow">Suggested scope</div><h2>${fmt(p.groups)} ${txt(p.scope)}</h2>
        <p>${p.arms.length} comparisons per group at up to ${fmt(p.upper_ticks_per_arm)} ticks each.</p>
        ${costInfo(p,p.groups)}
        <small class="hint">A preview for discussion. Rebuilding the prefix, retrying incomplete work, storing results and verifying evidence require a separate reserve.</small>
        <div class="actions">${button('review','Edit the proposal →','btn primary')}</div></section>
        ${counter(c)}
      </div></div>`;
  }
  function review(c) {
    const d=draftFor(c),p=c.proposal;
    const active=d.action==='propose';
    const validation=invalid(c,d);
    return `<div class="content review-grid"><div class="stack">
      <section class="box review">
       <div class="eyebrow">Local draft</div><h2>What should happen next?</h2>
       <label for="action">Decision</label>
       <select id="action" class="control">${config.actions.map(x=>
          `<option ${d.action===x?'selected':''} value="${txt(x)}" ${x==='propose'&&!d.limit?'disabled':''}>${txt(labels[x]||x)}</option>`).join('')}</select>
       <div id="budget" class="groups" ${active?'':'hidden'}>
         <div class="caption"><label for="groups">${txt(p.scope)}</label>
         <input class="control" id="groups" type="number" step="1" min="1" max="${d.limit}" value="${Number.isInteger(d.groups)?d.groups:''}"></div>
         <input type="range" id="range" min="1" max="${Math.max(d.limit,1)}" value="${d.groups||1}" aria-label="Change the group count">
         <div id="totals" aria-live="polite">${costInfo(p,d.groups)}</div>
         <small>Each group includes all ${p.arms.length} arms. The estimate excludes preparation, prefix replay, storage and retries.</small>
       </div>
       <div style="margin-top:17px"><label for="note" id="question">${txt(guidance[d.action])}</label>
       <textarea class="control" id="note" rows="4" maxlength="1200" placeholder="Record your reasoning here">${txt(d.note)}</textarea>
       <span class="length" id="length">${d.note.length} / 1,200</span></div>
       <details ${d.previous?'open':''}><summary>Continue an earlier decision</summary>
         <label for="previous" class="small">Previous decision ID from the local review history. Leave empty for the first decision.</label>
         <input id="previous" type="text" class="control mono" autocomplete="off" value="${txt(d.previous)}" placeholder="64 lowercase hexadecimal characters"></details>
       <div id="validation" class="warning" role="status">${txt(validation)}</div>
       <div class="actions">${button('export','Export review JSON','btn primary',`id="export" ${validation?'disabled':''}`)}
       ${button('reset','Reset draft','btn')}</div>
       <small class="hint">Reviews are drafts, not job requests. No runner is connected. Export your note before closing the page.</small>
       </section>
      </div><div class="stack">${arms(c)}${counter(c)}</div></div>`;
  }
  function sources(c){
    return `<div class="content"><div class="stack">
      <section class="box"><div class="eyebrow">Evidence index</div><h2>Where the numbers came from</h2>
      <p>${txt(c.selection)}</p>
      ${(c.sources||[]).map(s=>`<div class="receipt"><strong>${txt(s.path)}</strong><code>SHA-256 · ${txt(s.sha256)}</code></div>`).join('')}
      <small class="hint">Source paths refer to the measurement archive. This self-contained page holds the summarized case records and their identifiers.</small>
      </section>
      <details class="box"><summary>View the complete case record</summary>
      <pre>${txt(JSON.stringify(c,null,2))}</pre></details>
      </div><div class="stack">
       <section class="box"><div class="eyebrow">Case identity</div><h2>${txt(c.id)}</h2>
       <p>${txt(c.context)}</p>
       <div class="actions">${button('one','Download evidence JSON','btn primary')}</div>
       <small class="hint">Use the AI handoff to transfer the complete casebook or validate a review.</small>
       </section>${related(c)}
      </div></div>`;
  }
  function body(){
    const ids=available();
    const c=current();
    const position=ids.indexOf(selected);
    const list=button('list',open?'Hide list':'Case list','btn',`id="listToggle" aria-controls="rail" aria-expanded="${open}"`);
    if(!c||!ids.length) return `<div class="caption">${list}</div>
      <section class="hero"><h1>${cases.length?'No matches':'No cases in this snapshot'}</h1>
      <p class="lead">${cases.length?'Try a different origin, keyword or category.':'Coverage is available separately. A quiet inbox does not establish that every effect was found.'}</p>
      <div class="actions">${cases.length?button('clear','Clear filters'):button('coverage','Inspect coverage')}</div></section>`;
    const pageBody={evidence,test,review,sources}[tab];
    return `<div class="caption"><div class="actions">${list}
      <span class="category ${c.category==='Correction'?'warn':''}">${txt(c.category)}</span></div>
      <div class="pager"><span>${seq(position+1)} / ${seq(ids.length)}</span>
      ${button('back','←','btn',`aria-label="Previous case" ${position<=0?'disabled':''}`)}
      ${button('forward','→','btn',`aria-label="Next case" ${position>=ids.length-1?'disabled':''}`)}</div></div>
      <section class="hero"><h1>${txt(c.title)}</h1>
      <p class="lead">${txt(c.lead)}</p><p class="meta">${txt(c.context)}</p></section>
      <nav class="tabs" aria-label="Case sections">${Object.entries(sections).map(([k,v])=>
        `<button type="button" data-action="${k}" ${tab===k?'aria-current="page"':''}>${v}</button>`).join('')}</nav>
      ${pageBody(c)}
      <footer class="caption foot"><span class="small mono">${txt(c.id)} &nbsp;·&nbsp; ${txt(snapshot.revision.slice(0,12))}</span>
      <div class="actions">${button('one','Case JSON','textbtn')}${button('coverage','Coverage ↗','textbtn')}</div>
      </footer>`;
  }
  function coverage(){
    const title=`<section class="hero"><div class="eyebrow">Study scope</div><h1>What did the search cover?</h1>
      <p class="lead">Count each founding population once. Alternate fields and interventions test the same starting history.</p></section>`;
    if(!cohorts.length) return title+`<div class="box">No survey denominators were included in this snapshot.</div>`;
    const total = field => cohorts.every(c=>Number.isFinite(c[field])) ? cohorts.reduce((sum,c)=>sum+c[field],0) : null;
    const metric = (label,value,detail) =>
      `<div class="metric"><div class="eyebrow">${txt(label)}</div><b>${fmt(value)}</b><small>${txt(detail)}</small></div>`;
    const counts = [
      ['Founders','starts'],['Early losses','extinct_before_challenge'],['Entrants','entrants'],
      ['Intact survival','survived'],['Restricted survival','restricted_survivors'],['False alarms','false_alarms'],['Misses','misses']
    ];
    const values=cohorts.map(c=>[c.cohort,...counts.map(([k,f])=>fmt(c[f]))]);
    if(cohorts.length>1) values.push(['Total',...counts.map(([k,f])=>fmt(total(f)))]);
    const usable = cohorts[focusCohort];
    const sample=usable.attention && usable.attention.budgets && usable.attention.indicators;
    const keyNames={structural:'Recognized patterns',behavioral:'Behavioral response',both:'Both indicators',either:'Either indicator',
      combined:'Combined + sentinel',hash:'Blind draw'};
    const renderScore = data => table(['Rule','Selected','Survivors found','Survivors missed'],
      Object.entries(data).map(([k,x])=>{
        const [found,count]=Array.isArray(x)?x:[x.found,x.n];
        return [keyNames[k]||k,fmt(count),fmt(found),fmt(usable.survived-found)];
      }),'Coverage of intact survivors');
    const cov= Number.isFinite(total('survived')) && Number.isFinite(total('entrants')) && total('entrants')>0 ?
      `${pct(total('survived'),total('entrants'))} of entrants` : 'Among challenge entrants';
    return title+`<section class="fact-strip">
      ${metric('Fresh starts',total('starts'),'All founding populations')}
      ${metric('Entered challenge',total('entrants'),book.entry?`Reached tick ${fmt(book.entry)}`:'Survived the opening period')}
      ${metric('Intact survival',total('survived'),cov)}
      ${metric('Missed',total('misses'),'Survivors the structural flag missed')}
      </section><div class="stack"><section class="box"><h2>Founding histories</h2>
      ${table(['Cohort',...counts.map(([k,f])=>k)],values,'Survey counts')}
      <small class="hint">The false alarms and misses concern the structural flag. Early losses never entered the challenge. Dashes mark missing data.</small></section>
      ${cohorts.some(c=>c.attention)?`<section class="box"><h2>Detection and limited attention</h2>
         <div class="chips" role="group" aria-label="Select cohort">
           ${cohorts.map((x,j)=>chip('cohort',j,'Cohort '+x.cohort,j===focusCohort)).join('')}</div>
         ${sample?`<div class="content">
           <div class="stack"><h3>Uncapped flags</h3>${renderScore(usable.attention.indicators)}</div>
           <div class="stack"><h3>Five percent review queue</h3>${renderScore(usable.attention.budgets)}</div></div>
           <small class="hint">The capped queue rounds up to whole entrants. The combined rule saves one slot for a blind draw. Outcomes were recorded for all entrants, including those outside the queue.</small>`:
           '<p>No attention breakdown is available for this cohort.</p>'}
         </section>`:''}
      <footer class="caption">${button('cases','← Back to cases','btn')}${button('book','Export casebook JSON','btn')}</footer></div>`;
  }
  function handoff(){
    const c=current();
    return `<section class="hero"><div class="eyebrow">Offline exchange</div><h1>AI handoff</h1>
      <p class="lead">Give another investigator the question, evidence, strongest objection and next comparison. A proposed review cannot launch a job.</p></section>
      <div class="content"><div class="stack">
       <section class="box"><div class="eyebrow">Full snapshot</div><h2>${fmt(cases.length)} cases · ${fmt(cohorts.length)} cohorts</h2>
        <p>Save the verified casebook alongside the software. The command-line reviewer checks the embedded revision before reading decisions.</p>
        <div class="receipt"><strong>Casebook revision</strong><code>${txt(snapshot.revision)}</code></div>
        <div class="actions">${button('book','Export casebook.json','btn primary')}</div>
       </section>
       <section class="box"><h2>Validate a draft</h2>
        <p>Run the following from the autopilot source directory with the exported casebook and review file. The check verifies the schema, operation, note and comparison budget.</p>
        <pre>python3 -B -m desk --book casebook.json inbox
python3 -B -m desk --book casebook.json check ${txt(c?c.id:'case')}-review.json</pre>
        <small class="hint">The local decision journal checks the prior review ID when recording. Device allocation and execution are separate decisions.</small>
       </section></div>
       <div class="stack">${c?`<section class="box"><div class="eyebrow">Selected case</div>
         <h2>${txt(c.title)}</h2><p>${txt(c.counter)}</p>
         <div class="actions">${button('one','Case evidence JSON','btn')}${button('review','Draft a review','btn')}</div>
         <small class="hint">The single case is for reading. Use the complete casebook for validation.</small>
        </section>`:''}
        <section class="box"><h2>Notes in this tab</h2>
          ${[...drafts].some(([k,d])=>d.note.trim())?`<div class="stack">${[...drafts].filter(([k,d])=>d.note.trim()).map(([k,d])=>
            button('draft',txt(k)+' · '+txt(labels[d.action]),'btn',`data-number="${indexFor(k)}"`)).join('')}</div>`:
            '<p>No local notes yet. Use Review on a case to start a draft.</p>'}
          <small class="hint">Export each draft before closing the page. These notes are never added to shared evidence automatically.</small>
        </section>
       </div></div>`;
  }
  function show(focus=true,scroll=true) {
    const isCase=page==='cases';
    byId('rail').hidden=!isCase;
    layout.classList.toggle('full',!isCase);
    layout.classList.toggle('open',isCase && open);
    document.querySelectorAll('[data-nav]').forEach(x=>{
      if(x.dataset.nav===page) x.setAttribute('aria-current','page');
      else x.removeAttribute('aria-current');
    });
    updateList();
    screen.innerHTML=isCase?body():(page==='coverage'?coverage():handoff());
    if(focus && !open)screen.focus({preventScroll:true});
    if(scroll)window.scrollTo(0,0);
    if(focus && isCase && !open){
      const active=byId('items').querySelector('[aria-current]');
      if(active && byId('rail').clientHeight && byId('rail').scrollHeight>byId('rail').clientHeight){
        const box=active.getBoundingClientRect(),rail=byId('rail').getBoundingClientRect();
        if(box.top<rail.top || box.bottom>rail.bottom)active.scrollIntoView({block:'nearest'});
      }
    }
    reflectRoute();
  }
  function refreshReview(){
    const c=current(),d=draftFor(c),p=c.proposal;
    byId('budget').hidden=d.action!=='propose';
    byId('question').textContent=guidance[d.action];
    byId('length').textContent=`${d.note.length} / 1,200`;
    byId('totals').innerHTML=Number.isInteger(d.groups)&&d.groups>=1&&d.groups<=d.limit?
      costInfo(p,d.groups):'<p class="warning">Enter a valid comparison size.</p>';
    const problem=invalid(c,d);
    byId('validation').textContent=problem;
    byId('export').disabled=!!problem;
    updateList();
  }
  function handleInput(target){
    if(target.id==='search' || target.id==='filter'){
      progressiveList(); return;
    }
    if(!['action','range','groups','note','previous'].includes(target.id))return;
    if(page!=='cases'||tab!=='review'||!current())return;
    const d=draftFor(current());
    if(target.id==='range' || target.id==='groups'){
      d.groups=Number(target.value);
      if(target.id==='range')byId('groups').value=target.value;
      if(target.id==='groups' && Number.isInteger(d.groups) && d.groups>=1 && d.groups<=d.limit)
        byId('range').value=target.value;
    } else d[target.id]=target.value;
    refreshReview();
  }
  function handleAction(node){
    if(!node || node.disabled)return;
    const cmd=node.dataset.nav||node.dataset.action,i=Number(node.dataset.number);
    const c=current(), list=available(),position=list.indexOf(selected);
    if(cmd==='case'||cmd==='draft') { visit(i,cmd==='draft'?'review':'evidence'); return; }
    if(cmd==='back'||cmd==='forward'){visit(list[position+(cmd==='forward'?1:-1)]);return;}
    if(cmd==='clear'){resetFilter();show(false,false);return;}
    if(cmd==='list'){
      open=!open;show(false);
      (open?byId('search'):byId('listToggle')).focus();
      return;
    }
    if(['cases','coverage','handoff'].includes(cmd)){
      if(cmd==='cases' && !list.includes(selected))resetFilter();
      page=cmd;open=false;show();return;
    }
    if(cmd==='book'){download('casebook.json',snapshot);return;}
    if(cmd==='cohort' && cohorts[i]){
      focusCohort=i;show(false,false);
      screen.querySelector(`[data-action="cohort"][data-number="${i}"]`)?.focus({preventScroll:true});
      return;
    }
    if(!c)return;
    if(Object.hasOwn(sections,cmd)){visit(selected,cmd);return;}
    if(cmd==='one'){download(c.id+'-evidence.json',{revision:snapshot.revision,evidence:c});return;}
    if(cmd==='scene'){
      scene.set(c.id,i);
      show(false,false);
      screen.querySelector(`[data-action="scene"][data-number="${i}"]`)?.focus({preventScroll:true});
      return;
    }
    if(cmd==='reset'){
      drafts.delete(c.id);
      show(false,false);
      byId('action').focus({preventScroll:true});
      return;
    }
    if(cmd==='export'){
      const d=draftFor(c),problem=invalid(c,d);
      if(problem){notice(problem);return;}
      download(c.id+'-review.json',makeReview(c,d));
    }
  }
  function handleKey(e){
    if(e.ctrlKey||e.altKey||e.metaKey||page!=='cases')return;
    if(e.key==='Escape'){
      if(open){open=false;show();}
      else if(e.target.id==='search'){resetFilter();show();}
      return;
    }
    if(['INPUT','TEXTAREA','SELECT','BUTTON','SUMMARY'].includes(e.target.tagName))return;
    if(e.key==='/'){
      e.preventDefault();open=true;show(false);byId('search').focus();return;
    }
    if(e.key==='j'||e.key==='k'){
      const ids=available();
      visit(ids[ids.indexOf(selected)+(e.key==='j'?1:-1)]);
    }
  }
  byId('filter').innerHTML='<option value="">All categories</option>'+
    categories.map((v,i)=>`<option value="${i}">${txt(v)}</option>`).join('');
  document.addEventListener('click',e=>handleAction(e.target.closest('button')));
  document.addEventListener('input',e=>handleInput(e.target));
  document.addEventListener('change',e=>{if(e.target.tagName==='SELECT')handleInput(e.target);});
  document.addEventListener('keydown',handleKey);
  window.addEventListener('hashchange',()=>{if(parseRoute()){resetFilter();open=false;show();}});
  parseRoute();
  show(false,false);
})();
