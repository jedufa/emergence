/* End-to-end logic harness with a minimal event/DOM double. This does not test pixel layout. */
'use strict';
const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');

function ui(source, route) {
  const script=source.match(/<script>([\s\S]+?)<\/script>/)[1];
  const data=source.match(/<script id="data" type="application\/json">([\s\S]+?)<\/script>/)[1];
  const handlers={}, windowHandlers={}, downloads=[], objects=[], nodes={};
  const location={hash:route||''};
  let focused='';
  const attrs = s => Object.fromEntries([...s.matchAll(/([a-z0-9-]+)="([^"]*)"/g)].map(m=>[m[1],m[2]]));
  function element(id,tagName='DIV') {
    const classes=new Set();
    let html='';
    const obj={
      id, tagName, dataset:{}, value:'', textContent:'', hidden:false, disabled:false, clientHeight:0,scrollHeight:0,
      setAttribute(k,v) {this[k]=v;}, removeAttribute(k){delete this[k];},
      classList:{
        toggle(k,value){if(value)classes.add(k);else classes.delete(k);},
        contains(k){return classes.has(k);}
      },
      querySelector() {return null;},
      focus(){focused=id;}, remove(){}, appendChild(){},
      closest(k){return this.tagName==='BUTTON' && k==='button'?this:null;},
      click(){
        if(tagName==='A') downloads.push({name:this.download,data:objects[Number(this.href)]});
        else handlers.click({target:this});
      },
      set innerHTML(content){
        html=content;
        for(const m of html.matchAll(/<(button|select|input|label|textarea|div|span)\b([^>]*?)>/g)){
          const a=attrs(m[2]);
          if(!a.id)continue;
          const part=element(a.id,m[1].toUpperCase());
          part.value=a.value || '';
          part.disabled=/\bdisabled\b/.test(m[2]);
          part.hidden=/\bhidden\b/.test(m[2]);
          if(m[1]==='textarea')part.value=html.slice(m.index+m[0].length).split('</textarea>')[0];
          nodes[a.id]=part;
        }
      },
      get innerHTML(){return html;}
    };
    return obj;
  }
  for(const name of ['mainview','layout','rail','items','count','notice','data','filter','search'])
    nodes[name]=element(name,name==='filter'?'SELECT':name==='search'?'INPUT':'DIV');
  nodes.data.textContent=data;
  const nav=['cases','coverage','handoff'].map(k=>Object.assign(element('','BUTTON'),{dataset:{nav:k}}));
  const document={
    getElementById(id){assert.ok(nodes[id],`Missing element ${id}`);return nodes[id];},
    querySelectorAll(k){assert.equal(k,'[data-nav]');return nav;},
    body:element('body'),
    createElement(tag){return element('',tag.toUpperCase());},
    addEventListener(k,f){handlers[k]=f;}
  };
  const globals={
    document, location, window:{addEventListener(k,f){windowHandlers[k]=f;},scrollTo(){}},
    history:{replaceState(a,b,x){location.hash=x;}},
    URL:{createObjectURL(blob){objects.push(blob);return String(objects.length-1);},revokeObjectURL(){}},
    setTimeout(){return 1;},clearTimeout(){},
    Blob:class Blob {constructor(parts){this.object=JSON.parse(parts.join(''));}}
  };
  vm.runInNewContext(script,globals,{timeout:3500});
  function click(k,n) {
    const keys = [nodes.mainview,nodes.items].flatMap(x=>[...x.innerHTML.matchAll(/<button\b([^>]*)>/g)]);
    const found=keys.find(m=>{
      let a=attrs(m[1]);
      return a['data-action']===k && (n===undefined||a['data-number']===String(n));
    });
    assert.ok(found,`Action ${k} ${n} missing`);
    const a=attrs(found[1]);
    const b=a.id?nodes[a.id]:element('', 'BUTTON');
    if(!a.id) b.disabled=/\bdisabled\b/.test(found[1]);
    b.dataset={action:k,number:a['data-number']};
    b.click();
  }
  function input(id,value) {
    const target=document.getElementById(id);
    target.value=String(value);
    handlers.input({target});
  }
  const screen=()=>nodes.mainview.innerHTML;
  function expect(s){assert.ok(screen().includes(s),`Missing ${s}`);}
  const key=(key,id='mainview')=>handlers.keydown({key,target:nodes[id],preventDefault(){}});
  return {screen,nodes,downloads,expect,click,input,location,key,focused:()=>focused,
    nav(k){nav.find(x=>x.dataset.nav===k).click();},
    jump(path){location.hash=path;windowHandlers.hashchange();},
    record:()=>downloads.at(-1).data.object};
}

const generic=process.argv[2]==='--casebook';
if(process.argv.length>2 && !generic)throw Error('Unknown harness option');
const escapeText=value=>String(value??'').replace(/[&<>"']/g,ch=>(
  {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'})[ch]);
const source=fs.readFileSync(0,'utf-8');
const rec=JSON.parse(source.match(/<script id="data" type="application\/json">([\s\S]+?)<\/script>/)[1]);
const records=rec.snapshot.book.cases;
const u=ui(source);
const {expect,click,input,nav,nodes,screen}=u;
const drafts=[];
assert.equal(nodes.count.textContent,`${records.length} of ${records.length}`);
if(!records.length) {
  expect('No cases in this snapshot');nav('coverage');nav('handoff');click('book');
  assert.deepEqual(u.record(),rec.snapshot);
} else {
  assert.equal(u.location.hash,'#case/'+records[0].id+'/evidence');
  for(const [j,c] of records.entries()) {
    click('case',j);
    assert.ok(!screen().includes('<img') && !screen().includes('<script'));
    assert.equal(u.location.hash,'#case/'+c.id+'/evidence');
    expect(escapeText(c.title));expect(escapeText(c.counter));expect(escapeText(c.verdict));
    if(c.chart?.type==='arms'){
      for(const [i,g] of c.chart.groups.entries()) {click('scene',i);expect(escapeText(g.note));}
    }
    if(generic) {
      switch(c.chart?.type){
        case 'facts':
          for(const row of c.chart.rows){expect(escapeText(row.label));expect(escapeText(row.value));}
          break;
        case 'budget':
          for(const [k,panel] of c.chart.panels.entries()){
            click('scene',k);expect(panel.adaptive.ticks.toLocaleString('en-US'));
          }
          break;
        case 'duration':
          for(const r of c.chart.rows)expect(escapeText(r.field));
          break;
        case 'time':
          for(const r of c.chart.points){expect(escapeText(r[1]));expect(escapeText(r[2]));}
          break;
      }
    } else {
    if(c.chart?.type==='budget'){click('scene',0);expect('319,210');click('scene',1);expect('291,713');}
    if(c.chart?.type==='duration'){expect('additional fields');expect('Longer wins');expect('intact failure');}
    if(c.chart?.type==='time'){expect('3,535');expect('Expression');}
    if(c.chart?.type==='facts'){expect('Observed &amp; checked');expect('&lt;/script&gt;');}
    }
    click('sources');expect('Evidence index');
    for(const source of c.sources||[]){expect(escapeText(source.path));expect(escapeText(source.sha256));}
    click('one');
    assert.deepEqual(u.record(),{revision:rec.snapshot.revision,evidence:c});
    click('test');expect('Competing explanations');
    for(const rival of c.rivals)expect(escapeText(rival));
    for(const arm of c.proposal.arms)expect(escapeText(arm));
    click('review');expect('Local draft');
    assert.equal(nodes.export.disabled,true);
    const count=u.downloads.length;click('export');assert.equal(u.downloads.length,count);
    input('note','Consider <img src=x> & the other arm.');assert.equal(nodes.export.disabled,false);
    input('groups',0);assert.equal(nodes.export.disabled,true);
    input('groups',1.5);assert.equal(nodes.export.disabled,true);
    input('groups',33);assert.equal(nodes.export.disabled,true);
    const groups=generic?Math.min(2,Math.floor(rec.config.ceiling/(c.proposal.arms.length*c.proposal.upper_ticks_per_arm))):2;
    assert.ok(groups>0);
    input('range',groups);assert.equal(nodes.export.disabled,false);assert.equal(nodes.groups.value,String(groups));
    assert.ok(nodes.totals.innerHTML.includes((groups*c.proposal.arms.length*c.proposal.upper_ticks_per_arm).toLocaleString('en-US')));
    input('previous','stale');assert.equal(nodes.export.disabled,true);
    input('previous','f'.repeat(64));assert.equal(nodes.export.disabled,false);
    click('export');drafts.push(u.record());
    assert.equal(u.record().case,c.id);
    assert.equal(u.record().groups,groups);
    assert.equal(u.record().previous,'f'.repeat(64));
    input('previous','');
    for(const action of ['park','narrow','instrument']){
      input('action',action);assert.equal(nodes.budget.hidden,true);click('export');
      assert.equal(u.record().action,action);assert.equal(u.record().operation,null);
      assert.equal(u.record().groups,0);drafts.push(u.record());
    }
    nav('handoff');expect('Notes in this tab');click('draft',j);
    expect('Consider &lt;img src=x&gt; &amp; the other arm.');click('reset');assert.equal(nodes.export.disabled,true);
  }
  click('case',0);click('list');assert.equal(u.focused(),'search');
  input('search','zzz-no-such-observation-zzz');expect('No matches');click('clear');
  u.key('Escape','search');assert.equal(nodes.layout.classList.contains('open'),false);
  u.key('/');assert.equal(u.focused(),'search');u.key('Escape','search');
  if(records.length>1){
    u.key('j');assert.equal(u.location.hash,'#case/'+records[1].id+'/evidence');
    u.key('k');assert.equal(u.location.hash,'#case/'+records[0].id+'/evidence');
    click('forward');click('back');
    if(!generic){
    input('search',records[1].title);
    assert.equal(u.location.hash,'#case/'+records[1].id+'/evidence');
    input('search','');
    input('filter',1);assert.equal(nodes.count.textContent,`1 of ${records.length}`);
    input('filter','');
    }
  }
  if(generic){
    input('search',records[0].id);assert.ok(nodes.items.innerHTML.includes(escapeText(records[0].id)));
    input('search','');
    [...new Set(records.map(x=>x.category))].forEach((tag,k)=>{
      input('filter',k);
      const n=records.filter(x=>x.category===tag).length;
      assert.equal(nodes.count.textContent,n+' of '+records.length);
    });
    input('filter','');
  }
  nav('coverage');expect('search cover?');
  if(rec.snapshot.book.cohorts?.some(c=>c.attention)){
    if(!generic){click('cohort',1);expect('Cohort B');expect('Blind draw');}
    else for(const [k,c] of rec.snapshot.book.cohorts.entries()){
      click('cohort',k);expect('Cohort '+escapeText(c.cohort));
      if(c.attention?.budgets?.hash)expect('Blind draw');
    }
  }
  nav('handoff');click('book');assert.deepEqual(u.record(),rec.snapshot);
  const fragment='#case/'+records[0].id+'/sources';
  u.jump(fragment);expect('Evidence index');
  const second=ui(source,fragment);second.expect('Evidence index');
}
process.stdout.write(JSON.stringify(drafts));
