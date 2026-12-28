/* Test the actual script and generated attributes using a minimal DOM double. No rendering engine. */
'use strict';
const fs=require('node:fs');
const vm=require('node:vm');
const assert=require('node:assert/strict');
const page=fs.readFileSync(0,'utf-8');
const source=page.match(/<script>([\s\S]+?)<\/script>/)[1];
const ids={},listeners={},winHandlers={};
let focused='',prints=0;
function element(attrs,tag){
  const events={},classes=new Set();
  const data=Object.fromEntries(Object.entries(attrs).filter(([k])=>k.startsWith('data-')).map(([k,v])=>[k.slice(5),v]));
  const item={
    tagName:tag.toUpperCase(),id:attrs.id,attributes:attrs,dataset:data,clientHeight:0,scrollHeight:0,
    hidden:'hidden'in attrs, value:attrs.id==='kind'?'all':'',disabled:false,textContent:'',
    setAttribute(k,v){attrs[k]=v;},getAttribute(k){return attrs[k];},removeAttribute(k){delete attrs[k];},
    addEventListener(k,fn){events[k]=fn;},classList:{
      add(k){classes.add(k);},contains(k){return classes.has(k);},toggle(k,b){if(b)classes.add(k);else classes.delete(k);}
    },
    emit(key){events[key]({target:item,preventDefault(){}});},
    click(){if(!item.disabled)item.emit('click');},
    focus(){focused=item.id;}
  };
  if(attrs.id){assert.ok(!ids[attrs.id]);ids[attrs.id]=item;}
  return item;
}
const parse=(s)=>Array.from(s.matchAll(/<([a-z0-9]+)\b([^>]*?)>/g)).map(m=>{
  const attrs=Object.fromEntries(Array.from(m[2].matchAll(/\s([a-z0-9-]+)(?:="([^"]*)")?/g)).map(a=>[a[1],a[2]||'']));
  return element(attrs,m[1]);
});
const elements=parse(page.split('<script>')[0]);
const links=elements.filter(x=>x.attributes.class==='case-link');
const groups=Array.from(page.matchAll(/<section class="box repeats">([\s\S]*?)<\/section>/g)).map(m=>{
  const local=parse(m[1]);
  const keys=key=>local.filter(x=>key in x.dataset);
  return {
    querySelectorAll(k){return keys(k.slice(6,-1));},
    querySelector(k){return keys(k.slice(6,-1))[0];},
    buttons:keys('mode'),rows:keys('field'),empty:keys('empty')[0]
  };
});
const document={
  documentElement:element({},'html'),
  getElementById(id){assert.ok(ids[id],id);return ids[id];},
  querySelectorAll(q){return q==='.case-link'?links:groups;},
  addEventListener(k,f){listeners[k]=f;}
};
const location={hash:''};
const window={scrollTo(){},print(){prints++;},addEventListener(k,f){winHandlers[k]=f;}};
const history={replaceState(a,b,x){location.hash=x;}};
vm.runInNewContext(source,{document,location,history,window},{timeout:2000});
if(!links.length){
  assert.ok(ids.toolbar.hidden && ids.rail.hidden);
  assert.ok(ids['all-note']);
  process.exit(0);
}
const cases=links.map(x=>ids[x.attributes.href.slice(1)]);
assert.equal(location.hash,'#case-1');
assert.ok(ids.prev.disabled);
for(const [i,link] of links.entries()){
  link.click();
  assert.equal(location.hash,link.attributes.href);
  assert.equal(link.attributes['aria-current'],'page');
  assert.equal(focused,cases[i].id);
  assert.equal(cases.filter(c=>!c.hidden).length,1);
}
assert.ok(ids.next.disabled);
for(const mode of ['stable','hit','other','null','all']){
  ids.kind.value=mode;
  ids.kind.emit('change');
  const count=links.filter(link=>mode==='all'||mode===link.dataset.kind||(mode==='hit'&&link.dataset.kind==='stable')).length;
  assert.equal(links.filter(link=>!link.hidden).length,count);
  assert.equal(ids.count.textContent,count+' of '+links.length);
  assert.equal(ids.none.hidden,count>0);
}
ids.find.value='no-matching-origin-xyz';
ids.find.emit('input');
assert.ok(!ids.none.hidden);
ids.reset.click();
assert.equal(ids.find.value,'');
assert.equal(location.hash,'#case-1');
if(links.length>1){
  ids.next.click();assert.equal(location.hash,'#case-2');
  ids.prev.click();assert.equal(location.hash,'#case-1');
  location.hash='#case-2';winHandlers.hashchange();
  assert.equal(cases[1].hidden,false);
  listeners.keydown({key:'k',target:ids.pages});
  assert.equal(cases[0].hidden,false);
}
ids.list.click();
assert.equal(focused,'find');
assert.ok(ids.layout.classList.contains('open'));
listeners.keydown({key:'Escape',target:ids.find});
assert.ok(!ids.layout.classList.contains('open'));
for(const group of groups){
  assert.equal(group.buttons.length,3);
  assert.ok(group.rows.length>0);
  for(const chip of group.buttons){
    chip.click();
    assert.equal(chip.attributes['aria-pressed'],'true');
    const mode=chip.dataset.mode;
    for(const row of group.rows) {
      assert.equal(row.hidden,mode==='all'?false:mode==='failed'?row.dataset.field!=='failed':row.dataset.field==='match');
    }
    assert.equal(group.empty.hidden,group.rows.some(r=>!r.hidden));
  }
}
ids.print.click();assert.equal(prints,1);
process.stdout.write(JSON.stringify({cases:cases.length,repeats:groups.length}));
