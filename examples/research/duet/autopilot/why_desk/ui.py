"""Progressive enhancement. The full record remains readable without JavaScript."""
JS = r"""
(() => {
  'use strict';
  const byId = id => document.getElementById(id);
  const links = Array.from(document.querySelectorAll('.case-link'));
  const all = links.map(a=>byId(a.getAttribute('href').slice(1)));
  const selected = () => all.findIndex(x=>'#'+x.id===location.hash);
  let current = Math.max(0,selected());
  let matches = links.map((x,i)=>i);
  const search = byId('find'),filter = byId('kind'),layout=byId('layout');
  function toggleList(open) {
    layout.classList.toggle('open',open);
    byId('list').setAttribute('aria-expanded',String(open));
    byId('list').textContent=open?'Hide list':'Cases';
    if(open) search.focus();
  }
  function show(i,move=false) {
    current=i;
    const pos=matches.indexOf(i);
    all.forEach((card,j)=>{
      card.hidden=i!==j;
      if(j===i)links[j].setAttribute('aria-current','page');
      else links[j].removeAttribute('aria-current');
    });
    byId('position').textContent=matches.length?`${pos+1} of ${matches.length}`:'0 selected';
    byId('count').textContent=`${matches.length} of ${all.length}`;
    byId('prev').disabled=pos<=0;
    byId('next').disabled=pos<0||pos+1>=matches.length;
    byId('none').hidden=!!matches.length||!all.length;
    byId('clear').hidden=!(search.value||filter.value!=='all');
    if(i<0||!all[i])return;
    if(location.hash!=='#'+all[i].id){
      try {history.replaceState(null,'','#'+all[i].id);} catch {}
    }
    if(move){
      toggleList(false);
      all[i].focus({preventScroll:true});
      const rail=byId('rail');
      if(rail.clientHeight && rail.scrollHeight>rail.clientHeight){
        const rc=links[i].getBoundingClientRect(),rr=rail.getBoundingClientRect();
        if(rc.top<rr.top||rc.bottom>rr.bottom) links[i].scrollIntoView({block:'nearest'});
      }
      window.scrollTo(0,0);
    }
  }
  function update(){
    const q=search.value.toLowerCase().trim(),kind=filter.value;
    matches=[];
    links.forEach((a,i)=>{
      const state=a.dataset.kind;
      const ok=(kind==='all'||kind===state||(kind==='hit'&&state==='stable'))&&a.dataset.search.includes(q);
      a.hidden=!ok;
      if(ok)matches.push(i);
    });
    show(matches.includes(current)?current:(matches[0]??-1));
  }
  function clear(){
    search.value='';filter.value='all';update();
  }
  links.forEach((a,i)=>a.addEventListener('click',e=>{e.preventDefault();show(i,true);}));
  search.addEventListener('input',update);filter.addEventListener('change',update);
  byId('clear').addEventListener('click',clear);
  byId('reset').addEventListener('click',()=>{clear();show(current,true);});
  byId('list').addEventListener('click',()=>toggleList(!layout.classList.contains('open')));
  function step(delta){
    const i=matches[matches.indexOf(current)+delta];
    if(i!==undefined)show(i,true);
  }
  byId('prev').addEventListener('click',()=>step(-1));
  byId('next').addEventListener('click',()=>step(1));
  byId('print').addEventListener('click',()=>window.print());
  window.addEventListener('hashchange',()=>{
    const i=selected();
    if(i>=0){clear();show(i,true);}
  });
  document.addEventListener('keydown',e=>{
    if(e.ctrlKey||e.altKey||e.metaKey)return;
    if(e.key==='Escape'){toggleList(false);return;}
    if(['INPUT','SELECT','TEXTAREA'].includes(e.target.tagName))return;
    if(e.key==='/'){e.preventDefault();toggleList(true);}
    if(e.key==='j')step(1);
    if(e.key==='k')step(-1);
  });
  document.querySelectorAll('.repeats').forEach(section=>{
    const chips=section.querySelectorAll('[data-mode]');
    const rows=section.querySelectorAll('[data-field]');
    chips.forEach(chip=>chip.addEventListener('click',()=>{
      chips.forEach(c=>c.setAttribute('aria-pressed',String(c===chip)));
      let count=0;
      rows.forEach(row=>{
        const mode=chip.dataset.mode,kind=row.dataset.field;
        row.hidden=!(mode==='all'||mode===kind||(mode==='adverse'&&kind!=='match'));
        if(!row.hidden)count++;
      });
      section.querySelector('[data-empty]').hidden=count>0;
    }));
  });
  if(!links.length){
    byId('toolbar').hidden=true;
    byId('rail').hidden=true;
    layout.classList.add('empty');
  }
  document.documentElement.classList.add('enhanced');
  update();
})();
"""
