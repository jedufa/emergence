// Optional Node 22+ smoke test of the offline data bindings. No browser APIs beyond
// Canvas2D are needed. Enable --png with @napi-rs/canvas to inspect the actual boards.
const fs=require("node:fs"), vm=require("node:vm"), assert=require("node:assert/strict");
const html=fs.readFileSync(process.argv[2],"utf8");
const out=process.argv[3]==="--png";
function element(){
 return {children:[],textContent:"",innerHTML:"",attrs:{},append(e){this.children.push(e)},
 setAttribute(k,v){this.attrs[k]=String(v)},addEventListener(){},click(){this.onclick()}};
}
const els=Object.fromEntries(Array.from(html.matchAll(/ id="(\w+)"/g),v=>[v[1],element()]));
els.examples.children=[element(),element(),element()];
els.speed.value="24";
els.family=element();
for(const k of ["view0","view1","chart"]){
 const h=k==="chart"?120:960;
 if(out) els[k]=require("@napi-rs/canvas").createCanvas(960,h);
 else els[k].getContext=()=>new Proxy({},{get:(obj,key)=>()=>{}});
 els[k].clientWidth=480;els[k].clientHeight=h/2;
 els[k].getBoundingClientRect=()=>({left:0,top:0,width:480,height:h/2});
}
let request=null;
const doc={getElementById:k=>els[k],createElement:()=>element(),addEventListener(){}};
const context=vm.createContext({document:doc,window:element(),performance,DecompressionStream,atob,
  Blob,Response,requestAnimationFrame:f=>{request=f},console});
const src=html.match(/<script>([\s\S]+?)<\/script>/)[1];
const evaluate=text=>vm.runInContext(text,context);
const save=t=>{
 if(out)for(const k of ["view0","view1","chart"])fs.writeFileSync(k+"-"+t+".png",els[k].toBuffer("image/png"));
};
(async()=>{
 await evaluate(src);
 assert.equal(els.loading.hidden,true,els.loading.textContent);
 assert.equal(els.chapters.children.length,10);
 assert.equal(els.clock.textContent,"Tick 8");
 for(const [i,t] of [0,8,58,82,89,179,765,2400,2401,4800].entries()){
   els.chapters.children[i].click();
   assert.equal(evaluate("tick"),t);
   if(t===82)assert.match(els.person.innerHTML,/462 of 462/);
   if(t===0||t===8||t===82||t===765||t===2401||t===4800) save(t);
   if(t===4800){
     assert.match(els.pop0.textContent,/Extinct/);
     assert.match(els.pop1.textContent,/462/);
   }
 }
 assert.equal(evaluate("worlds[1].line.size"),2638);
 assert.equal(evaluate("[...worlds[1].line].filter(v=>v<=256).length"),9);
 assert.equal(evaluate("worlds[1].line.has(257)"),false);
 assert.equal(evaluate("worlds[1].line.has(268)"),true);
 for(let k=0;k<2;k++){
   let f=evaluate("worlds["+k+"].frames");
   assert.equal(f.length,k?4801:766);
   assert.equal(f.reduce((n,x)=>n+x.b,0),k?9818:25);
   assert.equal(f.reduce((n,x)=>n+x.d,0),k?9612:281);
 }
 els.prev.click();assert.equal(evaluate("tick"),4799);
 els.next.click();els.play.click();request(evaluate("stamp")+500);els.play.click();
 assert.equal(evaluate("tick"),12);
 els.chapters.children[1].click();
 els.view1.onclick({currentTarget:els.view1,clientX:21.5*15,clientY:9.5*15});
 assert.match(els.person.innerHTML,/#18/);
 els.line.checked=true;els.line.onchange();
 els.scrub.value="3000";els.scrub.oninput({target:els.scrub});
 assert.equal(evaluate("tick"),3000);
 els.labTab.click();
 assert.equal(els.world.hidden,true);
 for(const [i,v] of [-5,0,1].entries()){
   els.examples.children[i].click();
   assert.equal(Number(els.u2.textContent),v);
   els.a.value="851";els.a.oninput();
   assert.equal(Number(els.u2.textContent),v);
   assert.match(els.sample.textContent,/HYPOTHETICAL/);
   els.c.value="0";els.c.oninput();
   assert.equal(Number(els.u2.textContent),-Number(els.b.value));
   els.reset.click();assert.match(els.sample.textContent,/RECORDED/);
 }
 els.worldTab.click();assert.equal(els.lab.hidden,true);
 console.log("Both recordings, ancestry, census, stepping, playback, selection and calculator passed.");
})().catch(err=>{console.error(err); process.exitCode=1;});
