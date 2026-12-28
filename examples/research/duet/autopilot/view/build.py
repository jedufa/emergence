"""Build the stand-alone, read-only browser for completed survey snapshots."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

KEYS = "seed living carriers response_n response_d forecast behavioral end restricted dev_ticks".split()
WAVES = ("screen", "prioritize", "audit-sample", "reference")
GOALS = ("replicated_error", "field_sensitive", "repeated_loss", "benefit")


def read(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def table(path):
    if path.is_file():
        with path.open(encoding="utf-8", newline="") as stream:
            yield from csv.DictReader(stream)


def cohort(path, panel):
    data = {}
    for row in table(path):
        item = {k: int(row[k]) if row[k] else None for k in KEYS}
        if item["seed"] in data:
            raise ValueError(f"Duplicate origin in {path}")
        data[item["seed"]] = item
    if not data:
        raise ValueError(f"Empty survey {path}")

    adaptive = read(panel / "adaptive.json")
    comparison = read(panel / "comparison.json")
    selected = {int(r["seed"]): r["selection"] for r in table(panel / "selected.csv")}
    journal = panel / "journal"
    head = read(journal / "journal.json").get("head", {})
    design = head.get("spec", {}).get("design", {})
    if design and design["survey"] != hashlib.sha256(path.read_bytes()).hexdigest():
        raise ValueError(f"Panel belongs to another survey: {panel}")
    for seed in set(map(int, adaptive.get("decisions", {}))) | set(design.get("origins", [])):
        selected.setdefault(seed, "panel")
    for seed, reason in selected.items():
        if reason not in ("original", "response", "audit", "panel") or not data[seed]["living"]:
            raise ValueError(f"Unknown selection or nonentrant in {panel}")
        data[seed]["selection"] = reason
    for seed, d in adaptive.get("decisions", {}).items():
        data[int(seed)]["flags"] = [k for k in GOALS if d[k]]
        data[int(seed)]["observed"] = d["observed"]

    pairs = {}
    for i in range(1, head.get("count", 0) + 1):
        event = read(journal / f"{i:012d}.json")["event"]
        if event["kind"] != "done":
            continue
        stage, batch = event["key"], event["data"]
        wave = WAVES.index(stage)
        for j, (seed, f) in enumerate(batch["query"]):
            if (seed, f) in pairs:
                raise ValueError("Repeated journal pair")
            a, b = [batch["observations"][f"{seed}_{f}_{m}"] for m in (0, 8)]
            pairs[seed, f] = dict(field=f, wave=wave, audit=wave == 2 and j >= len(batch["query"])-2,
                                  intact=a["end"], restricted=b["end"], ticks=a["ticks"]+b["ticks"])
    saved = set()
    for r in table(panel / "pairs.csv"):
        key = int(r["seed"]), int(r["field"])
        x = {k: int(r[k]) for k in ("field", "intact", "restricted", "ticks")}
        if key in saved or key in pairs and any(pairs[key][k] != v for k, v in x.items()):
            raise ValueError(f"Inconsistent summary for {key}")
        saved.add(key)
        pairs.setdefault(key, dict(**x, wave=None))
    if saved and saved != set(pairs):
        raise ValueError("Incomplete pair table")
    for (seed, f), measurement in pairs.items():
        data[seed].setdefault("pairs", []).append(measurement)
    if saved and comparison and len(saved) != comparison["full"]["pairs"]:
        raise ValueError("Full panel count differs from pair table")
    if adaptive and head:
        for seed, d in adaptive["decisions"].items():
            subset = [p for p in data[int(seed)].get("pairs", []) if p["wave"] in (0, 1, 2)]
            if len(subset) != d["observed"]:
                raise ValueError(f"Stage count differs for origin {seed}")
    if comparison and adaptive and comparison["adaptive"] != adaptive["metrics"]:
        raise ValueError("Adaptive snapshot differs from comparison")
    return dict(name=path.parent.name, rows=list(data.values()), metrics=adaptive.get("metrics"),
                comparison=comparison or None, complete=bool(saved and comparison),
                stages=bool(head) and all(x["wave"] is not None for x in pairs.values()))


def build(root, out):
    cohorts = [cohort(p, root / "panels" / p.parent.name)
               for p in sorted((root / "samples").glob("*/origins.csv"))]
    if not cohorts:
        raise ValueError("No complete survey under samples/*/origins.csv")
    raw = json.dumps(cohorts, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    out.write_text(PAGE.replace("/*DATA*/", raw.replace("<", r"\u003c")), encoding="utf-8")
    print(f"{out}: {len(cohorts)} cohorts, {sum(len(c['rows']) for c in cohorts)} origins")


PAGE = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<title>Emergence • Investigation review</title>
<style>
*{box-sizing:border-box} :root{--ink:#172e3c;--muted:#526572;--line:#d6e0e3;--soft:#f3f6f7;--teal:#086859;--amber:#9a4806}
body{margin:0 auto;padding:24px clamp(14px,4vw,48px) 40px;max-width:1220px;color:var(--ink);background:#fafbfb;font:15px/1.45 system-ui,sans-serif;font-variant-numeric:tabular-nums}
h1,h2,h3,p{margin:0} h1{font-size:clamp(22px,3vw,32px);letter-spacing:-.04em}h2{font-size:21px;line-height:1.28;letter-spacing:-.02em}h3{font-size:15px}
small,.small{font-size:13px;color:var(--muted)}p{margin-top:6px}label,summary{font-weight:600}summary{cursor:pointer} button,input,select{font:inherit;color:inherit;background:white;border:1px solid #b9c9cf;padding:9px 10px;min-height:42px;border-radius:7px;min-width:0}
button,select{cursor:pointer}button{text-align:left}button:hover,select:hover{background:#edf4f3}button:focus-visible,select:focus-visible,input:focus-visible,summary:focus-visible{outline:3px solid #228dba;outline-offset:1px}
.between,header{display:flex;gap:12px;align-items:center;justify-content:space-between;flex-wrap:wrap}
header{margin-bottom:18px}#cohort{margin-left:5px}#totals{padding:10px 0;margin-bottom:8px;display:flex;flex-wrap:wrap;gap:6px 24px;border-block:1px solid var(--line)}
#goals{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin:12px 0}
#goals button{display:flex;flex-direction:column;justify-content:space-between;gap:4px;padding:12px 14px;border-color:var(--line)}
#goals b{font-size:22px}#goals span{font-size:14px;font-weight:600}
#goals button[aria-pressed=true],.current{background:#e5f4f0;border-color:var(--teal)}
details{margin-top:9px}#compare{margin-bottom:20px}#compare summary{font-size:14px}
main{display:grid;grid-template-columns:minmax(244px,30%) minmax(0,1fr);gap:18px;align-items:start}
aside,article{background:white;border:1px solid var(--line);border-radius:11px;padding:17px}
aside{padding:13px}#filter,#search{display:block;width:100%;margin-top:8px}#results{margin:10px -4px 0;max-height:590px;overflow:auto;overscroll-behavior:contain}
#results button{display:block;width:100%;border:1px solid transparent;padding:8px 9px;min-height:48px}
#results .current{border-color:var(--teal)}#results small{display:block;margin-top:1px}#results .small{padding:10px}
article{min-width:0}article>section{border-top:1px solid var(--line);margin-top:16px;padding-top:14px}
#detail:focus{outline:none}.teal{color:var(--teal)}.amber{color:var(--amber)}
.legend{display:flex;flex-wrap:wrap;gap:9px 20px;margin-top:12px}.legend b{font-size:18px}
table{width:100%;border-collapse:collapse;font-size:14px;margin:8px 0 2px}
th,td{text-align:right;padding:8px 7px;border-bottom:1px solid #e6ebed;white-space:nowrap}th{font-size:12px;color:var(--muted);font-weight:600}td:first-child,th:first-child{text-align:left}
.scroll{overflow-x:auto}.panel td:first-child{border-left:3px solid var(--teal)}.panel .ref td:first-child{border-left-color:#9cabb2}.ref,.pending{background:var(--soft)}.panel .pending td:first-child{border-left-color:#9cabb2}
output{display:block}footer{margin-top:20px}#over:empty,#compare:empty,#goals:empty{display:none}.em{font-weight:600}
@media(max-width:740px){body{padding-top:14px}main{display:block}article{margin-top:12px;padding:14px}#results{max-height:145px}#goals{grid-template-columns:1fr 1fr;gap:6px}#goals button{padding:9px}#goals b{font-size:18px}#goals span{font-size:13px}#totals{display:grid;grid-template-columns:1fr 1fr;gap:5px 12px}td,th{padding:7px 3px;font-size:12px}.panel td,.panel th{padding:7px 3px;font-size:12px}.legend{gap:8px 12px}.panel .tick{display:none}header{gap:6px;margin-bottom:10px}h2{font-size:18px}#cohort{padding:6px}}
</style></head>
<body>
<header><div><small>Emergence / W32 memory study</small><h1>Investigation review</h1></div>
<label>Cohort <select id="cohort"></select></label></header>
<div id="totals"></div>
<p class="small" id="over"></p>
<div id="goals"></div><div id="compare"></div>
<main><aside><div class="between"><h3>Origins</h3><span class="small" id="count"></span></div>
<select id="filter" aria-label="Filter origins"></select>
<input type="search" inputmode="numeric" id="search" placeholder="Find a founder seed" aria-label="Find a founder seed">
<div id="results"></div></aside>
<article id="detail" tabindex="-1" aria-live="polite"></article>
</main><footer class="small">Each origin is one founder history. Alternative food fields reuse the same population at tick 57,600. Counts across questions can overlap. This snapshot makes no claim beyond the measured fields.</footer>
<script>
'use strict';
const data=/*DATA*/;
const $=id=>document.getElementById(id), num=x=>x.toLocaleString('en-US');
const goals=['replicated_error','field_sensitive','repeated_loss','benefit'];
const names=['Repeated forecast error','Field changed outcome','Repeated restriction loss','Restriction helped'];
const meaning=['A wrong carrier forecast stays wrong on at least two more fields.',
'At least one field changes intact survival relative to the original.',
'Intact survives and restricted dies on at least two other fields.',
'Restricted survives while intact dies on at least one other field.'];
const carrierError=r=>!!r.living&&!!r.forecast!==!!r.end;
const error=r=>carrierError(r)||(!!r.living&&!!r.behavioral!==!!r.end);
const fmt=x=>x===null?'—':num(x), pred=x=>x?'Survive':'Die out';
const percent=(n,d)=>d?(100*n/d).toFixed(1)+'%':'No probes';
let c,rows,focus;
function signals(r,seq){
 const wins=seq.filter(p=>p.intact).length,loss=seq.filter(p=>p.intact&&!p.restricted).length;
 const flips=seq.filter(p=>!!p.intact!==!!r.end).length;
 const flags=[carrierError(r)&&seq.length-flips>=2,flips>0,loss>=2,seq.some(p=>p.restricted&&!p.intact)];
 return {wins,loss,flips,ids:goals.filter((k,i)=>flags[i])};
}
function classify(r){
 const pairs=r.pairs||[],a=signals(r,pairs.filter(p=>p.wave!==null&&p.wave<3)),full=signals(r,pairs);
 const known=r.flags||a.ids,late=c.complete&&r.flags?full.ids.filter(k=>!known.includes(k)):[];
 return {...r,pairs,a,full,known,late};
}
function options(){
 const f=[['panel','Selected for follow-up',r=>r.selection],['late','Missed in adaptive review',r=>r.late.length],
 ['errors','Either forecast wrong',error],['false','False alarm · carriers',r=>carrierError(r)&&!r.end],
 ['miss','Missed survivor · carriers',r=>carrierError(r)&&r.end],['survived','Original survivors',r=>r.end],
 ['empty','No adaptive signal',r=>r.flags&&!r.known.length],['unselected','Entrants outside panel',r=>c.metrics&&r.living&&!r.selection],
 ['entrants','Reached challenge',r=>r.living],['early','Extinct before challenge',r=>!r.living],['all','All starts',()=>true]];
 if(c.metrics) goals.forEach((g,i)=>f.push([g,names[i],r=>r.known.includes(g)||r.late.includes(g)]));
 return f;
}
function setCohort(){
 c=data[+$('cohort').value];rows=c.rows.map(classify);focus=null;
 const count=fn=>rows.filter(fn).length,selected=count(r=>r.selection);
 $('totals').innerHTML=[[rows.length,'starts'],[count(r=>!r.living),'early extinctions'],[count(r=>r.living),'entered challenge'],[count(r=>r.end),'survived intact'],[count(error),'origins with a wrong forecast']].map(([n,t])=>'<span><b>'+num(n)+'</b> '+t+'</span>').join('');
 $('over').textContent=(c.metrics?selected+' selected origins · '+c.metrics.pairs+' adaptive pairs. '+(c.complete?'Counts below show adaptive detections / full-panel detections.':'Reference panel incomplete.'):(selected?'Follow-up in progress. No final adaptive decisions yet.':'Survey only. No follow-up panel recorded.'));
 $('goals').replaceChildren();$('compare').replaceChildren();
 if(c.metrics){
  goals.forEach((g,i)=>{
   const card=document.createElement('button'),v=c.metrics[g],all=c.complete?c.comparison.full[g]:null;
   card.innerHTML='<span>'+names[i]+'</span><b>'+v+(all===null?'':' / '+all)+'</b><small>'+(all===null?'Adaptive only':all===0?'None observed':(all-v)+' missed by pilot')+'</small>';
   card.title=meaning[i];card.onclick=()=>{ $('filter').value=$('filter').value===g?'panel':g;reset(); };$('goals').append(card);
  });
  const body=c.comparison?Object.entries({adaptive:'Adaptive',fixed:'Two per origin',high_share:'Highest shares',full:'Full panel'}).map(([k,t])=>{
   const m=c.comparison[k];return '<tr><td>'+t+'</td>'+['pairs','ticks',...goals].map(g=>'<td>'+num(m[g])+'</td>').join('')+'</tr>';
  }).join(''):'';
  $('compare').innerHTML='<details><summary>How the pilot decided'+(body?' · compare allocations':'')+'</summary>'+
    (body?'<div class="scroll"><table><thead><tr><th>Plan</th><th>Pairs</th><th>Ticks</th><th>Errors</th><th>Switches</th><th>Losses</th><th>Benefits</th></tr></thead><tbody>'+body+'</tbody></table></div>':'')+
    '<p class="small">Cards count origins detected during adaptive screening / in the full panel, when available. Alternative allocations reuse the same observations. Equal pair counts can cost different numbers of ticks.</p>'+
    meaning.map((t,i)=>'<p class="small"><b>'+names[i]+'.</b> '+t+'</p>').join('')+'</details>';
 }
 $('filter').replaceChildren(...options().map(([k,t,fn])=>new Option(t+' ('+count(fn)+')',k)));
 $('filter').value=selected?'panel':count(error)?'errors':count(r=>r.living)?'entrants':'all';reset();
}
function reset(){$('search').value='';focus=null;renderList()}
function status(r){
 if(!r.living)return 'Extinct in development';
 if(r.late.length)return 'Reference found more';
 if(carrierError(r))return r.end?'Missed survivor':'False alarm';
 if(error(r))return 'Response forecast wrong';
 if(r.known.length)return names[goals.indexOf(r.known[0])];
 return r.end?'Survived intact':r.flags?'No signal in screen':r.selection?'Follow-up pending':'Extinct in challenge';
}
function renderList(){
 const filter=$('filter').value,rule=options().find(v=>v[0]===filter)[2];
 const list=rows.filter(r=>rule(r)&&String(r.seed).includes($('search').value.trim()));
 list.sort((a,b)=>b.late.length-a.late.length||Number(error(b))-Number(error(a))||b.known.length-a.known.length||b.end-a.end);
 if(!list.includes(focus))focus=list[0];
 $('count').textContent=num(list.length)+' shown';
 [...$('goals').children].forEach((el,i)=>el.setAttribute('aria-pressed',String(filter===goals[i])));
 const container=$('results');container.replaceChildren();container.scrollTop=0;
 for(const r of list){
  const button=document.createElement('button');button.className=r===focus?'current':'';
  button.setAttribute('aria-pressed',String(r===focus));
  button.innerHTML='<b>'+r.seed+'</b><small class="'+(r.late.length?'amber':r.known.length?'teal':'')+'">'+status(r)+'</small>';
  button.onclick=()=>{
   const old=container.querySelector('.current');
   if(old){old.className='';old.setAttribute('aria-pressed','false')}
   button.className='current';button.setAttribute('aria-pressed','true');focus=r;detail();
  };
  container.append(button);
 }
 if(!list.length)container.innerHTML='<div class="small">No matching origins</div>';
 detail();
}
function question(r){
 if(!r.living)return 'Extinction before the challenge';
 if(r.late.length)return 'What did the adaptive screen miss?';
 if(carrierError(r))return r.end?'Why did this population survive below the carrier cutoff?':'Why did this population die despite meeting the carrier cutoff?';
 if(error(r))return 'Why did the response forecast fail?';
 if(r.full.flips)return 'Does survival depend on the food field?';
 if(r.full.loss||r.end&&!r.restricted)return 'Does survival depend on the third reading?';
 if(r.full.ids.includes('benefit')||!r.end&&r.restricted)return 'When did the restriction help?';
 return r.selection?'Did the original outcome repeat?':'What happened on the original field?';
}
function detail(){
 const r=focus,box=$('detail');
 if(!r){box.innerHTML='<h3>No matching origin</h3><p class="small">Change the filter or clear the seed search.</p>';return}
 let html='<div class="between"><b class="small">Founder '+r.seed+'</b><small>'+status(r)+'</small></div><h2 style="margin-top:7px">'+question(r)+'</h2>';
 if(!r.living){
  box.innerHTML=html+'<p>Extinction at tick '+num(r.dev_ticks)+'. The population never entered the challenge at tick 57,600. Neither forecast nor challenge pair was evaluated.</p>';return;
 }
 const priority=error(r)?'At least one forecast failed.':r.end||r.restricted?'At least one original branch survived.':'Both branches died. Distance to the one-third cutoff broke ties.';
 const why={original:'Priority selection. '+priority,
  response:'One of the two strongest signed responses among the remaining entrants.',
  audit:'One of two outcome-blind selections from the remaining entrants.',
  panel:'Chosen for follow-up. Selection category unavailable.'};
 html+='<p>'+ (r.selection?why[r.selection]||why.panel:c.metrics?'Outside the selected panel. Only the original challenge is available.':'Survey recorded. No follow-up selection recorded.')+'</p>';
 html+='<section><h3>Original field</h3><div class="legend"><span><b>'+r.living+'</b> at entry</span><span><b>'+fmt(r.end)+'</b> intact</span><span><b>'+fmt(r.restricted)+'</b> restricted</span></div>'+
 '<p class="small">Agents alive at entry and at tick 72,000. Restriction replaces the third energy reading with the second when scoring actions.</p>'+
 '<div class="scroll"><table><thead><tr><th>Forecast</th><th>Observed</th><th>Prediction</th><th>Check</th></tr></thead><tbody>'+
 [[r.forecast,'Carriers ≥ ⅓',r.carriers+' / '+r.living],[r.behavioral,'Response ≥ ¼', percent(r.response_n,r.response_d)]].map(([flag,label,obs])=>
 '<tr><td>'+label+'</td><td>'+obs+'</td><td>'+pred(flag)+'</td><td>'+(flag===+!!r.end?'Agreed':'<b class="amber">Wrong</b>')+'</td></tr>').join('')+
 '</tbody></table></div></section>';
 if(r.selection||r.pairs.length){
  html+='<section><h3>Other food fields</h3>';
  const labels=ids=>ids.map(k=>names[goals.indexOf(k)]).join(' · ');
  if(r.flags)html+='<p class="teal"><b>Adaptive decision · '+r.observed+' '+(r.observed===1?'pair':'pairs')+'</b></p><p>'+ (labels(r.flags)||'No review condition met.')+'</p>';
  if(r.late.length)html+='<p class="amber"><b>Found after screening</b> · '+labels(r.late)+'</p>';
  if(r.pairs.length){
   const alive=n=>n?'<b>'+n+'</b>':'0';
   const stage=p=>p.wave===null?'Unknown':p.audit?'Coverage':['Screen','Priority','Recheck','Reference'][p.wave];
   if(c.stages){
    const steps=[],prior=[];
    for(const p of r.pairs.filter(p=>p.wave<3)){
     const earlier=signals(r,prior),open=carrierError(r)&&!earlier.ids.includes('replicated_error');
     const reason=p.wave===0?'All selected origins received one pair.':p.audit?'Reserved for coverage among the least tested.':
      open?'The original carrier forecast error still needed a repeat.':
      earlier.loss===1?'One loss under restriction needed a repeat.':
      earlier.ids.includes('benefit')?'A restricted copy had survived where the intact copy died.':
      earlier.flips?'An earlier field changed intact survival.':
      r.end?'Original survival gave this origin priority.':'Ranked by proximity to the cutoff and prior coverage.';
     steps.push('<p class="small"><b>'+stage(p)+'</b> · '+reason+'</p>');prior.push(p);
    }
    html+='<details><summary class="small">Why these follow-ups?</summary>'+steps.join('')+'</details>';
   }
   const subtitle=c.stages?'Green edge shows adaptive tests. Grey rows were measured later to check for misses.':'Missing stage records. Unassigned measurements are marked unknown.';
   html+='<p class="small">'+subtitle+' Final counts show living agents.</p>'+
   '<div class="scroll"><table class="panel"><thead><tr><th>Stage</th><th>Field</th><th>Intact</th><th>Restricted</th><th class="tick">Pair ticks</th></tr></thead><tbody>'+
   r.pairs.map(p=>'<tr class="'+(p.wave===3?'ref':p.wave===null?'pending':'')+'"><td>'+stage(p)+'</td><td>'+p.field+'</td><td>'+alive(p.intact)+'</td><td>'+alive(p.restricted)+'</td><td class="tick">'+num(p.ticks)+'</td></tr>').join('')+
   '</tbody></table></div><p class="small">Across '+r.pairs.length+' recorded pairs, intact survival differed from the original in '+r.full.flips+'. Restriction removed survival in '+r.full.loss+'.</p>';
  }else html+='<p class="small">No field-level measurements in this snapshot.</p>';
  html+='</section>';
 }
 box.innerHTML=html;
}
$('cohort').replaceChildren(...data.map((o,i)=>new Option(o.name,i)));
$('cohort').onchange=setCohort;$('filter').onchange=reset;$('search').oninput=renderList;
setCohort();
</script></body></html>'''


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=Path("Review.html"))
    args = parser.parse_args()
    build(args.root, args.out)
