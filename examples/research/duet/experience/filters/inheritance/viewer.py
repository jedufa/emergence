"""Build the offline two-mutation viewer from the published tables, or check its bytes."""
import argparse
import csv
from hashlib import sha256
from io import StringIO
import json
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[5]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def evidence():
    sources = {}

    def read(name):
        path = HERE / name
        raw = path.read_bytes()
        sources[path.relative_to(REPO).as_posix()] = sha256(raw).hexdigest()
        return raw.decode("utf-8")

    def table(name):
        return list(csv.DictReader(StringIO(read(name))))

    def integers(name):
        return [{k: int(v) for k, v in row.items()} for row in table(name)]

    def panel(paths, count, exclude=0):
        rows = [x for path in paths for x in table(path)]
        fields = {}
        for x in rows:
            arm = x["arm"]
            group = fields.setdefault(int(x["field"]), {})
            check(arm not in group, "duplicate condition")
            group[arm] = x
        check(len(fields) == count + exclude and
              len({tuple(group) for group in fields.values()}) == 1, "incomplete panel")
        prospective = list(fields)[exclude:]
        counts = {arm: {k for k in prospective if int(fields[k][arm].get("live",
                        fields[k][arm].get("active"))) > 0} for arm in next(iter(fields.values()))}
        return fields, counts

    # Paired survival on fresh keys only. Recalculate both directions and the family correction.
    def tests(name, counts, n):
        saved = table(name + "/contrasts.csv")
        for r in saved:
            a, b = counts[r["first"]], counts[r["second"]]
            wins, losses = len(a-b), len(b-a)
            d = wins + losses
            p = min(1., 2 * sum(comb(d, j) for j in range(min(wins, losses)+1)) / 2**d)
            adjusted = min(1., len(saved)*p)
            check([int(r[k]) for k in ("wins", "losses", "ties", "passed")] ==
                  [wins, losses, n-d, int(adjusted < .05)] and float(r["adjusted"]) == adjusted
                  and float(r["p"]) == p, "test mismatch in " + name)
        return dict(n=n, totals={k: len(v) for k, v in counts.items()}, tests=saved)

    ordinary, base = panel(["data/unedited.csv"], 512, 1)
    draws, varied = panel([f"streams/episodes_{i}.csv" for i in range(4)], 1024)
    first, a = panel(["birth/episodes.csv"], 256, 27)
    confirm, b = panel([f"confirm/episodes_{i}.csv" for i in range(3)], 512)
    last, c = panel(["later/episodes.csv"], 128, 1)
    for cases, skip, start, increment, n in (
            (ordinary, 1, 4200000007, 10853, 512), (draws, 0, 3930000053, 12109, 1024),
            (first, 27, 4190000019, 11909, 256), (confirm, 0, 4180000031, 13709, 512),
            (last, 1, 3910000037, 11807, 128)):
        check(list(cases)[skip:] == [start+increment*i for i in range(n)], "field order")
    panels = [tests("birth", a, 256), tests("confirm", b, 512), tests("later", c, 128),
              tests("streams", varied, 1024)]
    check([list(p["totals"].values()) for p in panels] ==
          [[4, 0, 16, 38, 0], [14, 0, 35, 78, 0, 0], [0, 0, 1, 0, 0], [21, 1, 35, 0]],
          "update interpretation of new field tests")
    h = json.loads(read("history/receipt.json"))
    v = json.loads(read("alternative/receipt.json"))
    left, right = h["field"], v["field"]
    check(h["seed"] == v["source_seed"] == 4082144908 and
          h["sha256"]["source"] == v["sha256"]["varied/source"] and
          len(base["intact"]) == 24 and next(k for k in ordinary if k in base["intact"]) == left
          and varied["varied"] == {right}, "selection")
    check(h["birth"]["changes"] == [[1, 45, 0, 1]] and v["first_draw"] == [0, 0]
          and [1, 45, 0, 1] in v["selected"]["child_changes"]
          and h["birth"]["site"] == v["selected"]["site"] == "edge_0_3", "birth identity")
    for early, later, row3 in (("inherited", "restored", [0, -2, 1]),
                                ("newborn", "actual", [0, -1, 1])):
        expected = [[1, -1], row3]
        check(h["birth"][early]["taps"][2:4] == expected ==
              [row["taps"] for row in v["selected"][later][2:4]], "comparison changed")
    check(v["mask"] == 853 and draws[right]["supplied"]["live"] == "0"
          and ordinary[h["seed"]]["intact"]["live"] == "0", "context controls")
    check(ordinary[left]["intact"]["sha256"] == first[left]["intact"]["sha256"] ==
          h["endpoint_sha256"] and draws[right]["varied"]["sha256"] ==
          last[right]["intact"]["sha256"] == v["varied"]["sha256"], "endpoint identity")
    check(first[left]["undo"]["live"] == last[right]["undo"]["active"] == "0" and
          int(last[right]["undo"]["ticks"]) + v["selected"]["step"] == v["undo"]["end_tick"],
          "undo controls")
    series = []
    for i, sub in enumerate(("history", "alternative")):
        birth = v["selected"] if i else h["birth"]
        event = birth["step" if i else "completed"]
        low = v["minimum"]["step"] if i else h["completed"]["first_minimum"]
        # Normalize the two recorders' names for the same six observations.
        names = ("step live physical positive exact both" if i else
                 "tick live copy1 continuous unchanged both").split()
        rows = [[x[k] for k in names] for x in integers(sub + "/timeline.csv")]
        dates = [x[0] for x in rows]
        check(dates == sorted(set(dates)) and set(range(57600, 72001, 300)) <= set(dates)
              and dates[-1] == 72000, "dates")
        check(all(0 <= exact <= pos <= via <= 2*n and 0 <= both <= n <= 512 and n
                  for _, n, via, pos, exact, both in rows), "invalid observation")
        check(rows[dates.index(event)][2:5] == [1, 1, 1] and
              min(rows, key=lambda x: x[1])[0] == low and
              rows[-1][2] == 2*rows[-1][1] and rows[-1][1] == (v["varied"]["live"] if i else int(first[left]["intact"]["live"])),
              "different trajectory")
        series.append(dict(field=(left, right)[i], child=birth["child"], birth=event, low=low,
                           rows=rows, undo=v["undo"]["end_tick"] if i else int(first[left]["undo"]["end_tick"])))
    check([(x["birth"], x["child"], min(r[1] for r in x["rows"]), x["rows"][-1][1])
           for x in series] == [(57601, 171459, 12, 396), (58289, 171944, 18, 425)],
          "review introductory text")

    dates = [58500, 59400, 61200, 64800, 68400]
    modes = ["intact", "frozen", "frozen_third"]
    keys = [3900000043 + 10211*i for i in range(24)]
    raw = table("timing/episodes.csv")
    outcomes = {(int(r["origin"]), int(r["tick"]), int(r["field"]), r["arm"]): r for r in raw}
    summary = integers("timing/summary.csv")
    check(len(raw) == len(outcomes) == 730 and len(summary) == 10, "timing coverage")
    for x, digest in zip(series, (h["endpoint_sha256"], v["varied"]["sha256"]), strict=True):
        x["forks"] = []
        f = x["field"]
        for t in dates:
            pop, = (r[1] for r in x["rows"] if r[0] == t)
            ref = outcomes[f, t, f, "intact"]
            check(ref["sha256"] == digest and int(ref["initial"]) == pop, "timing control")
            cells = []
            for m in modes:
                arm = [outcomes[f, t, k, m] for k in keys]
                check(all(int(r["initial"]) == pop and r["before"] == ref["before"]
                          and 0 <= int(r["active"]) <= 512 and
                          (int(r["ticks"]) == 72000-t or r["active"] == "0") for r in arm), "fork")
                cells.append([int(r["active"]) for r in arm])
            u, w, z = [{j for j, live in enumerate(arm) if live} for arm in cells]
            row, = (r for r in summary if r["origin"] == f and r["tick"] == t)
            check(row == dict(origin=f, tick=t, initial=pop, intact=len(u), frozen=len(w), third=len(z),
                              intact_only=len(u-w), frozen_only=len(w-u), frozen_over_third=len(w-z),
                              third_over_frozen=len(z-w)), "timing summary")
            x["forks"].append(dict(**row, cells=cells))
    check([[r["intact"] for r in x["forks"]] for x in series] ==
          [[0, 14, 23, 24, 24], [1, 12, 10, 24, 24]] and
          [r["frozen"] for r in summary] == [0, 24, 24, 24, 24, 2, 24, 22, 24, 24]
          and not any(r["third"] for r in summary), "review timing interpretation")
    for name in ("history/README.md", "alternative/README.md", "UNEDITED.md", "FIRST_BIRTH.md",
                 "CONFIRM.md", "STREAMS.md", "LATER.md", "TIMING.md", "viewer.py"):
        read(name)
    return dict(series=series, panels=panels, keys=keys, sources=dict(sorted(sources.items())))


PAGE = r'''<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<title>Two mutations · Emergence</title>
<style>
*{box-sizing:border-box}
:root{--ink:#112f33;--muted:#4b6264;--green:#00695b;--warm:#ab451d;--rule:#d3dcd6;--pale:#e6f2ec;--paper:#fffefa}
body{margin:0;color:var(--ink);background:#f4f4ed;font:17px/1.53 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1100px,93%);margin:auto;padding:18px 0 42px}
h1,h2,h3,p{margin:0}h1,h2{font:normal clamp(40px,6.4vw,80px)/1.02 Georgia,serif;letter-spacing:-.043em;text-wrap:balance}
h1{margin-top:32px}h2{font-size:clamp(30px,4vw,48px);margin:7px 0 14px}
h3{font-size:18px}p{max-width:76ch}p+p{margin-top:12px}
header,.flex,.seg,.nav,.badge,.legend{display:flex;align-items:center;gap:12px}
header,.flex{justify-content:space-between;flex-wrap:wrap}
header{border-bottom:1px solid #9db1ab;padding-bottom:15px}
.badge{font-size:18px;letter-spacing:.13em;color:var(--green);font-weight:780}
.tag,small{font:700 12px/1.3 system-ui,sans-serif;text-transform:uppercase;letter-spacing:.11em;color:var(--green)}
.lead{font-size:clamp(17px,2vw,21px);line-height:1.45;max-width:77ch;margin:15px 0 25px}
.fine,small,summary,.legend{font-size:14px;color:var(--muted)}
small{font-size:11px}
article{margin-top:46px}
.sheet{padding:clamp(14px,2.4vw,28px);border:1px solid var(--rule);border-radius:18px;background:var(--paper)}
button,input,select{font:inherit;color:inherit;min-width:0;cursor:pointer;accent-color:var(--green)}
button,select{border:1px solid #bdcbc6;background:var(--paper);font-size:14px;border-radius:9px;min-height:42px;padding:8px 13px;font-weight:625}
button:disabled{opacity:.42;cursor:default}
button:hover:not(:disabled),select:hover{border-color:var(--green)}
button[aria-pressed=true]{background:var(--ink);color:#fff;border-color:var(--ink)}
:focus-visible{outline:3px solid #df8234;outline-offset:3px}
.seg{gap:4px;padding:4px;border-radius:13px;background:#eef0e9}
.seg button{border:0;background:transparent}
.seg button[aria-pressed=true]{background:var(--ink)}
.seg button:hover:not([aria-pressed=true]){background:#dce7df}
#selection{margin:11px 0 21px}
.board{display:grid;grid-template-columns:minmax(0,1fr) 27%;gap:24px}
.legend{gap:18px;font-weight:620;flex-wrap:wrap}
.legend b{color:var(--green)}.legend strong{color:var(--warm)}
#graph{display:block;width:100%;height:280px;cursor:crosshair;touch-action:pan-y}
.nav{gap:9px;margin:6px 0 11px}.nav input{flex:1}
.nav button{font-size:19px;min-width:44px;padding:2px}
#date{width:128px}.marks{display:flex;gap:6px;flex-wrap:wrap}
.marks button{flex:auto;font-size:13px;min-height:37px;padding:6px 8px}
aside{background:#edf4ee;border-radius:13px;padding:18px;align-self:stretch}
#stats{display:grid;gap:14px;margin:12px 0}
#stats div{border-top:1px solid #c5d6cd;padding-top:8px}
#when,.big{font:normal 36px/1.14 Georgia,serif;font-variant-numeric:lining-nums tabular-nums}
.big{font:650 30px/1.25 system-ui,sans-serif;letter-spacing:-.035em;color:var(--green)}
.warm{color:var(--warm)}.notes{display:grid;grid-template-columns:1fr 1fr;gap:28px;margin-top:22px;border-top:1px solid var(--rule);padding-top:18px}
.notes p,.explain{font-size:16px}
#undo{border-left:3px solid var(--warm);padding-left:16px}
.callout{padding:16px 18px;background:var(--pale);border-radius:12px;max-width:none;margin:17px 0}
table{width:100%;border-collapse:collapse;font-size:15px}
th,td{text-align:right;border-bottom:1px solid var(--rule);padding:11px 7px}
th{text-align:left;font-weight:630}thead th{text-align:right;font-size:13px;color:var(--muted)}
thead th:first-child{text-align:left}tbody th{font-weight:520}
tr:last-child td,tr:last-child th{border-bottom:0}
#paired,#switches{margin-top:20px}
#paired{display:grid;grid-template-columns:1fr 1fr;gap:16px}
#paired h3{margin-bottom:14px}#paired p{margin:8px 0}
#paired table{margin:13px 0}#paired tbody tr:nth-child(-n+2){background:#f3f6f0}
details{margin-top:16px;border-top:1px solid var(--rule)}
summary{cursor:pointer;padding:12px 0;font-weight:650;color:var(--green)}
#switches table{margin:12px 0;table-layout:fixed}
#switches td{text-align:center}
#switches thead th{text-align:center}
#switches th:first-child{width:99px}
#switches th:nth-child(2){width:75px}
#forkRows tr.pick{background:#f4f2e7}
#forkRows button{padding:5px 10px;min-width:74px}
.score{display:block;background:#e4e9e3;border-radius:3px;height:7px;margin:6px 0}
.score i{display:block;height:100%;border-radius:3px;background:var(--green)}
#forkRows td:nth-child(4) i{background:#516599}
#switchInfo{margin:20px 0 10px}
#fieldList{display:grid;grid-template-columns:repeat(12,1fr);gap:5px}
#fieldList button{padding:4px 0;font-size:12px}
#fieldList span{display:block;font:800 13px/1.4 monospace;letter-spacing:1px}
#fieldResult{margin:10px 0}
code{font:13px/1.5 ui-monospace,monospace;overflow-wrap:anywhere}
#files div{padding:10px 0;border-bottom:1px solid var(--rule)}
#files code{display:block}#files code+code{color:var(--muted);font-size:12px}
footer{margin-top:32px}
@media(max-width:850px){
.board,.notes,#paired{grid-template-columns:minmax(0,1fr);gap:15px}
#stats{grid-template-columns:repeat(3,1fr);margin:8px 0}
#when{font-size:22px;margin-left:10px}aside{padding:13px}
#fieldList{grid-template-columns:repeat(8,1fr)}
}
@media(max-width:550px){
body{font-size:16px}main{width:94%}header{gap:6px}.badge{font-size:15px;gap:7px}
header .tag{font-size:10px}.seg{width:100%}.seg button{flex:1;padding:7px 4px;font-size:13px}
h1{margin-top:24px}.lead{margin:13px 0 18px}.sheet{padding:13px}
.nav{gap:4px}#date{width:104px;padding:5px}
#stats{gap:8px}.big{font-size:23px}.fine,.legend{font-size:13px}
.legend{gap:9px}#graph{height:248px}
#switches table{font-size:14px}
#switches thead th{font-size:12px;line-height:1.2}
#switches th:first-child{width:70px}#switches th:nth-child(2){width:41px}
#switches th,#switches td{padding:8px 2px}
#forkRows button{min-width:61px;padding:5px 4px;font-size:13px}
#fieldList{grid-template-columns:repeat(6,1fr);gap:4px}
#paired td,#paired th{padding:9px 5px}#paired table{font-size:14px}
}
</style></head>
<body><main>
<header>
<div class="badge"><svg aria-hidden="true" width="40" height="28" viewBox="0 0 40 28" fill="none" stroke="currentColor" stroke-width="2.4">
<path d="M5 22L20 6L35 22"/><path stroke="#ab451d" d="M5 22H35"/>
<g fill="#f4f4ed"><circle cx="5" cy="22" r="4"/><circle cx="20" cy="6" r="4"/><circle cx="35" cy="22" r="4"/></g>
</svg> EMERGENCE</div><span class="tag">Simulation study &nbsp; / &nbsp; Memory</span>
</header>
<h1>One connection.<br>Two recoveries.</h1>
<p class="lead">We traced two rare recoveries from the same 512 simulated agents. In each, a newborn gained the same new connection in its memory circuit. One population fell to 12 agents, the other to 18. Both recovered. When we undid that single change in each replay, both died out.</p>
<noscript>Open this file with JavaScript enabled to inspect the recorded observations.</noscript>
<section class="sheet" aria-label="Recorded histories">
<div class="flex">
<div class="seg" role="group" aria-label="Choose a history">
<button id="early">Earlier birth · 57,601</button><button id="late">Later birth · 58,289</button>
</div><button id="zoom">Zoom into the crash</button>
</div>
<p class="fine" id="selection"></p>
<div class="board">
<div>
<div class="legend"><b>● &nbsp;Living agents</b><strong>◆ &nbsp;Inherited share</strong></div>
<svg id="graph" role="img" aria-label="Two plots with a shared step axis. Use the date selector below to read each observation."></svg>
<div class="nav">
<button id="prev" aria-label="Previous observation">←</button>
<input id="slider" type="range" min="0" step="1" aria-label="Observation number">
<button id="next" aria-label="Next observation">→</button>
<select id="date" aria-label="Go to a recorded step"></select>
</div>
<div class="marks"><button id="start">Start</button><button id="event">Birth</button><button id="minimum">Lowest count</button><button id="all">First 100%</button><button id="end">End</button></div>
</div>
<aside aria-live="polite">
<small>Completed step</small> <span id="when"></span>
<div id="stats"></div><p class="fine" id="exact"></p>
</aside>
</div>
<div class="notes">
<p>Each agent has two copies of its memory instructions. <b class="warm">Inherited share</b> counts the fraction of all living copies passed down through this newborn’s second copy. A copy can change along the way. In both histories, every final copy traced back through that strand.</p>
<p id="undo"></p>
</div>
<details><summary>How to read the observations</summary>
<p class="explain">The horizontal axis gives completed simulation steps. The plots show only recorded values, spaced by elapsed steps. Select a point or step through the records with the arrows. The slider advances one observation at a time. Some early observations nearly coincide. “First 100%” marks the first saved observation with every living copy descended through the new connection’s original strand.</p>
<p class="explain">“Always positive” includes later changes from +1 to another positive value. “Always +1” requires keeping the exact value without interruption. Both exclude loss followed by regaining the connection. Inheritance is distinct from family ties through either parent.</p>
</details>
</section>
<article>
<div class="tag">01 &nbsp; / &nbsp; The change</div>
<h2>What could the newborn compare?</h2>
<p>One part of the circuit already compared the latest energy reading with the previous one. The new connection let another part compare that previous reading with the one before it. The two comparisons could distinguish whether energy had risen or fallen over each of the last two steps.</p>
<p class="fine">Call the readings A, B and C, newest first. In each child the value at position 45 changed from 0 to +1, connecting memory row 0 to row 3. That supplied B to row 3. Before clipping, C − 2B became C − B. Row 2 kept A − B. Both comparisons could influence the choice between resting and gathering food. Undoing the change can also affect later births and opportunities to mutate.</p>
</article>
<article>
<div class="tag">02 &nbsp; / &nbsp; Paired tests</div>
<h2>Would the change help elsewhere?</h2>
<p>These are two selected successes from one simulated starting population. We repeated the birth interventions on new food schedules. Each count in the tables is the number of schedules with at least one agent alive at step 72,000. The comparisons use the same schedules within each column.</p>
<div id="paired"></div>
<details><summary>How we chose these histories and tested the differences</summary>
<p>The population died out on its original food schedule. At step 57,600, risk rose and agents began paying individually for memory. We changed future food availability. The earlier history was the first of 24 successes in an ordered list of 512 schedules.</p>
<p>The later history was the sole unassisted recovery in 1,024 trials that also varied the draws for individual changes in memory. In those trials 21 survived with the original draws, and 35 survived when the earlier connection was supplied with the varied draws. Supplying it lost the one unassisted recovery. The earlier child lacked the connection in this run. Tracing the survivor’s ancestry led us to the later child, born 688 steps later. Undoing its connection left its other mutation intact.</p>
<p>For the first two columns, “move” puts the same change on the other copy, preserving the newborn’s initial circuit. “Only this change” stops all new mutations from the risk increase and supplies just this one. For the later child, mutation stops after birth in the last three rows. “Hide third” uses the second reading in place of the third when scoring actions.</p>
<p>We compared survival on each food schedule using two-sided exact sign tests, ignoring ties. We multiplied each probability by the number of planned comparisons in its panel and capped it at one. The cutoff was below 0.05 after adjustment. We kept each panel separate.</p>
<div id="tests" class="fine"></div>
</details>
</article>
<article>
<div class="tag">03 &nbsp; / &nbsp; Changing the food supply</div>
<h2>When could the recovery withstand a switch?</h2>
<p>We replayed each successful history to five different steps. From each step we tried the same 24 new food schedules. Each trial started from the recorded history at that step, with its agents and resources intact.</p>
<section class="sheet" id="switches" aria-label="Food schedule comparisons">
<div class="flex"><div class="seg" role="group" aria-label="Timing study history">
<button id="firstFork">Earlier birth</button><button id="secondFork">Later birth</button></div>
<b>Surviving schedules out of 24</b></div>
<table><thead><tr><th>Switch at</th><th>Alive then</th><th>Usual rules</th><th>No new mutations</th><th>Also hide third</th></tr></thead><tbody id="forkRows"></tbody></table>
<p class="fine">The last column stops new mutations and replaces the third energy reading with the second when choosing actions. The original food schedule is a separate check outside these 24.</p>
<div id="switchInfo" aria-live="polite"></div>
<details><summary>Inspect all 24 schedules at this step</summary>
<p class="fine">The buttons follow the order of the food schedules. Each shows the three outcomes in table order. A plus means survival. A dash means extinction.</p>
<div id="fieldList"></div><p id="fieldResult" class="fine" aria-live="polite"></p></details>
</section>
<p class="callout">With mutations continuing, the earlier history first reached 18 or more successes at 61,200. The later history dipped from 12 to 10 successes before reaching that threshold at 64,800. Both sustained it at the remaining tested steps. Without new mutations both reached it at 59,400. Hiding the third reading eliminated every recovery in that condition.</p>
<p class="fine">The switch dates were chosen after inspecting both histories. Later switches leave less time for extinction. Repeating food schedules cannot establish how often this connection would evolve in independent populations.</p>
</article>
<footer>
<details><summary>Evidence, source files and verification</summary>
<p class="fine">Repository jedufa/emergence · developmental seed 4082144908. Both branches share the same starting state at 57,600. The later branch also used point mutation mask 853. The viewer reads embedded observations and never simulates intermediate steps.</p>
<p class="fine">Check this file from the matching repository root with the Python standard library. The generator recalculates the paired tests and survival counts for 720 timing trials, checks the ten unchanged-food controls and compares the rebuilt HTML byte for byte.</p>
<p><code>python3 -BS examples/research/duet/experience/filters/inheritance/viewer.py --check Emergence_Two_Mutations.html</code></p>
<p class="fine">Each repository-relative path is followed by the SHA-256 digest of its source bytes.</p>
<div id="files"></div>
</details></footer></main>
<script type="application/json" id="evidence">__EVIDENCE__</script>
<script>
"use strict";
const $=id=>document.getElementById(id);
const data=JSON.parse($("evidence").textContent);
const num=n=>n.toLocaleString("en-US");
const pct=(n,d)=>num(Math.round(1000*n/d)/10)+"%";
const press=(id,on)=>$(id).setAttribute("aria-pressed",String(on));
const metric=(a,b,c="")=>'<div><span class="big '+c+'">'+a+'</span><p class="fine">'+b+'</p></div>';
let current=0, index=0, zoom=false, fork=1, field=0, positions=[];
const series=()=>data.series[current];
function graph(){
  const area=$("graph"), w=area.clientWidth||640,h=area.clientHeight||280;
  area.setAttribute("viewBox","0 0 "+w+" "+h);
  const a=42,b=w-23,top=17,gap=32,track=(h-top-29-gap)/2,lower=top+track+gap;
  const start=57600, end=zoom?60000:72000;
  const x=t=>a+(b-a)*(t-start)/(end-start);
  const rows=series().rows.filter(r=>r[0]<=end);
  positions=rows.map(r=>x(r[0]));
  const line=(u,v,k,l,color="#d8e0db")=>'<line x1="'+u+'" x2="'+k+'" y1="'+v+'" y2="'+l+'" stroke="'+color+'"/>';
  const label=(u,v,t,align)=>'<text x="'+u+'" y="'+v+'" text-anchor="'+align+'" fill="#4b6264" font-size="11">'+t+'</text>';
  let ink="";
  for(const f of [0,.5,1]){
    for(const y of [top,lower]){
      const v=y+track*(1-f);
      ink+=line(a,v,b,v)+label(a-7,v+4,y===top?512*f:100*f+"%","end");
    }
  }
  const steps=w<510?3:6;
  for(let i=0;i<=steps;i++){
    const t=start+i*(end-start)/steps;
    ink+=label(x(t),h-6,num(t),"middle");
  }
  const focus=positions[index];
  ink+=line(focus,top-9,focus,lower+track+7,"#213a3e");
  let mark="";
  rows.forEach(([t,n,via],i)=>{
    const u=x(t),v=top+track*(1-n/512),q=lower+track*(1-via/(2*n));
    const r=Math.min(3.9,Math.max(2.2,(b-a)/(rows.length*2.7)));
    ink+=line(u,v,u,top+track,"#9fcbbc");
    ink+='<circle fill="#00695b" cx="'+u+'" cy="'+v+'" r="'+r+'"/>';
    ink+='<rect fill="#ab451d" x="'+(-r*.8)+'" y="'+(-r*.8)+'" width="'+(1.6*r)+'" height="'+(1.6*r)+'" transform="translate('+u+' '+q+') rotate(45)"/>';
    if(i===index) for(const [y,color] of [[v,"#00695b"],[q,"#ab451d"]]){
      mark+='<circle cx="'+u+'" cy="'+y+'" r="7" stroke-width="2.5" stroke="'+color+'" fill="#fffefa"/><circle cx="'+u+'" cy="'+y+'" r="3" fill="'+color+'"/>';
    }
  });
  area.innerHTML=ink+mark;
}
function show(i){
  const s=series(),r=s.rows;
  index=Math.max(0,Math.min(i,r.length-1));
  const [t,n,via,pos,exact,pair]=r[index], d=n*2;
  if(t>60000)zoom=false;
  $("zoom").textContent=zoom?"Show full challenge":"Zoom into the crash";
  $("prev").disabled=index===0;
  $("next").disabled=index===r.length-1;
  $("slider").value=index;
  $("slider").setAttribute("aria-valuetext","Step "+num(t));
  $("date").value=index;
  $("when").textContent=num(t);
  $("stats").innerHTML=metric(num(n),"living agents")+
    metric(pct(via,d),num(via)+" of "+num(d)+" copies inherited","warm")+
    metric(num(pos),"copies always positive");
  $("exact").textContent=num(exact)+" copies always +1. "+num(pair)+" agents had both comparisons.";
  graph();
}
function choose(k){
  current=k;
  const s=series(),r=s.rows;
  zoom=false;
  press("early",k===0);press("late",k===1);
  $("selection").textContent="Child "+s.child+"  ·  Food schedule "+s.field+"  ·  "+
    (k?"Varied memory mutations":"Original mutation draws")+"  ·  "+r.length+" observations";
  $("date").innerHTML=r.map(([t],i)=>'<option value="'+i+'">'+num(t)+'</option>').join("");
  $("slider").max=r.length-1;
  $("start").onclick=()=>show(0);
  $("event").onclick=()=>show(r.findIndex(v=>v[0]===s.birth));
  $("minimum").onclick=()=>show(r.findIndex(v=>v[0]===s.low));
  $("end").onclick=()=>show(r.length-1);
  $("all").onclick=()=>show(r.findIndex(v=>v[2]===v[1]*2));
  $("undo").innerHTML="<b>Undoing the change.</b> At step "+num(s.birth)+
    " the connection changed from 0 to +1. Restoring only that zero led to extinction at "+num(s.undo)+
    ". Keeping the change left "+num(r[r.length-1][1])+" agents at 72,000.";
  $("minimum").onclick();
  timing();
}
$("early").onclick=$("firstFork").onclick=()=>choose(0);
$("late").onclick=$("secondFork").onclick=()=>choose(1);
$("slider").oninput=e=>show(Number(e.target.value));
$("date").onchange=e=>show(Number(e.target.value));
$("prev").onclick=()=>show(index-1);
$("next").onclick=()=>show(index+1);
$("zoom").onclick=()=>{
  zoom=!zoom;
  if(zoom && series().rows[index][0]>60000)$("minimum").onclick();
  else show(index);
};
$("graph").onclick=e=>{
  const x=e.clientX-$("graph").getBoundingClientRect().left;
  show(positions.reduce((j,u,i)=>Math.abs(u-x)<Math.abs(positions[j]-x)?i:j,0));
};
window.addEventListener("resize",graph);

function timing(){
  press("firstFork",current===0);press("secondFork",current===1);
  const rows=series().forks;
  $("forkRows").innerHTML=rows.map((r,j)=>
    '<tr id="tr'+j+'"><th><button id="point'+j+'">'+num(r.tick)+'</button></th><td>'+r.initial+
    '</td>'+[r.intact,r.frozen,r.third].map(n=>'<td>'+n+'<span class="score"><i style="width:'+
    (100*n/24)+'%"></i></span></td>').join("")+'</tr>').join("");
  rows.forEach((r,j)=>{$("point"+j).onclick=()=>pick(j)});
  pick(fork);
}
function pick(j){
  fork=j;
  const rows=series().forks,r=rows[j];
  rows.forEach((q,i)=>{
    press("point"+i,i===j);
    $("tr"+i).className=i===j?"pick":"";
  });
  $("switchInfo").innerHTML="<b>At "+num(r.tick)+"</b> · "+r.initial+" agents faced the switch. "+
    (r.intact-r.intact_only)+" schedules survived under both of the first two conditions, "+
    r.intact_only+" only with mutations continuing, "+r.frozen_only+" only with mutations stopped and "+
    (24-r.intact-r.frozen_only)+" under neither.";
  $("fieldList").innerHTML=data.keys.map((f,i)=>'<button id="field'+i+'" aria-label="Schedule '+f+'">'+
    (i+1)+'<span>'+r.cells.map(a=>a[i]?"+":"−").join("")+'</span></button>').join("");
  data.keys.forEach((k,i)=>{$("field"+i).onclick=()=>inspect(i)});
  inspect(field);
}
function inspect(i){
  field=i;
  data.keys.forEach((k,j)=>press("field"+j,i===j));
  const [a,b,c]=series().forks[fork].cells.map(arm=>arm[i]);
  $("fieldResult").textContent="Food schedule "+data.keys[i]+" ended with "+a+" agents under usual rules, "+
    b+" with mutations stopped and "+c+" with mutations stopped and the third reading hidden.";
}
function comparisons(){
  const [one,two,three]=data.panels;
  const titles=["Earlier birth · first test","Earlier birth · confirmation","Later birth","Point mutation schedules"];
  const names={intact:"Keep change",undo:"Undo change",relocate:"Move to other copy",
    isolated:"Only this change",frozen:"Stop mutations",isolated_third:"Only change, hide third",
    frozen_undo:"Stop mutations, undo",frozen_third:"Stop, keep, hide third",
    varied:"Varied draws",supplied:"Varied draws with supplied change",varied_third:"Varied draws, hide third"};
  function tab(arms,panels,late){
    return '<table><thead><tr><th>Treatment</th>'+panels.map(p=>'<th>Of '+p.n+'</th>').join("")+
      '</tr></thead><tbody>'+arms.map(m=>'<tr><th>'+(m==="frozen"&&late?"Stop mutations, keep":names[m])+
      '</th>'+panels.map(p=>'<td>'+(p.totals[m]??"—")+'</td>').join("")+'</tr>').join("")+'</tbody></table>';
  }
  $("paired").innerHTML='<section class="sheet"><h3>Earlier birth · step 57,601</h3>'+
    '<p class="fine">Food changed at 57,600, one step before birth.</p>'+
    tab(Object.keys(two.totals),[one,two],false)+
    '<p class="explain">The first 4 versus 0 comparison missed its statistical cutoff. On 512 new schedules, 14 versus 0 passed. Supplying only this change produced 78 successes. Hiding the third reading lost all 78.</p>'+
    '<p class="fine">The dash marks an untested condition. The two columns use distinct schedules.</p></section>'+
    '<section class="sheet"><h3>Later birth · step 58,289</h3>'+
    '<p class="fine">Food changed just after birth, before the child acted.</p>'+
    tab(Object.keys(three.totals),[three],true)+
    '<p class="explain">With mutations continuing, none of 128 new schedules survived, whether we kept the change or undid it. All three planned comparisons missed their cutoff.</p>'+
    '<p class="fine">The population had only 36 agents. The original successful schedule is outside the 128.</p></section>';
  $("tests").innerHTML=data.panels.map((p,j)=>{
    const label=m=>j===3&&m==="intact"?"Original draws":j===2&&m==="frozen"?"Stop mutations, keep":names[m];
    return '<h3>'+titles[j]+'</h3><ul>'+p.tests.map(t=>'<li>'+label(t.first)+' versus '+label(t.second)+
      ' · '+t.wins+' wins, '+t.losses+' losses, '+num(+t.ties)+' ties · adjusted p = '+
      Number((+t.adjusted).toPrecision(4))+'</li>').join("")+'</ul>';
  }).join("");
}
$("files").innerHTML=Object.entries(data.sources).map(([p,h])=>'<div><code>'+p+'</code><code>'+h+'</code></div>').join("");
comparisons();
choose(0);
</script>
</body></html>
'''


def render():
    payload = json.dumps(evidence(), ensure_ascii=True, separators=(",", ":")).replace("<", r"\u003c")
    return PAGE.replace("__EVIDENCE__", payload).encode("utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("html", type=Path, help="standalone HTML file outside the repository")
    cli.add_argument("--check", action="store_true", help="compare with a fresh build")
    args = cli.parse_args()
    blob = render()
    if args.check:
        check(args.html.read_bytes() == blob, "different HTML or source files")
        print("Verified", args.html, sha256(blob).hexdigest())
    else:
        with args.html.open("xb") as f:
            f.write(blob)
        print("Created", args.html, sha256(blob).hexdigest())
