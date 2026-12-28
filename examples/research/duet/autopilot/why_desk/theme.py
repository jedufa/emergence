"""Styles for the offline experiment notebook. All typography uses local system faces."""
CSS = r"""
:root{
 --paper:#f6f7f3;--white:#fff;--ink:#172e2b;--muted:#4e6460;--line:#d3dcd6;
 --jade:#126752;--deep:#143f36;--mint:#e2f1e9;--rust:#923b20;--peach:#fff0e7;
 --blue:#385b87;--ice:#e9f1fb;--gray:#ebefec;
 --mono:ui-monospace,"SFMono-Regular",Consolas,"Liberation Mono",monospace;
 --serif:"Iowan Old Style",Georgia,"Times New Roman",serif;
 font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Arial,sans-serif;
 font-size:16px;line-height:1.55;color:var(--ink);background:var(--paper);
 font-variant-numeric:tabular-nums;
}
*{box-sizing:border-box}
body,h1,h2,h3,h4,p,ol,ul,dl,dd,figure,pre{margin:0}
body{min-width:280px}
button,input,textarea,select{font:inherit;color:inherit}
button,summary,select{cursor:pointer}
button{border:0;background:transparent;padding:0;line-height:1.36}
button:disabled{opacity:.42;cursor:default}
button:focus-visible,summary:focus-visible,a:focus-visible,input:focus-visible,select:focus-visible,.scroll:focus-visible{
 outline:3px solid #d9842e;outline-offset:3px
}
[hidden]{display:none!important}
a{color:var(--jade)}
strong,b{font-weight:650}
p,li,a,button,summary,dt,dd,th,td,h1,h2,h3,small,.wrap{overflow-wrap:anywhere}
code,pre,.mono{font-family:var(--mono)}
code{font-size:.87em;overflow-wrap:anywhere}
svg{display:block}
small,.small{font-size:.83rem;color:var(--muted);line-height:1.5}
.eyebrow,.badge{font:600 .71rem/1.45 var(--mono);letter-spacing:.085em;text-transform:uppercase;color:var(--muted)}
.badge{color:var(--jade);font-size:.66rem;letter-spacing:.055em}
.badge.archive{color:var(--blue)}
.badge:before{content:'';margin-right:7px;display:inline-block;width:7px;height:7px;transform:rotate(45deg);background:currentColor}
.sr{position:absolute;height:1px;width:1px;left:-10000px;overflow:hidden}
.skip{position:absolute;top:-110px;left:15px;z-index:90;background:#fff;padding:10px 24px}
.skip:focus{top:12px}
h1,h2,h3{line-height:1.18}
h1{font:normal clamp(1.95rem,3.8vw,3.25rem)/1.08 var(--serif);letter-spacing:-.037em;text-wrap:balance}
h2{font-size:1.18rem;font-weight:650;letter-spacing:-.025em}
h3{font-size:1rem;font-weight:650;letter-spacing:-.012em}
header{background:#102f2c;color:white}
.head{max-width:1490px;margin:auto;padding:0 34px;display:flex;align-items:center;min-height:74px;gap:26px}
.brand{display:flex;align-items:center;gap:12px;font-weight:600;letter-spacing:-.03em;font-size:1.14rem}
.brand b{color:#c6dfd7;font-weight:400;border-left:1px solid #54716a;padding-left:13px;font-size:1.04rem}
.brand svg{color:#b4e8d1;flex:0 0 34px}
.head .status{font:normal .75rem var(--mono);margin-left:auto;color:#c5ded7;display:flex;gap:9px;align-items:center}
.status:before{content:'';border:1.6px solid currentColor;width:8px;height:8px;border-radius:50%}
.js{display:none!important}
.enhanced .js:not([hidden]){display:flex!important}
main{max-width:1490px;margin:0 auto}
.layout{display:grid;grid-template-columns:clamp(265px,23vw,320px) minmax(0,1fr);align-items:start}
#rail{padding:30px 21px 24px 30px;border-right:1px solid var(--line);position:sticky;top:0;max-height:100vh;overflow:auto;scrollbar-width:thin}
#rail h2{font-size:1.28rem}
.caption{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
.count{font:500 .78rem var(--mono);color:var(--muted)}
#items{display:grid;gap:5px;margin:15px 0}
.case-link{text-decoration:none;text-align:left;display:block;background:transparent;color:var(--ink);border:1px solid transparent;border-bottom-color:var(--line);padding:14px;border-radius:7px;width:100%;line-height:1.3}
.case-link:hover{background:#edf1ec}
.case-link[aria-current]{background:#e2eee8;border:1px solid #bbd4c8;box-shadow:inset 3px 0 var(--jade)}
.case-link strong{display:block;font-size:.95rem;margin:6px 0;color:var(--ink)}
.case-link .serial{font-size:.74rem;color:var(--muted);font-family:var(--mono);display:block}
#pages{min-width:0;padding:27px clamp(23px,3.1vw,52px) 48px;outline:0}
article{min-width:0;scroll-margin-top:12px}
article+article{margin-top:42px}
.enhanced article+article{margin-top:0}
article:focus{outline:none}
.hero{padding:14px 0 20px;max-width:1060px}
.hero .lead{font-size:clamp(1.03rem,1.3vw,1.19rem);color:#284846;font-weight:500;line-height:1.42;margin-top:12px;text-wrap:pretty;max-width:82ch}
.hero .meta{color:var(--muted);font:normal .8rem/1.65 var(--mono);margin-top:11px}
.actions,.pager{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.btn{display:inline-flex;align-items:center;justify-content:center;gap:7px;border:1px solid #c7d4cb;background:#fff;color:var(--deep);font-size:.85rem;font-weight:600;padding:8px 11px;border-radius:6px;min-height:38px;text-decoration:none}
.btn:hover:not(:disabled),.btn[aria-pressed=true]{background:var(--mint);border-color:#80aa9e}
.btn.primary{background:var(--jade);border-color:var(--jade);color:#fff}
.btn.primary:hover:not(:disabled){background:var(--deep);color:#fff}
.pager .btn{min-width:38px}
.pager .count{margin-right:5px}
.controls{margin:14px 0 8px;flex-direction:column;align-items:stretch}
.controls input,.controls select{display:block;padding:9px 11px;border:1px solid #c8d4cd;background:white;border-radius:7px;width:100%;min-height:40px;font-size:.9rem}
.stack{display:grid;gap:18px;min-width:0}
.split{display:grid;grid-template-columns:minmax(0,1.45fr) minmax(265px,1fr);align-items:start;gap:18px}
.relays{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,365px),1fr));gap:18px}
.relay th small{display:block;font-weight:400;font-size:.77rem;margin-top:3px}
.timing{margin-top:12px;table-layout:fixed}
.timing th,.timing td{white-space:normal;padding-inline:4px}
.timing th:first-child{width:42%}
.timing th:nth-child(2){width:19%}
.timing strong{font:500 1.15rem var(--mono)}
.box{padding:21px;border:1px solid var(--line);background:#fff;border-radius:10px;min-width:0}
.box h2,.box h3,.box .eyebrow{margin-bottom:10px}
.box>p+p{margin-top:10px}
.box p,.box li,.counter p{font-size:.94rem}
.box .actions{margin-top:14px}
.box .caption h2{margin-bottom:0}
.box .caption{margin-bottom:14px}
.hint{display:block;margin-top:13px}
.statement{background:var(--deep);color:#fff;border-color:var(--deep)}
.statement .eyebrow{color:#b9e8d3}
.statement p{color:#fff;font-size:1rem}
.counter{border-left:3px solid #c1724f;background:var(--peach);border-radius:0 7px 7px 0;padding:17px 19px}
.counter .eyebrow,.warn{color:var(--rust)}
.counter p{margin-top:6px}
summary{font-size:.94rem;color:var(--deep);font-weight:600}
details p{margin-top:10px}
details .scroll,details pre{margin-top:13px}
.facts{display:grid;margin-top:11px}
.facts>div{display:grid;grid-template-columns:minmax(108px,34%) minmax(0,1fr);gap:10px;padding:10px 0;border-bottom:1px solid var(--line);align-items:baseline}
.facts dt{color:var(--muted);font-size:.85rem}
.facts dd{font-weight:550;font-size:.93rem;white-space:pre-line}
.facts dd.mono{font:normal .8rem/1.6 var(--mono)}
.timeline{list-style:none;padding:0 0 0 9px;margin-top:17px}
.timeline li{position:relative;border-left:1px solid #b4c9bd;padding:0 0 18px 20px}
.timeline li:last-child{padding-bottom:0;border-left-color:transparent}
.timeline li:before{content:'';position:absolute;left:-6px;top:5px;width:8px;height:8px;border-radius:50%;border:2px solid var(--jade);background:white}
.timeline b{margin-right:10px;font:550 .84rem var(--mono);color:var(--jade)}
.timeline p{color:var(--muted);margin-top:5px;font-size:.9rem}
.scroll{overflow:auto;max-width:100%;scrollbar-width:thin}
table{width:100%;border-collapse:collapse;font-size:.85rem;text-align:right}
td,th{font-variant-numeric:tabular-nums;padding:11px 9px;border-bottom:1px solid var(--line);white-space:nowrap;line-height:1.4}
td:first-child,th:first-child{text-align:left;padding-left:2px}
th{font-size:.77rem;font-weight:600;color:var(--muted)}
th[scope=row]{font-weight:550;color:var(--ink);font-size:.85rem}
tr.emphasize{background:#ecf5f0}
tr.problem{background:var(--peach)}
pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#eff3ef;color:#304c44;border-radius:6px;padding:13px;font-size:.8rem}
.foot{border-top:1px solid var(--line);margin-top:30px;padding:14px 0}
#list{display:none}
"""

CSS += r"""
.journey{display:flex;gap:12px;flex-wrap:wrap;margin:5px 0 15px}
.journey b{font:550 .77rem/1.45 var(--mono);background:#ecf1ed;border-radius:4px;padding:3px 8px;display:inline-block}
.marker{display:inline-block;padding:4px 8px;border-radius:5px;background:var(--gray);color:var(--muted);font:500 .72rem/1.35 var(--mono)}
.marker.hit{background:#ffeadf;color:var(--rust)}
.marker.strong{background:var(--mint);color:var(--deep)}
.matrix{table-layout:fixed;border-collapse:separate;border-spacing:5px;margin:6px -5px 0;width:calc(100% + 10px);text-align:left}
.matrix td,.matrix th{border:0;white-space:normal;padding:0}
.matrix thead th{padding:3px 5px;text-align:center}
.matrix th[scope=row]{width:25%;font-size:.84rem;line-height:1.35}
.matrix td{background:#edf1ee;border:1px solid #e1e6e2;border-radius:7px;vertical-align:middle}
.matrix td.alive{background:var(--mint);border-color:#cbe1d7}
.matrix td.dead{background:var(--peach);border-color:#f1d8cc}
.cell{display:block;padding:12px;text-align:left;width:100%;border-radius:7px;line-height:1.32}
.cell strong{font:500 clamp(1.3rem,2.4vw,2.02rem)/1.2 var(--mono);letter-spacing:-.04em}
.cell span{display:block;font-size:.81rem}
.cell small{display:block;font-size:.73rem;margin-top:3px}
.dead,.dead strong,.dead small{color:var(--rust)}
.alive,.alive strong,.alive small{color:var(--deep)}
.status-text{display:inline-block;font:550 .76rem var(--mono)}
.armbar{display:grid;grid-template-columns:minmax(0,1.42fr) minmax(46px,1fr) 49px;align-items:center;gap:10px;font-size:.87rem}
.armbar+.armbar{margin-top:11px}
.armbar b{text-align:right;font:600 .93rem var(--mono)}
.track{background:#edf1ee;height:11px;border-radius:3px;position:relative}
.track i{display:block;background:var(--jade);height:100%;min-width:2px;border-radius:3px}
.track i.dead{background:#b24b2c;width:3px}
.controls-block{border-top:1px solid var(--line);padding-top:15px;margin-top:15px}
.list{padding-left:19px;margin:8px 0 0}
.list li+li{margin-top:8px}
.list li::marker{color:var(--jade)}
.slim{border-radius:6px;background:#eff4f1;padding:13px 15px;color:var(--deep);font-size:.89rem}
.number{font-family:var(--mono)}
#overview{background:#eef1eb;border-bottom:1px solid var(--line)}
#overview>div{max-width:1490px;padding:12px 34px;margin:auto}
#overview summary{display:flex;flex-wrap:wrap;gap:5px 20px;align-items:baseline;color:var(--deep);font-size:.86rem}
#overview summary::after{content:'Study scope  +';font:600 .75rem var(--mono);color:var(--jade);margin-left:auto}
#overview[open] summary::after{content:'Study scope  −'}
#overview summary span{font-weight:450}
#overview summary strong{font-family:var(--mono);font-size:.91rem}
#overview .metrics{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px 24px;margin-top:19px}
#overview .metrics dt{font-size:.79rem;color:var(--muted)}
#overview .metrics dd{font:600 1rem var(--mono);margin-top:3px}
#overview p{font-size:.88rem;color:var(--muted);max-width:96ch;margin:15px 0}
#overview small{font-size:.8rem;margin-top:12px;display:block}
#overview summary::-webkit-details-marker{display:none}
#overview .countline{display:flex;flex-wrap:wrap;gap:5px 20px}
strong.count{font:600 .9rem var(--mono);color:var(--deep)}
.disclosure{font-size:.86rem;padding:13px 0;border-top:1px solid var(--line);margin-top:16px}
.field-table tr :is(th,td){padding:9px 10px}
.field-table th[scope=row]{font-size:.8rem}
.field-table tr:focus-within{background:#f1f5f2}
.field-table td.zero{color:var(--rust);font-weight:650}
.field-table .paired{min-width:215px;text-align:left;white-space:normal}
.paired div+div{margin-top:6px}
.paired b{white-space:nowrap;display:inline-block;font:600 .83rem var(--mono)}
.note{font-size:.84rem;color:var(--muted);display:block;padding-top:10px}
span.hit{color:var(--rust)}
span.ok{color:var(--jade)}
#all-note{padding:23px;background:var(--mint);border-radius:9px;margin:0 0 20px}
#all-note p{font-size:.95rem;margin-top:6px}
.inspector .scroll{margin-top:10px}
.reference{background:var(--gray);padding:3px 5px;border-radius:4px}
.divider{height:1px;background:var(--line);margin:16px 0}
@media(min-width:1240px){.hero .lead{max-width:88ch}}
@media(max-width:1110px){
 .head{padding:0 22px;gap:12px}
 #rail{padding:27px 15px}
 #pages{padding:24px}
 .split{grid-template-columns:minmax(0,1fr)}
 .case-link{padding:12px 10px}
 .head .status{font-size:.65rem}
 #overview>div{padding-inline:22px}
 #overview .metrics{grid-template-columns:repeat(3,minmax(0,1fr))}
}
@media(max-width:810px){
 .layout{display:block}
 #rail{position:static;max-height:none;padding:16px 21px 12px;border-bottom:1px solid var(--line);border-right:0;background:#f0f3ef}
 .enhanced #rail{display:none}
 .enhanced main.open #rail{display:block}
 #items{max-height:42vh;overflow-y:auto}
 .enhanced #list{display:inline-flex}
 .head{flex-wrap:wrap;min-height:0;gap:0;padding:0 19px}
 .brand{min-height:59px;font-size:1.03rem}
 .brand b{font-size:1rem}
 #pages{padding:20px}
 .hero{padding-block:14px}
 .hero .meta{font-size:.75rem}
 #overview>div{padding-inline:20px}
 .controls{display:grid;grid-template-columns:minmax(0,1.5fr) minmax(0,1fr)}
 .controls input,.controls select{font-size:16px}
 #overview summary{gap:4px 10px}
 #overview summary::after{margin-left:0}
}
@media(max-width:570px){
 .brand{gap:8px}
 .brand b{padding-left:8px;font-size:.93rem}
 .head .status{font:normal .64rem var(--mono);gap:5px}
 .head .status span{display:none}
 .box{padding:16px}
 .counter{padding:15px}
 .caption{gap:8px}
 .btn{min-height:40px;font-size:.82rem}
 .matrix .cell{padding:10px 7px}
 .matrix .cell span,.matrix .cell small,.matrix th[scope=row],.matrix thead th{font-size:.73rem}
 .matrix .cell strong{font-size:1.42rem}
 .matrix thead th{padding-inline:2px}
 .matrix th:first-child{width:24%}
 .facts>div{grid-template-columns:1fr;gap:4px}
 .pager{gap:6px}
 .pager .btn{min-width:36px;padding:7px}
 .badge{font-size:.65rem}
 #pages{padding:15px}
 #overview>div{padding:11px 15px}
 #overview .metrics{grid-template-columns:repeat(2,minmax(0,1fr))}
 #overview summary{font-size:.81rem}
 #overview summary strong{font-size:.85rem}
 .armbar{font-size:.82rem;gap:7px;grid-template-columns:minmax(0,1.6fr) minmax(38px,1fr) 36px}
 .armbar b{font-size:.83rem}
 .mobile-hide{display:none}
 .hero h1{font-size:1.85rem}
 .journey{gap:5px}
}
@media(max-width:398px){
 .head .status{display:none}
 .head{padding-inline:12px}
 #pages{padding-inline:11px}
 .hero h1{font-size:1.72rem}
 .box{padding:13px}
}
@media print{
 body,header,.box,.statement,.counter,#overview{background:#fff!important;color:#000!important}
 .layout,.split,.stack,.relays,article[hidden],.field-table tr[hidden],details[open]>*{display:block!important}
 .field-table tr[hidden]{display:table-row!important}
 .enhanced .js:not([hidden]),.js,.status,#rail,.actions,.pager,.skip,button,.no-print,summary::after{display:none!important}
 .box,.counter,.timeline li,tr{break-inside:avoid}
 .box,.counter{margin:12px 0}
 .statement p,.statement .eyebrow{color:#000}
 .scroll{overflow:visible}
 .brand b{color:#263b39}
 .track,.matrix td{print-color-adjust:exact}
 article+article{break-before:page}
 #pages{padding:14px 0}
 .field-table{font-size:.71rem}
 .field-table th,.field-table td{white-space:normal;padding:5px}
 .field-table .paired{min-width:0}
}
"""

CSS += r"""
#overview{padding:14px max(22px,calc((100vw - 1422px)/2))}
#overview .metrics{margin-bottom:10px}
#overview p:last-child{margin-bottom:2px}
.layout.empty{display:block}
article .counter .list{font-size:.92rem}
@media(max-width:810px){#overview{padding:11px 15px}}
@media print{
 #pages article[hidden]{display:block!important}
 #pages .field-table tr[hidden]{display:table-row!important}
 #pages [data-empty]{display:none}
}
"""
