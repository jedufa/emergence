"use strict";
const el = id => document.getElementById(id);
let key = "", page, routes, replacing, editingRevision, busy = false, session = 0;
const fields = {question:"Research question", hypothesis:"Hypothesis", alternative:"Alternative explanation",
                prediction:"Prediction", falsifier:"Falsification criterion"};
function node(tag, value="", cls="") {
  const result = document.createElement(tag);
  result.textContent = value;
  result.className = cls;
  return result;
}
function button(text, fn, cls="") {
  const b = node("button", text, cls);
  b.onclick = () => Promise.resolve(fn()).catch(showError);
  return b;
}
function showError(error) {
  el("message").textContent = error.message;
  el("sync").textContent = "Refresh needed";
}
async function api(path, body) {
  const headers = {Authorization:"Bearer " + key};
  if (body) headers["Content-Type"] = "application/json";
  const res = await fetch("./" + path, {method:body?"POST":"GET", credentials:"omit",
    headers, body:body?JSON.stringify(body):undefined, cache:"no-store", redirect:"error"});
  const data = await res.json();
  if (!res.ok) throw Error(data.message || data.code || "Gateway unavailable");
  return data;
}
const date = value => value ? new Date(value).toLocaleString([], {month:"short",day:"numeric",hour:"2-digit",minute:"2-digit"}) : "No estimate";
async function inspect(row) {
  const detail = await api("pipeline/items/" + row.id);
  if (detail.job_id) {
    detail.job = await api("jobs/" + detail.job_id);
    if (detail.job.state === "completed") detail.evidence = await api("jobs/" + detail.job_id + "/summary");
  }
  el("record").textContent = JSON.stringify(detail,null,2);
  el("detail").showModal();
}
async function edit(action, values={}, revision=page.revision) {
  const request = {request_id:crypto.randomUUID(),expected_revision:revision,action,
    reason:"Dashboard " + action,...values};
  try { await api("pipeline", request); }
  catch (error) {
    if (!(error instanceof TypeError)) throw error;
    await api("pipeline", request);
  }
  await refresh();
}
function render(list, rows, empty) {
  const root = el(list);
  root.replaceChildren();
  if (!rows.length) root.append(node("span",empty,"sub"));
  rows.forEach((r, i) => {
    const row = node("div","","row"), desc = node("div","","desc");
    desc.append(button(r.question, () => inspect(r), "link"));
    if (list === "recent") {
      desc.append(node("div", date(r.updated_at),"sub"));
      row.append(desc,node("span",r.state,r.state==="completed"?"pill":"pill warn"));
    } else {
      const est = r.estimate;
      desc.append(node("div", [r.template,r.backend.toUpperCase(),r.state,r.review_after?"Review requested":"",
        r.independent?"Independent":"", ...r.holds].filter(Boolean).join(" · "),"sub"));
      desc.append(node("small", (est.seconds===null?"Uncalibrated":est.seconds+" s remaining")+
        " · Limit "+r.budget.max_elapsed_seconds+" s · "+date(r.estimated_finish_at)));
      row.append(desc);
      if (list === "waiting") {
        const actions = node("div","","actions");
        const move = pos => edit("move",{item_id:r.id,position:pos});
        const up = button("↑",()=>move(i-1)), down = button("↓",()=>move(i+1));
        up.disabled=i===0; down.disabled=i===rows.length-1;
        up.setAttribute("aria-label","Move earlier"); down.setAttribute("aria-label","Move later");
        actions.append(up,down,button("Replace",()=>compose(r)),button("Remove",()=>edit("remove",{item_id:r.id}),"danger"));
        row.append(actions);
      } else {
        const progress = node("progress"); progress.max=r.assigned_rows;
        if (r.job_id) progress.value=r.committed_rows;
        desc.append(progress);
        row.append(node("span",r.job_id?r.committed_rows+" / "+r.assigned_rows:"CPU assay","pill"));
      }
    }
    root.append(row);
  });
}
async function refresh() {
  const generation = session;
  const [p,status] = await Promise.all([api("pipeline"),api("status")]);
  if (generation!==session || (page && p.revision<page.revision)) return;
  page=p;
  el("message").textContent="";
  el("sync").textContent = (p.worker_fresh?"Online":"Stale heartbeat")+" · "+new Date(p.observed_at).toLocaleTimeString();
  el("toggle").textContent=p.pause_reason?"Resume":"Pause";
  el("clear").disabled=!p.waiting;
  const active=p.items.filter(r=>r.state!=="waiting");
  const cards = [["Pipeline", p.pause_reason?.replaceAll("_"," ") || (p.enabled?"Open":"Disabled")],
    ["GPU utilization",status.resources?.gpu_utilization_pct==null?"Unavailable":status.resources.gpu_utilization_pct+"%"],
    ["CPU studies",active.filter(r=>r.backend==="cpu").length+" active"],
    ["Estimated finish",date(p.estimated_finish_at)]];
  el("stats").replaceChildren(...cards.map(([name,value])=>{
    const d=node("div");d.append(node("small",name),node("strong",value));return d;
  }));
  const holds=(status.resources?.holds||[]).map(h=>h.message);
  if (holds.length) el("message").textContent=holds.join(" ");
  render("active",active,"No active pipeline experiments");
  render("waiting",p.items.filter(r=>r.state==="waiting"),"No waiting experiments");
  render("recent",p.recent,"No results yet");
  el("changes").replaceChildren(...p.changes.slice().reverse().map(c=>{
    const r=node("div","","row");r.append(node("small",date(c.at)),node("span",c.action+" · "+c.reason));return r;
  }));
}
function defaults() {
  const route=routes[el("template").selectedIndex];
  el("scope").textContent=route.controls;
  el("parameters").value=JSON.stringify(route.parameters,null,2);
  el("seconds").max=route.max_elapsed_seconds;
  el("seconds").value=Math.min(300,route.max_elapsed_seconds);
}
async function compose(row) {
  editingRevision=page.revision;
  const [cap,resume]=await Promise.all([api("capabilities"),api("research/resume")]);
  routes=page.cpu_templates.map(t=>({...t,parameters:t.template==="duet.d4.pilot.v1"?{origin:1130115396}:
    t.template==="duet.lifetime.history.v1"?{stock:"8"}:{}}));
  const gpu=cap.templates.find(t=>t.enabled && t.execution_kind==="gpu");
  for (const grant of resume.native_grants||[]) {
    if (!gpu || !grant.limits.autonomous_followup) continue;
    routes.push({...gpu,grant_id:grant.id,title:"GPU matched survival · "+grant.id,controls:gpu.reason,
      max_elapsed_seconds:604800,parameters:{founders:4,fields_per_founder:1,control_arm:"copy",prefix_ticks:57600,
        challenge_ticks:14400,max_batch_width:128,arms:[{arm_id:"copy",mode:1,law:0,intervention:0},
        {arm_id:"exchange",mode:1,law:2,intervention:0}]}});
  }
  if (!routes.length) throw Error("No authorized templates available");
  replacing=row?await api("pipeline/items/"+row.id):null;
  el("experiment").reset();
  el("template").disabled=replacing?.entry.proposal.design_role==="replication";
  el("invalid").textContent="";
  el("editorTitle").textContent=row?"Replace experiment":"Add experiment";
  el("template").replaceChildren(...routes.map(r=>node("option",r.title)));
  if (row) {
    const index=routes.findIndex(r=>r.template===row.template && r.grant_id===replacing.entry.grant_id);
    if (index<0) throw Error("Template unavailable for this grant");
    el("template").selectedIndex=index;
  }
  defaults();
  if (row) {
    const e=replacing.entry;
    for (const name in fields) el(name).value=e.proposal[name];
    el("parameters").value=JSON.stringify(e.proposal.parameters,null,2);
    el("seconds").value=e.proposal.budget.max_elapsed_seconds;
    el("review").checked=e.review_after;
    el("independent").checked=!!e.independent;
    el("scope").textContent += e.depends_on?" · Keeps dependency "+e.depends_on:"";
    if (e.proposal.design_role==="replication")
      el("scope").textContent += " · Matched replication of "+e.proposal.parent_job_id;
  }
  el("composer").showModal();
}
for (const [id,label] of Object.entries(fields)) {
  const box=node("label",label), field=node("input");
  field.required=true;field.maxLength=2000;field.id=id;box.append(field);el("fields").append(box);
}
el("experiment").onsubmit=async event=>{
  event.preventDefault();
  try {
    const r=routes[el("template").selectedIndex], seconds=+el("seconds").value;
    const proposal={template:r.template,engine_sha256:r.engine_sha256,parameters:JSON.parse(el("parameters").value),
      budget:{max_elapsed_seconds:seconds}};
    for (const id in fields) proposal[id]=el(id).value;
    if (r.execution_kind==="gpu") {
      const p=proposal.parameters;
      const original=replacing?.entry.proposal;
      Object.assign(proposal,{analysis_id:original?.analysis_id??"duet.matched_survival.v1",
        design_role:original?.design_role??"exploratory",parent_job_id:original?.parent_job_id??null,
        parent_snapshot_id:original?.parent_snapshot_id??null,question_id:original?.question_id??null});
      Object.assign(proposal.budget,{max_gpu_seconds:seconds,max_logical_world_ticks:p.founders*p.arms.length*72000,
        max_artifact_bytes:4294967296});
    }
    const entry={...replacing?.entry,source_revision:page.source_revision,grant_id:r.grant_id,proposal,
      review_after:el("review").checked,independent:el("independent").checked};
    await edit(replacing?"replace":"append",{entries:[entry],...(replacing?{item_id:replacing.id}:{})},editingRevision);
    el("composer").close();
  } catch(error) {el("invalid").textContent=error.message;}
};
el("template").onchange=defaults;
el("dismiss").onclick=()=>el("composer").close();
el("close").onclick=()=>el("detail").close();
el("refresh").onclick=()=>refresh().catch(showError);
el("toggle").onclick=()=>edit(page.pause_reason?"resume":"pause").catch(showError);
el("clear").onclick=()=>{if(confirm("Remove all waiting experiments?")) edit("clear").catch(showError);};
el("add").onclick=()=>compose().catch(showError);
el("logout").onclick=()=>{key="";session++;location.reload();};
el("login").onsubmit=async event=>{
  event.preventDefault();key=el("token").value.trim();el("token").value="";
  try {await refresh();el("desk").hidden=false;el("auth").hidden=true;el("logout").hidden=false;}
  catch(error) {key="";showError(error);}
};
setInterval(()=>{if(key && !document.hidden && !busy) {
  busy=true;refresh().catch(showError).finally(()=>{busy=false;});
}},15000);
