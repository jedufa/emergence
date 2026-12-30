"use strict";

const el = id => document.getElementById(id);
let key = "", page, latestStatus, latestResume, latestCap;
let routes = [], replacing = null, editingRevision = 0, busy = false, session = 0, pollCount = 0;
let recentFilter = "all", currentRecordJson = "", mobileTab = "overview";

const fields = {
  question: "Research question",
  hypothesis: "Hypothesis",
  alternative: "Alternative explanation",
  prediction: "Prediction",
  falsifier: "Falsification criterion",
};

const fieldHints = {
  question: "Specific causal or ecological question",
  hypothesis: "Expected primary mechanism",
  alternative: "Null, sham, or competing explanation",
  prediction: "Observable directional outcome",
  falsifier: "Outcome that refutes the hypothesis",
};

const TEMPLATE_TITLES = {
  "duet.vector4.panel.v1": "Matched Survival",
  "duet.vector4.fixture.v1": "Synthetic Fixture",
  "duet.d2.cuda.v1": "Shared D2 (CUDA)",
  "duet.d2.cpu.v1": "Shared D2 (CPU)",
  "duet.d4.pilot.v1": "D4 Ecology Replay",
  "duet.eimf.mixed.v1": "EIMF Behavior",
  "duet.lifetime.feedback.v1": "Lifetime Feedback",
  "duet.lifetime.history.v1": "Food Memory Audit",
};

const PAUSE_INFO = {
  review_requested: ["Review checkpoint:", "inspect latest result, then resume.", true],
  researcher_pause: ["Paused:", "waiting items held until resumed.", false],
  grant_budget: ["Grant budget reached:", "extend or switch grant before resuming.", true],
  unverified: ["Outcome unverified:", "inspect unverified record before resuming.", true],
  admission_closed: ["Emergency stop:", "new admissions closed by workstation owner.", true],
};

const ACTION_LABELS = {
  append: "Queued",
  replace: "Updated",
  move: "Reordered",
  remove: "Removed",
  clear: "Cleared queue",
  pause: "Paused",
  resume: "Resumed",
  dispatch: "Dispatched",
  finish: "Finished",
  hold: "Held",
};

const STATE_LABELS = {
  completed: "Verified",
  running: "Running",
  active: "Active",
  queued: "Admitted",
  waiting: "Waiting",
  paused: "Paused",
  held: "Held",
  failed: "Failed",
  unverified: "Unverified",
  skipped: "Skipped",
  cancelled: "Cancelled",
  quarantined: "Quarantined",
  removed: "Removed",
};

const isPhone = () => window.matchMedia?.("(max-width: 768px)").matches;

function node(tag, value = "", cls = "") {
  const result = document.createElement(tag);
  if (value !== "" && value !== null && value !== undefined) result.textContent = String(value);
  if (cls) result.className = cls;
  return result;
}

function button(text, fn, cls = "") {
  const b = node("button", text, cls);
  b.type = "button";
  b.onclick = event => {
    event.stopPropagation();
    Promise.resolve(fn()).catch(showError);
  };
  return b;
}

function humanCode(code) {
  if (!code) return "";
  return STATE_LABELS[code] || String(code).replaceAll("_", " ").replace(/^\w/, c => c.toUpperCase());
}

function templateName(id) {
  if (!id) return "Experiment";
  const cpuMatch = page?.cpu_templates?.find(t => t.template === id);
  return TEMPLATE_TITLES[id] || cpuMatch?.title || id;
}

function formatDuration(seconds) {
  if (seconds === null || seconds === undefined || Number.isNaN(Number(seconds))) return "Uncalibrated";
  const s = Math.max(0, Math.round(Number(seconds)));
  if (s < 60) return `${s}s`;
  const d = Math.floor(s / 86400);
  const h = Math.floor((s % 86400) / 3600);
  const m = Math.floor((s % 3600) / 60);
  const rem = s % 60;
  if (d > 0) return h > 0 ? `${d}d ${h}h` : `${d}d`;
  if (h > 0) return m > 0 ? `${h}h ${m}m` : `${h}h`;
  return rem > 0 && m < 10 ? `${m}m ${rem}s` : `${m}m`;
}

function formatBytes(bytes) {
  if (bytes === null || bytes === undefined || Number.isNaN(Number(bytes))) return "—";
  const n = Number(bytes);
  if (n >= 1073741824) return `${(n / 1073741824).toFixed(n % 1073741824 === 0 ? 0 : 1)}G`;
  if (n >= 1048576) return `${(n / 1048576).toFixed(0)}M`;
  if (n >= 1024) return `${(n / 1024).toFixed(0)}K`;
  return `${n}B`;
}

const date = value => value
  ? new Date(value).toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" })
  : "Pending";

function relativeTime(value) {
  if (!value) return "";
  const diffSec = Math.round((Date.now() - new Date(value).getTime()) / 1000);
  if (Number.isNaN(diffSec)) return "";
  if (Math.abs(diffSec) < 45) return "just now";
  const abs = Math.abs(diffSec);
  const unit = abs < 3600 ? `${Math.round(abs / 60)}m`
    : abs < 86400 ? `${Math.round(abs / 3600)}h`
    : `${Math.round(abs / 86400)}d`;
  return diffSec >= 0 ? `${unit} ago` : `in ${unit}`;
}

function dotClass(state) {
  if (state === "completed") return "status-dot ok";
  if (state === "running" || state === "active" || state === "queued") return "status-dot run";
  if (state === "failed" || state === "quarantined" || state === "unverified") return "status-dot err";
  return "status-dot warn";
}

function pillClass(state) {
  if (state === "completed") return "pill";
  if (state === "failed" || state === "quarantined" || state === "unverified") return "pill err";
  if (state === "waiting" || state === "skipped" || state === "cancelled") return "pill neutral";
  return "pill warn";
}

function showError(error) {
  el("message").textContent = error?.message || String(error);
  el("sync").textContent = "Refresh needed";
  el("syncPill").className = "sync-inline stale";
}

async function api(path, body) {
  const headers = { Authorization: "Bearer " + key };
  if (body) headers["Content-Type"] = "application/json";
  const res = await fetch("./" + path, {
    method: body ? "POST" : "GET",
    credentials: "omit",
    headers,
    body: body ? JSON.stringify(body) : undefined,
    cache: "no-store",
    redirect: "error",
  });
  const data = await res.json();
  if (!res.ok) throw Error(data.message || data.code || "Gateway unavailable");
  return data;
}

/* Theme */
function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
}

applyTheme(window.matchMedia?.("(prefers-color-scheme: dark)").matches ? "dark" : "light");
el("themeToggle").onclick = () => {
  applyTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
};

/* Mobile Tab Navigation */
function setMobileTab(tab) {
  mobileTab = tab;
  el("desk").dataset.mobileTab = tab;
  for (const b of el("mobileNav").querySelectorAll("button")) {
    b.classList.toggle("active", b.dataset.nav === tab);
  }
  if (page) {
    renderWaitingList();
    renderRecentList();
  }
  window.scrollTo?.({ top: 0, behavior: "instant" });
}

for (const b of el("mobileNav").querySelectorAll("button")) {
  b.onclick = () => setMobileTab(b.dataset.nav);
}
el("seeAllWaiting").onclick = () => setMobileTab("queue");
el("seeAllRecent").onclick = () => setMobileTab("results");
window.addEventListener("resize", () => {
  if (page) {
    renderWaitingList();
    renderRecentList();
  }
});

/* Inspector Modal & Dossier */
function setDetailTab(tab) {
  const overview = tab === "overview";
  el("dossier").hidden = !overview;
  el("recordWrap").hidden = overview;
  for (const btn of el("detailTabs").querySelectorAll("button")) {
    btn.classList.toggle("active", btn.dataset.tab === tab);
  }
}

for (const btn of el("detailTabs").querySelectorAll("button")) {
  btn.onclick = () => setDetailTab(btn.dataset.tab);
}

el("copyRecord").onclick = async () => {
  if (!currentRecordJson) return;
  try {
    await navigator.clipboard.writeText(currentRecordJson);
    const prev = el("copyRecord").textContent;
    el("copyRecord").textContent = "Copied!";
    setTimeout(() => { el("copyRecord").textContent = prev; }, 1300);
  } catch {
    setDetailTab("json");
  }
};

function kvCard(label, value, cls = "dossier-card") {
  const c = node("div", "", cls);
  c.append(node("div", label, "kv-label"), node("div", value ?? "—", "kv-val"));
  return c;
}

function buildEvidenceSection(ev) {
  const wrap = node("div", "", "dossier-card full");
  wrap.append(node("div", "Verified evidence", "kv-label"));

  const kpis = node("div", "", "kpi-strip");
  const addKpi = (label, val) => {
    const b = node("div", "", "kpi-box");
    b.append(node("small", label), node("strong", val));
    kpis.append(b);
  };

  if (ev.audit_state) addKpi("Audit", humanCode(ev.audit_state));
  if (ev.validity) addKpi("Validity", ev.validity);
  if (typeof ev.independent_founders === "number") addKpi("Founders", ev.independent_founders);
  if (typeof ev.early_extinctions === "number") addKpi("Early exits", ev.early_extinctions);
  if (typeof ev.committed_rows === "number" && typeof ev.assigned_rows === "number") {
    addKpi("Rows", `${ev.committed_rows}/${ev.assigned_rows}`);
  }
  if (typeof ev.elapsed_seconds === "number") addKpi("Runtime", formatDuration(ev.elapsed_seconds));
  if (typeof ev.complete === "number") addKpi("Arms done", ev.complete);
  if (kpis.childNodes.length) wrap.append(kpis);

  if (Array.isArray(ev.contrasts) && ev.contrasts.length) {
    const h = node("h3", "Paired contrasts");
    h.style.marginTop = "12px";
    wrap.append(h);
    for (const c of ev.contrasts) {
      const card = node("div", "", "evidence-item");
      const top = node("div", "", "evidence-top");
      const eff = c.effect === null || c.effect === undefined
        ? "—"
        : `${c.effect > 0 ? "+" : ""}${(c.effect * 100).toFixed(1)}%`;
      top.append(
        node("strong", `${c.treatment_arm} vs ${c.control_arm}`),
        node("span", eff, c.effect > 0 ? "pill" : "pill neutral"),
      );
      const sub = node(
        "small",
        `+${c.positive_pairs} wins · −${c.negative_pairs} losses · ${c.tied_pairs} ties (${c.complete_pairs}/${c.planned_pairs} pairs)`,
      );
      card.append(top, sub);
      wrap.append(card);
    }
  }

  if (Array.isArray(ev.arms) && ev.arms.length) {
    const h = node("h3", "Per-arm survival");
    h.style.marginTop = "14px";
    wrap.append(h);
    for (const a of ev.arms) {
      const pct = a.assigned_rows ? Math.round((a.survived_challenge / a.assigned_rows) * 100) : 0;
      const card = node("div", "", "evidence-item");
      const top = node("div", "", "evidence-top");
      top.append(
        node("strong", a.arm_id, "mono"),
        node("span", `${a.survived_challenge}/${a.assigned_rows} (${pct}%)`, "pill neutral"),
      );
      const sub = node(
        "small",
        `Entrants: ${a.challenge_entrants} · Early extinctions: ${a.early_extinctions}`,
      );
      card.append(top, sub);
      wrap.append(card);
    }
  }

  if (Array.isArray(ev.waves) && ev.waves.length) {
    const h = node("h3", "Study waves");
    h.style.marginTop = "12px";
    wrap.append(h);
    for (const w of ev.waves) {
      const line = node("div", JSON.stringify(w), "mono sub");
      line.style.marginTop = "4px";
      wrap.append(line);
    }
  }

  if (Array.isArray(ev.contradictions) && ev.contradictions.length) {
    const box = node("div", `Contradictions: ${ev.contradictions.join(" · ")}`, "scope-note");
    box.style.borderColor = "var(--danger-border)";
    box.style.color = "var(--danger-ink)";
    wrap.append(box);
  }

  const notes = [...(ev.controls || []), ...(ev.limitations || [])];
  if (notes.length) wrap.append(node("div", notes.join(" "), "scope-note"));

  const digest = ev.snapshot_sha256 || ev.receipt_sha256 || ev.sha256;
  if (digest) {
    const d = node("div", `Digest: ${digest.slice(0, 24)}…`, "mono muted");
    d.title = digest;
    d.style.marginTop = "8px";
    wrap.append(d);
  }
  return wrap;
}

function renderDossier(detail) {
  const root = el("dossier");
  root.replaceChildren();
  const entry = detail.entry || {};
  const prop = entry.proposal || {};

  el("detailTitle").textContent = prop.question || "Experiment record";
  el("detailSub").textContent = [
    templateName(prop.template),
    humanCode(detail.state),
    detail.updated_at ? date(detail.updated_at) : "",
  ].filter(Boolean).join(" · ");

  const strip = node("div", "", "bar");
  strip.style.marginBottom = "12px";
  const auditLabel = detail.job?.audit_state ? humanCode(detail.job.audit_state) : "";
  const stateLabel = detail.state === "completed" && detail.job?.audit_state === "verified_complete"
    ? "Verified complete"
    : humanCode(detail.state);
  strip.append(node("span", stateLabel, pillClass(detail.state)));
  if (prop.design_role) strip.append(node("span", humanCode(prop.design_role), "pill neutral"));
  if (entry.grant_id) strip.append(node("span", entry.grant_id, "pill neutral mono"));
  if (entry.review_after) strip.append(node("span", "Review after", "pill warn"));
  if (entry.independent) strip.append(node("span", "Independent", "pill neutral"));
  if (auditLabel && auditLabel !== stateLabel) {
    strip.append(node("span", auditLabel, "pill"));
  }
  root.append(strip);

  if (detail.evidence) {
    const evGrid = node("div", "", "dossier-grid");
    evGrid.append(buildEvidenceSection(detail.evidence));
    root.append(evGrid);
  }

  const sciGrid = node("div", "", "dossier-grid");
  sciGrid.append(
    kvCard("Hypothesis", prop.hypothesis),
    kvCard("Alternative", prop.alternative),
    kvCard("Prediction", prop.prediction),
    kvCard("Falsifier", prop.falsifier),
  );
  if (prop.parent_job_id || entry.depends_on) {
    const lineage = [
      prop.parent_job_id ? `Parent job: ${prop.parent_job_id}` : "",
      entry.depends_on ? `Depends on: ${entry.depends_on}` : "",
    ].filter(Boolean).join(" · ");
    sciGrid.append(kvCard("Lineage", lineage, "dossier-card full mono"));
  }
  root.append(sciGrid);

  const execGrid = node("div", "", "dossier-grid");
  const budget = prop.budget || {};
  const budgetSummary = [
    budget.max_elapsed_seconds ? `Cap ${formatDuration(budget.max_elapsed_seconds)}` : "",
    budget.max_logical_world_ticks ? `${Number(budget.max_logical_world_ticks).toLocaleString()} ticks` : "",
    budget.max_artifact_bytes ? formatBytes(budget.max_artifact_bytes) : "",
  ].filter(Boolean).join(" · ") || "—";

  const progressText = detail.job?.progress
    ? `${detail.job.progress.committed_rows} / ${detail.job.progress.assigned_rows} rows`
    : humanCode(detail.state);

  execGrid.append(
    kvCard("Progress", progressText),
    kvCard("Budget", budgetSummary),
    kvCard("Template & source", `${prop.template || "—"} · ${(entry.source_revision || "").slice(0, 9)}`, "dossier-card mono"),
    kvCard("Parameters", JSON.stringify(prop.parameters || {}), "dossier-card mono"),
  );
  root.append(execGrid);
}

async function inspect(row) {
  const detail = await api("pipeline/items/" + row.id);
  if (detail.job_id) {
    detail.job = await api("jobs/" + detail.job_id);
    if (detail.job.state === "completed") detail.evidence = await api("jobs/" + detail.job_id + "/summary");
  }
  currentRecordJson = JSON.stringify(detail, null, 2);
  el("record").textContent = currentRecordJson;
  renderDossier(detail);
  setDetailTab("overview");
  el("detail").showModal();
}

async function edit(action, values = {}, revision = page.revision) {
  const request = {
    request_id: crypto.randomUUID(),
    expected_revision: revision,
    action,
    reason: "Dashboard " + action,
    ...values,
  };
  try {
    await api("pipeline", request);
  } catch (error) {
    if (!(error instanceof TypeError)) throw error;
    await api("pipeline", request);
  }
  await refresh(true);
}

function emptyRow(text) {
  const row = node("div", "", "empty-row");
  row.append(node("span", text));
  return row;
}

function buildMetaLine(r) {
  const meta = node("div", "", "meta-line");
  const isGpu = r.backend === "gpu";
  meta.append(
    node("span", isGpu ? "GPU" : "CPU", `lane-tag ${isGpu ? "gpu" : "cpu"}`),
    node("span", "·"),
    node("span", templateName(r.template)),
  );
  const est = r.estimate || {};
  if (est.seconds !== null && est.seconds !== undefined) {
    meta.append(node("span", "·"), node("span", `~${formatDuration(est.seconds)}`));
  } else if (r.budget?.max_elapsed_seconds) {
    meta.append(node("span", "·"), node("span", `Cap ${formatDuration(r.budget.max_elapsed_seconds)}`));
  }
  if (r.review_after) meta.append(node("span", "·"), node("span", "Review", "flag-warn"));
  if (r.independent) meta.append(node("span", "·"), node("span", "Independent"));
  if (r.depends_on) meta.append(node("span", "·"), node("span", "Linked"));
  for (const h of r.holds || []) {
    meta.append(node("span", "·"), node("span", humanCode(h), "flag-err"));
  }
  return meta;
}

function renderActiveList(rows) {
  const root = el("active");
  root.replaceChildren();
  if (!rows.length) {
    root.append(emptyRow("No active experiments running right now."));
    return;
  }
  for (const r of rows) {
    const row = node("div", "", "row clickable");
    row.onclick = () => inspect(r).catch(showError);

    const desc = node("div", "", "desc");
    desc.append(button(r.question, () => inspect(r), "link"), buildMetaLine(r));

    const pwrap = node("div", "", "progress-wrap");
    const progress = node("progress");
    progress.max = Math.max(1, r.assigned_rows || 1);
    if (r.job_id) progress.value = r.committed_rows || 0;
    const pct = r.job_id && r.assigned_rows
      ? `${Math.round((r.committed_rows / r.assigned_rows) * 100)}% (${r.committed_rows}/${r.assigned_rows})`
      : "Running";
    pwrap.append(progress, node("small", pct));
    desc.append(pwrap);

    row.append(node("span", "", dotClass(r.state)), desc, node("span", "›", "chevron"));
    root.append(row);
  }
}

function renderWaitingList() {
  if (!page) return;
  const all = page.items.filter(r => r.state === "waiting");
  el("waitingCount").textContent = String(all.length);
  el("navQueueCount").textContent = all.length ? `(${all.length})` : "";

  const previewMode = isPhone() && mobileTab === "overview";
  const rows = previewMode ? all.slice(0, 3) : all;
  el("seeAllWaiting").hidden = !(previewMode && all.length > 3);
  if (all.length > 3) el("seeAllWaiting").textContent = `All ${all.length} →`;

  const root = el("waiting");
  root.replaceChildren();
  if (!rows.length) {
    root.append(emptyRow("Queue is empty."));
    return;
  }

  rows.forEach((r, i) => {
    const row = node("div", "", previewMode ? "row clickable" : "row queue-row");
    const desc = node("div", "", "desc");
    desc.append(button(r.question, () => inspect(r), "link"), buildMetaLine(r));

    if (previewMode) {
      row.onclick = () => inspect(r).catch(showError);
      row.append(node("span", String(i + 1), "rank-num"), desc, node("span", "›", "chevron"));
    } else {
      const mainWrap = node("div", "", "queue-main");
      mainWrap.style.flex = "1";
      mainWrap.style.minWidth = "0";
      mainWrap.style.display = "flex";
      mainWrap.style.alignItems = "flex-start";
      mainWrap.style.gap = "10px";
      mainWrap.append(node("span", String(i + 1), "rank-num"), desc);

      const actions = node("div", "", "row-actions");
      const move = pos => edit("move", { item_id: r.id, position: pos });
      const up = button("↑", () => move(i - 1), "sq");
      const down = button("↓", () => move(i + 1), "sq");
      up.disabled = i === 0;
      down.disabled = i === all.length - 1;
      up.setAttribute("aria-label", "Move earlier");
      down.setAttribute("aria-label", "Move later");
      const rm = button("×", () => {
        if (confirm(`Remove "${r.question.slice(0, 80)}" from queue?`)) {
          return edit("remove", { item_id: r.id });
        }
      }, "sq rm");
      rm.setAttribute("aria-label", "Remove experiment");
      rm.title = "Remove";
      actions.append(up, down, button("Edit", () => compose(r)), rm);
      row.append(mainWrap, actions);
    }
    root.append(row);
  });
}

function renderRecentList() {
  if (!page) return;
  const all = page.recent || [];
  el("recentCount").textContent = String(all.length);
  el("navRecentCount").textContent = all.length ? `(${all.length})` : "";

  const filtered = all.filter(r => {
    if (recentFilter === "completed") return r.state === "completed";
    if (recentFilter === "attention") return r.state !== "completed";
    return true;
  });

  const previewMode = isPhone() && mobileTab === "overview";
  const rows = previewMode ? filtered.slice(0, 3) : filtered;
  el("seeAllRecent").hidden = !(previewMode && filtered.length > 3);
  if (filtered.length > 3) el("seeAllRecent").textContent = `All ${filtered.length} →`;

  const root = el("recent");
  root.replaceChildren();
  if (!rows.length) {
    root.append(emptyRow("No completed results yet."));
    return;
  }

  for (const r of rows) {
    const row = node("div", "", "row clickable");
    row.onclick = () => inspect(r).catch(showError);

    const desc = node("div", "", "desc");
    desc.append(button(r.question, () => inspect(r), "link"));
    const meta = node("div", "", "meta-line");
    const rel = relativeTime(r.updated_at);
    meta.append(
      node("span", humanCode(r.state), r.state === "completed" ? "" : "flag-warn"),
      node("span", "·"),
      node("span", rel || date(r.updated_at)),
    );
    desc.append(meta);
    row.append(node("span", "", dotClass(r.state)), desc, node("span", "›", "chevron"));
    root.append(row);
  }
}

for (const btn of el("recentFilters").querySelectorAll("button")) {
  btn.onclick = () => {
    recentFilter = btn.dataset.filter;
    for (const b of el("recentFilters").querySelectorAll("button")) {
      b.classList.toggle("active", b === btn);
    }
    renderRecentList();
  };
}

function renderBanner(p) {
  const banner = el("reviewBanner");
  if (!p.pause_reason) {
    banner.hidden = true;
    return;
  }
  const [title, body, isWarn] = PAUSE_INFO[p.pause_reason] || [
    `Paused · ${humanCode(p.pause_reason)}`,
    "Inspect active holds or recent outcomes before resuming.",
    true,
  ];
  banner.hidden = false;
  banner.className = isWarn ? "banner review" : "banner";
  el("bannerTitle").textContent = title;
  el("bannerBody").textContent = body;
}

function renderStats(p, status, active) {
  const res = status.resources || {};
  const gpuPct = res.gpu_utilization_pct;
  const temp = res.gpu_temperature_c;
  const vram = res.vram_free_bytes;
  const gpuActive = active.filter(r => r.backend === "gpu").length;
  const cpuActive = active.filter(r => r.backend === "cpu").length;

  const pipelineText = p.pause_reason
    ? (p.pause_reason === "review_requested" ? "Review pause" : "Paused")
    : (p.enabled ? "Open" : "Disabled");

  const card1 = node("div", "", "stat-cell");
  card1.append(
    node("span", "Pipeline", "stat-label"),
    node("strong", pipelineText, "stat-value"),
    node("div", `${p.waiting} queued · #${p.revision}`, "stat-foot"),
  );

  const card2 = node("div", "", "stat-cell");
  const meter = node("div", "", "meter"), fill = node("span");
  fill.style.width = `${Math.min(100, Math.max(0, gpuPct ?? 0))}%`;
  meter.append(fill);
  const gpuSub = [
    temp != null ? `${temp}°C` : null,
    vram != null ? `${formatBytes(vram)} free` : null,
  ].filter(Boolean).join(" · ") || humanCode(res.gpu_lease_state || "disabled");
  card2.append(
    node("span", "GPU", "stat-label"),
    node("strong", gpuPct == null ? "—" : `${gpuPct}%`, "stat-value"),
    meter,
    node("div", gpuSub, "stat-foot"),
  );

  const card3 = node("div", "", "stat-cell");
  const laneVal = active.length ? `${active.length} active` : "Idle";
  const laneSub = `GPU ${gpuActive ? "busy" : "idle"} · CPU ${cpuActive ? "busy" : "idle"}`;
  card3.append(
    node("span", "Compute", "stat-label"),
    node("strong", laneVal, "stat-value"),
    node("div", laneSub, "stat-foot"),
  );

  const card4 = node("div", "", "stat-cell");
  const etaVal = !p.items.length ? "Clear"
    : p.remaining_seconds != null ? `~${formatDuration(p.remaining_seconds)}`
    : p.pause_reason ? "On hold" : "Calibrating";
  const etaSub = p.estimated_finish_at
    ? date(p.estimated_finish_at)
    : (p.remaining_cap_seconds ? `Cap ${formatDuration(p.remaining_cap_seconds)}` : "No cap");
  card4.append(
    node("span", "Finish", "stat-label"),
    node("strong", etaVal, "stat-value"),
    node("div", etaSub, "stat-foot"),
  );

  el("stats").replaceChildren(card1, card2, card3, card4);
}

function renderHostInfo(p, status) {
  const root = el("hostInfo");
  root.replaceChildren();
  const res = status.resources || {};
  const rows = [
    ["Heartbeat", `${p.worker_fresh ? "Online" : "Stale"} · ${new Date(p.observed_at).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}`],
    ["Queue revision", `#${p.revision}`],
    ["GPU lease", humanCode(res.gpu_lease_state || "disabled")],
    ["Native admission", res.native_admission_enabled ? "Enabled" : "Closed"],
  ];
  for (const [k, v] of rows) {
    const r = node("div", "", "info-row");
    r.append(node("span", k, "muted"), node("strong", v));
    root.append(r);
  }
}

function renderGrants(p, resume) {
  const root = el("grants");
  root.replaceChildren();
  const items = [];

  for (const g of resume?.native_grants || []) {
    const c = node("div", "", "grant-item");
    const top = node("div", "", "grant-top");
    top.append(
      node("strong", g.id, "mono"),
      node("span", g.unrestricted_research ? "GPU · Unrestricted" : "GPU native", "pill"),
    );
    const sub = g.unrestricted_research
      ? `${(g.templates || []).length} templates · Exp ${date(g.expires_at)}`
      : `${g.attempts_remaining} attempts · ${formatDuration(g.remaining_gpu_seconds)} · Exp ${date(g.expires_at)}`;
    c.append(top, node("small", sub));
    items.push(c);
  }

  const cpuByGrant = new Map();
  for (const t of p.cpu_templates || []) {
    const info = cpuByGrant.get(t.grant_id) || { max: t.max_elapsed_seconds, count: 0 };
    info.count++;
    cpuByGrant.set(t.grant_id, info);
  }
  for (const [gid, info] of cpuByGrant) {
    const c = node("div", "", "grant-item");
    const top = node("div", "", "grant-top");
    top.append(node("strong", gid, "mono"), node("span", "CPU science", "pill neutral"));
    c.append(top, node("small", `${info.count} templates · Cap ${formatDuration(info.max)}`));
    items.push(c);
  }

  for (const g of resume?.grants || []) {
    const c = node("div", "", "grant-item");
    const top = node("div", "", "grant-top");
    top.append(node("strong", g.id, "mono"), node("span", "Fixture", "pill neutral"));
    c.append(top, node("small", `${g.jobs_remaining} jobs left · ${formatDuration(g.remaining?.max_elapsed_seconds)} wall`));
    items.push(c);
  }

  el("grantCount").textContent = String(items.length);
  if (!items.length) {
    root.append(emptyRow("No active grants."));
    return;
  }
  root.append(...items);
}

async function refresh(includeAuthMeta = false) {
  const generation = session;
  const wantMeta = includeAuthMeta || !latestResume || (pollCount % 4 === 0);
  pollCount++;
  const calls = [api("pipeline"), api("status")];
  if (wantMeta) calls.push(api("research/resume"), api("capabilities"));

  const [p, status, resume, cap] = await Promise.all(calls);
  if (generation !== session || (page && p.revision < page.revision)) return;

  page = p;
  latestStatus = status;
  if (resume) latestResume = resume;
  if (cap) latestCap = cap;

  el("message").textContent = "";
  const clock = new Date(p.observed_at).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  el("syncPill").hidden = false;
  el("syncPill").className = `sync-inline ${p.worker_fresh ? "online" : "stale"}`;
  el("sync").textContent = `${p.worker_fresh ? "Online" : "Stale"} · ${clock}`;
  el("deskSub").textContent = `${p.worker_fresh ? "Online" : "Stale heartbeat"} · Synced ${clock} · Rev #${p.revision}`;

  if (p.source_revision) {
    const chip = el("revChip");
    chip.hidden = false;
    chip.textContent = p.source_revision.slice(0, 9);
    chip.onclick = async () => {
      try {
        await navigator.clipboard.writeText(p.source_revision);
        chip.textContent = "Copied!";
        setTimeout(() => { chip.textContent = p.source_revision.slice(0, 9); }, 1200);
      } catch {}
    };
  }

  el("revLabel").textContent = p.more_changes ? `Latest 10 of ${p.revision}` : `${p.changes.length}`;
  el("toggle").textContent = p.pause_reason ? "Resume" : "Pause";
  el("toggle").className = p.pause_reason ? "soft-primary" : "soft-warn";
  el("clear").disabled = !p.waiting;

  const active = p.items.filter(r => r.state !== "waiting");
  el("activeCount").textContent = String(active.length);

  renderBanner(p);
  renderStats(p, status, active);
  renderHostInfo(p, status);

  const hasNonGpuRoutes = Boolean(p.cpu_templates?.length || latestResume?.grants?.length);
  const holds = (status.resources?.holds || [])
    .filter(h => !(h.code === "native_disabled" && hasNonGpuRoutes))
    .map(h => h.message);
  if (holds.length) el("message").textContent = holds.join(" ");

  renderActiveList(active);
  renderWaitingList();
  renderRecentList();
  renderGrants(p, latestResume);

  const changesRoot = el("changes");
  changesRoot.replaceChildren();
  if (!p.changes.length) {
    changesRoot.append(emptyRow("No queue activity yet."));
  } else {
    for (const c of p.changes.slice().reverse()) {
      const item = node("div", "", "timeline-item");
      const isWarn = c.action === "hold" || c.action === "pause" || c.reason === "review_requested";
      item.append(node("span", "", `tl-dot ${isWarn ? "warn" : ""}`));
      const body = node("div");
      body.style.minWidth = "0";
      const head = node("div");
      head.append(
        node("strong", ACTION_LABELS[c.action] || humanCode(c.action)),
        node("span", ` #${c.revision}`, "mono muted"),
      );
      body.append(head, node("small", `${humanCode(c.reason)} · ${date(c.at)}`));
      item.append(body);
      changesRoot.append(item);
    }
  }
}

/* Composer */
function updateSecondsHelper() {
  const val = Number(el("seconds").value);
  el("secondsHuman").textContent = val > 0 ? formatDuration(val) : "—";
}

function summarizeParameters() {
  const badge = el("jsonStatus");
  const summary = el("paramSummary");
  try {
    const p = JSON.parse(el("parameters").value);
    if (!p || typeof p !== "object" || Array.isArray(p)) throw Error("Object required");
    badge.textContent = "Valid";
    badge.className = "pill";
    const parts = [];
    if (typeof p.founders === "number") parts.push(`${p.founders} founders`);
    if (Array.isArray(p.origins)) parts.push(`${p.origins.length} origins`);
    if (Array.isArray(p.arms)) {
      const names = p.arms.map(a => typeof a === "string" ? a : a?.arm_id).filter(Boolean);
      parts.push(`${p.arms.length} arms (${names.join(", ")})`);
    }
    if (typeof p.prefix_ticks === "number" && typeof p.challenge_ticks === "number") {
      parts.push(`${(p.prefix_ticks + p.challenge_ticks).toLocaleString()} ticks/world`);
    } else if (typeof p.total_ticks === "number") {
      parts.push(`${p.total_ticks.toLocaleString()} ticks/world`);
    }
    if (p.origin !== undefined) parts.push(`Origin ${p.origin}`);
    if (p.stock !== undefined) parts.push(`Stock ${p.stock}`);
    summary.textContent = parts.length ? parts.join(" · ") : `${Object.keys(p).length} fields`;
  } catch {
    badge.textContent = "Invalid";
    badge.className = "pill err";
    summary.textContent = "Fix JSON syntax (double-quoted keys, exact integers).";
  }
}

function renderDurationPresets(maxSec) {
  const root = el("durationPresets");
  root.replaceChildren();
  const candidates = [[60, "1m"], [300, "5m"], [900, "15m"], [3600, "1h"]].filter(([s]) => s < maxSec);
  candidates.push([maxSec, `Max (${formatDuration(maxSec)})`]);
  for (const [sec, label] of candidates) {
    root.append(button(label, () => {
      el("seconds").value = sec;
      updateSecondsHelper();
    }, "preset-btn"));
  }
}

function defaults() {
  const route = routes[el("template").selectedIndex];
  if (!route) return;
  el("scope").textContent = `${route.controls} · Grant ${route.grant_id} · Max ${formatDuration(route.max_elapsed_seconds)}`;
  el("parameters").value = JSON.stringify(route.parameters, null, 2);
  el("seconds").max = route.max_elapsed_seconds;
  el("seconds").value = Math.min(300, route.max_elapsed_seconds);
  renderDurationPresets(route.max_elapsed_seconds);
  updateSecondsHelper();
  summarizeParameters();
}

function buildRoutes(cap, resume) {
  const list = (page.cpu_templates || []).map(t => ({
    ...t,
    kind: "cpu",
    parameters: t.template === "duet.d4.pilot.v1" ? { origin: 1130115396 }
      : t.template === "duet.lifetime.history.v1" ? { stock: "8" }
      : {},
  }));

  const enabledByName = new Map((cap.templates || []).filter(t => t.enabled).map(t => [t.template, t]));
  const panelTpl = enabledByName.get("duet.vector4.panel.v1");

  for (const grant of resume.native_grants || []) {
    const allowed = grant.templates || ["duet.vector4.panel.v1"];
    if (panelTpl && grant.limits?.autonomous_followup && allowed.includes("duet.vector4.panel.v1")) {
      list.push({
        ...panelTpl,
        kind: "panel",
        grant_id: grant.id,
        title: `GPU Matched Survival · ${grant.id}`,
        controls: panelTpl.reason,
        max_elapsed_seconds: Math.min(604800, grant.remaining_wall_seconds || 604800),
        parameters: {
          founders: 4,
          fields_per_founder: 1,
          control_arm: "copy",
          prefix_ticks: 57600,
          challenge_ticks: 14400,
          max_batch_width: 128,
          arms: [
            { arm_id: "copy", mode: 1, law: 0, intervention: 0 },
            { arm_id: "exchange", mode: 1, law: 2, intervention: 0 },
          ],
        },
      });
    }
    for (const d2Name of ["duet.d2.cuda.v1", "duet.d2.cpu.v1"]) {
      const d2Tpl = enabledByName.get(d2Name);
      if (d2Tpl && grant.limits?.autonomous_followup && allowed.includes(d2Name)) {
        const backend = d2Name.includes("cuda") ? "cuda" : "cpu";
        list.push({
          ...d2Tpl,
          kind: "d2",
          grant_id: grant.id,
          title: `${TEMPLATE_TITLES[d2Name]} · ${grant.id}`,
          controls: d2Tpl.reason,
          max_elapsed_seconds: Math.min(660, grant.remaining_wall_seconds || 660),
          parameters: {
            schema_version: "EIEL_DUET_D2_REQUEST_V1",
            backend,
            world_size: 32,
            states: 4,
            arms: ["baseline", "active"],
            cost: 1,
            d4: false,
            gap_ticks: [8],
            origins: [1, 2, 3, 4],
            field: 1,
            total_ticks: 512,
            checkpoint_ticks: [256],
            batch_size: 8,
            dispatch_ticks: 64,
            workers: 1,
            trace: false,
            wall_seconds: 120,
          },
        });
      }
    }
  }

  const fixtureTpl = enabledByName.get("duet.vector4.fixture.v1");
  for (const grant of resume.grants || []) {
    if (!fixtureTpl || grant.jobs_remaining <= 0) continue;
    const wall = Math.min(604800, grant.remaining?.max_elapsed_seconds || 300);
    if (wall < 15) continue;
    list.push({
      ...fixtureTpl,
      kind: "fixture",
      grant_id: grant.id,
      title: `Synthetic Fixture · ${grant.id}`,
      controls: fixtureTpl.reason,
      max_elapsed_seconds: wall,
      max_artifact_bytes: grant.remaining?.max_artifact_bytes || 1000000,
      max_gpu_seconds: grant.remaining?.max_gpu_seconds || 100,
      parameters: {
        founders: 4,
        fields_per_founder: 1,
        control_arm: "blank",
        prefix_ticks: 20,
        challenge_ticks: 10,
        max_batch_width: 4,
        arms: [
          { arm_id: "blank", mode: 0, law: 0, intervention: 0 },
          { arm_id: "copy", mode: 1, law: 0, intervention: 0 },
        ],
      },
    });
  }
  return list;
}

async function compose(row) {
  editingRevision = page.revision;
  const [cap, resume] = await Promise.all([api("capabilities"), api("research/resume")]);
  latestCap = cap;
  latestResume = resume;
  routes = buildRoutes(cap, resume);
  if (!routes.length) throw Error("No authorized templates available");

  replacing = row ? await api("pipeline/items/" + row.id) : null;
  el("experiment").reset();
  el("template").disabled = replacing?.entry.proposal.design_role === "replication";
  el("invalid").textContent = "";
  el("editorTitle").textContent = row ? "Edit waiting experiment" : "Add experiment";
  el("template").replaceChildren(...routes.map(r => node("option", r.title)));

  if (row) {
    const index = routes.findIndex(r => r.template === row.template && r.grant_id === replacing.entry.grant_id);
    if (index < 0) throw Error("Template unavailable for this grant");
    el("template").selectedIndex = index;
  }
  defaults();

  if (row) {
    const e = replacing.entry;
    for (const name in fields) el(name).value = e.proposal[name];
    el("parameters").value = JSON.stringify(e.proposal.parameters, null, 2);
    el("seconds").value = e.proposal.budget.max_elapsed_seconds;
    el("review").checked = e.review_after;
    el("independent").checked = !!e.independent;
    if (e.depends_on) el("scope").textContent += ` · Keeps dependency ${e.depends_on}`;
    if (e.proposal.design_role === "replication") {
      el("scope").textContent += ` · Matched replication of ${e.proposal.parent_job_id}`;
    }
    updateSecondsHelper();
    summarizeParameters();
  }
  el("composer").showModal();
}

for (const [id, label] of Object.entries(fields)) {
  const box = node("label", label, id === "question" ? "field-label full" : "field-label");
  const field = node("textarea");
  field.rows = 2;
  field.required = true;
  field.maxLength = 2000;
  field.id = id;
  field.placeholder = fieldHints[id] || "";
  box.append(field);
  el("fields").append(box);
}

el("parameters").addEventListener("input", summarizeParameters);
el("seconds").addEventListener("input", updateSecondsHelper);
el("formatJson").onclick = () => {
  try {
    el("parameters").value = JSON.stringify(JSON.parse(el("parameters").value), null, 2);
    summarizeParameters();
  } catch (err) {
    el("invalid").textContent = "Invalid JSON: " + err.message;
  }
};

el("experiment").onsubmit = async event => {
  event.preventDefault();
  try {
    const r = routes[el("template").selectedIndex];
    const seconds = Math.trunc(Number(el("seconds").value));
    const params = JSON.parse(el("parameters").value);
    const proposal = {
      template: r.template,
      engine_sha256: r.engine_sha256,
      parameters: params,
      budget: { max_elapsed_seconds: seconds },
    };
    for (const id in fields) proposal[id] = el(id).value.trim();

    if (r.kind === "panel" || r.kind === "fixture") {
      const original = replacing?.entry.proposal;
      const horizon = Math.trunc((params.prefix_ticks || 0) + (params.challenge_ticks || 0)) || 72000;
      const ticks = Math.max(1, Math.trunc(params.founders * params.arms.length * horizon));
      Object.assign(proposal, {
        analysis_id: original?.analysis_id ?? "duet.matched_survival.v1",
        design_role: original?.design_role ?? "exploratory",
        parent_job_id: original?.parent_job_id ?? null,
        parent_snapshot_id: original?.parent_snapshot_id ?? null,
        question_id: original?.question_id ?? null,
      });
      Object.assign(proposal.budget, {
        max_gpu_seconds: r.kind === "fixture" ? Math.min(seconds, r.max_gpu_seconds || seconds) : seconds,
        max_logical_world_ticks: ticks,
        max_artifact_bytes: r.kind === "fixture" ? Math.min(1000000, r.max_artifact_bytes || 1000000) : 4294967296,
      });
    } else if (r.kind === "d2") {
      const ticks = Math.max(1, Math.trunc(params.origins.length * params.arms.length * params.total_ticks));
      const minTime = Math.max(seconds, Math.trunc((params.wall_seconds || 60) + 60));
      proposal.source_revision = page.source_revision;
      Object.assign(proposal.budget, {
        max_elapsed_seconds: minTime,
        max_gpu_seconds: minTime,
        max_logical_world_ticks: ticks,
        max_artifact_bytes: 1073741824,
      });
    }

    const entry = {
      ...replacing?.entry,
      source_revision: page.source_revision,
      grant_id: r.grant_id,
      proposal,
      review_after: el("review").checked,
      independent: el("independent").checked,
    };
    await edit(
      replacing ? "replace" : "append",
      { entries: [entry], ...(replacing ? { item_id: replacing.id } : {}) },
      editingRevision,
    );
    el("composer").close();
  } catch (error) {
    el("invalid").textContent = error.message;
    el("invalid").scrollIntoView?.({ block: "nearest", behavior: "smooth" });
  }
};

el("template").onchange = defaults;
el("dismiss").onclick = () => el("composer").close();
el("dismissTop").onclick = () => el("composer").close();
el("close").onclick = () => el("detail").close();
el("refresh").onclick = () => refresh(true).catch(showError);
el("toggle").onclick = () => edit(page.pause_reason ? "resume" : "pause").catch(showError);
el("clear").onclick = () => {
  if (confirm("Remove all waiting experiments?")) edit("clear").catch(showError);
};
el("add").onclick = () => compose().catch(showError);
el("addFromQueue").onclick = () => compose().catch(showError);
el("logout").onclick = () => {
  key = "";
  session++;
  location.reload();
};

el("toggleToken").onclick = () => {
  const input = el("token");
  const hide = input.type === "text";
  input.type = hide ? "password" : "text";
  el("toggleToken").textContent = hide ? "Show" : "Hide";
};

el("login").onsubmit = async event => {
  event.preventDefault();
  key = el("token").value.trim();
  el("token").value = "";
  el("token").type = "password";
  el("toggleToken").textContent = "Show";
  const btn = el("loginBtn");
  btn.disabled = true;
  btn.textContent = "Connecting…";
  try {
    await refresh(true);
    el("desk").hidden = false;
    el("auth").hidden = true;
    el("logout").hidden = false;
    el("refresh").hidden = false;
  } catch (error) {
    key = "";
    showError(error);
  } finally {
    btn.disabled = false;
    btn.textContent = "Connect";
  }
};

setInterval(() => {
  if (key && !document.hidden && !busy) {
    busy = true;
    refresh(false).catch(showError).finally(() => { busy = false; });
  }
}, 15000);
