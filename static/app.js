"use strict";
// ---------------------------------------------------------------- helpers
const $ = (s, el = document) => el.querySelector(s);
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const VIDEO_EXT = [".mjpeg", ".mjpg", ".mjp", ".avi", ".mp4", ".mov", ".mkv"];
const COND = { Baseline: { label: "Baseline", color: "var(--base)" }, Stim: { label: "Stim", color: "var(--stim)" } };
const S = { exp: null, sub: null, tab: "videos", state: null, subject: null, jobs: [], rv: null, pending: {} };

async function api(path, opts = {}) {
  let r;
  try { r = await fetch("/api/" + path, opts.body !== undefined && !(opts.body instanceof Blob) && !(opts.body instanceof File)
    ? { method: "POST", headers: { "Content-Type": "application/json" }, ...opts, body: JSON.stringify(opts.body) } : opts); }
  catch (e) { throw new Error("Bionics Lab Cut is not running. Start it from the Desktop shortcut (keep its black window open), then try again."); }
  const t = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(t.error || r.statusText);
  return t;
}
const qs = o => new URLSearchParams(o).toString();
const fileUrl = rel => "/files/" + rel.split("/").map(encodeURIComponent).join("/");
function toast(msg, bad = false) {
  const t = $("#toast"); t.textContent = msg; t.className = "toast" + (bad ? " bad" : "");
  clearTimeout(toast.h); toast.h = setTimeout(() => t.classList.add("hidden"), bad ? 7000 : 3200);
}
// in-page dialogs (the app's browser window may block the browser's own pop-up boxes)
function dialog({ title, text = "", input = null, ok = "OK", danger = false }) {
  return new Promise(res => {
    const m = $("#modal");
    m.innerHTML = `<div class="mbox"><h3>${esc(title)}</h3>${text ? `<p>${esc(text)}</p>` : ""}
      ${input !== null ? `<input id="mInput" placeholder="${esc(input)}" style="width:100%">` : ""}
      <div class="row" style="justify-content:flex-end;margin-top:14px"><button class="ghost" id="mNo">Cancel</button>
      <button id="mYes" class="${danger ? "dangerfill" : ""}">${esc(ok)}</button></div></div>`;
    m.classList.remove("hidden");
    const close = v => { m.classList.add("hidden"); m.innerHTML = ""; res(v); };
    const inp = $("#mInput");
    $("#mYes").onclick = () => close(inp ? inp.value.trim() || null : true);
    $("#mNo").onclick = () => close(inp ? null : false);
    m.onclick = e => { if (e.target === m) close(inp ? null : false); };
    (inp || $("#mYes")).focus();
    m.onkeydown = e => { if (e.key === "Enter") $("#mYes").click(); if (e.key === "Escape") $("#mNo").click(); };
  });
}
const askConfirm = (title, text, ok = "OK", danger = false) => dialog({ title, text, ok, danger });
const askText = (title, placeholder, ok = "Create") => dialog({ title, input: placeholder, ok });
async function askDelete(kind, name, what) {
  const typed = await dialog({ title: `Delete ${kind} "${name}"?`, danger: true, ok: "Delete", input: `type ${name} to confirm`,
    text: `${what} It is moved to the _deleted folder in your data folder (not erased), so it can be restored by moving it back. Type the ${kind} name to confirm.` });
  if (typed === null) return false;
  if (typed !== name) { toast(`Not deleted: the name typed did not match "${name}".`, true); return false; }
  return true;
}
async function deleteSubject() {
  if (!(await askDelete("subject", S.sub, `This removes ${S.sub}'s Baseline and Stim recordings, labels, corrections, frame ranges and analyses from the app.`))) return;
  const r = await api("delete/subject", { body: { exp: S.exp, sub: S.sub, confirm: S.sub } });
  toast("Moved to " + r.moved_to); S.sub = null; location.hash = encodeURIComponent(S.exp);
}

async function guard(fn) { try { return await fn(); } catch (e) { toast(e.message, true); } }
const isVideo = n => VIDEO_EXT.some(e => n.toLowerCase().endsWith(e));
const stem = n => n.replace(/\.[^.]+$/, "");
const norm = n => stem(n).toLowerCase().replace(/(timestamps?|times?|ts|frames?)/g, "").replace(/[^a-z0-9]+/g, "");

// ---------------------------------------------------------------- shell
async function loadState() {
  S.state = await api("state");
  $("#dataRoot").textContent = "Data: " + S.state.data_root;
  $("#dataRoot").title = S.state.data_root;
  $("#gpuTag").textContent = S.state.gpu ? "GPU: " + S.state.gpu : "GPU not found - running on CPU";
  $("#gpuTag").className = "gputag" + (S.state.gpu ? "" : " off");
  const sel = $("#expSelect"); const names = S.state.experiments.map(e => e.name);
  sel.innerHTML = names.length ? names.map(n => `<option ${n === S.exp ? "selected" : ""}>${esc(n)}</option>`).join("") : "<option value=''>(create an experiment)</option>";
  if (!S.exp || !names.includes(S.exp)) S.exp = names[0] || null;
  renderSubjects(); renderJobs(S.state.jobs);
}
function renderSubjects() {
  const e = S.state.experiments.find(x => x.name === S.exp);
  const list = $("#subjectList");
  if (!e) { list.innerHTML = `<div class="hint" style="padding:6px">Create an experiment first (top bar).</div>`; return; }
  list.innerHTML = e.subjects.length ? e.subjects.map(s => {
    const n = s.counts.Baseline + s.counts.Stim; const done = s.stages.filter(x => x === "reviewed").length;
    return `<a class="subj ${s.name === S.sub && S.tab !== "overview" ? "active" : ""}" href="#${encodeURIComponent(S.exp)}/${encodeURIComponent(s.name)}">${esc(s.name)}<small>${n ? `${done}/${n} reviewed` : "no videos"}</small></a>`;
  }).join("") : `<div class="hint" style="padding:6px">No subjects yet.</div>`;
  $("#overviewLink").classList.toggle("active", S.tab === "overview");
}
function route() {
  const [exp, sub, tab] = location.hash.slice(1).split("/").map(decodeURIComponent);
  if (exp) S.exp = exp;
  if (sub === "_overview") { S.tab = "overview"; S.sub = null; }
  else { S.sub = sub || null; S.tab = tab || "videos"; }
  render();
}
async function render() {
  await guard(loadState);
  const m = $("#main");
  if (!S.exp) { m.innerHTML = welcome(); return; }
  if (S.tab === "overview") return renderOverview();
  if (!S.sub) { m.innerHTML = welcome(); return; }
  await guard(async () => { S.subject = await api("subject?" + qs({ exp: S.exp, sub: S.sub })); });
  if (!S.subject) return;
  m.innerHTML = `<div class="row" style="justify-content:space-between;align-items:flex-start"><h1>${esc(S.sub)}</h1>
    <button class="ghost danger" id="delSubBtn" title="Delete this subject">Delete subject</button></div>
    <div class="sub">Experiment ${esc(S.exp)} · created ${esc(S.subject.profile.created || "")}</div>
    <div class="tabs">${[["videos", "1", "Videos"], ["review", "2", "Review labels"], ["analysis", "3", "Frame ranges & analysis"]]
      .map(([k, n, l]) => `<div class="tab ${S.tab === k ? "active" : ""}" data-tab="${k}"><span class="n">${n}</span>${l}</div>`).join("")}</div>
    <div id="tabBody"></div>`;
  $("#delSubBtn").onclick = () => guard(deleteSubject);
  m.querySelectorAll(".tab").forEach(t => t.onclick = () => location.hash = `${encodeURIComponent(S.exp)}/${encodeURIComponent(S.sub)}/${t.dataset.tab}`);
  ({ videos: renderVideos, review: renderReview, analysis: renderAnalysis })[S.tab]();
}
function welcome() {
  return `<h1>Bionics Lab Cut</h1><div class="sub">Local hind-limb gait analysis. Everything runs and stays on this computer.</div>
  <div class="card note" style="max-width:760px">
  <b>How it works</b><ol style="margin:8px 0 0 18px;padding:0;line-height:1.7">
  <li>Create an experiment (top bar), then a rat profile (left) - just its name. Each profile gets a <b>Baseline</b> and a <b>Stim</b> folder.</li>
  <li>Drop the MJPEG recordings and their timestamps files into each folder. They are converted to MP4, a frame-numbered copy is made, and the
  hind limb (Hip, Knee, Ankle, MTP, Toe) is auto-labelled with the v5 model.</li>
  <li>Review the labels frame by frame. Doubtful frames are listed; for any joint you get numbered placement options to choose from.</li>
  <li>Enter the frame ranges to analyse (numbers printed on the video) and run the analysis.</li>
  <li><b>All subjects overview</b> combines every subject of the experiment.</li></ol></div>`;
}

// ---------------------------------------------------------------- jobs
function renderJobs(list) {
  S.jobs = list;
  const live = list.filter(j => j.status === "queued" || j.status === "running");
  const b = $("#jobsBadge"); b.textContent = live.length; b.classList.toggle("hidden", !live.length);
  $("#jobsList").innerHTML = list.length ? list.map(j => `<div class="job"><div class="t"><span>${esc(j.title)}</span>
    <span class="pill ${j.status === "done" ? "ok" : j.status === "error" ? "bad" : "run"}">${j.status}</span></div>
    ${j.status === "running" ? `<div class="bar"><div style="width:${(100 * j.progress).toFixed(1)}%"></div></div>` : ""}
    <div class="msg">${esc(j.message || "")}</div></div>`).join("") : `<div class="empty">No jobs.</div>`;
}
function jobFor(rel) { return S.jobs.find(j => j.target === rel && (j.status === "running" || j.status === "queued")); }
let lastLive = 0;
async function pollJobs() {
  try {
    const list = await api("jobs"); renderJobs(list);
    const live = list.filter(j => j.status === "queued" || j.status === "running").length;
    if (S.tab === "videos" && S.subject) updateRecProgress();
    if (live !== lastLive) { lastLive = live; if (S.tab !== "review") softRefresh(); else loadState().catch(() => {}); }
    $("#offline").classList.add("hidden");
  } catch (e) { $("#offline").classList.remove("hidden"); }
  setTimeout(pollJobs, 2000);
}
async function softRefresh() {
  if (S.uploading) return;
  if (S.tab === "videos" && S.sub) { S.subject = await api("subject?" + qs({ exp: S.exp, sub: S.sub })); loadState(); renderVideosLists(); }
  else if (S.tab === "analysis" && S.sub) { S.subject = await api("subject?" + qs({ exp: S.exp, sub: S.sub })); renderRuns($("#runsBox"), S.subject.runs); }
  else if (S.tab === "overview") renderOverview(true);
}

// ---------------------------------------------------------------- tab 1: videos
function renderVideos() {
  $("#tabBody").innerHTML = `
  <div class="hint" style="margin-bottom:14px">Folder: ${esc(S.state.data_root)}\\${esc(S.subject.rel.replaceAll("/", "\\"))}</div>
  <div class="grid2">${Object.keys(COND).map(c => `
    <div class="card" id="cond_${c}"><div class="cond-head"><span class="cond-dot" style="background:${COND[c].color}"></span><h3 style="margin:0">${c}</h3>
      <span class="hint" id="count_${c}"></span></div>
      <div class="drop" data-cond="${c}"><b>Drop a camera folder here</b> (e.g. <i>gragas_${c === "Stim" ? "stimulation" : "baseline"}</i>)<br>
        or MJPEG videos with their timestamps files<br>
        <span class="droplinks">click to choose files · <a href="#" class="pickdir">choose a folder</a></span>
        <input type="file" multiple class="hidden pickfiles" accept=".mjpeg,.mjpg,.mjp,.avi,.mp4,.mov,.mkv,.txt,.csv,.tsv,.dat,.log,.json,.timestamps">
        <input type="file" class="hidden pickfolder" webkitdirectory directory multiple></div>
      <div class="pairbox"></div><div class="reclist"></div></div>`).join("")}</div>
  <div class="hint" style="margin-top:12px">Each recording: conversion to MP4 (one MP4 frame per camera frame, timing from the timestamps file) →
  frame-numbered video and auto-labelling run in parallel → labelled video. Frame numbers start at ${S.state.first_frame_number}.</div>`;
  document.querySelectorAll(".drop").forEach(dz => {
    const inp = $(".pickfiles", dz), dir = $(".pickfolder", dz), c = dz.dataset.cond;
    dz.onclick = e => { if (e.target !== inp && e.target !== dir) inp.click(); };
    $(".pickdir", dz).onclick = e => { e.preventDefault(); e.stopPropagation(); dir.click(); };
    inp.onchange = () => guard(() => pairFiles(c, [...inp.files].map(f => ({ file: f, dir: "" }))));
    dir.onchange = () => guard(() => pairFiles(c, [...dir.files].map(f => ({ file: f, dir: (f.webkitRelativePath || "").split("/").slice(0, -1).join("/") }))));
    dz.ondragover = e => { e.preventDefault(); dz.classList.add("over"); };
    dz.ondragleave = () => dz.classList.remove("over");
    dz.ondrop = e => { e.preventDefault(); dz.classList.remove("over"); guard(async () => pairFiles(c, await filesFromDrop(e.dataTransfer))); };
  });
  renderVideosLists();
}
// ---- dropped / chosen files and folders -> [{file, dir}] (folders are read recursively)
async function filesFromDrop(dt) {
  const entries = [...dt.items].filter(i => i.kind === "file").map(i => i.webkitGetAsEntry && i.webkitGetAsEntry()).filter(Boolean);
  if (!entries.length) return [...dt.files].map(f => ({ file: f, dir: "" }));
  const out = [];
  const walk = async (entry, dir) => {
    if (entry.isFile) out.push({ file: await new Promise((res, rej) => entry.file(res, rej)), dir });
    else if (entry.isDirectory) {
      const sub = dir ? dir + "/" + entry.name : entry.name, reader = entry.createReader();
      for (;;) {
        const batch = await new Promise((res, rej) => reader.readEntries(res, rej));
        if (!batch.length) break;
        for (const e of batch) await walk(e, sub);
      }
    }
  };
  for (const e of entries) await walk(e, "");
  return out;
}
const TS_EXT = [".txt", ".csv", ".tsv", ".dat", ".log", ".json", ".timestamps"];
const isManifest = n => /^camera_recordings.*\.csv$/i.test(n);
function parseCsv(text) {
  const lines = text.split(/\r?\n/).filter(l => l.trim());
  if (!lines.length) return [];
  const head = lines[0].split(",").map(h => h.trim());
  return lines.slice(1).map(l => { const v = l.split(","); return Object.fromEntries(head.map((h, i) => [h, (v[i] || "").trim()])); });
}
async function pairFiles(cond, items) {
  const dirs = [...new Set(items.map(x => x.dir))];
  const videoDirs = dirs.filter(d => items.some(x => x.dir === d && isVideo(x.file.name)));
  const multi = videoDirs.length > 1;
  const pairs = [], tsAll = [], used = new Set(), ignored = [];
  for (const d of dirs) {
    const here = items.filter(x => x.dir === d);
    const vids = here.filter(x => isVideo(x.file.name)).map(x => x.file);
    const man = here.find(x => isManifest(x.file.name));
    const ts = here.filter(x => !isVideo(x.file.name) && !isManifest(x.file.name) && TS_EXT.some(e => x.file.name.toLowerCase().endsWith(e))).map(x => x.file);
    tsAll.push(...ts.map(f => ({ f, label: multi ? `${d.split("/").pop()}/${f.name}` : f.name })));
    let rows = [];
    if (man) { try { rows = parseCsv(await man.file.text()); } catch (e) { rows = []; } }
    for (const v of vids) {
      const row = rows.find(r => r.video_file === v.name);
      let best = row && row.timestamps_file ? ts.find(t => t.name === row.timestamps_file && !used.has(t)) : null;
      const k = norm(v.name);
      if (!best) best = ts.find(t => !used.has(t) && norm(t.name) === k) || ts.find(t => !used.has(t) && norm(t.name) && (norm(t.name).startsWith(k) || k.startsWith(norm(t.name))));
      if (!best && vids.length === 1 && ts.length === 1) best = ts[0];
      if (best) used.add(best);
      const folder = d.split("/").pop();
      const cam = row ? [row.camera_resolution, row.camera_framerate_fps && `${(+row.camera_framerate_fps).toFixed(0)} fps`, row.video_frame_count && `${row.video_frame_count} frames`].filter(Boolean).join(" · ") : "";
      pairs.push({ video: v, ts: best || null, name: multi && folder ? `${folder}-${stem(v.name)}` : stem(v.name), dir: d, cam });
    }
    here.filter(x => !isVideo(x.file.name) && !isManifest(x.file.name) && !ts.includes(x.file)).forEach(x => ignored.push(x.file.name));
  }
  if (!pairs.length) throw new Error("No video file found (.mjpeg, .mjpg, .avi, .mp4) in what was dropped");
  pairs.sort((a, b) => a.dir.localeCompare(b.dir, undefined, { numeric: true }) || a.name.localeCompare(b.name, undefined, { numeric: true }));
  tsAll.filter(t => !used.has(t.f)).forEach(t => ignored.push(t.label));
  const ts = tsAll.map(t => t.f), tsLabel = tsAll.map(t => t.label);
  S.pending[cond] = { pairs, ts };
  // warn when a folder name points at the other condition (e.g. a *_stimulation folder dropped on Baseline)
  const other = cond === "Baseline" ? /stim/i : /base/i;
  const wrong = videoDirs.filter(d => other.test(d.split("/").pop()));
  const noTs = pairs.filter(p => !p.ts).length;
  const box = $(`#cond_${cond} .pairbox`);
  box.innerHTML = `${wrong.length ? `<div class="warnline" style="margin-bottom:8px">Check the condition: ${wrong.map(esc).join(", ")} looks like ${cond === "Baseline" ? "Stim" : "Baseline"}, but you dropped it on <b>${cond}</b>.</div>` : ""}
    <div class="hint" style="margin-bottom:6px">${pairs.length} recording(s)${videoDirs.length ? " from " + videoDirs.map(d => `<b>${esc(d || "(files)")}</b>`).join(", ") : ""}
    · ${pairs.length - noTs} paired with a timestamps file${noTs ? ` · <span class="bad">${noTs} without</span>` : ""}${ignored.length ? ` · not used: ${esc(ignored.slice(0, 6).join(", "))}${ignored.length > 6 ? ` and ${ignored.length - 6} more` : ""}` : ""}</div>
    <div class="tablebox" style="max-height:340px"><table class="pairs"><tr><th>Recording name</th><th>Video</th><th>Timestamps file</th><th>fps*</th></tr>
    ${pairs.map((p, i) => `<tr><td><input data-i="${i}" class="pname" value="${esc(p.name)}"></td><td>${esc(p.video.name)}<br><span class="hint">${(p.video.size / 1e6).toFixed(1)} MB${p.cam ? " · camera: " + esc(p.cam) : ""}</span></td>
    <td><select data-i="${i}" class="pts"><option value="">(none)</option>${ts.map((t, k) => `<option value="${k}" ${p.ts === t ? "selected" : ""}>${esc(tsLabel[k])}</option>`).join("")}</select></td>
    <td><input data-i="${i}" class="pfps" type="number" step="any" placeholder="from ts" style="width:80px"></td></tr>`).join("")}</table></div>
    <div class="row" style="margin-top:8px"><button class="go">Upload & process ${pairs.length}</button><button class="ghost cancel">Cancel</button>
    <span class="hint">*fps is only used when there is no timestamps file. A name that already exists asks before replacing.</span></div><div class="upmsg msg"></div>`;
  $(".cancel", box).onclick = () => { box.innerHTML = ""; delete S.pending[cond]; };
  $(".go", box).onclick = () => uploadPairs(cond, box);
}
function putFile(params, file, onprog) {
  return new Promise((res, rej) => {
    const x = new XMLHttpRequest(); x.open("PUT", "/api/upload?" + qs(params));
    x.upload.onprogress = e => e.lengthComputable && onprog(e.loaded / e.total);
    x.onload = () => x.status < 300 ? res() : rej(new Error((JSON.parse(x.responseText || "{}").error) || x.statusText));
    x.onerror = () => rej(new Error("Bionics Lab Cut is not running. Start it from the Desktop shortcut (keep its black window open), then try again.")); x.send(file);
  });
}
async function uploadPairs(cond, box) {
  const P = S.pending[cond]; const msg = $(".upmsg", box); $(".go", box).disabled = true; S.uploading = true;
  const rows = P.pairs.map((p, i) => ({ ...p, name: $(`.pname[data-i="${i}"]`, box).value.trim(), ts: ($(`.pts[data-i="${i}"]`, box).value !== "" ? P.ts[+$(`.pts[data-i="${i}"]`, box).value] : null), fps: $(`.pfps[data-i="${i}"]`, box).value }));
  const existing = S.subject.recordings[cond].map(r => r.name);
  try {
    for (const r of rows) {
      if (!r.name) throw new Error("every recording needs a name");
      if (existing.includes(r.name) && !(await askConfirm("Recording already exists", `${cond}/${r.name} already exists. Replace its files and reprocess it?`, "Replace"))) continue;
      const base = { exp: S.exp, sub: S.sub, cond, rec: r.name };
      await putFile({ ...base, kind: "video", name: r.video.name }, r.video, f => msg.textContent = `Uploading ${r.video.name}: ${(100 * f).toFixed(0)} %`);
      if (r.ts) await putFile({ ...base, kind: "timestamps", name: r.ts.name }, r.ts, () => msg.textContent = `Uploading ${r.ts.name}`);
      await api("process", { body: { ...base, fps: r.fps || null } });
      msg.textContent = `${r.name}: queued`;
    }
    box.innerHTML = ""; delete S.pending[cond]; toast("Uploaded. Conversion and labelling run in the background.");
  } catch (e) { toast(e.message, true); $(".go", box).disabled = false; }
  S.uploading = false; softRefresh();
}
function stagePill(r) {
  const s = r.stage || "new";
  const cls = s === "reviewed" ? "ok" : s === "labelled" ? "ok" : s === "error" || s === "interrupted" ? "bad" : ["uploaded", "new"].includes(s) ? "" : "run";
  return `<span class="pill ${cls}">${s === "labelled" ? "labelled - review" : s}</span>`;
}
function renderVideosLists() {
  for (const c of Object.keys(COND)) {
    const recs = S.subject.recordings[c]; const el = $(`#cond_${c} .reclist`); if (!el) return;
    $(`#count_${c}`).textContent = recs.length ? `${recs.length} recording${recs.length > 1 ? "s" : ""}` : "";
    el.innerHTML = recs.length ? recs.map(r => recCard(c, r)).join("") : `<div class="empty">No recordings yet.</div>`;
    el.querySelectorAll("[data-act]").forEach(b => b.onclick = () => recAction(c, b.dataset.rec, b.dataset.act));
  }
  updateRecProgress();
}
function recCard(c, r) {
  const ts = r.timestamps || {};
  const info = [r.n_frames ? `${r.n_frames} frames` : "", r.fps ? `${(+r.fps).toFixed(2)} fps` : "", r.width ? `${r.width}×${r.height}` : "",
    ts.dropped_frames_est ? `${ts.dropped_frames_est} dropped frame(s) in timestamps` : "",
    r.all_five_pct !== undefined ? `all 5 joints on ${r.all_five_pct}% of frames` : "", r.corrections ? `${r.corrections} correction(s)` : ""].filter(Boolean).join(" · ");
  const f = r.files || {};
  return `<div class="rec" data-rel="${esc(r.rel)}"><div class="rec-top"><span class="rec-name">${esc(r.name)}</span>${stagePill(r)}
    ${r.labeled_stale ? `<span class="pill warn">markers changed - redraw</span>` : ""}</div>
    <div class="rec-info">${esc(info) || esc(r.raw.join(", "))}</div>
    ${r.error ? `<div class="err">${esc(r.error)}</div>` : ""}
    ${(r.warnings || []).map(w => `<div class="warnline">${esc(w)}</div>`).join("")}
    <div class="prog"></div>
    <div class="rec-actions">
      ${f.numbered ? `<a class="btn ghost small" href="${fileUrl(r.rel + "/numbered.mp4")}" target="_blank">▶ Frame-numbered video</a>` : ""}
      ${f.labeled ? `<a class="btn ghost small" href="${fileUrl(r.rel + "/labeled.mp4")}" target="_blank">▶ Labelled video</a>` : ""}
      ${f.keypoints ? `<button class="small" data-act="review" data-rec="${esc(r.name)}">Review labels</button>` : ""}
      ${["error", "interrupted", "uploaded"].includes(r.stage) ? `<button class="small" data-act="${f.video ? (f.keypoints ? "render" : "label") : "convert"}" data-rec="${esc(r.name)}">Retry</button>` : ""}
      ${f.video && !f.numbered && r.stage !== "converting" ? `<button class="ghost small" data-act="numbered" data-rec="${esc(r.name)}">Make numbered video</button>` : ""}
      ${f.keypoints ? `<button class="ghost small" data-act="label" data-rec="${esc(r.name)}">Re-label</button>` : ""}
      <button class="danger small" data-act="delete" data-rec="${esc(r.name)}">Delete</button>
    </div></div>`;
}
function updateRecProgress() {
  document.querySelectorAll(".rec[data-rel]").forEach(el => {
    const live = S.jobs.filter(j => j.target === el.dataset.rel && (j.status === "running" || j.status === "queued"));
    $(".prog", el).innerHTML = live.map(j => `<div class="msg">${esc(j.title.split(" ")[0] === "Auto-label" ? "Auto-labelling" : j.kind)} – ${j.status === "queued" ? "waiting in queue" : esc(j.message)}</div>
      ${j.status === "running" ? `<div class="bar"><div style="width:${(100 * j.progress).toFixed(1)}%"></div></div>` : ""}`).join("");
  });
}
async function recAction(cond, rec, act) {
  if (act === "review") { S.reviewPick = { cond, rec }; location.hash = `${encodeURIComponent(S.exp)}/${encodeURIComponent(S.sub)}/review`; return; }
  if (act === "delete" && !(await askConfirm("Delete recording?", `Delete ${cond}/${rec} and all its files (uploaded video, converted videos, labels, corrections)? This cannot be undone.`, "Delete", true))) return;
  if (act === "label" && !(await askConfirm("Re-label?", `Run auto-labelling again for ${rec}? Your corrections are kept and re-applied.`, "Re-label"))) return;
  await guard(async () => { await api("action", { body: { exp: S.exp, sub: S.sub, cond, rec, action: act } }); toast(act === "delete" ? "Deleted" : "Queued"); softRefresh(); });
}

// ---------------------------------------------------------------- tab 2: review
function renderReview() {
  const recs = Object.entries(S.subject.recordings).flatMap(([c, l]) => l.filter(r => r.files.keypoints).map(r => ({ c, r })));
  if (!recs.length) { $("#tabBody").innerHTML = `<div class="card empty">No labelled recordings yet. Upload videos in tab 1; auto-labelling runs in the background.</div>`; return; }
  const pick = S.reviewPick && recs.find(x => x.c === S.reviewPick.cond && x.r.name === S.reviewPick.rec) ? S.reviewPick : { cond: recs[0].c, rec: recs[0].r.name };
  S.reviewPick = pick;
  $("#tabBody").innerHTML = `
  <div class="row" style="margin-bottom:12px"><label>Recording <select id="recSel">${recs.map(x => `<option value="${esc(x.c)}|${esc(x.r.name)}" ${x.c === pick.cond && x.r.name === pick.rec ? "selected" : ""}>${x.c} / ${esc(x.r.name)} – ${x.r.stage}</option>`).join("")}</select></label>
    <span id="rvStatus"></span><div class="spacer" style="flex:1"></div>
    <button class="ghost" id="markBtn" title="Pick a joint, then click it on each frame where it is missing">✎ Mark missing joints</button>
    <button class="ghost" id="fixBtn" title="Tick one or more joints, then click where each should be, frame by frame">✥ Correct joints</button>
    <button class="ghost" id="redrawBtn">Redraw labelled video</button><button class="ok" id="approveBtn">Mark reviewed ✓</button></div>
  <div class="review"><div>
    <div id="markBar" class="markbar hidden"></div>
    <div class="viewer"><canvas id="cv"></canvas>
      <div class="vbar"><span class="frameno" id="fno"></span>
        <button class="ghost small" id="pf" title="previous flagged frame (Shift+←)">⇤ flagged</button>
        <button class="ghost small" id="p1" title="previous frame (←)">◀</button>
        <input type="range" id="slider" min="0" value="0"><button class="ghost small" id="n1" title="next frame (→)">▶</button>
        <button class="ghost small" id="nf" title="next flagged frame (Shift+→)">flagged ⇥</button>
        <input type="number" id="fin" title="go to frame">
        <span class="seg"><button class="ghost small" id="zCorr">Corridor</button><button class="ghost small" id="zLeg">Zoom on leg</button></span>
        <span id="ftime" style="font-size:12px;color:#9aa4b2"></span></div></div>
    <details style="margin-top:12px"><summary style="cursor:pointer;font-weight:600">Play the labelled video</summary><video id="lv" controls preload="none" style="margin-top:8px"></video></details>
    <div class="card rangecard" style="margin-top:12px">
      <h3>Labels accurate? Enter the walking range to analyse</h3>
      <div class="hint">Use the frame numbers shown on the image (both ends included). Step to the first frame of the walk and press <b>use current frame</b>, then do the same for the last frame.</div>
      <div class="row" style="margin-top:10px;flex-wrap:wrap;gap:8px;align-items:center">
        <label>Start frame <input type="number" id="rgStart" style="width:96px"></label><button class="ghost small" id="rgStartCur">use current frame</button>
        <span style="width:10px"></span>
        <label>End frame <input type="number" id="rgEnd" style="width:96px"></label><button class="ghost small" id="rgEndCur">use current frame</button>
        <span style="width:10px"></span>
        <button class="ghost" id="rgAdd">Save range</button><button id="rgGo">Save &amp; go to analysis →</button>
      </div>
      <div id="rgList" style="margin-top:10px"></div>
    </div>
  </div>
  <div class="side">
    <div class="card"><h3>Joints on this frame</h3><div class="joints" id="joints"></div>
      <div class="hint" style="margin-top:6px">Click a joint (or its marker) to see placement options.</div></div>
    <div class="card" id="optCard"><h3 id="optTitle">Options</h3><div id="opts" class="hint">Select a joint.</div></div>
    <div class="card"><h3>Frames to check <span class="hint" id="flagCount"></span></h3>
      <div class="row" style="margin-bottom:6px"><label class="hint"><input type="checkbox" id="onlySerious"> only missing / out-of-line</label></div>
      <div class="flaglist" id="flags"></div></div>
    <div class="card"><h3>Corrections</h3><div id="corrs" class="hint"></div></div>
    <div class="hint"><kbd>←</kbd><kbd>→</kbd> frame · <kbd>Shift</kbd>+arrows flagged frames · <kbd>1</kbd>–<kbd>9</kbd> use option · <kbd>Del</kbd> delete mark · drag a marker to move it · <kbd>Z</kbd> zoom</div>
  </div></div>`;
  $("#recSel").onchange = e => { const [c, r] = e.target.value.split("|"); S.reviewPick = { cond: c, rec: r }; loadReview(); };
  loadReview();
}
async function loadReview(keepFrame) {
  const p = S.reviewPick; const prev = S.rv && keepFrame ? S.rv : null;
  const d = await guard(() => api("review?" + qs({ exp: S.exp, sub: S.sub, cond: p.cond, rec: p.rec })));
  if (!d) return;
  const rec = S.subject.recordings[p.cond].find(r => r.name === p.rec);
  S.rv = { ...d, i: prev ? prev.i : (d.flags[0] ? d.flags[0].i : 0), joint: prev ? prev.joint : null, zoom: prev ? prev.zoom : true, mark: prev ? prev.mark : null, opts: null, place: false, rel: rec.rel, params: { exp: S.exp, sub: S.sub, cond: p.cond, rec: p.rec } };
  const R = S.rv;
  $("#slider").max = R.n - 1; $("#lv").src = rec.files.labeled ? fileUrl(rec.rel + "/labeled.mp4") + "?v=" + Date.now() : "";
  $("#rvStatus").innerHTML = (R.status.stage === "reviewed" ? `<span class="pill ok">reviewed</span>` : `<span class="pill warn">not yet reviewed</span>`) +
    (R.status.labeled_stale ? ` <span class="pill warn">labelled video out of date</span>` : "");
  $("#approveBtn").textContent = R.status.stage === "reviewed" ? "Reviewed ✓ (undo)" : "Mark reviewed ✓";
  $("#approveBtn").onclick = () => guard(async () => { await api("action", { body: { ...R.params, action: R.status.stage === "reviewed" ? "unapprove" : "approve" } }); S.subject = await api("subject?" + qs({ exp: S.exp, sub: S.sub })); loadReview(true); toast("Saved"); });
  $("#markBtn").onclick = () => S.rv.mark ? guard(finishMarking) : toggleMark(true);
  $("#fixBtn").onclick = () => toggleMark(true, "fix");
  $("#redrawBtn").onclick = () => guard(async () => { await api("action", { body: { ...R.params, action: "render" } }); toast("Redrawing the labelled video in the background"); });
  $("#slider").oninput = e => go(+e.target.value);
  $("#fin").onchange = e => go(+e.target.value - R.base);
  $("#p1").onclick = () => go(R.i - 1); $("#n1").onclick = () => go(R.i + 1);
  $("#pf").onclick = () => jumpFlag(-1); $("#nf").onclick = () => jumpFlag(1);
  $("#zCorr").onclick = () => { R.zoom = false; draw(true); }; $("#zLeg").onclick = () => { R.zoom = true; draw(true); };
  $("#onlySerious").onchange = renderFlags;
  const cv = $("#cv"); bindCanvas(cv);
  // (flag timeline bar removed at the user's request; flagged frames stay in the "Frames to check" list)
  $("#rgStartCur").onclick = () => { $("#rgStart").value = R.i + R.base; };
  $("#rgEndCur").onclick = () => { $("#rgEnd").value = R.i + R.base; };
  $("#rgAdd").onclick = () => guard(() => saveReviewRange(false));
  $("#rgGo").onclick = () => guard(() => saveReviewRange(true));
  renderRangeCard();
  renderFlags(); renderCorrs(); renderMarkBar(); go(R.i, true);
}
// ---- "Mark missing joints" mode: pick a joint, click it on the image, skeleton updates at once
function missingFrames(k) { const R = S.rv; const out = []; for (let i = 0; i < R.n; i++) if (R.src[i][k] === "") out.push(i); return out; }
// selected joints still missing on frame i, in hip -> toe order
function todoHere(i) { const R = S.rv; if (R.mark.mode === "fix") return R.mark.sel.filter(k => !R.mark.done.includes(k)); return R.mark.sel.filter(k => R.src[i][k] === ""); }
function markFrames() { const R = S.rv; const out = []; for (let i = 0; i < R.n; i++) if (todoHere(i).length) out.push(i); return out; }
// current joint = first selected joint still missing on this frame (keeps the current one if none is missing)
function pickK() { const R = S.rv, t = todoHere(R.i); if (t.length) R.mark.k = t[0]; else if (!R.mark.sel.includes(R.mark.k) && R.mark.sel.length) R.mark.k = R.mark.sel[0]; }
function toggleMark(on, mode = "mark") {
  const R = S.rv;
  if (on) {
    const sel = mode === "fix" ? [] : R.names.map((_, j) => j).filter(j => R.src[R.i][j] === "");     // pre-tick what is missing here
    R.mark = { mode, k: sel[0] ?? 0, sel, done: [], next: "frame", picking: true, auto: true, hist: [], i: R.i }; R.joint = null; R.opts = null; R.place = false;
    $("#optTitle").textContent = "Options"; $("#opts").innerHTML = mode === "fix" ? "Correct mode: tick the joints to correct, then press Start correcting." : "Marking mode: tick the joints to mark, then press Start marking.";
  } else {
    const changed = R.mark && R.mark.hist.length; R.mark = null;
    if (changed) loadReview(true);
  }
  renderMarkBar(); renderFlags(); renderJoints(); paint();
}
function startMarking() {
  const R = S.rv; if (!R.mark.sel.length) return toast("Tick at least one joint to mark", true);
  R.mark.sel.sort((a, b) => a - b); R.mark.picking = false;
  if (R.mark.mode === "fix") { R.mark.i = R.i; R.mark.done = []; R.mark.k = R.mark.sel[0]; renderMarkBar(); renderFlags(); renderJoints(); paint(); return; }
  if (todoHere(R.i).length) { pickK(); renderMarkBar(); renderFlags(); renderJoints(); paint(); return; }
  const fr = markFrames(); renderFlags();
  if (!fr.length) { R.mark.k = R.mark.sel[0]; renderMarkBar(); paint(); return toast("The selected joints are not missing on any frame - click to move them, or drag a marker"); }
  go(fr.find(f => f > R.i) ?? fr[0], true);
}
function renderMarkBar() {
  const R = S.rv, bar = $("#markBar"); if (!bar) return;
  $("#markBtn").textContent = R.mark ? `✓ Finish ${R.mark.mode === "fix" ? "correcting" : "marking"} & save into video` : "✎ Mark missing joints"; $("#markBtn").classList.toggle("on", !!R.mark);
  $("#fixBtn").classList.toggle("hidden", !!R.mark);
  $("#cv").classList.toggle("marking", !!R.mark && !R.mark.picking);
  if (!R.mark) { bar.classList.add("hidden"); bar.innerHTML = ""; return; }
  bar.classList.remove("hidden");
  const chip = (n, j, on, extra = "") => `<button class="small chip ${on ? "on" : ""}" data-mk="${j}" title="key ${j + 1}">${extra}<span class="sw" style="background:${R.colors[j]}"></span>${n} <span class="cnt">${missingFrames(j).length}</span></button>`;
  if (R.mark.mode === "fix") return renderFixBar(bar, chip);
  if (R.mark.picking) {
    bar.innerHTML = `<div class="row" style="gap:6px;flex-wrap:wrap;align-items:center"><b>1. Tick the joints to mark:</b>
      ${R.names.map((n, j) => chip(n, j, R.mark.sel.includes(j), R.mark.sel.includes(j) ? "✓ " : "")).join("")}
      <button class="ghost small" id="mkAll">${R.mark.sel.length === R.names.length ? "Clear all" : "Select all"}</button>
      <span style="flex:1"></span>
      <button class="small" id="mkStart" ${R.mark.sel.length ? "" : "disabled"}>2. Start marking →</button>
      <button class="ghost small" id="mkCancel">Cancel</button></div>
      <div class="hint" style="margin-top:6px">Numbers = frames where that joint is missing. On each frame you will be asked for the ticked joints in order Hip → Knee → Ankle → MTP → Toe (only the ones missing there); after the last one it goes to the next frame. Keys <kbd>1</kbd>–<kbd>5</kbd> tick, <kbd>Enter</kbd> start.</div>`;
    bar.querySelectorAll("[data-mk]").forEach(b => b.onclick = () => toggleSel(+b.dataset.mk));
    $("#mkAll").onclick = () => { R.mark.sel = R.mark.sel.length === R.names.length ? [] : R.names.map((_, j) => j); renderMarkBar(); };
    $("#mkStart").onclick = startMarking;
    $("#mkCancel").onclick = () => toggleMark(false);
    return;
  }
  const k = R.mark.k, todo = todoHere(R.i), here = R.src[R.i][k] === "", left = markFrames().length;
  bar.innerHTML = `<div class="row" style="gap:6px;flex-wrap:wrap;align-items:center"><b>Now marking:</b>
    ${R.mark.sel.map(j => chip(R.names[j], j, j === k, todo.includes(j) ? "" : "✓ ")).join("")}
    <button class="ghost small" id="mkPick">Change joints</button>
    <span style="flex:1"></span>
    <label class="hint"><input type="checkbox" id="mkAuto" ${R.mark.auto ? "checked" : ""}> next joint / next frame automatically</label>
    <button class="ghost small" id="mkDel" ${R.xy[R.i][k] && R.xy[R.i][k][0] !== null ? "" : "disabled"}>Delete ${R.names[k]} here (Del)</button>
    <button class="ghost small" id="mkUndo" ${R.mark.hist.length ? "" : "disabled"}>Undo last (U)</button>
    <button class="small ok" id="mkDone">✓ Finish marking &amp; save into video</button></div>
    <div class="hint" style="margin-top:6px">Click on the image where the <b style="color:${R.colors[k]}">${R.names[k]}</b> is.
    ${here ? `It is <b>missing</b> on this frame${todo.length > 1 ? ` (then ${todo.filter(j => j !== k).map(j => R.names[j]).join(", ")})` : ""}.` : todo.length ? "" : `All ticked joints are marked on this frame: click to move the ${R.names[k]}, or drag any marker.`}
    ${left} frame(s) still missing a ticked joint · ${R.mark.hist.length} marked so far · keys: <kbd>N</kbd> next frame to mark, <kbd>Del</kbd> delete, <kbd>←</kbd><kbd>→</kbd> step, <kbd>1</kbd>–<kbd>5</kbd> joint, <kbd>U</kbd> undo, <kbd>Esc</kbd> stop</div>`;
  bar.querySelectorAll("[data-mk]").forEach(b => b.onclick = () => setMarkJoint(+b.dataset.mk));
  $("#mkPick").onclick = () => { R.mark.picking = true; renderMarkBar(); renderFlags(); paint(); };
  $("#mkAuto").onchange = e => { R.mark.auto = e.target.checked; };
  $("#mkUndo").onclick = () => guard(markUndo);
  $("#mkDel").onclick = () => guard(deleteMark);
  $("#mkDone").onclick = () => guard(finishMarking);
}
function renderFixBar(bar, chip) {
  const R = S.rv;
  if (R.mark.picking) {
    bar.innerHTML = `<div class="row" style="gap:6px;flex-wrap:wrap;align-items:center"><b>1. Tick the joints to correct:</b>
      ${R.names.map((n, j) => chip(n, j, R.mark.sel.includes(j), R.mark.sel.includes(j) ? "✓ " : "")).join("")}
      <button class="ghost small" id="mkAll">${R.mark.sel.length === R.names.length ? "Clear all" : "Select all"}</button>
      <span style="flex:1"></span>
      <button class="small" id="mkStart" ${R.mark.sel.length ? "" : "disabled"}>2. Start correcting →</button>
      <button class="ghost small" id="mkCancel">Cancel</button></div>
      <div class="hint" style="margin-top:6px">On each frame you will be asked for the ticked joints in order Hip → Knee → Ankle → MTP → Toe: click where the joint should be (or <b>Skip</b> if it is already right). After the last one it goes to the next frame. Keys <kbd>1</kbd>–<kbd>5</kbd> tick, <kbd>Enter</kbd> start.</div>`;
    bar.querySelectorAll("[data-mk]").forEach(b => b.onclick = () => toggleSel(+b.dataset.mk));
    $("#mkAll").onclick = () => { R.mark.sel = R.mark.sel.length === R.names.length ? [] : R.names.map((_, j) => j); renderMarkBar(); };
    $("#mkStart").onclick = startMarking;
    $("#mkCancel").onclick = () => toggleMark(false);
    return;
  }
  const k = R.mark.k, todo = todoHere(R.i), has = R.xy[R.i][k] && R.xy[R.i][k][0] !== null;
  bar.innerHTML = `<div class="row" style="gap:6px;flex-wrap:wrap;align-items:center"><b>Now correcting:</b>
    ${R.mark.sel.map(j => chip(R.names[j], j, j === k, R.mark.done.includes(j) ? "✓ " : "")).join("")}
    <button class="ghost small" id="mkPick">Change joints</button>
    <span style="flex:1"></span>
    <button class="small" id="mkSkip">Skip ${R.names[k]} – it's right (S)</button>
    <label class="hint"><input type="checkbox" id="mkAuto" ${R.mark.auto ? "checked" : ""}> then go to</label>
    <select id="mkNext" class="small"><option value="frame" ${R.mark.next === "frame" ? "selected" : ""}>next frame</option><option value="flag" ${R.mark.next === "flag" ? "selected" : ""}>next flagged frame</option></select>
    <button class="ghost small" id="mkDel" ${has ? "" : "disabled"}>Delete ${R.names[k]} here (Del)</button>
    <button class="ghost small" id="mkUndo" ${R.mark.hist.length ? "" : "disabled"}>Undo last (U)</button>
    <button class="small ok" id="mkDone">✓ Finish correcting &amp; save into video</button></div>
    <div class="hint" style="margin-top:6px">${todo.length ? `Click on the image where the <b style="color:${R.colors[k]}">${R.names[k]}</b> should be${has ? " (or drag its marker)" : " - it has no marker on this frame"}${todo.length > 1 ? `; then ${todo.filter(j => j !== k).map(j => R.names[j]).join(", ")}` : ""}.`
      : `All ticked joints done on this frame - press <kbd>N</kbd> for the next frame, or click again to move the ${R.names[k]}.`}
    ${R.mark.hist.length} change(s) so far · keys: <kbd>S</kbd>/<kbd>Space</kbd> skip joint, <kbd>N</kbd> next frame, <kbd>Del</kbd> delete, <kbd>←</kbd><kbd>→</kbd> step, <kbd>1</kbd>–<kbd>5</kbd> joint, <kbd>U</kbd> undo, <kbd>Esc</kbd> stop</div>`;
  bar.querySelectorAll("[data-mk]").forEach(b => b.onclick = () => setMarkJoint(+b.dataset.mk));
  $("#mkPick").onclick = () => { R.mark.picking = true; renderMarkBar(); renderFlags(); paint(); };
  $("#mkSkip").onclick = skipJoint;
  $("#mkAuto").onchange = e => { R.mark.auto = e.target.checked; };
  $("#mkNext").onchange = e => { R.mark.next = e.target.value; renderFlags(); };
  $("#mkUndo").onclick = () => guard(markUndo);
  $("#mkDel").onclick = () => guard(deleteMark);
  $("#mkDone").onclick = () => guard(finishMarking);
}
// correct mode: this joint is done on this frame -> next ticked joint, or the next frame when all are done
function fixAdvance(i) {
  const R = S.rv; const left = todoHere(i);
  if (left.length) { R.mark.k = left[0]; renderMarkBar(); renderJoints(); paint(); return; }
  renderMarkBar();
  if (R.mark.auto) setTimeout(() => { if (S.rv === R && R.mark && R.i === i) nextMissing(); }, 300);
}
function skipJoint() {
  const R = S.rv; if (!R.mark || R.mark.mode !== "fix" || R.mark.picking) return;
  if (!R.mark.done.includes(R.mark.k)) R.mark.done.push(R.mark.k);
  fixAdvance(R.i);
}
function fixFrames() { const R = S.rv; const only = $("#onlySerious").checked; return R.flags.filter(f => !only || f.severity === 2).map(f => f.i); }
function toggleSel(j) {
  const R = S.rv, sel = R.mark.sel; R.mark.sel = sel.includes(j) ? sel.filter(x => x !== j) : [...sel, j].sort((a, b) => a - b);
  renderMarkBar(); renderFlags();
}
// leave marking mode and draw every saved mark into labeled.mp4 (marks themselves are saved on each click)
async function finishMarking() {
  const R = S.rv; const n = R.mark ? R.mark.hist.length : 0; R.mark = null;
  await api("action", { body: { ...R.params, action: "render" } });
  await loadReview(true);
  toast((n ? `${n} change(s) saved. ` : "") + "Saving them into the labelled video - it is redrawn in the background (Jobs panel).");
}
function setMarkJoint(k) {
  const R = S.rv; if (R.mark.picking) return toggleSel(k);
  if (!R.mark.sel.includes(k)) R.mark.sel = [...R.mark.sel, k].sort((a, b) => a - b);
  R.mark.k = k; renderMarkBar(); renderFlags(); renderJoints(); paint();
}
function nextMissing() {
  const R = S.rv;
  if (R.mark.mode === "fix") {
    if (R.mark.next === "flag") { const nx = fixFrames().find(f => f > R.i); return nx !== undefined ? go(nx) : toast("No more flagged frames after this one"); }
    return R.i < R.n - 1 ? go(R.i + 1) : toast("This is the last frame");
  } const fr = markFrames(); const nx = fr.find(f => f > R.i);
  if (nx !== undefined) go(nx);
  else toast(fr.length ? `No more frames after this one need marking (${fr.length} earlier frame(s) still do - press N from the start or use the list)` : "Done - every ticked joint is marked on every frame");
}
// save one joint change that is already shown on screen (prev = what it was before); undo-able in mark mode
async function saveJoint(i, k, prev, action, x, y, option) {
  const R = S.rv, j = R.names[k];
  try { await api("correct", { body: { ...R.params, frame: i + R.base, joint: j, action, x, y, option } }); }
  catch (e) { R.xy[i][k] = prev.xy; R.src[i][k] = prev.src; paint(); renderJoints(); toast(e.message, true); return false; }
  if (R.mark) R.mark.hist.push({ i, k, prev });
  R.corrections = R.corrections.filter(c => !(+c.frame === i + R.base && c.joint === j)).concat([{ frame: i + R.base, joint: j, action, option }]);
  R.status.labeled_stale = true; renderCorrs(); renderJoints();
  if (R.mark) { renderMarkBar(); renderFlags(); }
  else if (R.joint === j) loadOptions();
  return true;
}
async function markAt(x, y) {
  const R = S.rv, k = R.mark.k, i = R.i;
  const prev = { xy: R.xy[i][k], src: R.src[i][k] };
  x = Math.round(x * 10) / 10; y = Math.round(y * 10) / 10;
  R.xy[i][k] = [x, y]; R.src[i][k] = "corrected"; paint(); renderJoints();          // skeleton redrawn at once
  const fix = R.mark.mode === "fix";
  if (!(await saveJoint(i, k, prev, "set", x, y, fix ? "corrected by click" : "marked by click"))) return;
  if (R.mark && fix) { if (!R.mark.done.includes(k)) R.mark.done.push(k); return fixAdvance(i); }
  if (!R.mark || !R.mark.auto) return;
  const left = todoHere(i);
  if (left.length) { R.mark.k = left[0]; renderMarkBar(); renderJoints(); paint(); return; }     // next joint, hip -> toe
  setTimeout(() => { if (S.rv === R && R.mark && R.i === i) nextMissing(); }, 300);              // frame done -> next frame
}
async function deleteMark() {
  const R = S.rv; const k = R.mark ? R.mark.k : R.names.indexOf(R.joint); const i = R.i;
  if (k < 0) return toast("Select a joint first", true);
  const p = R.xy[i][k]; if (!p || p[0] === null) return toast(`No ${R.names[k]} marker on this frame`, true);
  const prev = { xy: p, src: R.src[i][k] };
  R.xy[i][k] = [null, null]; R.src[i][k] = "removed"; paint();
  if (await saveJoint(i, k, prev, "remove", null, null, "deleted")) toast(`${R.names[k]} deleted on frame ${i + R.base}`);
}
// ---- drag an existing marker to a new place (skeleton follows while dragging)
function canvasPoint(e) {
  const R = S.rv, b = $("#cv").getBoundingClientRect(), reg = R.imgReg || R.reg;
  return { x: reg[0] + (e.clientX - b.left) / b.width * (reg[2] - reg[0]), y: reg[1] + (e.clientY - b.top) / b.height * (reg[3] - reg[1]), s: (reg[2] - reg[0]) / b.width };
}
function markerNear(pt) {
  const R = S.rv; let best = -1, bd = 14 * pt.s;
  R.xy[R.i].forEach((p, k) => { if (p && p[0] !== null) { const d = Math.hypot(p[0] - pt.x, p[1] - pt.y); if (d < bd) { bd = d; best = k; } } });
  return best;
}
function bindCanvas(cv) {
  cv.onclick = null;
  cv.onpointerdown = e => {
    if (e.button !== 0) return;
    const R = S.rv, pt = canvasPoint(e), k = markerNear(pt);
    R.drag = { k, x0: e.clientX, y0: e.clientY, moved: false, prev: k >= 0 ? { xy: R.xy[R.i][k], src: R.src[R.i][k] } : null };
    cv.setPointerCapture(e.pointerId);
  };
  cv.onpointermove = e => {
    const R = S.rv; if (!R) return; const d = R.drag;
    if (!d) { cv.style.cursor = markerNear(canvasPoint(e)) >= 0 ? "grab" : ""; return; }
    if (d.k < 0) return;
    if (!d.moved && Math.hypot(e.clientX - d.x0, e.clientY - d.y0) < 4) return;
    d.moved = true; cv.style.cursor = "grabbing";
    const pt = canvasPoint(e); R.xy[R.i][d.k] = [pt.x, pt.y]; R.src[R.i][d.k] = "corrected"; paint();
  };
  cv.onpointerup = e => {
    const R = S.rv, d = R.drag; R.drag = null; cv.style.cursor = "";
    if (!d) return;
    if (d.moved && d.k >= 0) {
      const p = R.xy[R.i][d.k], x = Math.round(p[0] * 10) / 10, y = Math.round(p[1] * 10) / 10;
      R.xy[R.i][d.k] = [x, y];
      guard(() => saveJoint(R.i, d.k, d.prev, "set", x, y, "moved by dragging"));
    } else canvasClick(e);
  };
  cv.onpointercancel = () => { const R = S.rv, d = R.drag; R.drag = null; if (d && d.moved && d.prev) { R.xy[R.i][d.k] = d.prev.xy; R.src[R.i][d.k] = d.prev.src; paint(); } };
}
async function markUndo() {
  const R = S.rv; const h = R.mark && R.mark.hist.pop(); if (!h) return; const j = R.names[h.k];
  await api("correct", { body: { ...R.params, frame: h.i + R.base, joint: j, action: "undo" } });
  if (h.prev.src === "corrected" && h.prev.xy) await api("correct", { body: { ...R.params, frame: h.i + R.base, joint: j, action: "set", x: h.prev.xy[0], y: h.prev.xy[1], option: "restored" } });
  R.xy[h.i][h.k] = h.prev.xy; R.src[h.i][h.k] = h.prev.src;
  R.corrections = R.corrections.filter(c => !(+c.frame === h.i + R.base && c.joint === j));
  R.mark.k = h.k; R.mark.i = h.i; R.mark.picking = false; R.mark.done = R.mark.sel.filter(x => x < h.k); renderCorrs(); go(h.i, true); renderMarkBar(); renderFlags(); toast(`Undid ${j} on frame ${h.i + R.base}`);
}

// ---- frame ranges entered from the review page (same ranges.csv as tab 3)
const filled = r => r.start_frame !== "" && r.end_frame !== "" && r.start_frame != null && r.end_frame != null;
function recRanges(cond, rec) { return S.subject.ranges.filter(r => r.condition === cond && r.recording === rec && filled(r)); }
function renderRangeCard() {
  const R = S.rv; const { cond, rec } = R.params; const list = recRanges(cond, rec); const fps = R.status.fps;
  $("#rgList").innerHTML = list.length ? `<div class="hint" style="margin-bottom:4px">Saved ranges for this video:</div>` + list.map(r => {
    const n = +r.end_frame - +r.start_frame + 1;
    return `<div class="rgitem"><b>Interval ${esc(r.interval)}</b>: frames ${esc(r.start_frame)} – ${esc(r.end_frame)}
      <span class="hint">(${n} frames${fps ? `, ${(n / fps).toFixed(2)} s` : ""}${String(r.include) === "true" ? "" : ", not used"})</span>
      <button class="ghost small" data-gof="${esc(r.start_frame)}">show start</button><button class="ghost small" data-rgdel="${esc(r.interval)}">remove</button></div>`;
  }).join("") : `<div class="hint">No range saved for this video yet.</div>`;
  $("#rgList").querySelectorAll("[data-gof]").forEach(b => b.onclick = () => go(+b.dataset.gof - R.base));
  $("#rgList").querySelectorAll("[data-rgdel]").forEach(b => b.onclick = () => guard(async () => {
    const rows = S.subject.ranges.filter(r => !(r.condition === cond && r.recording === rec && String(r.interval) === b.dataset.rgdel));
    await api("ranges", { body: { exp: S.exp, sub: S.sub, rows } }); S.subject.ranges = rows; renderRangeCard(); toast("Range removed");
  }));
}
async function saveReviewRange(goAnalysis) {
  const R = S.rv; const { cond, rec } = R.params; const base = R.base, last = R.n - 1 + base;
  const a = $("#rgStart").value.trim(), b = $("#rgEnd").value.trim();
  if (a === "" || b === "") throw new Error("fill in both the start and the end frame");
  const s = Math.round(+a), e = Math.round(+b);
  if (!(e > s)) throw new Error("the end frame must be after the start frame");
  if (s < base || e > last) throw new Error(`frames must be between ${base} and ${last}`);
  const clash = recRanges(cond, rec).find(r => s <= +r.end_frame && e >= +r.start_frame);
  if (clash) throw new Error(`overlaps interval ${clash.interval} (frames ${clash.start_frame}–${clash.end_frame}); remove that one first or pick other frames`);
  const rows = S.subject.ranges.map(r => ({ ...r }));
  const blank = rows.find(r => r.condition === cond && r.recording === rec && !filled(r));
  if (blank) Object.assign(blank, { start_frame: String(s), end_frame: String(e), include: "true" });
  else {
    const nums = rows.filter(r => r.condition === cond && r.recording === rec).map(r => +r.interval || 0);
    rows.push({ condition: cond, recording: rec, interval: String((nums.length ? Math.max(...nums) : 0) + 1), start_frame: String(s), end_frame: String(e), include: "true" });
  }
  await api("ranges", { body: { exp: S.exp, sub: S.sub, rows } });
  S.subject.ranges = rows; $("#rgStart").value = ""; $("#rgEnd").value = "";
  renderRangeCard(); toast(`Range ${s}–${e} saved for ${cond}/${rec}`);
  if (goAnalysis) { S.analysisFocus = { cond, rec }; location.hash = `${encodeURIComponent(S.exp)}/${encodeURIComponent(S.sub)}/analysis`; }
}
function renderFlags() {
  const R = S.rv; const only = $("#onlySerious").checked;
  if (R.mark && R.mark.mode !== "fix") {
    const fr = markFrames();
    $("#flagCount").textContent = `(${fr.length} of ${R.n} frames missing a ticked joint)`;
    $("#flags").innerHTML = fr.length ? fr.map(i => `<div class="flag s2 ${i === R.i ? "cur" : ""}" data-i="${i}"><span class="fn">${i + R.base}</span><span>${todoHere(i).map(k => R.names[k]).join(", ")} missing</span></div>`).join("")
      : `<div class="empty">${R.mark.sel.length ? "The ticked joints are present on every frame." : "Tick the joints to mark."}</div>`;
    $("#flags").querySelectorAll(".flag").forEach(el => el.onclick = () => go(+el.dataset.i));
    return;
  }
  const fl = R.flags.filter(f => !only || f.severity === 2);
  $("#flagCount").textContent = `(${fl.length} of ${R.n} frames)`;
  $("#flags").innerHTML = fl.length ? fl.map(f => `<div class="flag s${f.severity} ${f.i === R.i ? "cur" : ""}" data-i="${f.i}"><span class="fn">${f.i + R.base}</span><span>${esc(f.issues.join("; "))}</span></div>`).join("")
    : `<div class="empty">Nothing flagged.</div>`;
  $("#flags").querySelectorAll(".flag").forEach(el => el.onclick = () => go(+el.dataset.i));
  if ($("#tl")) $("#tl").innerHTML = R.flags.map(f => `<i style="left:${(100 * f.i / Math.max(1, R.n - 1)).toFixed(2)}%;background:${f.severity === 2 ? "#f04438" : "#f79009"}"></i>`).join("") + `<span class="cur" id="tlcur"></span>`;
}
function renderCorrs() {
  const R = S.rv;
  $("#corrs").innerHTML = R.corrections.length ? R.corrections.map(c => `<div class="row" style="justify-content:space-between;padding:3px 0">
    <span><b>frame ${c.frame}</b> ${esc(c.joint)}: ${c.action === "remove" ? "no marker" : esc(c.option || "placed")}</span>
    <button class="ghost small" data-f="${c.frame}" data-j="${esc(c.joint)}">undo</button></div>`).join("") : "None yet.";
  $("#corrs").querySelectorAll("button").forEach(b => b.onclick = () => applyFix({ frame: +b.dataset.f, joint: b.dataset.j, action: "undo" }));
}
function jumpFlag(dir) {
  const R = S.rv; const only = $("#onlySerious").checked;
  const fl = R.mark && R.mark.mode !== "fix" ? markFrames() : R.flags.filter(f => !only || f.severity === 2).map(f => f.i);
  const t = dir > 0 ? fl.find(i => i > R.i) : [...fl].reverse().find(i => i < R.i);
  if (t !== undefined) go(t);
}
function region() {
  const R = S.rv; const cv = $("#cv");
  if (!R.zoom) return R.view;
  const s = R.width / 3840;   // this video px per 4K px
  const pts = R.xy[R.i].filter(p => p && p[0] !== null);
  let cx, cy;
  if (pts.length) { cx = pts.reduce((a, p) => a + p[0], 0) / pts.length; cy = pts.reduce((a, p) => a + p[1], 0) / pts.length; }
  else [cx, cy] = R.anchor[R.i] && R.anchor[R.i][0] !== null ? [R.anchor[R.i][0], R.anchor[R.i][1] + 150 * s] : [(R.view[0] + R.view[2]) / 2, (R.view[1] + R.view[3]) / 2];
  const w = Math.round(1250 * s), h = Math.round(w * 9 / 16);   // 1250 4K px
  let x0 = Math.min(Math.max(0, cx - w / 2), R.width - w), y0 = Math.min(Math.max(0, cy - h / 2), R.height - h);
  return [x0, y0, x0 + w, y0 + h];
}
function go(i, force) {
  const R = S.rv; i = Math.max(0, Math.min(R.n - 1, i));
  if (i === R.i && !force) return;
  R.i = i; R.opts = null; R.place = false;
  $("#slider").value = i; $("#fin").value = i + R.base; $("#fno").textContent = `frame ${i + R.base}`;
  $("#ftime").textContent = R.time[i] !== null ? `t = ${R.time[i].toFixed(3)} s` : "";
  const c = $("#tlcur"); if (c) c.style.left = (100 * i / Math.max(1, R.n - 1)) + "%";
  document.querySelectorAll(".flag").forEach(el => el.classList.toggle("cur", +el.dataset.i === i));
  const cur = $(`.flag[data-i="${i}"]`); if (cur) cur.scrollIntoView({ block: "nearest" });
  if (R.mark && !R.mark.picking && R.mark.i !== i) { R.mark.i = i; R.mark.done = []; pickK(); }
  renderJoints(); draw(true); if (R.mark) renderMarkBar();
  if (R.joint) loadOptions();
  else $("#opts").innerHTML = "Select a joint.";
}
function draw(fetchImg) {
  const R = S.rv; const cv = $("#cv"); const reg = region(); R.reg = reg;
  const W = cv.clientWidth || 900; const H = Math.round(W * (reg[3] - reg[1]) / (reg[2] - reg[0]));
  const dpr = window.devicePixelRatio || 1;
  if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(H * dpr)) { cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); cv.style.height = H + "px"; }
  $("#zCorr").classList.toggle("on", !R.zoom); $("#zLeg").classList.toggle("on", R.zoom);
  if (fetchImg) {
    const tok = (R.tok = (R.tok || 0) + 1); const img = new Image();
    img.onload = () => { if (tok === R.tok) { R.img = img; R.imgReg = reg; paint(); } };
    img.src = "/api/frame?" + qs({ ...R.params, i: R.i, x0: reg[0], y0: reg[1], x1: reg[2], y1: reg[3], w: Math.round(W * dpr) });
  } else paint();
}
function paint() {
  const R = S.rv; const cv = $("#cv"); const ctx = cv.getContext("2d"); const reg = R.imgReg || R.reg;
  if (R.img) ctx.drawImage(R.img, 0, 0, cv.width, cv.height); else { ctx.fillStyle = "#000"; ctx.fillRect(0, 0, cv.width, cv.height); }
  const s = cv.width / (reg[2] - reg[0]); const P = p => [(p[0] - reg[0]) * s, (p[1] - reg[1]) * s];
  const dpr = window.devicePixelRatio || 1; const pts = R.xy[R.i]; const hl = R.mark ? R.names[R.mark.k] : R.joint;
  ctx.lineWidth = 3 * dpr; ctx.strokeStyle = "#282828";
  for (let k = 0; k < 4; k++) if (pts[k] && pts[k][0] !== null && pts[k + 1] && pts[k + 1][0] !== null) {
    const a = P(pts[k]), b = P(pts[k + 1]); ctx.beginPath(); ctx.moveTo(...a); ctx.lineTo(...b); ctx.stroke();
  }
  pts.forEach((p, k) => {
    if (!p || p[0] === null) return; const [x, y] = P(p); const r = (hl === R.names[k] ? 11 : 8) * dpr;
    ctx.strokeStyle = R.colors[k]; ctx.lineWidth = 3 * dpr;
    ctx.beginPath(); ctx.moveTo(x - r, y); ctx.lineTo(x + r, y); ctx.moveTo(x, y - r); ctx.lineTo(x, y + r); ctx.stroke();
    if (R.src[R.i][k] === "corrected") { ctx.strokeStyle = "#fff"; ctx.lineWidth = 2 * dpr; ctx.beginPath(); ctx.arc(x, y, 13 * dpr, 0, 7); ctx.stroke(); }
    if (hl === R.names[k]) { ctx.strokeStyle = "#fff"; ctx.setLineDash([4 * dpr, 4 * dpr]); ctx.beginPath(); ctx.arc(x, y, 18 * dpr, 0, 7); ctx.stroke(); ctx.setLineDash([]); }
  });
  if (R.opts) R.opts.options.forEach(o => {
    const [x, y] = P([o.x, o.y]); const r = 12 * dpr; const k = R.names.indexOf(R.joint);
    ctx.fillStyle = "#111827e6"; ctx.strokeStyle = R.colors[k]; ctx.lineWidth = 2.5 * dpr;
    ctx.beginPath(); ctx.arc(x, y, r, 0, 7); ctx.fill(); ctx.stroke();
    ctx.fillStyle = "#fff"; ctx.font = `bold ${13 * dpr}px Segoe UI`; ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.fillText(o.n, x, y + .5);
  });
}
function renderJoints() {
  const R = S.rv;
  $("#joints").innerHTML = R.names.map((n, k) => {
    const s = R.src[R.i][k]; const p = R.xy[R.i][k];
    const lab = { measured: "found", rescued: "low confidence", interpolated: "gap-filled", corrected: "corrected", removed: "removed by you", "": "missing" }[s] ?? s;
    const cls = s === "" || s === "removed" ? "miss" : s === "corrected" ? "fix" : s === "interpolated" || s === "rescued" ? "gap" : "";
    return `<div class="j ${R.joint === n ? "sel" : ""}" data-j="${n}"><span class="sw" style="background:${R.colors[k]}"></span><b>${n}</b>
      <span class="src ${cls}">${lab}</span><span class="hint">${p && p[0] !== null ? `${Math.round(p[0])}, ${Math.round(p[1])}` : ""}</span></div>`;
  }).join("");
  $("#joints").querySelectorAll(".j").forEach(el => el.onclick = () => selectJoint(el.dataset.j));
}
function selectJoint(j) { const R = S.rv; if (R.mark) return setMarkJoint(R.names.indexOf(j)); R.joint = R.joint === j ? null : j; R.place = false; renderJoints(); if (R.joint) loadOptions(); else { R.opts = null; $("#opts").innerHTML = "Select a joint."; paint(); } }
async function loadOptions() {
  const R = S.rv; const i = R.i, j = R.joint;
  const o = await guard(() => api("candidates?" + qs({ ...R.params, i, joint: j })));
  if (!o || R.i !== i || R.joint !== j) return;
  R.opts = o; const k = R.names.indexOf(j); const corrected = R.src[i][k] === "corrected" || R.src[i][k] === "removed";
  $("#optTitle").innerHTML = `<span class="sw" style="display:inline-block;vertical-align:-2px;background:${R.colors[k]}"></span> ${j} on frame ${i + R.base}`;
  $("#opts").innerHTML = `<div class="hint" style="margin-bottom:6px">Current: ${o.current ? `${Math.round(o.current.x)}, ${Math.round(o.current.y)} (${esc(o.current.source)})` : "no marker"}. Numbered circles on the image show each option.</div>` +
    (o.options.length ? o.options.map(op => `<div class="opt"><span class="num">${op.n}</span><span class="why">${esc(op.why)}</span><button class="small" data-n="${op.n}">Use ${op.n}</button></div>`).join("") : `<div class="hint">No automatic options for this frame.</div>`) +
    `<div class="row" style="margin-top:10px"><button class="ghost small" id="noMark">Delete mark on this frame</button>
     <button class="ghost small" id="placeBtn">${R.place ? "Click on the image…" : "Place by clicking"}</button>
     ${corrected ? `<button class="ghost small" id="undoFix">Undo my correction</button>` : ""}</div>`;
  $("#opts").querySelectorAll("[data-n]").forEach(b => b.onclick = () => useOption(+b.dataset.n));
  $("#noMark").onclick = () => applyFix({ frame: i + R.base, joint: j, action: "remove", option: "no marker" });
  $("#placeBtn").onclick = () => { R.place = !R.place; loadOptions(); };
  if (corrected) $("#undoFix").onclick = () => applyFix({ frame: i + R.base, joint: j, action: "undo" });
  paint();
}
function useOption(n) {
  const R = S.rv; const o = R.opts && R.opts.options.find(x => x.n === n); if (!o) return;
  applyFix({ frame: R.i + R.base, joint: R.joint, action: "set", x: o.x, y: o.y, option: `option ${n}: ${o.why}` });
}
function canvasClick(e) {
  const R = S.rv; const cv = $("#cv"); const b = cv.getBoundingClientRect(); const reg = R.imgReg || R.reg;
  const x = reg[0] + (e.clientX - b.left) / b.width * (reg[2] - reg[0]), y = reg[1] + (e.clientY - b.top) / b.height * (reg[3] - reg[1]);
  if (R.mark && R.mark.picking) return toast("Tick the joints to mark, then press Start marking", true);
  if (R.mark) return guard(() => markAt(x, y));
  if (R.place && R.joint) { applyFix({ frame: R.i + R.base, joint: R.joint, action: "set", x: Math.round(x * 10) / 10, y: Math.round(y * 10) / 10, option: "placed by click" }); return; }
  const s = (reg[2] - reg[0]) / b.width; let best = null, bd = 25 * s;
  if (R.opts) R.opts.options.forEach(o => { const d = Math.hypot(o.x - x, o.y - y); if (d < bd) { bd = d; best = { opt: o.n }; } });
  if (best) return useOption(best.opt);
  R.xy[R.i].forEach((p, k) => { if (p && p[0] !== null) { const d = Math.hypot(p[0] - x, p[1] - y); if (d < bd) { bd = d; best = { j: R.names[k] }; } } });
  if (best) selectJoint(best.j);
}
async function applyFix(body) {
  const R = S.rv;
  await guard(async () => {
    await api("correct", { body: { ...R.params, ...body } });
    const keepJ = R.joint; await loadReview(true); S.rv.joint = keepJ; renderJoints(); if (keepJ) loadOptions();
    toast(body.action === "undo" ? "Correction removed" : "Saved - the labelled video is redrawn when you press Redraw or Mark reviewed");
  });
}
document.addEventListener("keydown", e => {
  if (S.tab !== "review" || !S.rv || ["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement.tagName)) return;
  const R = S.rv;
  if (R.mark) {
    if (/^[1-5]$/.test(e.key)) { setMarkJoint(+e.key - 1); return; }
    if (R.mark.picking && e.key === "Enter") { startMarking(); e.preventDefault(); return; }
    if (R.mark.mode === "fix" && (e.key === "s" || e.key === "S" || e.key === " ")) { skipJoint(); e.preventDefault(); return; }
    if (e.key === "n" || e.key === "N") { nextMissing(); return; }
    if (e.key === "u" || e.key === "U") { guard(markUndo); return; }
    if (e.key === "Delete" || e.key === "Backspace" || e.key === "x" || e.key === "X") { guard(deleteMark); e.preventDefault(); return; }
    if (e.key === "Escape") { toggleMark(false); return; }
  }
  if (e.key === "ArrowRight" || e.key === "d") { e.shiftKey ? jumpFlag(1) : go(R.i + 1); e.preventDefault(); }
  else if (e.key === "ArrowLeft" || e.key === "a") { e.shiftKey ? jumpFlag(-1) : go(R.i - 1); e.preventDefault(); }
  else if (/^[1-9]$/.test(e.key) && R.opts) useOption(+e.key);
  else if ((e.key === "x" || e.key === "X" || e.key === "Delete") && R.joint) applyFix({ frame: R.i + R.base, joint: R.joint, action: "remove", option: "no marker" });
  else if (e.key === "z" || e.key === "Z") { R.zoom = !R.zoom; draw(true); }
  else if (e.key === "Escape") { R.joint = null; R.opts = null; renderJoints(); $("#opts").innerHTML = "Select a joint."; paint(); }
});
window.addEventListener("resize", () => { if (S.tab === "review" && S.rv) draw(true); });

// ---------------------------------------------------------------- tab 3: ranges + analysis
function renderAnalysis() {
  const recs = S.subject.recordings; const base = S.state.first_frame_number;
  let rows = S.subject.ranges.map(r => ({ ...r }));
  for (const c of Object.keys(COND)) for (const r of recs[c])
    if (!rows.some(x => x.condition === c && x.recording === r.name)) rows.push({ condition: c, recording: r.name, interval: "1", start_frame: "", end_frame: "", include: "true" });
  rows = rows.filter(r => recs[r.condition] && recs[r.condition].some(x => x.name === r.recording));
  S.ranges = rows;
  $("#tabBody").innerHTML = `
  <div class="note">Type the <b>start and end frame</b> of each walking interval to analyse, using the numbers printed on the frame-numbered or labelled
  video (frames start at ${base}; both ends included). Leave a row empty or untick it to skip that video. Use <b>+ interval</b> for a second, non-overlapping interval of the same video.</div>
  <div class="card" style="margin-top:14px"><table class="data" id="rangeTable"></table>
    <div class="row" style="margin-top:12px"><button class="ghost" id="saveRanges">Save ranges</button>
    <span class="hint" id="rangeMsg">Use <b>Analyse this video</b> on a row to analyse just that video.</span></div></div>
  <div class="card overallbar"><div><b>Overall analysis for ${esc(S.sub)}</b><div class="hint">All ticked ranges of every video of this subject together (Baseline vs Stim figures appear once both have ranges).</div></div>
    <div class="row"><button id="runAnalysis">Save &amp; analyse all videos</button><a class="btnlink" href="#${encodeURIComponent(S.exp)}/_overview">All subjects overview →</a></div></div>
  <h2>Results</h2><div id="runsBox"></div>`;
  drawRangeTable();
  $("#saveRanges").onclick = () => guard(async () => { await saveRanges(); toast("Ranges saved"); });
  $("#runAnalysis").onclick = () => guard(async () => { await saveRanges(); await api("analyze", { body: { exp: S.exp, sub: S.sub } }); toast("Overall analysis started - results appear below when it finishes"); });
  const f = S.analysisFocus; S.analysisFocus = null;
  if (f) { const row = $(`#rangeTable tr[data-rec="${CSS.escape(f.cond + "|" + f.rec)}"]`); if (row) { row.classList.add("focus"); row.scrollIntoView({ block: "center" }); } }
  renderRuns($("#runsBox"), S.subject.runs);
}
function drawRangeTable() {
  const recs = S.subject.recordings; const base = S.state.first_frame_number;
  const t = $("#rangeTable");
  t.innerHTML = `<tr><th>Condition</th><th>Recording</th><th>Status</th><th>Interval</th><th>Start frame</th><th>End frame</th><th>Use</th><th></th><th>Analysis</th></tr>` +
    S.ranges.map((r, i) => {
      const rec = recs[r.condition].find(x => x.name === r.recording) || {};
      const firstRow = S.ranges.findIndex(x => x.condition === r.condition && x.recording === r.recording) === i;
      const on = String(r.include).toLowerCase() === "true";
      const max = rec.n_frames ? rec.n_frames - 1 + base : "";
      return `<tr class="${on ? "" : "off"}" data-rec="${esc(r.condition + "|" + r.recording)}"><td><span class="cond-dot" style="display:inline-block;background:${COND[r.condition].color}"></span> ${r.condition}</td>
      <td>${esc(r.recording)} ${rec.files && rec.files.numbered ? `<a href="${fileUrl(rec.rel + "/numbered.mp4")}" target="_blank" class="hint">▶</a>` : ""}</td>
      <td>${stagePill(rec)}</td><td>${esc(r.interval)}</td>
      <td><input type="number" data-i="${i}" data-k="start_frame" value="${esc(r.start_frame)}" min="${base}" max="${max}"></td>
      <td><input type="number" data-i="${i}" data-k="end_frame" value="${esc(r.end_frame)}" min="${base}" max="${max}"> <span class="hint">${max !== "" ? "≤ " + max : ""}</span></td>
      <td><input type="checkbox" data-i="${i}" data-k="include" ${on ? "checked" : ""}></td>
      <td><button class="ghost small" data-add="${i}">+ interval</button>${+r.interval > 1 ? ` <button class="ghost small" data-del="${i}">×</button>` : ""}</td>
      <td>${firstRow ? `<button class="small" data-one="${i}" title="Analyse only this video's ticked ranges">Analyse this video</button>` : ""}</td></tr>`;
    }).join("");
  t.querySelectorAll("input").forEach(inp => inp.onchange = () => {
    const r = S.ranges[+inp.dataset.i]; r[inp.dataset.k] = inp.type === "checkbox" ? String(inp.checked) : inp.value; if (inp.type === "checkbox") drawRangeTable();
  });
  t.querySelectorAll("[data-add]").forEach(b => b.onclick = () => {
    const r = S.ranges[+b.dataset.add]; const n = Math.max(...S.ranges.filter(x => x.condition === r.condition && x.recording === r.recording).map(x => +x.interval)) + 1;
    S.ranges.splice(+b.dataset.add + 1, 0, { condition: r.condition, recording: r.recording, interval: String(n), start_frame: "", end_frame: "", include: "true" }); drawRangeTable();
  });
  t.querySelectorAll("[data-del]").forEach(b => b.onclick = () => { S.ranges.splice(+b.dataset.del, 1); drawRangeTable(); });
  t.querySelectorAll("[data-one]").forEach(b => b.onclick = () => guard(async () => {
    const r = S.ranges[+b.dataset.one];
    const ok = S.ranges.some(x => x.condition === r.condition && x.recording === r.recording && String(x.include) === "true" && filled(x));
    if (!ok) throw new Error(`${r.condition}/${r.recording}: enter a start and end frame first`);
    await saveRanges();
    await api("analyze", { body: { exp: S.exp, sub: S.sub, cond: r.condition, rec: r.recording } });
    toast(`Analysing ${r.condition}/${r.recording} - results appear below when it finishes`);
  }));
}
async function saveRanges() {
  const recs = S.subject.recordings; const base = S.state.first_frame_number;
  for (const r of S.ranges) {
    if (String(r.include) !== "true" || (r.start_frame === "" && r.end_frame === "")) continue;
    if (r.start_frame === "" || r.end_frame === "") throw new Error(`${r.condition}/${r.recording}: fill in both start and end frame`);
    const rec = recs[r.condition].find(x => x.name === r.recording);
    if (+r.end_frame <= +r.start_frame) throw new Error(`${r.condition}/${r.recording}: end frame must be after start frame`);
    if (rec && rec.n_frames && (+r.start_frame < base || +r.end_frame > rec.n_frames - 1 + base)) throw new Error(`${r.condition}/${r.recording}: frames must be between ${base} and ${rec.n_frames - 1 + base}`);
  }
  await api("ranges", { body: { exp: S.exp, sub: S.sub, rows: S.ranges } });
  S.subject.ranges = S.ranges;
}
const FIG_TITLES = {
  "all_rats.png": "All subjects: average step, rat-level paired changes", "all_rats_change_table.png": "Change with stimulation, every subject",
  "rat_comparison_angles.png": "Joint angles, subject vs subject (0–100 % of interval)", "ankle_mtp_change_table.png": "Ankle and MTP changes, every subject",
  "ankle_mtp_curves.png": "Ankle and MTP through the step", "interval_pct_angles.png": "Joint angles, 0–100 % of the selected interval",
  "rat_comparison_speed_px_frame.png": "Foot marker speed, subject vs subject", "interval_pct_speed_px_s.png": "Foot marker speed (px/s, from timestamps)",
  "interval_pct_speed_px_frame.png": "Foot marker speed (px/frame)"
};
function renderRuns(box, runs) {
  if (!box) return;
  if (!runs.length) { box.innerHTML = `<div class="card empty">No analysis yet.</div>`; return; }
  const cur = box.dataset.run && runs.find(r => r.id === box.dataset.run) ? box.dataset.run : runs[0].id;
  box.dataset.run = cur; const r = runs.find(x => x.id === cur);
  box.innerHTML = `<div class="runs">${runs.map(x => `<button class="${x.id === cur ? "" : "ghost"} small" data-run="${esc(x.id)}">${esc(x.id.replace(/^(\d{4})(\d\d)(\d\d)_(\d\d)(\d\d)(\d\d)(_\d+)?$/, "$1-$2-$3 $4:$5"))}${x.scope ? " · " + esc(x.scope) : ""}${x.failed ? " (failed)" : x.running ? " (running…)" : ""}</button>`).join("")}</div>` +
    (r.running ? `<div class="card empty">This analysis is still running – the results appear here when it finishes.</div>` : r.failed ? `<div class="card err">${esc(r.error)}<br>Details: ${esc(r.folder)}/analysis_log.txt</div>` : `
    <div class="hint" style="margin-bottom:10px">${r.scope ? esc(r.scope) + " · " : ""}${r.intervals} intervals · subjects: ${esc(r.subjects.join(", "))} · folder: ${esc(S.state.data_root)}\\${esc(r.folder.replaceAll("/", "\\"))}
    ${r.problems.length ? `<div class="warnline">${esc(r.problems.join("; "))}</div>` : ""}</div>
    <div class="gallery">${r.figures.map(f => { const n = f.split("/").pop(); return `<div class="fig"><img loading="lazy" src="${fileUrl(f)}" data-full="${fileUrl(f)}"><div class="cap"><b>${esc(FIG_TITLES[n] || n.replace(/^rat_/, "Subject page: ").replace(".png", ""))}</b><br>${esc(f.split("/").slice(-2).join("/"))}</div></div>`; }).join("")}</div>
    <h2>Tables</h2><div class="row">${r.tables.map(t => `<button class="ghost small" data-table="${esc(t)}">${esc(t.split("/").pop())}</button>`).join("")}</div><div id="tableView"></div>`);
  box.querySelectorAll("[data-run]").forEach(b => b.onclick = () => { box.dataset.run = b.dataset.run; renderRuns(box, runs); });
  box.querySelectorAll("img[data-full]").forEach(im => im.onclick = () => { $("#lightboxImg").src = im.dataset.full; $("#lightbox").classList.remove("hidden"); });
  box.querySelectorAll("[data-table]").forEach(b => b.onclick = () => showTable(b.dataset.table, $("#tableView", box)));
}
async function showTable(path, el) {
  const t = await guard(() => api("table?" + qs({ path }))); if (!t) return;
  const f = v => typeof v === "number" ? (Math.abs(v) >= 1000 || Number.isInteger(v) ? v : v.toFixed(3)) : esc(v ?? "");
  el.innerHTML = `<div class="hint" style="margin-top:10px">${esc(path)} <a href="${fileUrl(path)}" download>download CSV</a></div><div class="tablebox"><table class="data"><tr>${t.columns.map(c => `<th>${esc(c)}</th>`).join("")}</tr>
    ${t.rows.map(r => `<tr>${r.map(v => `<td>${f(v)}</td>`).join("")}</tr>`).join("")}</table></div>`;
}

// ---------------------------------------------------------------- overview
async function renderOverview(soft) {
  const d = await guard(() => api("overview?" + qs({ exp: S.exp }))); if (!d) return;
  if (soft && $("#ovRuns")) { renderRuns($("#ovRuns"), d.runs); return; }
  $("#main").innerHTML = `<h1>All subjects – ${esc(S.exp)}</h1><div class="sub">Combines the saved frame ranges of every selected subject. The subject (rat) is the unit of replication.</div>
  <div class="card"><table class="data"><tr><th>Use</th><th>Subject</th><th>Baseline intervals</th><th>Stim intervals</th></tr>
  ${d.subjects.map(s => `<tr class="${s.baseline && s.stim ? "" : "off"}"><td><input type="checkbox" class="ovs" value="${esc(s.name)}" ${s.baseline || s.stim ? "checked" : ""}></td>
    <td><a href="#${encodeURIComponent(S.exp)}/${encodeURIComponent(s.name)}/analysis">${esc(s.name)}</a></td><td>${s.baseline}</td><td>${s.stim}</td></tr>`).join("")}</table>
  <div class="row" style="margin-top:12px"><button id="runOv">Run overall analysis</button>
  <span class="hint">Subjects need frame ranges in both conditions to enter the paired, rat-level comparison. With n subjects the smallest possible p of the exact sign-flip test is 2/2ⁿ (n = 5 → 0.0625).</span></div></div>
  <h2>Results</h2><div id="ovRuns"></div>`;
  $("#runOv").onclick = () => guard(async () => {
    const subs = [...document.querySelectorAll(".ovs:checked")].map(x => x.value);
    if (!subs.length) throw new Error("select at least one subject");
    await api("overview", { body: { exp: S.exp, subjects: subs } }); toast("Overall analysis started");
  });
  renderRuns($("#ovRuns"), d.runs);
}

// ---------------------------------------------------------------- boot
$("#expSelect").onchange = e => { location.hash = encodeURIComponent(e.target.value); };
$("#newExpBtn").onclick = () => guard(async () => {
  const n = await askText("New experiment", "Experiment name (e.g. Corridor_gait_2026)"); if (!n) return;
  const r = await api("experiment", { body: { name: n } }); location.hash = encodeURIComponent(r.name);
});
$("#delExpBtn").onclick = () => guard(async () => {
  if (!S.exp) throw new Error("no experiment selected");
  const e = S.state.experiments.find(x => x.name === S.exp); const n = e ? e.subjects.length : 0;
  if (!(await askDelete("experiment", S.exp, `This removes the experiment with all ${n} subject(s), their recordings, labels, analyses and the all-subjects overview.`))) return;
  const r = await api("delete/experiment", { body: { exp: S.exp, confirm: S.exp } });
  toast("Moved to " + r.moved_to); S.exp = null; S.sub = null; location.hash = "";
});
$("#newSubjectForm").onsubmit = e => {
  e.preventDefault();
  guard(async () => {
    if (!S.exp) throw new Error("create an experiment first");
    const r = await api("subject", { body: { exp: S.exp, name: $("#newSubjectName").value.trim() } });
    $("#newSubjectName").value = ""; location.hash = `${encodeURIComponent(S.exp)}/${encodeURIComponent(r.name)}`;
  });
};
$("#overviewLink").onclick = e => { e.preventDefault(); if (S.exp) location.hash = `${encodeURIComponent(S.exp)}/_overview`; };
$("#jobsBtn").onclick = () => $("#jobsPanel").classList.toggle("hidden");
$("#jobsClose").onclick = () => $("#jobsPanel").classList.add("hidden");
$("#lightbox").onclick = () => $("#lightbox").classList.add("hidden");
window.addEventListener("hashchange", route);
route(); pollJobs();
