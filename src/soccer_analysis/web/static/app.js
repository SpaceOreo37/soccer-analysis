// Local web app: plain JavaScript, no build step. Server data is always inserted as text
// (textContent), never as HTML.
"use strict";

const $ = (sel) => document.querySelector(sel);
const el = (tag, text, cls) => { const e = document.createElement(tag); if (text != null) e.textContent = text; if (cls) e.className = cls; return e; };

async function api(path, opts = {}) {
  const r = await fetch(path, opts);
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(body.detail || `HTTP ${r.status}`);
  return body;
}

function fmtTime(iso) {
  if (!iso) return "";
  const d = new Date(iso);
  return d.toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
}

function stateOf(a) {
  if (a.phase === "error") return "error";
  if (a.worker_unreachable && !a.results) return "PC unreachable";
  if (a.phase === "submitting") return "submitting";
  if (a.busy === "fetching") return "fetching results";
  if (a.has_results || a.results) return "done";
  return a.status ? a.status.state : a.phase;
}

// ---------------------------------------------------------------------------------- home page
const Home = {
  settings: null,

  async init() {
    this.settings = await api("/api/settings");
    this.fillVideos(this.settings.videos);
    const groups = [["Your cameras", "data/calib/"], ["SoccerTrack (dataset)", "configs/calib/"]];
    for (const [label, prefix] of groups) {
      const items = this.settings.calibrations.filter((c) => c.startsWith(prefix));
      if (!items.length) continue;
      const og = document.createElement("optgroup"); og.label = label;
      for (const c of items) og.append(new Option(c.replace(prefix, "").replace(/\.json$/, ""), c));
      $("#calib").append(og);
    }
    const box = $("#backends");
    for (const [key, label] of [["local", "This computer"], ["remote", "Remote GPU worker"]]) {
      const b = this.settings.backends[key];
      const row = el("label", null, "backend");
      const radio = el("input"); radio.type = "radio"; radio.name = "backend"; radio.value = key;
      radio.disabled = !b.available; radio.checked = key === this.settings.default_backend;
      const note = key === "local" ? `device: ${b.device}` : (b.available ? "runs on the GPU PC; the video is copied there" : b.note);
      const noteEl = el("span", note, "muted small");
      if (key === "remote") { noteEl.id = "remote-note"; radio.addEventListener("change", () => this.checkWorker(true)); }
      row.append(radio, el("span", label), noteEl);
      box.append(row);
    }
    if (this.settings.backends.remote.available) this.checkWorker(false);
    $("#file").addEventListener("change", () => this.upload());
    $("#video").addEventListener("change", () => this.guessCalib());
    $("#new").addEventListener("submit", (e) => { e.preventDefault(); this.start(); });
    this.refreshList();
    setInterval(() => this.refreshList(), 5000);
  },

  async checkWorker(refresh) {
    const note = $("#remote-note"), box = $("#worker-note");
    note.textContent = "checking whether the GPU PC is awake…";
    let w;
    try { w = await api(`/api/worker${refresh ? "?refresh=true" : ""}`); }
    catch (e) { note.textContent = ""; box.textContent = e.message; return; }
    box.replaceChildren();
    if (w.reachable) { note.textContent = "GPU PC is awake ✓ (the video is copied there)"; return; }
    note.textContent = "GPU PC can't be reached right now";
    const again = el("button", "Check again", "secondary small-btn"); again.type = "button";
    again.addEventListener("click", () => this.checkWorker(true));
    box.append(document.createTextNode(w.message + " "), again);
  },

  fillVideos(videos, select) {
    const s = $("#video");
    while (s.options.length > 1) s.remove(1);
    for (const v of videos) s.append(new Option(`${v.path}  (${v.size_mb} MB)`, v.path));
    if (select) { s.value = select; this.guessCalib(); }
  },

  guessCalib() {
    const v = $("#video").value;
    const m = v.match(/\d{5,}/g) || [];
    const hit = this.settings.calibrations.find((c) => m.some((id) => c.endsWith(`/${id}.json`)));
    if (hit) $("#calib").value = hit;
  },

  upload() {
    const file = $("#file").files[0];
    if (!file) return;
    const bar = $("#upload-bar"), note = $("#upload-note");
    bar.classList.remove("hidden"); $("#start").disabled = true;
    note.textContent = `Copying ${file.name} (${(file.size / 1e6).toFixed(0)} MB) into the project…`;
    const xhr = new XMLHttpRequest();   // fetch() can't report upload progress
    xhr.open("PUT", `/api/videos/${encodeURIComponent(file.name)}`);
    xhr.upload.onprogress = (e) => { if (e.lengthComputable) bar.firstElementChild.style.width = `${(100 * e.loaded / e.total).toFixed(1)}%`; };
    xhr.onload = async () => {
      $("#start").disabled = false;
      if (xhr.status !== 200) { note.textContent = `Upload failed: ${xhr.responseText}`; return; }
      const res = JSON.parse(xhr.responseText);
      note.textContent = `Ready: ${res.path}`;
      this.settings = await api("/api/settings");
      this.fillVideos(this.settings.videos, res.path);
    };
    xhr.onerror = () => { $("#start").disabled = false; note.textContent = "Upload failed (is the app still running?)"; };
    xhr.send(file);
  },

  async start() {
    const err = $("#start-error"); err.textContent = "";
    const video = $("#video").value;
    if (!video) { err.textContent = "Choose a video first."; return; }
    const body = {
      video, calib: $("#calib").value || null,
      backend: (document.querySelector("input[name=backend]:checked") || {}).value || "local",
      max_frames: $("#quick").checked ? Number($("#max-frames").value) : null,
    };
    $("#start").disabled = true;
    try {
      const res = await api("/api/analyses", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
      location.href = `/analysis/${encodeURIComponent(res.name)}`;
    } catch (e) { err.textContent = e.message; $("#start").disabled = false; }
  },

  async refreshList() {
    const tbody = $("#analyses");
    let list;
    try { list = await api("/api/analyses"); } catch { return; }
    tbody.replaceChildren();
    if (!list.length) { const tr = el("tr"); const td = el("td", "None yet.", "muted"); td.colSpan = 5; tr.append(td); tbody.append(tr); return; }
    for (const a of list) {
      const tr = el("tr");
      const link = el("a", a.name); link.href = `/analysis/${encodeURIComponent(a.name)}`;
      const name = el("td"); name.append(link);
      const st = stateOf(a);
      const state = el("td"); state.append(el("span", st, `badge ${st}`));
      tr.append(name, el("td", a.video.split("/").pop()), el("td", a.backend === "remote" ? "GPU worker" : "this computer"),
                el("td", fmtTime(a.created)), state);
      tbody.append(tr);
    }
  },
};

// ------------------------------------------------------------------------------ analysis page
const Analysis = {
  name: decodeURIComponent(location.pathname.split("/").pop()),
  timer: null,
  shown: false,

  init() {
    $("#title").textContent = this.name;
    $("#show-short").addEventListener("change", () => this.lastResults && this.renderTracks(this.lastResults));
    this.poll();
  },

  async poll() {
    let a;
    try { a = await api(`/api/analyses/${encodeURIComponent(this.name)}`); }
    catch (e) { $("#error").textContent = e.message; return; }
    this.render(a);
    const st = a.status ? a.status.state : null;
    const finished = (a.results && !a.busy) || a.phase === "error" || ["failed", "stopped", "missing"].includes(st);
    if (!finished) this.timer = setTimeout(() => this.poll(), 3000);
  },

  render(a) {
    $("#subtitle").textContent = `${a.video} · ${a.backend === "remote" ? "remote GPU worker" : "this computer"} · started ${fmtTime(a.created)}`
      + (a.max_frames ? ` · first ${a.max_frames} frames only` : "");
    const st = stateOf(a);
    const badge = $("#state"); badge.textContent = st; badge.className = `badge ${st}`;
    const p = a.progress;
    let step = "";
    if (a.phase === "submitting") step = a.backend === "remote" ? "Updating the worker and copying the video…" : "Starting…";
    else if (a.busy === "fetching") step = "Copying the results back from the worker…";
    else if (p && p.steps && st !== "done") step = `Step ${p.step} of ${p.steps}: ${p.label}`;
    $("#step").textContent = step;
    const frac = st === "done" ? 1 : (p ? p.fraction : 0);
    $("#bar").firstElementChild.style.width = `${(100 * frac).toFixed(1)}%`;
    $("#bar").setAttribute("aria-valuenow", Math.round(100 * frac));
    $("#worker-note").textContent = a.worker_unreachable && !a.results
      ? `${a.worker_unreachable} This page checks again by itself.` : "";
    if (a.worker_unreachable && !a.results) $("#step").textContent = "Waiting for the GPU PC…";
    const errs = [a.error, a.status_error && `Can't read the job's status right now: ${a.status_error}`,
                  a.status && a.status.error, ...(a.notes || [])].filter(Boolean);
    if (a.status && ["failed", "stopped"].includes(a.status.state)) errs.unshift(`The job ${a.status.state}. See the log below.`);
    $("#error").textContent = errs.join("\n");
    if (a.status) $("#log").textContent = [...a.status.log_tail, ...(a.status.err_tail.length ? ["--- errors:", ...a.status.err_tail] : [])].join("\n");
    if (a.results && !this.shown) { this.showResults(a.results); this.shown = true; }
  },

  showResults(res) {
    this.lastResults = res;
    const files = res.analysis.files || {};
    const url = (f) => `/api/analyses/${encodeURIComponent(this.name)}/files/${encodeURIComponent(f)}`;
    $("#results").classList.remove("hidden");
    const notes = $("#notes");
    notes.replaceChildren();
    const a = res.analysis;
    notes.append(el("li", `Detector: ${a.detector}. Calibration: ${a.calibration || "none"}. Took ${Math.round(a.seconds_taken)} s.`));
    if (a.max_frames) notes.append(el("li", `Quick test: only the first ${a.max_frames} frames were analysed.`));
    for (const n of a.notes || []) notes.append(el("li", n));
    if (res.summary) {
      const s = res.summary;
      notes.append(el("li", `${s.reliable_shown} of ${s.tracks_shown} tracks on screen for ${Math.round(s.min_seconds)} s or more pass all reliability checks; ` +
        "the others are marked as unreliable below (hatched / ⚠)."));
    }
    if (files.team_report) {
      $("#team-link").classList.remove("hidden");
      $("#team-link a").href = `/analysis/${encodeURIComponent(this.name)}/team`;
    }
    for (const [key, card] of [["radar", "#radar-card"], ["annotated", "#annotated-card"]]) {
      if (files[key]) { $(card).classList.remove("hidden"); $(`#${key}`).src = url(files[key]); }
    }
    for (const key of ["heatmaps", "shape", "distance"]) {
      if (files[key]) { $(`#${key}-card`).classList.remove("hidden"); $(`#${key}`).src = url(files[key]); }
    }
    if (res.summary) {
      const teams = $("#teams"); teams.replaceChildren();
      for (const [t, v] of Object.entries(res.summary.teams)) {
        const span = el("span");
        const sw = el("span", null, "swatch"); sw.style.background = `rgb(${v.rgb.map((c) => Math.round(255 * c)).join(",")})`;
        span.append(sw, document.createTextNode(`Team ${t}: ${v.name} shirts, defends the ${v.defends} goal`));
        teams.append(span);
      }
      const r = res.summary.rules, rules = $("#rules"); rules.replaceChildren();
      rules.append(el("li", `On screen for less than ${Math.round(100 * r.min_coverage)}% of the clip (the player is split over several IDs).`),
                   el("li", `Shirt colour says the other team more than ${Math.round(100 * (1 - r.min_team_share))}% of the time (the ID jumped to an opponent).`),
                   el("li", `More than ${r.max_close} close calls (< ${r.close_m} m) with teammates: same-shirt swaps are invisible to the colour check.`),
                   el("li", `Distances use positions smoothed over ${r.smooth_s} s; the method itself is about ±10%.`));
    }
    if (res.tracks) this.renderTracks(res);
  },

  renderTracks(res) {
    const tbody = $("#tracks tbody"); tbody.replaceChildren();
    const all = $("#show-short").checked;
    const teams = (res.summary || {}).teams || {};
    const minS = (res.summary || {}).min_seconds ?? 30;
    const rows = res.tracks.filter((t) => t.team && (all || Number(t.seconds) >= minS))
      .sort((x, y) => Number(y.distance_m) - Number(x.distance_m));
    for (const t of rows) {
      const ok = t.reliable === "true";
      const tr = el("tr", null, ok ? "" : "flagged");
      const team = t.team in teams ? `${t.team} (${teams[t.team].name})` : t.team;
      const role = t.role === "goalkeeper" ? " · goalkeeper" : "";
      const trust = el("td"); trust.append(el("span", ok ? "✓ reliable" : `⚠ ${t.issue || "unreliable"}`, ok ? "trust-ok" : "trust-bad"));
      tr.append(el("td", `#${t.track_id}`), el("td", team + role), el("td", `${Math.round(t.seconds)} s (${Math.round(100 * t.coverage)}%)`, "num"),
                el("td", `${Math.round(t.distance_m)} m`, "num"), trust);
      tbody.append(tr);
    }
    if (!rows.length) { const tr = el("tr"); const td = el("td", "No tracks to show.", "muted"); td.colSpan = 5; tr.append(td); tbody.append(tr); }
  },
};
