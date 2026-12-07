// Pitch calibration tool (fixed cameras). Plain JavaScript; server data is inserted as text only.
// Uses $, el and api from app.js.
"use strict";

const SVGNS = "http://www.w3.org/2000/svg";
const svg = (tag, attrs = {}) => { const e = document.createElementNS(SVGNS, tag); for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v); return e; };

const Cal = {
  settings: null, info: null, pitch: null, size: [105, 68],
  clicks: {},          // landmark id -> [x, y] image pixels
  lineClicks: [],      // {line, x, y}
  history: [],         // for undo
  sel: null,           // {kind: "lm" | "line", id}
  fit: null, fitTimer: null, fitSeq: 0,
  view: { s: 1, s0: 1, tx: 0, ty: 0 },
  frameSource: null,   // {video, time}

  async init() {
    this.settings = await api("/api/settings");
    for (const v of this.settings.videos) $("#video").append(new Option(`${v.path}  (${v.size_mb} MB)`, v.path));
    for (const c of this.settings.calibrations.filter((c) => c.startsWith("data/calib/")))
      $("#saved").append(new Option(c.replace("data/calib/", "").replace(/\.json$/, ""), c));
    const q = new URLSearchParams(location.search);
    if (q.get("video")) $("#video").value = q.get("video");
    if (q.get("edit")) setTimeout(() => { $("#saved").value = `data/calib/${q.get("edit")}.json`; this.loadSaved(); }, 0);
    $("#load").addEventListener("click", () => this.loadFrame());
    $("#saved").addEventListener("change", () => this.loadSaved());
    for (const id of ["#len", "#wid"]) $(id).addEventListener("change", () => this.loadPitch().then(() => this.scheduleFit()));
    $("#undo").addEventListener("click", () => this.undo());
    $("#clear-all").addEventListener("click", () => { this.remember(); this.clicks = {}; this.lineClicks = []; this.changed(); });
    $("#show-lines").addEventListener("change", () => this.drawOverlay());
    $("#zoom-fit").addEventListener("click", () => this.resetView());
    $("#save").addEventListener("click", () => this.save());
    document.addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === "z") { e.preventDefault(); this.undo(); }
      if (e.key === "Escape") this.select(null);
    });
    this.setupViewport();
    window.addEventListener("resize", () => this.info && this.resetView());
    await this.loadPitch();
  },

  // ------------------------------------------------------------------------- loading
  async loadPitch() {
    const L = Number($("#len").value), W = Number($("#wid").value);
    try { this.pitch = await api(`/api/calib/pitch?length=${L}&width=${W}`); }
    catch (e) { $("#load-error").textContent = e.message; return; }
    this.size = [L, W];
    $("#load-error").textContent = "";
    this.buildList(); this.drawMini();
  },

  async loadFrame(video = $("#video").value, time = Number($("#time").value), frameUrl = null, imageSize = null) {
    $("#load-error").textContent = "";
    if (!video && !frameUrl) { $("#load-error").textContent = "Choose a video first."; return; }
    try {
      this.info = imageSize ? { width: imageSize[0], height: imageSize[1] } : await api(`/api/video-info?video=${encodeURIComponent(video)}`);
    } catch (e) { $("#load-error").textContent = e.message; return; }
    if (this.info.seconds && time > this.info.seconds) time = Math.max(0, this.info.seconds - 1);
    $("#time").value = time;
    if (this.info.seconds) $("#time").max = this.info.seconds;
    this.frameSource = { video, time };
    const img = $("#frame");
    img.onload = () => {
      for (const id of ["#click-card", "#check-card", "#save-card"]) $(id).classList.remove("hidden");
      $("#stage").style.width = `${this.info.width}px`; $("#stage").style.height = `${this.info.height}px`;
      const ov = $("#overlay");
      ov.setAttribute("viewBox", `0 0 ${this.info.width} ${this.info.height}`);
      ov.setAttribute("width", this.info.width); ov.setAttribute("height", this.info.height);
      this.resetView(); this.drawMarks(); this.scheduleFit();
      if (!$("#name").value && video) $("#name").value = video.split("/").pop().replace(/\.[^.]+$/, "").replace(/[^A-Za-z0-9_.-]+/g, "-").slice(0, 40) + "-cam";
    };
    img.onerror = () => { $("#load-error").textContent = "Couldn't read a frame from this video."; };
    img.src = frameUrl || `/api/frame?video=${encodeURIComponent(video)}&t=${time}`;
  },

  async loadSaved() {
    const path = $("#saved").value;
    if (!path) return;
    const name = path.replace("data/calib/", "").replace(/\.json$/, "");
    let c;
    try { c = await api(`/api/calib/saved/${encodeURIComponent(name)}`); }
    catch (e) { $("#load-error").textContent = e.message; return; }
    $("#len").value = c.pitch_size[0]; $("#wid").value = c.pitch_size[1];
    await this.loadPitch();
    this.clicks = c.clicks || {}; this.lineClicks = c.line_clicks || []; this.history = [];
    $("#name").value = name;
    const video = c.frame && c.frame.video;
    const known = video && [...$("#video").options].some((o) => o.value === video);
    if (known) { $("#video").value = video; await this.loadFrame(video, c.frame.time_s); }
    else await this.loadFrame(video || "", c.frame ? c.frame.time_s : 0, `/api/calib/saved/${encodeURIComponent(name)}/frame`, c.image_size);
    this.buildList();
  },

  // -------------------------------------------------------------------- list + mini pitch
  buildList() {
    const box = $("#lm-list"); box.replaceChildren();
    const groups = {};
    this.pitch.landmarks.forEach((m, i) => { m.n = i + 1; (groups[m.group] ||= []).push(m); });
    const err = {};
    for (const p of (this.fit && this.fit.report.per_point) || []) err[p.id] = p;
    for (const [g, items] of Object.entries(groups)) {
      const d = el("details"); d.open = true; d.append(el("summary", g));
      for (const m of items) d.append(this.listRow("lm", m.id, `${m.n}. ${m.name}`, this.clicks[m.id] ? "✓" : "", err[m.id]));
      box.append(d);
    }
    const d = el("details"); d.open = true;
    d.append(el("summary", "Points along lines (anywhere on the line)"));
    for (const ln of this.pitch.lines) {
      const n = this.lineClicks.filter((c) => c.line === ln.id).length;
      d.append(this.listRow("line", ln.id, ln.name, n ? `${n} ✓` : ""));
    }
    box.append(d);
  },

  listRow(kind, id, label, state, err) {
    const row = el("div", null, "lm-row" + (this.sel && this.sel.kind === kind && this.sel.id === id ? " selected" : ""));
    const b = el("button", label, "lm-pick"); b.type = "button";
    b.addEventListener("click", () => this.select({ kind, id }));
    row.append(b, el("span", state, "lm-state"));
    if (err && err.loo_error_m != null) row.append(el("span", `${err.loo_error_m} m`, err.suspect ? "lm-err bad" : "lm-err"));
    if (state) {
      const x = el("button", "×", "lm-clear"); x.type = "button"; x.title = "Remove";
      x.addEventListener("click", () => {
        this.remember();
        if (kind === "lm") delete this.clicks[id]; else this.lineClicks = this.lineClicks.filter((c) => c.line !== id);
        this.changed();
      });
      row.append(x);
    }
    return row;
  },

  drawMini() {
    const [L, W] = this.size, m = 4, mini = $("#mini");
    mini.setAttribute("viewBox", `${-m} ${-m} ${L + 2 * m} ${W + 2 * m}`);
    mini.replaceChildren(svg("rect", { x: -m, y: -m, width: L + 2 * m, height: W + 2 * m, class: "mini-grass" }));
    for (const pl of this.pitch.drawing) mini.append(svg("polyline", { points: pl.map((p) => p.join(",")).join(" "), class: "mini-line" }));
    if (this.sel && this.sel.kind === "line") {
      const ln = this.pitch.lines.find((l) => l.id === this.sel.id);
      const [a, b] = ln.axis === "x" ? [[ln.value, ln.lo], [ln.value, ln.hi]] : [[ln.lo, ln.value], [ln.hi, ln.value]];
      mini.append(svg("line", { x1: a[0], y1: a[1], x2: b[0], y2: b[1], class: "mini-line-sel" }));
    }
    for (const lm of this.pitch.landmarks) {
      const sel = this.sel && this.sel.kind === "lm" && this.sel.id === lm.id;
      const c = svg("circle", { cx: lm.x, cy: lm.y, r: sel ? 2.4 : 1.4, class: "mini-pt" + (this.clicks[lm.id] ? " placed" : "") + (sel ? " sel" : "") });
      const t = svg("title"); t.textContent = lm.name; c.append(t);
      c.addEventListener("click", () => this.select({ kind: "lm", id: lm.id }));
      mini.append(c);
    }
    mini.append(Object.assign(svg("text", { x: L / 2, y: W + 3.2, class: "mini-text" }), { textContent: "near side (camera)" }));
  },

  select(sel) {
    this.sel = sel;
    let text = "Nothing picked.";
    if (sel && sel.kind === "lm") text = `Now click: ${this.pitch.landmarks.find((m) => m.id === sel.id).name}`;
    if (sel && sel.kind === "line") text = `Now click anywhere on: ${this.pitch.lines.find((l) => l.id === sel.id).name} (as many points as you like; Esc when done)`;
    $("#picked").textContent = text;
    this.buildList(); this.drawMini(); this.drawMarks();
  },

  // ------------------------------------------------------------------------ the frame
  setupViewport() {
    const vp = $("#viewport");
    let down = null;
    vp.addEventListener("wheel", (e) => {
      e.preventDefault();
      const r = vp.getBoundingClientRect(), cx = e.clientX - r.left, cy = e.clientY - r.top, v = this.view;
      const s = Math.min(v.s0 * 24, Math.max(v.s0, v.s * Math.exp(-e.deltaY * 0.0015)));
      v.tx = cx - (cx - v.tx) * (s / v.s); v.ty = cy - (cy - v.ty) * (s / v.s); v.s = s;
      this.applyView();
    }, { passive: false });
    vp.addEventListener("mousedown", (e) => { down = { x: e.clientX, y: e.clientY, tx: this.view.tx, ty: this.view.ty, moved: false }; });
    window.addEventListener("mousemove", (e) => {
      if (!down) return;
      const dx = e.clientX - down.x, dy = e.clientY - down.y;
      if (Math.hypot(dx, dy) > 4) down.moved = true;
      if (down.moved) { this.view.tx = down.tx + dx; this.view.ty = down.ty + dy; this.applyView(); }
    });
    window.addEventListener("mouseup", (e) => {
      if (down && !down.moved && e.target.closest("#viewport")) this.place(e);
      down = null;
    });
  },

  resetView() {
    if (!this.info) return;
    const vp = $("#viewport"), w = vp.clientWidth;
    const s0 = Math.min(w / this.info.width, (window.innerHeight * 0.75) / this.info.height);
    vp.style.height = `${Math.round(this.info.height * s0)}px`;
    this.view = { s: s0, s0, tx: (w - this.info.width * s0) / 2, ty: 0 };
    this.applyView();
  },

  applyView() {
    const v = this.view, vp = $("#viewport");
    const w = this.info.width * v.s, h = this.info.height * v.s;   // keep the frame in view
    v.tx = Math.min(Math.max(v.tx, Math.min(0, vp.clientWidth - w)), Math.max(0, vp.clientWidth - w));
    v.ty = Math.min(Math.max(v.ty, Math.min(0, vp.clientHeight - h)), Math.max(0, vp.clientHeight - h));
    $("#stage").style.transform = `translate(${v.tx}px, ${v.ty}px) scale(${v.s})`;
    this.drawMarks(); this.drawOverlay();
  },

  place(e) {
    if (!this.sel) { $("#picked").textContent = "Pick a point in the list or on the small pitch first."; return; }
    const r = $("#viewport").getBoundingClientRect();
    const x = (e.clientX - r.left - this.view.tx) / this.view.s, y = (e.clientY - r.top - this.view.ty) / this.view.s;
    if (x < 0 || y < 0 || x > this.info.width || y > this.info.height) return;
    this.remember();
    const p = [Math.round(x * 10) / 10, Math.round(y * 10) / 10];
    if (this.sel.kind === "lm") { this.clicks[this.sel.id] = p; this.sel = null; $("#picked").textContent = "Placed. Pick the next point."; }
    else this.lineClicks.push({ line: this.sel.id, x: p[0], y: p[1] });
    this.changed();
  },

  drawMarks() {
    if (!this.info || !this.pitch) return;
    const g = $("#marks"); g.replaceChildren();
    const k = 1 / this.view.s;   // keep markers the same size on screen at any zoom
    for (const m of this.pitch.landmarks) {
      const p = this.clicks[m.id]; if (!p) continue;
      const bad = this.fit && (this.fit.report.per_point.find((q) => q.id === m.id) || {}).suspect;
      g.append(svg("circle", { cx: p[0], cy: p[1], r: 6 * k, class: "mark" + (bad ? " bad" : ""), "stroke-width": 2 * k }));
      g.append(svg("line", { x1: p[0] - 3 * k, y1: p[1], x2: p[0] + 3 * k, y2: p[1], class: "mark-x", "stroke-width": 1 * k }));
      g.append(svg("line", { x1: p[0], y1: p[1] - 3 * k, x2: p[0], y2: p[1] + 3 * k, class: "mark-x", "stroke-width": 1 * k }));
      const t = svg("text", { x: p[0] + 8 * k, y: p[1] - 8 * k, class: "mark-label", "font-size": 13 * k, "stroke-width": 3 * k });
      t.textContent = String(m.n); g.append(t);
    }
    for (const c of this.lineClicks) {
      const s = 4 * k, sel = this.sel && this.sel.kind === "line" && this.sel.id === c.line;
      g.append(svg("rect", { x: c.x - s, y: c.y - s, width: 2 * s, height: 2 * s, class: "mark-line" + (sel ? " sel" : ""), "stroke-width": 1.5 * k }));
    }
  },

  drawOverlay() {
    const g = $("#ov-lines"); g.replaceChildren();
    if (!this.fit || !$("#show-lines").checked) return;
    for (const pl of this.fit.overlay)
      g.append(svg("polyline", { points: pl.map((p) => p.join(",")).join(" "), class: "ov-line", "stroke-width": 1.6 / this.view.s }));
  },

  // ---------------------------------------------------------------------- fit / save
  remember() { this.history.push(JSON.stringify({ c: this.clicks, l: this.lineClicks })); if (this.history.length > 200) this.history.shift(); },
  undo() { const h = this.history.pop(); if (!h) return; const s = JSON.parse(h); this.clicks = s.c; this.lineClicks = s.l; this.changed(); },
  changed() { this.buildList(); this.drawMini(); this.drawMarks(); this.scheduleFit(); },

  body() {
    return { video: this.frameSource.video, time_s: this.frameSource.time, image_size: [this.info.width, this.info.height],
             pitch_size: this.size, clicks: this.clicks, line_clicks: this.lineClicks };
  },

  scheduleFit() {
    clearTimeout(this.fitTimer);
    const n = Object.keys(this.clicks).length;
    if (!this.info) return;
    if (n < 4) {
      this.fit = null; this.drawOverlay(); this.showReport(null, `Click at least 4 points to see the fitted pitch (${n} so far; 8 or more for wide-angle cameras, spread over the whole visible pitch).`);
      return;
    }
    $("#fit-state").textContent = "Fitting…";
    this.fitTimer = setTimeout(async () => {
      const seq = ++this.fitSeq;
      try {
        const res = await api("/api/calib/fit", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(this.body()) });
        if (seq !== this.fitSeq) return;   // a newer fit is on its way
        this.fit = res; this.showReport(res.report);
      } catch (e) { if (seq === this.fitSeq) { this.fit = null; this.showReport(null, e.message); } }
      this.buildList(); this.drawMarks(); this.drawOverlay();
    }, 350);
  },

  showReport(rep, message) {
    const sum = $("#fit-summary"), warn = $("#fit-warnings");
    sum.replaceChildren(); warn.replaceChildren();
    $("#save").disabled = !rep;
    if (!rep) { $("#fit-state").textContent = message || ""; return; }
    const models = { "homography": "ideal lens (no bending)", "homography + spline": "ideal lens + fine correction", "lens": "ordinary lens (bending measured from your clicks)", "lens + spline": "ordinary lens (measured) + fine correction",
                     "wide-angle lens": "wide-angle / fisheye lens (measured from your clicks)", "wide-angle lens + spline": "wide-angle / fisheye lens (measured) + fine correction" };
    $("#fit-state").textContent = rep.loo_median_m == null ? "Fitted (accuracy not checked yet)." :
      `Typical error ${rep.loo_median_m} m, worst ${rep.loo_max_m} m.`;
    sum.append(el("li", `${rep.points} points and ${rep.line_points} points along lines; camera model: ${models[rep.model] || rep.model}.`));
    if (rep.loo_median_m != null) sum.append(el("li", "How the error is measured: each point is left out in turn, and the others predict where it is on the pitch."));
    for (const w of rep.warnings) warn.append(el("li", w));
  },

  async save() {
    const msg = $("#save-msg"); msg.textContent = ""; msg.className = "small";
    const name = $("#name").value.trim();
    if (!/^[A-Za-z0-9_.-]{1,50}$/.test(name)) { msg.textContent = "Name: letters, digits, - _ . only."; msg.className = "small error"; return; }
    $("#save").disabled = true;
    try {
      const res = await api("/api/calib/save", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ ...this.body(), name }) });
      msg.textContent = `Saved as ${res.path}. Choose it under "Pitch calibration" on the home page for videos from this camera.`;
      if (![...$("#saved").options].some((o) => o.value === res.path)) $("#saved").append(new Option(name, res.path));
    } catch (e) { msg.textContent = e.message; msg.className = "small error"; }
    $("#save").disabled = false;
  },
};
