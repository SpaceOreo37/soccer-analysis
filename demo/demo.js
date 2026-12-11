// Static demo: the Team report for one analysis, from data.js (window.DEMO, made by scripts/build_demo.py).
// No network requests. Data is always inserted as text (textContent), never as HTML.
"use strict";

const D = window.DEMO;
const SUMMARY_KINDS = new Set(["overview", "overview_width", "compare"]);
const $ = (s) => document.querySelector(s);

function el(tag, text, cls) {
  const e = document.createElement(tag);
  if (text != null) e.textContent = text;
  if (cls) e.className = cls;
  return e;
}

function mmss(t) {
  t = Math.max(0, Math.round(t));
  return `${Math.floor(t / 60)}:${String(t % 60).padStart(2, "0")}`;
}

// ------------------------------------------------------------------ players
// The radar covers the whole analysis and is the clock; the camera clip only covers the start and follows the
// radar while the time is inside it. Either can be played or scrubbed with its own controls.
const Players = {
  init() {
    this.cam = $("#cam");
    this.radar = $("#radar");
    this.clipEnd = D.clip.duration;
    const { cam, radar } = this;
    cam.addEventListener("loadedmetadata", () => { this.clipEnd = cam.duration || this.clipEnd; });
    radar.addEventListener("play", () => { if (this.inClip(radar.currentTime)) cam.play().catch(() => {}); });
    radar.addEventListener("pause", () => cam.pause());
    radar.addEventListener("seeked", () => this.follow());
    radar.addEventListener("timeupdate", () => {
      if (!radar.paused && this.inClip(radar.currentTime) && Math.abs(cam.currentTime - radar.currentTime) > 0.3) {
        cam.currentTime = radar.currentTime;   // drift correction
      }
      this.camNote();
    });
    cam.addEventListener("play", () => {
      if (Math.abs(cam.currentTime - radar.currentTime) > 0.25) radar.currentTime = cam.currentTime;
      if (radar.paused) radar.play().catch(() => {});
    });
    cam.addEventListener("pause", () => { if (!cam.ended && !radar.paused) radar.pause(); });
    cam.addEventListener("seeked", () => {
      if (Math.abs(cam.currentTime - radar.currentTime) > 0.25) radar.currentTime = cam.currentTime;
    });
  },

  inClip(t) { return t < this.clipEnd - 0.1; },

  follow() {   // put the camera on the radar's moment, if the clip covers it
    const t = this.radar.currentTime;
    if (this.inClip(t)) {
      if (Math.abs(this.cam.currentTime - t) > 0.25) this.cam.currentTime = t;
    } else {
      this.cam.pause();
    }
    this.camNote();
  },

  camNote() {
    const out = !this.inClip(this.radar.currentTime);
    this.cam.classList.toggle("stale", out);   // dimmed: the camera isn't showing the radar's moment
    $("#cam-note").textContent = out ? `The camera clip ends at ${mmss(this.clipEnd)}: from here on, watch the radar.` : "";
  },

  seek(t, label) {
    const radar = this.radar;
    radar.currentTime = t;
    this.follow();
    radar.play().catch(() => {});
    history.replaceState(null, "", `#t=${Math.round(t)}`);   // the address now links to this moment
    $("#now").textContent = `Jumping to ${mmss(t)} (${label})…`;
    radar.addEventListener("seeked", () => {   // confirm from the video itself
      const cam = this.inClip(radar.currentTime) ? `, camera at ${mmss(this.cam.currentTime)}` : ", radar only";
      $("#now").textContent = `Radar at ${mmss(radar.currentTime)}${cam} (${label}).`;
    }, { once: true });
    const box = $("#players");
    if (getComputedStyle(box).position !== "sticky") box.scrollIntoView({ behavior: "smooth", block: "start" });
  },
};

// ------------------------------------------------------------------ report
const Report = {
  filter: "all",

  init() {
    for (const e of document.querySelectorAll(".clip-end")) e.textContent = mmss(D.clip.duration);
    $("#clip-secs").textContent = String(Math.round(D.clip.duration));
    $("#cam-caption").textContent = `(first ${mmss(D.clip.duration)}, compressed)`;
    $("#radar-caption").textContent = `(all ${mmss(D.radar.duration)})`;
    const tc = D.truth_check;
    $("#truth").textContent = tc ? `Checked against the dataset's labelled player positions: ${tc.hold} of ${tc.notes} ` +
      "notes also hold there (each note is marked)." : "";
    this.renderFilters();
    this.renderNotes();
    this.renderCharts();
    this.renderHow();
  },

  renderFilters() {
    const box = $("#filters"); box.replaceChildren();
    const opts = [["all", "Both teams"], ...["A", "B"].map((t) => [t, `Team ${t} (${D.teams[t].name})`])];
    for (const [key, label] of opts) {
      const b = el("button", label, "secondary" + (this.filter === key ? " on" : ""));
      b.type = "button";
      b.setAttribute("aria-pressed", String(this.filter === key));
      b.addEventListener("click", () => { this.filter = key; this.renderFilters(); this.renderNotes(); });
      box.append(b);
    }
  },

  renderNotes() {
    const box = $("#notes"); box.replaceChildren();
    const notes = D.notes.filter((n) => this.filter === "all" || n.team === this.filter);
    const firstT = (n) => (n.times.length ? Math.min(...n.times.map((x) => x.at)) : 0);
    const groups = [
      ["Summary", notes.filter((n) => SUMMARY_KINDS.has(n.kind))],
      ["Moments, in order", notes.filter((n) => !SUMMARY_KINDS.has(n.kind)).sort((a, b) => firstT(a) - firstT(b))],
    ];
    for (const [title, list] of groups) {
      if (!list.length) continue;
      box.append(el("h3", title));
      for (const n of list) box.append(this.noteCard(n));
    }
  },

  noteCard(n) {
    const card = el("article", null, "note" + (n.certainty === "good" ? "" : " uncertain"));
    const head = el("div", null, "note-head");
    const sw = el("span", null, "swatch");
    sw.style.background = `rgb(${D.teams[n.team].rgb.map((c) => Math.round(255 * c)).join(",")})`;
    head.append(sw, el("strong", n.title));
    if (n.certainty !== "good") head.append(el("span", "less certain", "badge warn"));
    if (n.truth) head.append(el("span", n.truth.holds ? "✓ holds on labels" : "✗ not on labels",
      "badge " + (n.truth.holds ? "ok" : "bad")));
    card.append(head, el("p", n.text));
    if (n.times.length) {
      const row = el("div", null, "times");
      for (const x of n.times) {
        const radarOnly = x.t >= D.clip.duration - 0.1;
        const b = el("button", `▶ ${mmss(x.at)} ${x.label}${radarOnly ? " · radar" : ""}`, "secondary");
        b.type = "button";
        b.title = radarOnly ? "After the camera clip: plays on the radar only" : "Plays the camera clip and the radar";
        b.addEventListener("click", () => Players.seek(x.t, `${n.title}, ${x.label}`));
        row.append(b);
      }
      card.append(row);
    }
    const how = el("details", null, "small");
    how.append(el("summary", "How we know"), el("p", n.how));
    if (n.truth) how.append(el("p", `Check on the labelled positions: ${n.truth.why}.`, "muted"));
    card.append(how);
    return card;
  },

  renderCharts() {
    const box = $("#charts"); box.replaceChildren();
    for (const c of D.charts) {
      const a = el("a"); a.href = `charts/${c.file}`; a.target = "_blank"; a.rel = "noopener";
      const img = el("img"); img.src = `charts/${c.file}`; img.alt = `${c.title} over time, both teams`; img.loading = "lazy";
      a.append(img);
      const fig = el("figure");
      fig.append(a, el("figcaption", `${c.title}: ${c.about}`, "small"));
      box.append(fig);
    }
  },

  renderHow() {
    const r = D.rules, ul = $("#how"); ul.replaceChildren();
    const lines = [
      "Every note is a fixed sentence filled in with measured numbers. No causes or guesses: the notes say what " +
        "happened on the pitch and when, and you judge why in the video.",
      `Positions come from the pitch calibration; a team is measured only when 7+ of its 10 outfield players are on ` +
        "screen. Goalkeepers are left out.",
      `Situations need to last at least ${r.min_episode_s} s (on the 5-second average): defending deep = back line ` +
        `under ${r.deep_line_m} m from its own goal; high line = over ${r.high_line_m} m; big gap between lines = over ` +
        `${r.big_gap_m} m; stretched = spread over more than ${r.stretched_m} m along the pitch; compact = under ` +
        `${r.compact_m} m.`,
      `Fast shifts: the team centre moving ${r.shift_m} m or more within ${r.shift_window_s} s.`,
      `At most ${r.max_per_kind} notes of each kind per team (the longest or biggest).`,
      "Width and compactness (area) depend on the single widest player, so one missed or wrongly coloured player " +
        "changes them a lot: they only appear as averages, marked \"less certain\".",
      "These thresholds are common coaching rules of thumb, not tuned on any clip.",
    ];
    const acc = D.accuracy;
    if (acc) {
      const f = (k, u = "m") => `${acc[k].median_abs} ${u} (90% within ${acc[k].p90_abs} ${u})`;
      lines.push(`Accuracy against the labelled positions, 5-second average, typical error: team position ` +
        `${f("field_position_m")}, back line ${f("def_line_m")}, width ${f("width_m")}.`);
    }
    for (const line of lines) ul.append(el("li", line));
  },
};

Players.init();
Report.init();
const m = location.hash.match(/t=(\d+(?:\.\d+)?)/);   // e.g. …/#t=83 opens at that moment (paused)
if (m) {
  Players.radar.currentTime = Number(m[1]);
  Players.follow();
}
