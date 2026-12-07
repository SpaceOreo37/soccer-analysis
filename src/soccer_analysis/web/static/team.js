// Team report page: rule-based coaching notes with timestamp links into the video.
// Server data is always inserted as text (textContent), never as HTML.
"use strict";

const SUMMARY_KINDS = new Set(["overview", "overview_width", "compare"]);

function mmss(t) {
  t = Math.max(0, Math.round(t));
  return `${Math.floor(t / 60)}:${String(t % 60).padStart(2, "0")}`;
}

const Team = {
  async init() {
    this.name = decodeURIComponent(location.pathname.split("/")[2] || "");
    $("#back").href = `/analysis/${encodeURIComponent(this.name)}`;
    $("#subtitle").textContent = this.name;
    this.filter = "all";
    this.useLlm = false;
    try {
      this.rep = await api(`/api/analyses/${encodeURIComponent(this.name)}/team-report`);
    } catch (e) {
      $("#error").textContent = `Couldn't load the team report: ${e.message}`;
      return;
    }
    if (!this.rep.available) { $("#error").textContent = this.rep.reason; return; }
    $("#report").classList.remove("hidden");
    this.setupPlayers();
    this.renderFilters();
    this.renderLlm();
    this.renderNotes();
    this.renderCharts();
    this.renderHow();
    const m = location.hash.match(/t=(\d+(?:\.\d+)?)/);   // e.g. /analysis/x/team#t=83: open at that moment
    if (m) this.seek(Number(m[1]), "from the link", false);
  },

  file(f) { return `/api/analyses/${encodeURIComponent(this.name)}/files/${encodeURIComponent(f)}`; },

  setupPlayers() {
    const video = $("#video"), radar = $("#radar"), r = this.rep;
    if (r.video.available) {
      video.src = `/api/analyses/${encodeURIComponent(this.name)}/video`;
      video.classList.remove("hidden");
      this.main = video;
    } else {
      $("#video-note").textContent = `The analysed video (${r.video.path}) isn't on this computer, so the time links ` +
        "play the radar view instead. Put the video at that path to see the real footage.";
    }
    if (r.radar) {
      radar.src = this.file("radar.mp4");
      radar.classList.remove("hidden");
      if (!this.main) { this.main = radar; $("#player-title").textContent = "Radar (top-down)"; $("#radar-caption").classList.add("hidden"); }
    } else {
      $("#radar-caption").classList.add("hidden");
    }
    if (!this.main) { $("#video-note").textContent += " There is no radar video either."; return; }
    if (this.main === video && r.radar) {   // keep the radar on the same moment as the video
      video.addEventListener("play", () => radar.play().catch(() => {}));
      video.addEventListener("pause", () => radar.pause());
      video.addEventListener("seeked", () => { radar.currentTime = video.currentTime; });
    }
  },

  seek(t, label, play = true) {
    if (!this.main) return;
    this.main.currentTime = t;
    if (play) this.main.play().catch(() => {});
    history.replaceState(null, "", `#t=${Math.round(t)}`);   // the address now links to this moment
    $("#now").textContent = `Jumping to ${mmss(t)} (${label})…`;
    this.main.addEventListener("seeked", () => {   // confirm from the video itself
      $("#now").textContent = `${this.main.id === "radar" ? "Radar" : "Video"} at ${mmss(this.main.currentTime)} (${label}).`;
    }, { once: true });
    if (window.innerWidth < 1000) this.main.scrollIntoView({ behavior: "smooth", block: "center" });
  },

  renderFilters() {
    const box = $("#filters"); box.replaceChildren();
    const opts = [["all", "Both teams"], ...["A", "B"].map((t) => [t, `Team ${t} (${this.rep.teams[t].name})`])];
    for (const [key, label] of opts) {
      const b = el("button", label, "secondary small-btn" + (this.filter === key ? " on" : ""));
      b.type = "button";
      b.setAttribute("aria-pressed", String(this.filter === key));
      b.addEventListener("click", () => { this.filter = key; this.renderFilters(); this.renderNotes(); });
      box.append(b);
    }
  },

  renderLlm() {
    const box = $("#llm-box"); box.replaceChildren();
    const llm = this.rep.llm || {};
    const has = this.rep.notes.some((n) => n.llm);
    if (has) {
      const lab = el("label", null, "inline");
      const cb = el("input"); cb.type = "checkbox"; cb.checked = this.useLlm;
      cb.addEventListener("change", () => { this.useLlm = cb.checked; this.renderNotes(); });
      lab.append(cb, document.createTextNode(` Reworded by ${llm.model || "LLM"}`));
      box.append(lab);
    }
    if (llm.configured) {
      const b = el("button", has ? "Reword again" : `Reword with ${llm.model}`, "secondary small-btn");
      b.type = "button";
      b.addEventListener("click", () => this.reword(b));
      box.append(b);
    } else if (llm.error) {
      $("#llm-msg").textContent = `LLM settings problem: ${llm.error}`;
    }
  },

  async reword(btn) {
    btn.disabled = true;
    $("#llm-msg").textContent = "Asking the LLM to reword the notes… (a local model can take a minute)";
    try {
      const r = await api(`/api/analyses/${encodeURIComponent(this.name)}/team-report/llm`, { method: "POST" });
      const byId = Object.fromEntries(r.notes.map((n) => [n.id, n.llm]));
      for (const n of this.rep.notes) n.llm = byId[n.id];
      this.useLlm = true;
      $("#llm-msg").textContent = `${r.kept} of ${r.notes.length} rewordings kept; the others changed a number or ` +
        "time, so the rule-based text is shown for them.";
    } catch (e) {
      $("#llm-msg").textContent = `Rewording failed: ${e.message}. The rule-based notes are unchanged.`;
    }
    btn.disabled = false;
    this.renderLlm();
    this.renderNotes();
  },

  renderNotes() {
    const box = $("#notes"); box.replaceChildren();
    const notes = this.rep.notes.filter((n) => this.filter === "all" || n.team === this.filter);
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
    if (!notes.length) box.append(el("p", "No notes for this team.", "muted"));
    const tc = this.rep.truth_check;
    $("#truth").textContent = tc ? `Checked against the dataset's labelled player positions: ${tc.hold} of ${tc.notes} ` +
      "notes also hold there (each note is marked)." : "";
  },

  noteCard(n) {
    const card = el("article", null, "note" + (n.certainty === "good" ? "" : " uncertain"));
    const head = el("div", null, "note-head");
    const sw = el("span", null, "swatch");
    sw.style.background = `rgb(${this.rep.teams[n.team].rgb.map((c) => Math.round(255 * c)).join(",")})`;
    head.append(sw, el("strong", n.title));
    if (n.certainty !== "good") head.append(el("span", "less certain", "badge warn"));
    if (n.truth) head.append(el("span", n.truth.holds ? "✓ holds on labels" : "✗ not on labels",
      "badge " + (n.truth.holds ? "done" : "error")));
    card.append(head);
    const reworded = this.useLlm && n.llm && n.llm.kept;
    card.append(el("p", reworded ? n.llm.text : n.text));
    if (reworded) {
      const d = el("details", null, "small");
      d.append(el("summary", "Rule-based text (what the numbers say)"), el("p", n.text));
      card.append(d);
    } else if (this.useLlm && n.llm && !n.llm.kept) {
      card.append(el("p", `LLM rewording not used: ${n.llm.why}.`, "small muted"));
    }
    if (n.times.length) {
      const row = el("div", null, "times");
      for (const x of n.times) {
        const b = el("button", `▶ ${mmss(x.at)} ${x.label}`, "secondary small-btn");
        b.type = "button";
        b.addEventListener("click", () => this.seek(x.t, `${n.title}, ${x.label}`));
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
    if (this.rep.charts.includes("overview.png")) $("#overview").src = this.file("overview.png");
    else $("#overview").classList.add("hidden");
    if (this.rep.truth_check) $("#dashed-note").textContent = "; dashed: from the labelled positions (check)";
    const links = $("#chart-links"); links.replaceChildren(document.createTextNode("One chart per number: "));
    this.rep.charts.filter((c) => c !== "overview.png").forEach((c, i) => {
      if (i) links.append(document.createTextNode(" · "));
      const a = el("a", c.replace(".png", "").replaceAll("_", " ")); a.href = this.file(c); a.target = "_blank";
      links.append(a);
    });
  },

  renderHow() {
    const r = this.rep.rules, ul = $("#how"); ul.replaceChildren();
    for (const line of [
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
    ]) ul.append(el("li", line));
  },
};
