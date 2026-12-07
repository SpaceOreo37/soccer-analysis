"""Team report: plain-language coaching notes from the team metrics (team_metrics.py), each with the
video moments that show it. Rule-based: every note is a fixed template filled with measured
numbers, and carries its claim in a checkable form (`claim`), so a note can be re-tested against
other data (e.g. labelled positions: `verify`) and an optional LLM rewording can be checked
against it (report_llm.py). No causes, no guesses: notes say what the numbers show and where.

Thresholds (RULES) come from common coaching rules of thumb, set before looking at any clip's
notes; they are not tuned on the test clips. They are printed with every note ("how we know").

Width and compactness (area) depend on the single widest player, so one missed or wrongly
coloured player moves them a lot (on M7: 90% of seconds within 9.6 m of the truth, vs 2 m for
the others). They get no episode notes, only their averages, marked "less certain".
Our own code (Apache-2.0).
"""

from __future__ import annotations

import polars as pl

from soccer_analysis import team_metrics as tm

RULES = {
    "min_episode_s": 8,       # a situation has to last this long (on the 5 s average) to get a note
    "merge_gap_s": 2,         # ... gaps up to this long don't split it
    "deep_line_m": 25.0,      # back line closer than this to its own goal = defending deep (~ edge of the box + 8 m)
    "high_line_m": 45.0,      # back line further than this = high line (halfway line is 52.5 m)
    "big_gap_m": 20.0,        # lines further apart than this = a big gap between the lines (usual aim ~10-15 m)
    "stretched_m": 50.0,      # outfield players spread over more than this along the pitch = stretched
    "compact_m": 30.0,        # ... over less than this = compact block
    "shift_m": 25.0,          # team centre moving this far ...
    "shift_window_s": 10,     # ... within this many seconds = a big shift (moving up / dropping back)
    "compare_min_m": 3.0,     # teams' averages must differ by this much to be compared in a note
    "max_per_kind": 3,        # at most this many notes per kind and team (the longest / biggest)
    "lead_in_s": 2,           # video links start this many seconds before the moment
}
FRAGILE = {"width_m", "area_m2"}


def mmss(t: float) -> str:
    t = max(0, int(round(t)))
    return f"{t // 60}:{t % 60:02d}"


def _team_name(teams: dict, t: str) -> str:
    return f"Team {t} ({teams[t]['name']})"


def _series(sm: pl.DataFrame, team: str, key: str) -> tuple[list[float], list[float | None]]:
    g = sm.filter(pl.col("team") == team).sort("t_s")
    return g["t_s"].to_list(), g[key].to_list()


def episodes(ts: list[float], vals: list[float | None], cond, min_s: float, merge_gap_s: float) -> list[tuple[int, int]]:
    """Index ranges [i, j] (inclusive) where cond(value) holds for at least min_s seconds;
    gaps up to merge_gap_s seconds (failing or unmeasured) are bridged."""
    runs, start, last = [], None, None
    for i, v in enumerate(vals):
        ok = v is not None and cond(v)
        if ok:
            if start is None or ts[i] - ts[last] > merge_gap_s + 1:
                if start is not None:
                    runs.append((start, last))
                start = i
            last = i
    if start is not None:
        runs.append((start, last))
    return [(i, j) for i, j in runs if ts[j] - ts[i] + 1 >= min_s]


def _times(*pairs) -> list[dict]:
    lead = RULES["lead_in_s"]
    return [{"t": max(0.0, float(t) - lead), "at": float(t), "label": label} for t, label in pairs]


EPISODES = [   # kind, metric, op, threshold rule, headline, sentence, "extreme" word, peak picks max?
    ("deep_line", "def_line_m", "<", "deep_line_m", "Defending deep",
     "{team}'s back line stayed under {thr:.0f} m from its own goal from {a} to {b} ({dur} s); closest {peak:.0f} m at {pt}.",
     False),
    ("high_line", "def_line_m", ">", "high_line_m", "High defensive line",
     "{team}'s back line stayed over {thr:.0f} m from its own goal from {a} to {b} ({dur} s); highest {peak:.0f} m at {pt}.",
     True),
    ("gap_def_mid", "gap_def_mid_m", ">", "big_gap_m", "Big gap: back line to midfield",
     "{team} had more than {thr:.0f} m between its back line and its midfield line from {a} to {b} ({dur} s); "
     "largest {peak:.0f} m at {pt}.", True),
    ("gap_mid_att", "gap_mid_att_m", ">", "big_gap_m", "Big gap: midfield to attack",
     "{team} had more than {thr:.0f} m between its midfield line and its attack line from {a} to {b} ({dur} s); "
     "largest {peak:.0f} m at {pt}.", True),
    ("stretched", "depth_m", ">", "stretched_m", "Stretched team",
     "{team}'s outfield players were spread over more than {thr:.0f} m of the pitch's length from {a} to {b} "
     "({dur} s); most {peak:.0f} m at {pt}.", True),
    ("compact", "depth_m", "<", "compact_m", "Compact block",
     "{team}'s outfield players were all within {thr:.0f} m of each other along the pitch from {a} to {b} "
     "({dur} s); tightest {peak:.0f} m at {pt}.", False),
]


def build(ps: pl.DataFrame, teams: dict, rules: dict | None = None) -> list[dict]:
    """Notes from per-second team metrics (team_metrics.per_second output / team_metrics.csv)."""
    R = {**RULES, **(rules or {})}
    sm = tm.smooth(ps)
    notes: list[dict] = []
    avg = tm.summarise(ps)

    # 1. per team: what a typical moment looked like (clip averages)
    for t in ("A", "B"):
        a = avg[t]
        if a["field_position_m"] is None:
            continue
        ts, fp = _series(sm, t, "field_position_m")
        known = [(x, v) for x, v in zip(ts, fp) if v is not None]
        hi, lo = max(known, key=lambda p: p[1]), min(known, key=lambda p: p[1])
        notes.append({
            "kind": "overview", "team": t, "title": f"{_team_name(teams, t)}: on average", "certainty": "good",
            "text": (f"On average {_team_name(teams, t)}'s centre was {a['field_position_m']:.0f} m from its own goal "
                     f"and its back line {a['def_line_m']:.0f} m. Its outfield players covered {a['depth_m']:.0f} m "
                     f"of the pitch's length, with {a['gap_def_mid_m']:.0f} m from back line to midfield and "
                     f"{a['gap_mid_att_m']:.0f} m from midfield to attack. Furthest up: {hi[1]:.0f} m at {mmss(hi[0])}; "
                     f"deepest: {lo[1]:.0f} m at {mmss(lo[0])}."),
            "times": _times((hi[0], "furthest up"), (lo[0], "deepest")),
            "claim": {"type": "averages", "team": t,
                      "values": {k: a[k] for k in ("field_position_m", "def_line_m", "depth_m", "gap_def_mid_m", "gap_mid_att_m")},
                      "points": [{"metric": "field_position_m", "t": hi[0], "value": hi[1]},
                                 {"metric": "field_position_m", "t": lo[0], "value": lo[1]}]},
            "how": "Average over the seconds where 7+ of the team's 10 outfield players were on screen."})
        notes.append({
            "kind": "overview_width", "team": t, "title": f"{_team_name(teams, t)}: width and compactness",
            "certainty": "less certain",
            "text": (f"On average {_team_name(teams, t)}'s outfield players covered about {a['width_m']:.0f} m of the "
                     f"pitch's width (give or take a few metres), inside an area of about {a['area_m2']:.0f} m² "
                     f"(give or take 15%)."),
            "times": [],
            "claim": {"type": "averages", "team": t, "values": {k: a[k] for k in ("width_m", "area_m2")}},
            "how": ("Width and area depend on the single widest player: one missed or wrongly coloured player "
                    "changes them a lot, so they're less certain than the other numbers.")})

    # 2. the two teams compared
    for key, what in (("def_line_m", "back line"), ("field_position_m", "team centre")):
        va, vb = avg["A"][key], avg["B"][key]
        if va is None or vb is None or abs(va - vb) < R["compare_min_m"]:
            continue
        hi_t, lo_t = ("A", "B") if va > vb else ("B", "A")
        j = (sm.filter(pl.col("team") == hi_t).select("t_s", pl.col(key).alias("h"))
               .join(sm.filter(pl.col("team") == lo_t).select("t_s", pl.col(key).alias("l")), on="t_s")
               .drop_nulls().with_columns((pl.col("h") - pl.col("l")).alias("d")).sort("d", descending=True))
        top = j.head(1).to_dicts()
        notes.append({
            "kind": "compare", "team": hi_t, "title": f"Higher {what}: {_team_name(teams, hi_t)}", "certainty": "good",
            "text": (f"{_team_name(teams, hi_t)}'s {what} was higher up the pitch than {_team_name(teams, lo_t)}'s: "
                     f"{max(va, vb):.0f} m vs {min(va, vb):.0f} m from their own goals on average."
                     + (f" Biggest difference: {top[0]['d']:.0f} m at {mmss(top[0]['t_s'])}." if top else "")),
            "times": _times((top[0]["t_s"], "biggest difference")) if top else [],
            "claim": {"type": "compare", "metric": key, "higher": hi_t, "lower": lo_t, "min_diff": R["compare_min_m"]},
            "how": f"Clip averages; compared only when they differ by {R['compare_min_m']:.0f} m or more."})

    # 3. situations that lasted a while (on the 5 s average)
    for kind, key, op, rule, title, sentence, peak_max in EPISODES:
        thr = R[rule]
        cond = (lambda v, thr=thr: v < thr) if op == "<" else (lambda v, thr=thr: v > thr)
        for t in ("A", "B"):
            ts, vals = _series(sm, t, key)
            found = []
            for i, j in episodes(ts, vals, cond, R["min_episode_s"], R["merge_gap_s"]):
                seg = [(ts[k], vals[k]) for k in range(i, j + 1) if vals[k] is not None]
                pk = (max if peak_max else min)(seg, key=lambda p: p[1])
                dur = int(ts[j] - ts[i] + 1)
                found.append({
                    "kind": kind, "team": t, "title": f"{title}: {_team_name(teams, t)}", "certainty": "good",
                    "text": sentence.format(team=_team_name(teams, t), thr=thr, a=mmss(ts[i]), b=mmss(ts[j] + 1),
                                            dur=dur, peak=pk[1], pt=mmss(pk[0])),
                    "times": _times((ts[i], "start"), (pk[0], "peak")),
                    "claim": {"type": "episode", "team": t, "metric": key, "op": op, "value": thr,
                              "start": ts[i], "end": ts[j], "peak": {"t": pk[0], "value": pk[1]}},
                    "how": (f"{tm.METRICS[key][0]} {'under' if op == '<' else 'over'} {thr:.0f} m for at least "
                            f"{R['min_episode_s']} s on the 5-second average."),
                    "_rank": dur})
            notes += sorted(found, key=lambda n: -n["_rank"])[:R["max_per_kind"]]

    # 4. big shifts of the whole team (moving up / dropping back)
    w = R["shift_window_s"]
    for t in ("A", "B"):
        ts, fp = _series(sm, t, "field_position_m")
        pos = {x: v for x, v in zip(ts, fp) if v is not None}
        cands = []
        for x0, v0 in pos.items():
            for dx in range(1, w + 1):
                v1 = pos.get(x0 + dx)
                if v1 is not None and abs(v1 - v0) >= R["shift_m"]:
                    cands.append((abs(v1 - v0) / dx, x0, x0 + dx, v0, v1))
                    break
        used: list[tuple[float, float]] = []
        for _, x0, x1, v0, v1 in sorted(cands, reverse=True):
            if any(x0 <= b + w and x1 >= a - w for a, b in used):
                continue
            used.append((x0, x1))
            up = v1 > v0
            notes.append({
                "kind": "shift_up" if up else "shift_back", "team": t,
                "title": f"{'Moved up' if up else 'Dropped back'} fast: {_team_name(teams, t)}", "certainty": "good",
                "text": (f"{_team_name(teams, t)}'s centre {'moved up' if up else 'dropped back'} {abs(v1 - v0):.0f} m in "
                         f"{int(x1 - x0)} s, from {v0:.0f} m to {v1:.0f} m from its own goal ({mmss(x0)} to {mmss(x1)})."),
                "times": _times((x0, "start")),
                "claim": {"type": "shift", "team": t, "start": x0, "end": x1, "from": v0, "to": v1, "min": R["shift_m"]},
                "how": f"The team centre (5-second average) moving {R['shift_m']:.0f} m or more within {w} s.",
                "_rank": abs(v1 - v0)})
            if len(used) >= R["max_per_kind"]:
                break

    for i, n in enumerate(notes):
        n.pop("_rank", None)
        n["id"] = f"n{i + 1}"
    return notes


# ------------------------------------------------------------------------------ checking notes
FRAGILE_TOL = {"width_m": 4.0, "area_m2": 0.15}   # "give or take a few metres / 15%", as the note says


def verify(notes: list[dict], ps_truth: pl.DataFrame, ps_ours: pl.DataFrame | None = None, tol_m: float = 2.0,
           min_share: float = 0.7) -> list[dict]:
    """Does each note's claim also hold on other per-second metrics (e.g. from labelled positions)?
    Adds note["truth"] = {"holds": bool, "why": str}. Episodes: the condition holds on >= 70% of the
    measured seconds; shifts: the same move of >= 80% of the threshold; compare: same order; averages
    and named moments: within tol_m metres (width, area: as precise as the note says, FRAGILE_TOL).
    ps_ours: averages are then compared over the same seconds (ours skips seconds with too few
    players on screen; the labels don't)."""
    sm = tm.smooth(ps_truth)
    same = ps_truth
    if ps_ours is not None:
        seen = ps_ours.filter(pl.col("field_position_m").is_not_null()).select("t_s", "team")
        same = ps_truth.join(seen, on=["t_s", "team"])
    avg = tm.summarise(same)

    def val(team, key, t):
        r = sm.filter((pl.col("team") == team) & (pl.col("t_s") == t))
        return r[key][0] if len(r) else None

    for n in notes:
        c = n["claim"]
        if c["type"] == "episode":
            g = sm.filter((pl.col("team") == c["team"]) & pl.col("t_s").is_between(c["start"], c["end"]))[c["metric"]].drop_nulls()
            ok_share = float(((g < c["value"]) if c["op"] == "<" else (g > c["value"])).mean()) if len(g) else 0.0
            n["truth"] = {"holds": ok_share >= min_share, "why": f"condition true in {ok_share:.0%} of those seconds"}
        elif c["type"] == "shift":
            v0, v1 = val(c["team"], "field_position_m", c["start"]), val(c["team"], "field_position_m", c["end"])
            moved = None if v0 is None or v1 is None else v1 - v0
            same = moved is not None and moved * (c["to"] - c["from"]) > 0 and abs(moved) >= 0.8 * c["min"]
            n["truth"] = {"holds": same, "why": f"truth moved {moved:.0f} m" if moved is not None else "not measured"}
        elif c["type"] == "compare":
            hi, lo = avg[c["higher"]][c["metric"]], avg[c["lower"]][c["metric"]]
            n["truth"] = {"holds": hi is not None and lo is not None and hi > lo,
                          "why": f"truth {hi} vs {lo}"}
        elif c["type"] == "averages":
            bad = []
            for k, v in c["values"].items():
                tv = avg[c["team"]][k]
                lim = (FRAGILE_TOL[k] * abs(tv or 0) if k == "area_m2" else FRAGILE_TOL.get(k, tol_m))
                if tv is None or abs(tv - v) > lim:
                    bad.append(f"{k} {v} vs {tv}")
            for p in c.get("points", []):
                tv = val(c["team"], p["metric"], p["t"])
                if tv is None or abs(tv - p["value"]) > tol_m:
                    bad.append(f"{p['metric']} at {mmss(p['t'])}: {p['value']:.1f} vs {tv}")
            n["truth"] = {"holds": not bad, "why": "; ".join(bad) or f"all within {tol_m:.0f} m"}
    return notes


def markdown(notes: list[dict], title: str) -> str:
    """The notes as a Markdown file (with times), for reading outside the web app."""
    out = [f"# Team report: {title}", "",
           "Rule-based notes from the team metrics. Times are minutes:seconds into the video.", ""]
    for n in notes:
        tag = " *(less certain)*" if n["certainty"] != "good" else ""
        times = ", ".join(f"{mmss(x['at'])} ({x['label']})" for x in n["times"])
        out += [f"## {n['title']}{tag}", "", n["text"], ""]
        if times:
            out += [f"Watch: {times}", ""]
        out += [f"How we know: {n['how']}", ""]
        if "truth" in n:
            out += [f"Check against labelled positions: {'holds' if n['truth']['holds'] else 'DOES NOT HOLD'} "
                    f"({n['truth']['why']})", ""]
    return "\n".join(out)
