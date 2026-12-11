"""Build the static, read-only demo site (Team report of one analysis) into outputs/demo-site/.

    uv run python scripts/build_demo.py            # M7 (SoccerTrack v2 test match 128057), Mac, ~1 minute

The page template is in demo/ (tracked). This script adds the media and data, which never go in git
(the pre-commit hook blocks videos):
  clip.mp4     the camera clip, downscaled and compressed (only the start of the match: --clip)
  radar.mp4    the analysis' radar video, compressed (the whole analysis)
  charts/      the team charts, reduced to 256 colours
  data.js      the Team report notes (built fresh, checked against the labels if the analysis has them)
Then it scans every text file for private values (home paths, the hosts/users/paths/words in
configs/local.toml, private IPs, emails) and refuses to finish if it finds one.
Deploying is done by hand: see demo/README.md.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import polars as pl
from PIL import Image

from soccer_analysis import team_report

REPO = Path(__file__).resolve().parents[1]
TEMPLATE = REPO / "demo"
SITE_FILES = ["index.html", "demo.js", "demo.css", "vercel.json"]
CHART_ORDER = ["field_position", "def_line", "gap_def_mid", "gap_mid_att", "depth", "width", "area"]


def ffmpeg(src: Path, dst: Path, width: int, crf: int) -> None:
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-an", "-vf", f"scale={width}:-2",
                    "-c:v", "libx264", "-preset", "slow", "-crf", str(crf), "-pix_fmt", "yuv420p",
                    "-g", "50", "-movflags", "+faststart", str(dst)], check=True)   # keyframe every 2 s: quick seeks


def duration(p: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)],
                         check=True, capture_output=True, text=True).stdout
    return round(float(out), 2)


def small_png(src: Path, dst: Path) -> None:
    Image.open(src).convert("RGB").quantize(256).save(dst, optimize=True)


def private_values() -> list[str]:
    conf = REPO / "configs" / "local.toml"
    if not conf.exists():
        return []
    c = tomllib.loads(conf.read_text())
    words = [c.get("remote", {}).get(k, "") for k in ("host", "user", "repo")]
    words += c.get("privacy", {}).get("never_commit", [])
    repo = c.get("remote", {}).get("repo", "")
    if repo:
        words.append(repo.replace("\\", "/"))
    return [w for w in words if isinstance(w, str) and len(w) >= 4]


PRIVATE_RE = re.compile(
    r"/Users/[A-Za-z0-9._-]+|[A-Za-z]:[\\/]+Users[\\/]|/home/[a-z]|"
    r"(^|[^0-9.])(10\.[0-9]{1,3}|192\.168|100\.(6[4-9]|[7-9][0-9]|1[01][0-9]|12[0-7]))\.[0-9]{1,3}\.[0-9]{1,3}([^0-9.]|$)|"
    r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+\.[a-z]{2,}|\.ts\.net")


def privacy_scan(site: Path) -> list[str]:
    words = [w.lower() for w in private_values()]
    bad = []
    for p in site.rglob("*"):
        if p.suffix in {".html", ".js", ".css", ".json"} and ".vercel" not in p.parts:
            text = p.read_text()
            if PRIVATE_RE.search(text) or any(w in text.lower() for w in words):
                bad.append(str(p.relative_to(site)))   # never print the matching text itself
    return bad


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis", type=Path, default=REPO / "outputs/analyses/M7-full-128057")
    ap.add_argument("--clip", type=Path, default=REPO / "data/clips/128057_30s.mp4",
                    help="camera video that starts at the same moment as the analysis (may be shorter)")
    ap.add_argument("--out", type=Path, default=REPO / "outputs/demo-site")
    ap.add_argument("--clip-width", type=int, default=1600)
    ap.add_argument("--radar-width", type=int, default=690)
    ap.add_argument("--crf", type=int, default=32, help="H.264 quality (higher = smaller, blurrier)")
    a = ap.parse_args()

    out = a.out.resolve()
    if not out.is_relative_to((REPO / "outputs").resolve()):
        sys.exit("--out must be inside outputs/ (gitignored)")
    d = a.analysis
    for need in ("team_metrics.csv", "team_metrics.json", "radar.mp4", "overview.png"):
        if not (d / need).exists():
            sys.exit(f"{d / need} is missing: run the analysis (scripts/analyse_video.py) first")
    if not a.clip.exists():
        sys.exit(f"{a.clip} is missing")

    out.mkdir(parents=True, exist_ok=True)
    for p in out.iterdir():   # rebuild from scratch, but keep Vercel's project link (.vercel/)
        if p.name != ".vercel":
            shutil.rmtree(p) if p.is_dir() else p.unlink()
    for f in SITE_FILES:
        shutil.copy2(TEMPLATE / f, out / f)

    print("videos …")
    ffmpeg(a.clip, out / "clip.mp4", a.clip_width, a.crf)
    ffmpeg(d / "radar.mp4", out / "radar.mp4", a.radar_width, a.crf)

    print("charts …")
    meta = json.loads((d / "team_metrics.json").read_text())
    (out / "charts").mkdir()
    small_png(d / "overview.png", out / "charts" / "overview.png")
    by_stem = {k.rsplit("_", 1)[0]: v for k, v in meta["metrics"].items()}
    charts = []
    for stem in [s for s in CHART_ORDER if s in by_stem] + sorted(set(by_stem) - set(CHART_ORDER)):
        if (d / f"{stem}.png").exists():
            small_png(d / f"{stem}.png", out / "charts" / f"{stem}.png")
            charts.append({"file": f"{stem}.png", "title": by_stem[stem]["title"], "about": by_stem[stem]["about"]})

    print("report …")
    ps = pl.read_csv(d / "team_metrics.csv")
    notes = team_report.build(ps, meta["teams"])
    truth_check = None
    if (d / "team_metrics_truth.csv").exists():
        team_report.verify(notes, pl.read_csv(d / "team_metrics_truth.csv"), ps_ours=ps)
        truth_check = {"notes": len(notes), "hold": sum(n["truth"]["holds"] for n in notes)}
    check = meta.get("check", {}).get("smoothed_5s")
    data = {
        "clip": {"duration": duration(out / "clip.mp4")},
        "radar": {"duration": duration(out / "radar.mp4")},
        "teams": meta["teams"], "rules": team_report.RULES, "notes": notes, "truth_check": truth_check,
        "charts": charts,
        "accuracy": {k: check[k] for k in ("field_position_m", "def_line_m", "width_m")} if check else None,
    }
    (out / "data.js").write_text("// Made by scripts/build_demo.py from the analysis' team metrics.\n"
                                 f"window.DEMO = {json.dumps(data, ensure_ascii=False, indent=1)};\n")

    bad = privacy_scan(out)
    if bad:
        shutil.rmtree(out)
        sys.exit(f"Privacy check failed in: {', '.join(bad)}. The site folder was deleted; nothing to deploy.")
    files = [p for p in out.rglob("*") if p.is_file() and ".vercel" not in p.parts]
    total = sum(p.stat().st_size for p in files)
    for p in sorted(files):
        print(f"  {p.relative_to(out)}  {p.stat().st_size / 1e6:.2f} MB")
    print(f"Done: {out.relative_to(REPO)}/ ({len(files)} files, {total / 1e6:.1f} MB), privacy check passed. "
          f"{truth_check['hold'] if truth_check else '?'} of {len(notes)} notes hold on the labels.")


if __name__ == "__main__":
    main()
