"""Team report for one analysis folder: rule-based coaching notes from team_metrics.csv/json
(scripts/team_metrics.py), written as team_report.json + team_report.md next to them.

    uv run python scripts/team_report.py --dir outputs/analyses/<name>
    uv run python scripts/team_report.py --dir outputs/team/128057 --truth outputs/team/128057/team_metrics_truth.csv

--truth (labelled clips only) re-tests every note's claim on the metrics from labelled positions
and reports how many hold. --llm also rewords the notes with the LLM from configs/local.toml
[report] (off by default; see src/soccer_analysis/report_llm.py).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from soccer_analysis import report_llm, team_report


def make(folder: Path, truth: Path | None = None, llm: bool = False) -> dict:
    ps = pl.read_csv(folder / "team_metrics.csv")
    meta = json.loads((folder / "team_metrics.json").read_text())
    notes = team_report.build(ps, meta["teams"])
    rep = {"name": meta["name"], "rules": team_report.RULES, "notes": notes, "llm": None}
    if truth:
        team_report.verify(notes, pl.read_csv(truth), ps_ours=ps)
        held = [n["truth"]["holds"] for n in notes]
        rep["truth_check"] = {"notes": len(held), "hold": sum(held), "file": truth.as_posix()}
    if llm:
        cfg = report_llm.llm_settings()
        if cfg is None:
            raise SystemExit("no LLM configured: set [report] in configs/local.toml (see report_llm.py)")
        rep["notes"] = report_llm.reword(notes, cfg)
        rep["llm"] = {"model": cfg["model"], "kept": sum(n["llm"]["kept"] for n in rep["notes"])}
    (folder / "team_report.json").write_text(json.dumps(rep, indent=2) + "\n")
    (folder / "team_report.md").write_text(team_report.markdown(rep["notes"], meta["name"]) + "\n")
    return rep


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", type=Path, required=True, help="folder with team_metrics.csv + team_metrics.json")
    p.add_argument("--truth", type=Path, help="team_metrics_truth.csv (labelled clips) to check the notes")
    p.add_argument("--llm", action="store_true", help="also reword with the configured LLM")
    a = p.parse_args()
    rep = make(a.dir, a.truth, a.llm)
    for n in rep["notes"]:
        mark = "" if "truth" not in n else ("  [holds]" if n["truth"]["holds"] else f"  [DOES NOT HOLD: {n['truth']['why']}]")
        print(f"- {n['title']}{mark}\n  {n['text']}")
    if "truth_check" in rep:
        print(f"\n{rep['truth_check']['hold']} of {rep['truth_check']['notes']} notes hold on the labelled positions")


if __name__ == "__main__":
    main()
