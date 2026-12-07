"""Optional: reword the team report's rule-based notes with an LLM. OFF by default.

The LLM never sees the video or the metrics, only the finished notes, and may only reword them.
Every rewording is checked: it must contain exactly the same numbers and times as the rule-based
note (nothing added, changed or dropped) and stay short; otherwise the rule-based text is kept.
The page always shows the rule-based text next to the rewording. (Numbers can be checked
mechanically; added words can't, so the prompt forbids causes, advice and guesses, and the
original is always one click away.)

Configured in configs/local.toml (gitignored), section [report]:

    [report]
    llm = "openai-compatible"            # "off" (default) or "openai-compatible"
    url = "http://127.0.0.1:11434/v1"    # e.g. a local Ollama / llama.cpp / LM Studio server
    model = "llama3.1:8b"
    api_key_env = ""                     # NAME of an environment variable holding a key, if the
                                         # server needs one; the key itself is never in a file here

Any server with the OpenAI-style /chat/completions endpoint works (local ones need no account).
Uses only the Python standard library (urllib). Our own code (Apache-2.0).
"""

from __future__ import annotations

import json
import os
import re
import tomllib
import urllib.request
from pathlib import Path

from soccer_analysis.settings import LOCAL_CONFIG

PROMPT = """You reword short notes about a youth football (soccer) match for the team's coach.
Rules:
- Keep every number and every time (like 2:05) exactly as written. Don't add any new numbers or times.
- Don't add causes, reasons, advice, opinions or anything that isn't in the note. Only reword.
- Plain, friendly language, at most 2 sentences per note. Keep the team names exactly.
Answer with JSON only: {"notes": [{"id": "...", "text": "..."}]} with the same ids."""

NUM_RE = re.compile(r"\d+(?::\d\d|\.\d+)?")


class LLMError(RuntimeError):
    pass


def llm_settings(path: Path | None = None) -> dict | None:
    """The [report] settings, or None when the LLM is off / not configured."""
    p = Path(path or os.environ.get("SOCCER_ANALYSIS_CONFIG") or LOCAL_CONFIG)
    if not p.exists():
        return None
    r = tomllib.loads(p.read_text(encoding="utf-8")).get("report", {})
    if r.get("llm", "off") == "off":
        return None
    if r.get("llm") != "openai-compatible" or not r.get("url") or not r.get("model"):
        raise LLMError(f"{p}: [report] needs llm = \"openai-compatible\", url and model (or llm = \"off\")")
    return {"url": str(r["url"]).rstrip("/"), "model": str(r["model"]), "api_key_env": str(r.get("api_key_env", ""))}


def numbers(text: str) -> list[str]:
    return sorted(NUM_RE.findall(text))


def accept(original: str, reworded: str) -> tuple[bool, str]:
    """A rewording is kept only if it has exactly the same numbers/times and isn't much longer."""
    if not reworded or not reworded.strip():
        return False, "empty"
    if numbers(original) != numbers(reworded):
        return False, f"numbers changed: {numbers(original)} -> {numbers(reworded)}"
    if len(reworded) > 1.6 * len(original) + 40:
        return False, "too long"
    return True, "ok"


def _chat(cfg: dict, messages: list[dict], timeout: float) -> str:
    headers = {"Content-Type": "application/json"}
    if cfg["api_key_env"]:
        key = os.environ.get(cfg["api_key_env"])
        if not key:
            raise LLMError(f"environment variable {cfg['api_key_env']} is not set")
        headers["Authorization"] = f"Bearer {key}"
    body = json.dumps({"model": cfg["model"], "messages": messages, "temperature": 0.2}).encode()
    req = urllib.request.Request(cfg["url"] + "/chat/completions", data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())["choices"][0]["message"]["content"]
    except (OSError, KeyError, ValueError) as e:
        raise LLMError(f"LLM request failed: {e}") from None


def reword(notes: list[dict], cfg: dict, timeout: float = 180.0) -> list[dict]:
    """Adds note["llm"] = {"text": ..., "kept": bool, "why": ...} to every note (input not changed)."""
    payload = [{"id": n["id"], "text": n["text"]} for n in notes]
    content = _chat(cfg, [{"role": "system", "content": PROMPT},
                          {"role": "user", "content": json.dumps({"notes": payload})}], timeout)
    m = re.search(r"\{.*\}", content, re.S)   # some models wrap JSON in prose or code fences
    try:
        got = {str(x["id"]): str(x["text"]) for x in json.loads(m.group(0) if m else content)["notes"]}
    except (ValueError, KeyError, TypeError, AttributeError):
        raise LLMError("the LLM's answer wasn't the expected JSON") from None
    out = []
    for n in notes:
        ok, why = accept(n["text"], got.get(n["id"], ""))
        out.append({**n, "llm": {"text": got.get(n["id"], "") if ok else n["text"], "kept": ok, "why": why,
                                 "model": cfg["model"]}})
    return out
