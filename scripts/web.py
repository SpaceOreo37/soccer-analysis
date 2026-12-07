"""Start the local, private web app (only reachable from this machine), then open the URL.

    uv run python scripts/web.py              # http://127.0.0.1:8765
    uv run python scripts/web.py --port 9000

Choose a video, start an analysis on the configured backend (configs/local.toml: local by
default, or the remote GPU worker), follow its progress, and see the results. Stop with Ctrl+C;
running analyses keep going (they are background jobs) and show up again on the next start.
"""

from __future__ import annotations

import argparse

import uvicorn


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=8765)
    a = p.parse_args()
    print(f"Open http://127.0.0.1:{a.port}  (local only; Ctrl+C to stop)")
    # host 127.0.0.1: never listen on the network. One worker: the app keeps a little state in memory.
    uvicorn.run("soccer_analysis.web.app:app", host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
