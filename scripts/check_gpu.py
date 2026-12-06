"""Print PyTorch / GPU info (quick health check, e.g. for remote worker background jobs).

    uv run python scripts/check_gpu.py                       # on the Mac
    uv run python scripts/remote_job.py start gpu-check -- scripts/check_gpu.py --sleep 60
"""

from __future__ import annotations

import argparse
import getpass
import os
import platform
import time

import torch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sleep", type=int, default=0, help="then wait N seconds, printing a heartbeat")
    parser.add_argument("--device", help="ignored (accepted so remote_job.py can pass --device)")
    args = parser.parse_args()

    print(f"python {platform.python_version()} | torch {torch.__version__} | user {getpass.getuser()} | "
          f"home {os.path.expanduser('~')}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)} (HIP {torch.version.hip})")
        x = torch.randn(2048, 2048, device="cuda")
        print(f"GPU matmul ok: {float((x @ x).abs().mean()):.2f}")
    elif torch.backends.mps.is_available():
        print("GPU: Apple MPS")
    else:
        print("GPU: none (CPU only)")
    for i in range(args.sleep // 10):
        time.sleep(10)
        print(f"heartbeat {10 * (i + 1)} s", flush=True)
    print("done")


if __name__ == "__main__":
    main()
