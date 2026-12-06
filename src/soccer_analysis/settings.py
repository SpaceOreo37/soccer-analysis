"""Machine-specific settings, kept OUT of git.

Real values live in `configs/local.toml` (gitignored; the pre-commit hook also refuses it).
`configs/local.example.toml` (committed) shows every setting with placeholders: copy it to
`configs/local.toml` and fill it in. Another file can be used with the environment variable
SOCCER_ANALYSIS_CONFIG=/path/to/file.toml. Without any file, everything runs locally.

    [backend]  mode = "local" | "remote"   where processing jobs run (default local)
               device = "auto"             local device: auto | cuda | mps | cpu
    [remote]   host, user, repo, ...       the SSH GPU worker (only used by mode = "remote"
                                           and by scripts/remote_*.py)

Standard library only (tomllib), so the CLIs and the web API can import it cheaply.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath

REPO_ROOT = Path(__file__).resolve().parents[2]
LOCAL_CONFIG = REPO_ROOT / "configs" / "local.toml"
EXAMPLE_CONFIG = REPO_ROOT / "configs" / "local.example.toml"
ENV_VAR = "SOCCER_ANALYSIS_CONFIG"
BACKENDS = ("local", "remote")
DEVICES = ("auto", "cuda", "mps", "cpu")


class ConfigError(RuntimeError):
    """A missing or invalid setting, with a message saying how to fix it."""


@dataclass
class RemoteSettings:
    host: str = ""                        # SSH host name or ~/.ssh/config alias
    user: str = ""                        # optional; usually set in ~/.ssh/config instead
    repo: str = ""                        # the repo clone on the worker (Windows path, e.g. D:\path\soccer-analysis)
    device: str = "cuda"                  # PyTorch device on the worker (AMD ROCm also uses "cuda")
    wsl_distro: str = "rocm"              # WSL2 distro used for training jobs (remote_job.py --wsl)
    wsl_repo: str = "/root/soccer-analysis"  # the repo clone inside that distro

    @property
    def target(self) -> str:
        """What to pass to ssh/scp: user@host, or just host (alias)."""
        return f"{self.user}@{self.host}" if self.user else self.host

    @property
    def repo_in_wsl(self) -> str:
        r"""The Windows repo as seen from WSL: D:\a\b -> /mnt/d/a/b."""
        p = PureWindowsPath(self.repo)
        if not p.drive:
            return self.repo
        return "/mnt/" + p.drive.rstrip(":").lower() + "/" + "/".join(p.parts[1:])

    def check(self) -> None:
        missing = [k for k in ("host", "repo") if not getattr(self, k)]
        if missing:
            raise ConfigError(
                f"Remote worker not configured: set [remote] {', '.join(missing)} in {LOCAL_CONFIG.relative_to(REPO_ROOT)} "
                f"(copy {EXAMPLE_CONFIG.relative_to(REPO_ROOT)} and fill it in).")


@dataclass
class Settings:
    backend: str = "local"
    device: str = "auto"
    remote: RemoteSettings = field(default_factory=RemoteSettings)
    source: Path | None = None            # the file the settings came from (None = defaults)


def load_settings(path: Path | str | None = None) -> Settings:
    """Settings from `path`, $SOCCER_ANALYSIS_CONFIG, or configs/local.toml; defaults if none exists."""
    p = Path(path or os.environ.get(ENV_VAR) or LOCAL_CONFIG)
    if not p.exists():
        if path or os.environ.get(ENV_VAR):
            raise ConfigError(f"Config file not found: {p}")
        return Settings()
    data = tomllib.loads(p.read_text(encoding="utf-8"))
    b, r = data.get("backend", {}), data.get("remote", {})
    known = set(RemoteSettings.__dataclass_fields__)
    unknown = sorted(set(r) - known) + sorted(set(b) - {"mode", "device"})
    if unknown:
        raise ConfigError(f"{p}: unknown setting(s) {unknown}")
    s = Settings(backend=b.get("mode", "local"), device=b.get("device", "auto"),
                 remote=RemoteSettings(**{k: str(v) for k, v in r.items()}), source=p)
    if s.backend not in BACKENDS:
        raise ConfigError(f"{p}: [backend] mode must be one of {BACKENDS}, got {s.backend!r}")
    if s.device not in DEVICES:
        raise ConfigError(f"{p}: [backend] device must be one of {DEVICES}, got {s.device!r}")
    return s


def resolve_device(device: str = "auto") -> str:
    """'auto' -> cuda (NVIDIA, or AMD ROCm) if available, else mps (Apple GPU), else cpu."""
    if device != "auto":
        return device
    import torch  # heavy; only when needed

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
