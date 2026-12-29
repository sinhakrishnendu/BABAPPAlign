"""Finding, downloading and checking the BABAPPAScore weights."""

from __future__ import annotations

import hashlib
import os
import urllib.request
from pathlib import Path
from typing import Callable

SCORER_NAME = "babappascore.pt"
SCORER_SIZE = 49_310_590
SCORER_SHA256 = "b1a93594db6e8de40b546dcc78fac2cf4f76f803e6dd2f67ea89fcc71a65e292"
SCORER_URLS = (
    "https://zenodo.org/records/18053201/files/babappascore.pt",
    "https://github.com/sinhakrishnendu/BABAPPAlign/releases/download/v1.0.4/babappascore.pt",
)


class DownloadProblem(Exception):
    """The model weights could not be fetched. The message says what to do instead."""


def get_cache_dir(subdir: str = "") -> Path:
    """~/.cache/babappalign, or the same folder under BABAPPALIGN_CACHE or XDG_CACHE_HOME."""
    if os.environ.get("BABAPPALIGN_CACHE"):
        base = Path(os.environ["BABAPPALIGN_CACHE"]).expanduser()
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "babappalign"
    path = base / subdir
    path.mkdir(parents=True, exist_ok=True)
    return path


def scorer_path() -> Path:
    return get_cache_dir("models") / SCORER_NAME


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def scorer_is_ready() -> bool:
    path = scorer_path()
    return path.is_file() and path.stat().st_size == SCORER_SIZE and sha256(path) == SCORER_SHA256


def _download(url: str, target: Path, progress: Callable[[int, int], None] | None) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "BABAPPAlign"})
    with urllib.request.urlopen(request, timeout=60) as reply, open(target, "wb") as out:
        done = 0
        for block in iter(lambda: reply.read(1 << 18), b""):
            out.write(block)
            done += len(block)
            if progress:
                progress(done, SCORER_SIZE)


def ensure_scorer(progress: Callable[[int, int], None] | None = None) -> Path:
    """Path of the verified scorer weights, downloading them (49 MB, once) when needed."""
    path = scorer_path()
    if scorer_is_ready():
        return path
    partial = path.with_name(f"{SCORER_NAME}.{os.getpid()}.part")
    failures = []
    try:
        for url in SCORER_URLS:
            try:
                _download(url, partial, progress)
            except OSError as exc:
                failures.append(f"  {url}\n    {exc}")
                continue
            if sha256(partial) == SCORER_SHA256:
                os.replace(partial, path)
                return path
            failures.append(f"  {url}\n    the file arrived damaged (checksum does not match)")
    finally:
        partial.unlink(missing_ok=True)
    raise DownloadProblem(
        "The BABAPPAScore weights (49 MB) could not be downloaded:\n" + "\n".join(failures) + "\n"
        f"Check the internet connection, or download the file in a browser and save it as:\n  {path}"
    )
