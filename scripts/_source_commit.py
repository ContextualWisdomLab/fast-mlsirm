"""Fail-closed Git HEAD identity lookup for repository automation."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

GIT_METADATA_TIMEOUT_SECONDS = 5
_FULL_OBJECT_ID_PATTERN = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")


def _source_commit(
    repo_root: Path,
    *,
    invalid_identity_message: str = "source commit lookup returned invalid identity",
) -> str:
    """Return the exact HEAD SHA, failing closed when Git provenance is unavailable."""
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
            timeout=GIT_METADATA_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("source commit lookup timed out") from exc
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError("source commit lookup failed") from exc
    candidate = completed.stdout.strip()
    if not _FULL_OBJECT_ID_PATTERN.fullmatch(candidate):
        raise RuntimeError(invalid_identity_message)
    return candidate
