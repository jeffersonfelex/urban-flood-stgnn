"""PreToolUse hook: refuse Write/Edit on raw data, the lock file, secrets and saved results.

Raw datasets must stay byte-identical to their source (checksums are recorded at acquisition).
Files already in results/runs/ are evidence: new ones may be created, none rewritten.
Agent worktrees under .claude/worktrees/<name>/ follow the same rules.
Only Write/Edit are covered; shell commands that write there are not intercepted.
Exit code 2 blocks the call and sends stderr back to Claude.
"""

import json
import os
import sys
from pathlib import Path

PROTECTED = ("data/raw/", "uv.lock", ".env")
ALLOWED = (".env.example",)
WORKTREES = (".claude", "worktrees")


def main() -> int:
    payload = json.load(sys.stdin)
    raw = (payload.get("tool_input") or {}).get("file_path")
    if not raw:
        return 0
    root = Path(os.environ.get("CLAUDE_PROJECT_DIR", ".")).resolve()
    try:
        path = Path(raw).resolve().relative_to(root)
    except ValueError:
        return 0  # outside the project
    if path.parts[:2] == WORKTREES:
        path = Path(*path.parts[3:])
    relative = path.as_posix()
    if relative.endswith(ALLOWED):
        return 0
    if any(relative == p.rstrip("/") or relative.startswith(p) for p in PROTECTED):
        print(
            f"Blocked: {relative} is protected (raw data, lock file or secrets). "
            "Write derived data to data/processed/ and ask the user before touching it.",
            file=sys.stderr,
        )
        return 2
    if relative.startswith("results/runs/") and Path(raw).exists():
        print(
            f"Blocked: {relative} is a saved result. Write to a new file or run directory.",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
