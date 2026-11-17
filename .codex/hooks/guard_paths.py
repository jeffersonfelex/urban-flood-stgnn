"""PreToolUse hook: refuse Write/Edit on raw data, the lock file and secrets.

Raw datasets must stay byte-identical to their source (checksums are recorded at acquisition).
Only Write/Edit are covered; shell commands that write there are not intercepted.
Exit code 2 blocks the call and sends stderr back to Claude.
"""

import json
import os
import sys
from pathlib import Path

PROTECTED = ("data/raw/", "uv.lock", ".env")
ALLOWED = (".env.example",)


def main() -> int:
    payload = json.load(sys.stdin)
    raw = (payload.get("tool_input") or {}).get("file_path")
    if not raw:
        return 0
    root = Path(os.environ.get("CLAUDE_PROJECT_DIR", ".")).resolve()
    try:
        relative = Path(raw).resolve().relative_to(root).as_posix()
    except ValueError:
        return 0  # outside the project
    if relative.endswith(ALLOWED):
        return 0
    if any(relative == p.rstrip("/") or relative.startswith(p) for p in PROTECTED):
        print(
            f"Blocked: {relative} is protected (raw data, lock file or secrets). "
            "Write derived data to data/processed/ and ask the user before touching it.",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
