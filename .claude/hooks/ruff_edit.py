"""PostToolUse hook: format and lint Python files in src/ and tests/ after Write/Edit.

Mirrors the documented checks (`ruff check src tests`, `ruff format`). Formatting is applied in
place; remaining lint errors are returned to Claude (exit code 2) so it fixes them.
"""

import json
import os
import subprocess
import sys
from pathlib import Path


def main() -> int:
    payload = json.load(sys.stdin)
    raw = (payload.get("tool_input") or {}).get("file_path")
    if not raw or not raw.endswith(".py"):
        return 0
    root = Path(os.environ.get("CLAUDE_PROJECT_DIR", ".")).resolve()
    try:
        relative = Path(raw).resolve().relative_to(root).as_posix()
    except ValueError:
        return 0
    if not relative.startswith(("src/", "tests/")):
        return 0
    run = lambda *args: subprocess.run(  # noqa: E731
        ["uv", "run", "--no-sync", "ruff", *args, relative],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=60,
    )
    run("format")
    check = run("check", "--output-format", "concise")
    if check.returncode:
        print(check.stdout + check.stderr, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
