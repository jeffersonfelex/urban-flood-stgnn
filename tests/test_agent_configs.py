"""The Claude and Codex agent definitions must stay in step, and the path guard must hold."""

import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
AGENTS = sorted((ROOT / ".claude/agents").glob("*.md"))
READ_ONLY = {path.stem for path in AGENTS} - {"pipeline-implementer"}


def _agent(path):
    _, header, body = path.read_text(encoding="utf-8").split("---\n", 2)
    return dict(line.split(": ", 1) for line in header.splitlines()), body


@pytest.mark.parametrize("path", AGENTS, ids=lambda path: path.stem)
def test_codex_copy_matches_claude_agent(path):
    fields, body = _agent(path)
    codex = tomllib.loads((ROOT / f".codex/agents/{path.stem}.toml").read_text(encoding="utf-8"))
    assert fields["name"] == codex["name"] == path.stem
    assert fields["description"] == codex["description"]
    assert body.split() == codex["developer_instructions"].split()


def test_only_the_implementer_can_edit():
    for path in AGENTS:
        fields, _ = _agent(path)
        tools = set(fields["tools"].split(", "))
        assert bool(tools & {"Write", "Edit"}) == (path.stem not in READ_ONLY)
    assert _agent(ROOT / ".claude/agents/pipeline-implementer.md")[0]["isolation"] == "worktree"


def test_skill_copies_match():
    skills = sorted((ROOT / ".claude/skills").glob("*/SKILL.md"))
    assert skills
    for path in skills:
        copy = ROOT / ".agents/skills" / path.parent.name / "SKILL.md"
        assert path.read_text(encoding="utf-8") == copy.read_text(encoding="utf-8")


@pytest.mark.parametrize("client", [".claude", ".codex"])
@pytest.mark.parametrize(
    ("target", "code"),
    [
        ("data/raw/a.csv", 2),
        ("uv.lock", 2),
        (".env", 2),
        (".env.example", 0),
        ("src/a.py", 0),
        ("results/runs/old/metrics.json", 2),
        ("results/runs/new/report.md", 0),
        (".claude/worktrees/x/uv.lock", 2),
        (".claude/worktrees/x/src/a.py", 0),
    ],
)
def test_guard_paths(tmp_path, client, target, code):
    saved = tmp_path / "results/runs/old/metrics.json"
    saved.parent.mkdir(parents=True)
    saved.write_text("{}")
    result = subprocess.run(
        [sys.executable, str(ROOT / client / "hooks/guard_paths.py")],
        input=json.dumps({"tool_input": {"file_path": str(tmp_path / target)}}),
        env={**os.environ, "CLAUDE_PROJECT_DIR": str(tmp_path)},
        capture_output=True,
        text=True,
    )
    assert result.returncode == code, result.stderr
