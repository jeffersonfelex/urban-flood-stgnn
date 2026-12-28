"""The tables of the paper come from the small files in paper/results."""

import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_tables_of_the_paper_are_the_ones_the_small_files_give(tmp_path):
    script = runpy.run_path(str(ROOT / "scripts" / "paper_results.py"))
    for name in ("matched_tables", "measured_tables", "alert_table"):
        script[name](tmp_path)
    made = sorted(p.name for p in tmp_path.iterdir())
    assert len(made) == 12
    for name in made:
        saved = (ROOT / "paper" / "tables" / name).read_text(encoding="utf-8")
        assert (tmp_path / name).read_text(encoding="utf-8") == saved, name
