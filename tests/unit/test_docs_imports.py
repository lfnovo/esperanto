"""Import every esperanto name that the README and docs examples import."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
FENCE = re.compile(r"^```.*?^```", re.MULTILINE | re.DOTALL)
IMPORT = re.compile(
    r"^(?:from esperanto\S* import (?:\([^)]*\)|.*)|import esperanto.*)", re.MULTILINE
)


def docs_imports():
    for path in [ROOT / "README.md", *sorted((ROOT / "docs").rglob("*.md"))]:
        # Drop indentation and quote markers so nested code blocks match too
        text = re.sub(
            r"^[ >]+", "", path.read_text(encoding="utf-8"), flags=re.MULTILINE
        )
        for block in FENCE.finditer(text):
            for match in IMPORT.finditer(text, *block.span()):
                line = text.count("\n", 0, match.start()) + 1
                name = path.relative_to(ROOT).as_posix()
                yield pytest.param(match.group(), id=f"{name}:{line}")


@pytest.mark.parametrize("statement", list(docs_imports()))
def test_docs_import(statement):
    try:
        exec(statement, {})
    except ModuleNotFoundError as exc:
        if exc.name.startswith("esperanto"):
            raise
        pytest.skip(f"needs {exc.name}")
