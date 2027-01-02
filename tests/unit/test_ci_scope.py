"""Exercise the PR classifier against real Git history, including renames."""

import subprocess
from pathlib import Path

import pytest

from scripts.ci_scope import docs_only, is_documentation


@pytest.mark.parametrize(
    "path",
    [
        "README.md",
        "docs/guide.md",
        "src/esperanto/AGENTS.md",
        "CLAUDE.md",
        ".maintainer/profile.toml",
        ".maintainer/release/runbook.md",
        "changelog.d/+fix-vertex-quota.fixed.md",
        "changelog.d/_template.md",
        "changelog.d/README.md",
    ],
)
def test_documentation(path):
    assert is_documentation(path)


@pytest.mark.parametrize(
    "path",
    [
        "src/esperanto/factory.py",
        "tests/fixtures/example.md",
        "uv.lock",
        "pyproject.toml",
        ".github/workflows/test.yml",
        ".pre-commit-config.yaml",
        "Makefile",
        "docs/example.py",
        "unknown/file.md",
        "changelog.d/notes.txt",
        ".github/workflows/changelog.yml",
        "scripts/changelog_check.py",
    ],
)
def test_full_checks(path):
    assert not is_documentation(path)


def test_full_pr_diff(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def git(*args):
        return subprocess.check_output(["git", *args], text=True).strip()

    def commit():
        git("add", "--", "docs")
        git(
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "-qm",
            "fixture",
        )
        return git("rev-parse", "HEAD")

    git("init", "-q")
    Path("docs").mkdir()
    Path("docs/old.md").write_text("old")
    Path("sample.py").write_text("pass")
    git("add", "--", "sample.py")
    base = commit()
    pr = {"base": {"sha": base}, "head": {"sha": base}}
    payload = {"pull_request": pr}
    assert not docs_only("pull_request", payload)

    Path("docs/old.md").unlink()
    Path("docs/new\nname.md").write_text("new")
    pr["head"]["sha"] = commit()
    assert docs_only("pull_request", payload)
    for event in ("push", "workflow_dispatch", "workflow_call"):
        assert not docs_only(event, payload)

    git("mv", "sample.py", "docs/sample.md")
    pr["head"]["sha"] = commit()
    assert not docs_only("pull_request", payload)
    Path("docs/guide.md").write_text("more docs")
    pr["head"]["sha"] = commit()
    assert not docs_only("pull_request", payload)
    pr["base"]["sha"] = "0" * 40
    assert not docs_only("pull_request", payload)
