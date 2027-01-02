"""Run the changelog gate against real Git history and the real towncrier."""

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.changelog_check import check, is_fragment, pull_request

ROOT = Path(__file__).resolve().parents[2]
CHANGELOG = "# Changelog\n\n## [Unreleased]\n\n<!-- towncrier release notes start -->\n\n## [1.0.0] - 2026-01-01\n"
FIX = "`thing()` no longer fails. (#1)\n"


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], text=True).strip()


def commit(message: str = "change") -> None:
    git("add", "-A")
    git(
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.invalid",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-qm",
        message,
    )


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A repository on a PR branch, with this repository's towncrier setup."""
    monkeypatch.chdir(tmp_path)
    pyproject = (ROOT / "pyproject.toml").read_text()
    config = re.search(r"^\[tool\.towncrier\].*?(?=^\[(?!\[tool\.towncrier)|\Z)", pyproject, re.M | re.S)
    assert config, "pyproject.toml has no [tool.towncrier] table"
    Path("pyproject.toml").write_text('[project]\nname = "demo"\nversion = "1.1.0"\n\n' + config.group(0))
    Path("changelog.d").mkdir()
    for name in ("_template.md", "README.md"):
        Path("changelog.d", name).write_text((ROOT / "changelog.d" / name).read_text())
    Path("CHANGELOG.md").write_text(CHANGELOG)
    Path("code.py").write_text("pass\n")
    git("init", "-q", "-b", "main")
    commit("base")
    git("checkout", "-qb", "pr")
    return tmp_path


def change_code() -> None:
    Path("code.py").write_text("x = 1\n")


def add_fragment(name: str = "+pr.fixed.md", text: str = FIX) -> None:
    Path("changelog.d", name).write_text(text)


def run() -> int:
    return check("main", set(), "someone")[0]


def test_code_without_fragment_fails(repo):
    change_code()
    commit()
    code, message = check("main", set(), "someone")
    assert code == 1
    assert "skip-changelog" in message


def test_code_with_fragment_passes(repo):
    change_code()
    add_fragment()
    commit()
    assert run() == 0


def test_invalid_type_fails(repo):
    change_code()
    add_fragment("+pr.documentation.md")
    commit()
    assert run() == 1


def test_hand_edited_changelog_fails(repo):
    change_code()
    Path("CHANGELOG.md").write_text(CHANGELOG.replace("## [1.0.0]", "### Fixed\n\n- x (#1)\n\n## [1.0.0]"))
    commit()
    code, message = check("main", set(), "someone")
    assert code == 1
    assert "create a fragment in changelog.d/" in message


def test_hand_edited_changelog_with_new_fragment_fails(repo):
    # towncrier check alone passes this PR: it skips itself when CHANGELOG.md changes.
    change_code()
    add_fragment()
    Path("CHANGELOG.md").write_text(CHANGELOG + "\nextra\n")
    commit()
    assert run() == 1


def test_deleting_readme_or_template_is_not_a_release(repo):
    Path("changelog.d/README.md").unlink()
    Path("CHANGELOG.md").write_text(CHANGELOG + "\nextra\n")
    commit()
    assert run() == 1


def test_release_build_passes(repo):
    add_fragment()
    commit("fragment")
    git("checkout", "-q", "main")
    git("merge", "-q", "--ff-only", "pr")
    git("checkout", "-qb", "release")
    subprocess.run(
        [sys.executable, "-m", "towncrier", "build", "--yes", "--version", "1.1.0"],
        check=True,
        capture_output=True,
    )
    commit("release")
    assert "- `thing()` no longer fails. (#1)" in Path("CHANGELOG.md").read_text()
    assert not Path("changelog.d/+pr.fixed.md").exists()
    assert run() == 0


def test_skip_label_passes(repo):
    Path("CHANGELOG.md").write_text(CHANGELOG + "\nextra\n")
    change_code()
    commit()
    assert check("main", {"bug", "skip-changelog"}, "someone")[0] == 0


def test_dependabot_passes(repo):
    change_code()
    commit()
    assert check("main", set(), "dependabot[bot]")[0] == 0
    assert check("main", set(), "dependabot")[0] == 1


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("changelog.d/+pr.fixed.md", True),
        ("changelog.d/123.added.md", True),
        ("changelog.d/README.md", False),
        ("changelog.d/_template.md", False),
        ("docs/changelog.d/+pr.fixed.md", False),
        ("CHANGELOG.md", False),
    ],
)
def test_is_fragment(path, expected):
    assert is_fragment(path) is expected


def test_pull_request_payload(tmp_path):
    assert pull_request(None) == (set(), "")
    assert pull_request("") == (set(), "")
    event = tmp_path / "event.json"
    event.write_text(json.dumps({"pull_request": {"labels": [{"name": "skip-changelog"}], "user": {"login": "dependabot[bot]"}}}))
    assert pull_request(str(event)) == ({"skip-changelog"}, "dependabot[bot]")
    event.write_text(json.dumps({"pull_request": {"labels": [], "user": None}}))
    assert pull_request(str(event)) == (set(), "")
    event.write_text(json.dumps({"push": {}}))
    assert pull_request(str(event)) == (set(), "")


def test_cli_reads_the_event(repo, tmp_path_factory):
    change_code()
    commit()
    event = tmp_path_factory.mktemp("event") / "event.json"
    event.write_text(json.dumps({"pull_request": {"labels": [{"name": "skip-changelog"}], "user": {"login": "x"}}}))
    script = str(ROOT / "scripts" / "changelog_check.py")
    env = {"PATH": "/usr/bin:/bin", "GITHUB_EVENT_PATH": str(event)}
    skipped = subprocess.run([sys.executable, script, "--base", "main"], env=env, capture_output=True, text=True)
    assert skipped.returncode == 0, skipped.stdout
    env.pop("GITHUB_EVENT_PATH")
    failed = subprocess.run([sys.executable, script, "--base", "main"], env=env, capture_output=True, text=True)
    assert failed.returncode == 1, failed.stdout
