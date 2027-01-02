"""Require a changelog fragment in changelog.d/ on every pull request.

usage: python scripts/changelog_check.py --base origin/main

Run it with towncrier installed, as CI does:
    uv run --locked --only-group changelog python scripts/changelog_check.py ...

In CI the labels and the author come from the pull_request event payload.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path, PurePosixPath

SKIP_LABEL = "skip-changelog"
EXEMPT_AUTHORS = {"dependabot[bot]"}
FRAGMENTS = "changelog.d"
NOT_FRAGMENTS = {"README.md", "_template.md"}
NEWS_FILE = "CHANGELOG.md"


def is_fragment(path: str) -> bool:
    file = PurePosixPath(path)
    return file.parent == PurePosixPath(FRAGMENTS) and file.name not in NOT_FRAGMENTS


def changed_files(base: str) -> list[tuple[str, str]]:
    """Return (status, path) for every file the branch changes since base."""
    out = subprocess.check_output(
        ["git", "diff", "--no-renames", "--name-status", "-z", f"{base}...HEAD", "--"]
    )
    fields = [os.fsdecode(f) for f in out.split(b"\0")[:-1]]
    return list(zip(fields[::2], fields[1::2]))


def check(base: str, labels: set[str], author: str) -> tuple[int, str]:
    if SKIP_LABEL in labels:
        return 0, f"Skipped: the PR has the {SKIP_LABEL} label."
    if author in EXEMPT_AUTHORS:
        return 0, f"Skipped: {author} PRs need no changelog fragment."
    changes = changed_files(base)
    edits_news = any(path == NEWS_FILE for _, path in changes)
    consumes = any(status == "D" and is_fragment(path) for status, path in changes)
    # towncrier check passes any PR that edits the news file, so catch a
    # hand-edited CHANGELOG.md here. Only the release build deletes fragments.
    if edits_news and not consumes:
        return 1, (
            f"{NEWS_FILE} changed, but no fragment was consumed. Only the release "
            f"PR edits it: create a fragment in {FRAGMENTS}/ instead "
            f"({FRAGMENTS}/README.md says how). To correct an old entry, ask a "
            f"maintainer for the {SKIP_LABEL} label."
        )
    result = subprocess.run(
        [sys.executable, "-m", "towncrier", "check", "--compare-with", base],
        capture_output=True,
        text=True,
    )
    output = (result.stdout + result.stderr).strip()
    if result.returncode != 0:
        output += (
            f"\n\nAdd a fragment in {FRAGMENTS}/ ({FRAGMENTS}/README.md says how), "
            f"or ask a maintainer for the {SKIP_LABEL} label if users will not "
            "notice this change."
        )
    return result.returncode, output


def pull_request(event_path: str | None) -> tuple[set[str], str]:
    if not event_path:
        return set(), ""
    pr = json.loads(Path(event_path).read_text()).get("pull_request") or {}
    labels = {label["name"] for label in pr.get("labels", [])}
    return labels, (pr.get("user") or {}).get("login", "")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", required=True, help="e.g. origin/main")
    args = parser.parse_args()
    labels, author = pull_request(os.environ.get("GITHUB_EVENT_PATH"))
    code, message = check(args.base, labels, author)
    print(message)
    sys.exit(code)
