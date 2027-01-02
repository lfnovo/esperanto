"""Skip expensive CI steps only for a known documentation-only PR."""

import json
import os
import subprocess
from pathlib import Path, PurePosixPath


def is_documentation(path: str) -> bool:
    file = PurePosixPath(path)
    if file.name in {"AGENTS.md", "CLAUDE.md"}:
        return True
    if path == ".maintainer/profile.toml":
        return True
    return file.suffix == ".md" and (
        len(file.parts) == 1 or file.parts[0] in {"docs", "decisions", ".maintainer", "changelog.d"}
    )


def docs_only(event: str, payload: dict) -> bool:
    if event != "pull_request":
        return False
    try:
        pr = payload["pull_request"]
        base, head = pr["base"]["sha"], pr["head"]["sha"]
        # A rename becomes a deletion and an addition, so both paths count.
        diff = subprocess.check_output(
            [
                "git",
                "diff",
                "--no-renames",
                "--name-only",
                "-z",
                f"{base}...{head}",
                "--",
            ]
        )
    except (KeyError, OSError, subprocess.CalledProcessError):
        return False
    paths = diff.split(b"\0")[:-1]
    return bool(paths) and all(is_documentation(os.fsdecode(path)) for path in paths)


if __name__ == "__main__":
    payload = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    skip = docs_only(os.environ["GITHUB_EVENT_NAME"], payload)
    print(f"docs_only={str(skip).lower()}")
