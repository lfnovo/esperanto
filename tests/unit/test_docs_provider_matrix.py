"""Keep the provider matrices in the docs in line with the factory registry."""

import ast
import re
from pathlib import Path

import pytest

from esperanto import AIFactory
from esperanto.providers.llm import profiles

ROOT = Path(__file__).parents[2]

# Column header (without " Support") to model type. JSON mode is not in the registry.
COLUMNS = {
    "LLM": "language",
    "Embedding": "embedding",
    "Reranking": "reranker",
    "Speech-to-Text": "speech_to_text",
    "Text-to-Speech": "text_to_speech",
}

# README labels that are not just the provider name in another case.
README_LABELS = {
    "Google (GenAI)": "google",
    "Vertex AI": "vertex",
    "Azure OpenAI": "azure",
    "Z.ai": "zai",
    "PayPerQ (PPQ)": "ppq",
    "Eden AI": "edenai",
}


@pytest.fixture
def available(monkeypatch):
    monkeypatch.setattr(profiles, "_USER_PROFILES", {})
    return AIFactory.get_available_providers()


def read(path):
    return (ROOT / path).read_text(encoding="utf-8")


def matrix_rows(path):
    section = read(path).split("## Provider Support Matrix\n")[1].split("\n## ")[0]
    rows = [line for line in section.splitlines() if line.startswith("|")]
    header, _, *body = [
        [cell.strip() for cell in row.strip("|").split("|")] for row in rows
    ]
    assert [h.removesuffix(" Support") for h in header[1:6]] == list(COLUMNS)
    for label, *cells in body:
        link = re.match(r"\[.+\]\(\./(.+)\.md\)", label)
        provider = link[1] if link else README_LABELS.get(label, label.lower())
        yield provider, *cells[: len(COLUMNS)]


@pytest.mark.parametrize("path", ["README.md", "docs/providers/README.md"])
def test_matrix_matches_registry(path, available):
    expected = [
        (
            provider,
            *("✅" if provider in available[t] else "❌" for t in COLUMNS.values()),
        )
        for provider in set().union(*available.values())
    ]
    assert sorted(matrix_rows(path)) == sorted(expected)


def test_readme_sample_output(available):
    sample = re.search(
        r"print\(providers\)\n# Output:\n((?:# .*\n)+)", read("README.md")
    )
    assert ast.literal_eval(re.sub(r"(?m)^# ", "", sample[1])) == available


def test_docs_index_links_every_provider(available):
    pages = set(re.findall(r"\]\(\./providers/(.+?)\.md\)", read("docs/README.md")))
    assert set().union(*available.values()) <= pages
    assert pages <= {page.stem for page in (ROOT / "docs/providers").glob("*.md")}


def test_env_example_lists_profile_api_keys():
    names = set(re.findall(r"(?m)^(?:# )?(\w+)=", read(".env.example")))
    assert {p.api_key_env for p in profiles.BUILTIN_PROFILES.values()} <= names
