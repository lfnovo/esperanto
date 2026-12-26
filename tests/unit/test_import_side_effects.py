"""Importing Esperanto must not load heavy ML libraries or configure logging."""

import importlib.util
import json
import subprocess
import sys

import pytest

PROBE = """
import json, logging, sys
import esperanto
logger = logging.getLogger("esperanto")
print(json.dumps({
    "modules": sorted(m for m in ("torch", "transformers", "sentence_transformers") if m in sys.modules),
    "handlers": [type(h).__name__ for h in logger.handlers],
    "level": logger.level,
}))
"""


def _import_esperanto():
    out = subprocess.run(
        [sys.executable, "-c", PROBE], capture_output=True, text=True, check=True
    )
    return json.loads(out.stdout.strip().splitlines()[-1])


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is None, reason="torch is not installed"
)
def test_import_does_not_load_torch():
    assert _import_esperanto()["modules"] == []


def test_import_leaves_logging_to_the_application():
    result = _import_esperanto()
    assert result["handlers"] == ["NullHandler"]
    assert result["level"] == 0


def test_transformers_reranker_still_importable_from_package():
    pytest.importorskip("torch")
    from esperanto.providers.reranker import TransformersRerankerModel
    from esperanto.providers.reranker.transformers import (
        TransformersRerankerModel as Direct,
    )

    assert TransformersRerankerModel is Direct
