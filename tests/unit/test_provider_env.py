"""Check new providers against the isolation rules used by the mocked suite."""

import ast
import os
import socket
from pathlib import Path

import pytest
from pytest_socket import SocketConnectBlockedError

from tests.conftest import is_provider_env


def provider_env_names():
    for path in (Path(__file__).parents[2] / "src").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if (
                isinstance(node, ast.Call)
                and node.args
                and ast.unparse(node.func)
                in (
                    "os.getenv",
                    "os.environ.get",
                )
            ):
                key = node.args[0]
            elif isinstance(node, ast.keyword) and node.arg in (
                "api_key_env",
                "base_url_env",
            ):
                key = node.value
            elif (
                isinstance(node, ast.Subscript)
                and isinstance(node.ctx, ast.Load)
                and ast.unparse(node.value) == "os.environ"
            ):
                key = node.slice
            elif isinstance(node, ast.Constant) and str(node.value).startswith(
                "ESPERANTO_"
            ):
                key = node
            else:
                continue
            if (
                isinstance(key, ast.Constant)
                and isinstance(key.value, str)
                and key.value.isidentifier()
            ):
                yield key.value


def test_provider_environment_is_isolated():
    names = set(provider_env_names())
    assert "OPENAI_API_KEY" in names
    assert not {name for name in names if not is_provider_env(name)}
    assert not names.intersection(os.environ)


@pytest.mark.filterwarnings("ignore:A test tried to use socket.socket.connect:UserWarning")
def test_socket_guard_restricts_connections_to_allowed_host():
    with socket.socket() as client, pytest.raises(SocketConnectBlockedError):
        client.connect(("127.0.0.2", 80))


def test_default_google_credentials_are_disabled():
    auth = pytest.importorskip("google.auth")
    with pytest.raises(auth.exceptions.DefaultCredentialsError, match="disabled in tests"):
        auth.default()
