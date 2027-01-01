"""Skip database integration tests when the local pgvector database is down."""

from __future__ import annotations

import socket
from urllib.parse import urlparse

import pytest

from server.config import settings


def _database_reachable() -> bool:
    parsed = urlparse(settings.database_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 5432
    try:
        with socket.create_connection((host, port), timeout=0.5):
            return True
    except OSError:
        return False


@pytest.fixture(autouse=True)
def _skip_without_database(request):
    if "db" in request.keywords and not _database_reachable():
        pytest.skip("local Postgres + pgvector is not running")
