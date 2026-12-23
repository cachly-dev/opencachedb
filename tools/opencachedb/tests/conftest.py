from __future__ import annotations

import pytest

from opencachedb.scope import ScopePool, TenantScope


@pytest.fixture(params=[0, 1_000_000], ids=["files", "cached"])
def mode(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> int:
    """Runs a test twice: reading the files, and with the rows held in memory."""
    for cls in (TenantScope, ScopePool):
        monkeypatch.setitem(cls.__init__.__kwdefaults__, "cache_rows", request.param)
    return request.param
