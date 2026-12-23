"""Point reads, upserts and deletes by (tenant_id, record_id), plus SQL over the same rows.

`get`, `put`, `delete` and friends come from the Rust module `opencachedb_native` and never touch SQL. Install it
with `pip install ./cortex-rs/crates/opencachedb-py`.
"""

from __future__ import annotations

import os
import threading
from collections import defaultdict
from typing import Any

import opencachedb_native

from opencachedb.scope import IsolationError, TenantScope, check_tenant

StoreError = opencachedb_native.StoreError


class Store(opencachedb_native.Store):
    """One data folder, open in one process at a time. Safe to use from several threads.

    Take `tenant_id` from the authenticated session, never from the request.
    """

    def __new__(cls, root: str | os.PathLike[str], *, max_index_mib: int = 1024) -> Store:
        self = super().__new__(cls, root, max_index_mib=max_index_mib)
        self.root = root
        self._files = defaultdict(threading.Lock)  # By tenant: nobody lists files that are being replaced.
        return self

    def scope(self, tenant_id: str, **options: Any) -> TenantScope:
        """SQL over one tenant, with every change confirmed before this call.

        Later changes to `records` are not in it. Open a new one to see them.
        """
        check_tenant(tenant_id)
        self.flush()
        with self._files[tenant_id]:
            return TenantScope(self.root, tenant_id, **options)

    def compact(self, tenant_id: str) -> None:
        """Rewrite one tenant as one file without old versions and tombstones."""
        if tenant_id not in self._files:
            try:
                check_tenant(tenant_id)  # Before it gets a lock of its own.
            except IsolationError as e:
                raise ValueError(str(e)) from e
        with self._files[tenant_id]:
            super().compact(tenant_id)

    def __enter__(self) -> Store:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
