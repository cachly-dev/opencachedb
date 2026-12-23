# Tenant isolation

`TenantScope` gives one tenant read access to its own data and nothing else. It is the equivalent of Postgres
row-level security for openCacheDB, but enforced by files instead of rows.

```python
from opencachedb.scope import TenantScope

with TenantScope("/data", tenant_id) as scope:
    scope.query("SELECT count(*) FROM usage_events WHERE query_hash = ?", [value])
```

**`tenant_id` must come from the authenticated session.** The scope cannot know who is asking, just as Postgres
trusts whoever sets the RLS variable.

## Layers

| Layer | Stops |
|---|---|
| The tenant id is one safe path component, 1 to 128 characters from `A-Z a-z 0-9 - _ .`, no leading dot | empty ids, `..`, slashes, wildcards, quotes |
| Python lists the files, not SQL. Symbolic links are refused | links into another tenant's folder |
| Every file is checked for rows of another tenant, by footer statistics or by reading it | misplaced or mixed files |
| New rows come from the shared write-ahead log. Python picks the tenant's frames by their header, then checks size, checksum and the tenant name inside the frame. SQL sees only a table in memory | reading the log, frames filed under the wrong name |
| DuckDB may open only the listed files, and its configuration is locked | `read_parquet`, `glob`, `read_text`, `ATTACH`, `COPY`, path traversal |
| One statement per call, and every node of the parsed query must be one that reads (`guard.py`) | `SET`, stacked statements, `COPY` or `INSERT` hidden in a `WITH` clause (possible since DuckDB 2.0), SQL built from strings |
| Each query runs in a read-only transaction | changes to the tables in memory |
| Limits per query (`Limits`) and memory per scope | queries that run for ever or return more than the process can hold |
| The views filter on `tenant_id` | what the file check would miss |

There is no setting to turn a layer off. Limits can be changed, defaults: 30 seconds, 1,000,000 rows, 256 MiB of result,
65,536 characters of SQL, `memory_limit` 1 GB. A query beyond them raises `LimitExceeded`.

`cache_rows=N` copies the usage events of a tenant with at most N rows into a table in memory. The copy lives in the
DuckDB of this one scope, is made after the file check and through the same filter, and is never shared.

## Point access

`opencachedb.store.Store` reads and changes single records without SQL, so DuckDB's lock does not protect it. Its rules:

- Every call takes the tenant id and the record id. The index hashes and compares both. No call searches by record id alone.
- The tenant id follows the same rule as above. The record id may be any text, because it never becomes part of a path.
- Opening the store reads all files and stops at a row of another tenant or a symbolic link. The tenant's folder is checked
  again before each write and each cleanup, so a link planted later is not followed either.
- `put` and `delete` can only name rows of the tenant that was passed.

`tests/test_store.py` tries 15 crafted record ids and 15 crafted tenant ids against reading, changing and deleting, and
checks after each one that B's rows are unchanged. It also passes 5 values that are not text as the tenant id and runs 7 SQL
attacks on `records`.

## Proof

`tests/test_tenant_isolation.py` hides a canary in tenant B's data, in its files and in the shared log, and runs a list of attacks as tenant A. Each
attack runs with and without `cache_rows`, and each time three times: through the scope, through the scope without the SELECT rule, and against an unprotected DuckDB.
The last run must find the canary. Otherwise the attack is broken and proves nothing.

`tests/test_redteam.py` holds the attacks that got through until December 2026. The audit is in
`docs/internal/opencachedb-security-audit-2026-12.md`.

```bash
cd tools/opencachedb && pip install duckdb pyarrow pytest hypothesis && python -m pytest tests
```

The attacks on point access need the Rust module, otherwise they are skipped:

```bash
pip install ./cortex-rs/crates/opencachedb-py && cd tools/opencachedb && python -m pytest tests/test_store.py
```

## Not covered

- **Python code in the same process.** Whoever can run Python there can open the files directly.
- **Whoever can write to the data folder.** Files are checked when the scope opens, not again on each read.
- **Memory of the point index.** One budget for all tenants; one of them can use it up.
- **Load beyond the limits.** DuckDB can be interrupted while it runs a query, not while it plans one, so a query built
  to be hard to plan can take longer than `seconds`. One huge value can take several times `memory_limit`, because Python
  holds a copy. A `ScopePool` may use `memory_limit` once per open scope. For a hard bound, run the process in a container
  with its own memory and CPU limit.
- **Timing.** Whether other tenants cause load can be guessed from response times.
- **Encryption.** Files are plain Parquet, and the log is plain Arrow.
- **Other readers.** `opencachedb-query` reads one snapshot folder and does not use a scope.

## Staying current

A scope can stay open. Each query sees every batch confirmed before it started: new rows come from the log, and when the
engine merges files, the scope moves to the new ones. `ScopePool` keeps scopes for many tenants and does this in the
background. `records` and snapshot tables such as `lessons` are read when the scope opens or rebuilds. Tables without data have no
view, so a query on them fails.

## Deleting a tenant

Use `Ingestor::erase`. Removing the folder is not enough: rows may still be in `.wal/`, which all tenants share. An open
scope notices the deletion with its next query and drops its rows in memory then; a `ScopePool` does so in the background.
A deletion interrupted by a crash is finished when the engine starts again. It does not reach backups.

**`erase` covers `usage_events` only.** `Store` has no call that deletes a whole tenant from `records` yet: delete each record,
then call `compact`.
