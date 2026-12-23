-- Tables as cortex-rs/crates/opencachedb-export writes them, one per Parquet file. A file that is not in
-- the snapshot leaves its table empty.
CREATE TABLE snapshot (tenant_id VARCHAR, as_of TIMESTAMP, lesson_time_unit VARCHAR);

CREATE TABLE lessons (
    tenant_id VARCHAR, row_id UBIGINT, key VARCHAR, valid_from BIGINT, valid_until BIGINT, recorded_at BIGINT,
    superseded_by UBIGINT);

CREATE TABLE temporal_edges (
    tenant_id VARCHAR, src_id UINTEGER, src VARCHAR, dst_id UINTEGER, dst VARCHAR, scope VARCHAR,
    predicate VARCHAR, relation_id USMALLINT, valid_from BIGINT, valid_until BIGINT, role VARCHAR,
    contested BOOLEAN, enabled BOOLEAN);

CREATE TABLE claims_and_reputation (
    tenant_id VARCHAR, claim_id BLOB, domain VARCHAR, last_proof BIGINT, last_refute BIGINT,
    voter_principal UINTEGER, voter_family USMALLINT, vote_pro BOOLEAN, vote_confidence DOUBLE,
    vote_independent BOOLEAN, voter_brier DOUBLE, voter_weight DOUBLE, voter_established BOOLEAN);

CREATE TABLE cache_telemetry (
    tenant_id VARCHAR, observed_at_ms UBIGINT, cache VARCHAR, hits UBIGINT, misses UBIGINT,
    evictions UBIGINT, invalidations UBIGINT);

-- cortex-rsd writes one 'query' row per request with CORTEX_OCDB_EVENTS=1: time, hash, hit and latency. It has no
-- per-lesson events and no token counts, so the ROI and cost views stay empty until another source adds them.
-- event is 'query', 'recall' or 'credit'.
CREATE TABLE usage_events (
    tenant_id VARCHAR, ts_ms BIGINT, event VARCHAR, query_hash VARCHAR, hit BOOLEAN, latency_us UBIGINT,
    cost_tokens UBIGINT, lesson_row_id UBIGINT, injected_tokens UBIGINT, prevented_tokens UBIGINT,
    prevented_error BOOLEAN);

-- Integers to UTC time. Outside the years 1 to 9999 the result is NULL, which means open or unknown.
CREATE MACRO utc_ms(x) AS CASE WHEN x BETWEEN -62135596800000 AND 253402300799999 THEN epoch_ms(x::BIGINT) END;
CREATE MACRO utc_s(x) AS CASE WHEN x BETWEEN -62135596800 AND 253402300799 THEN epoch_ms(x::BIGINT * 1000) END;
