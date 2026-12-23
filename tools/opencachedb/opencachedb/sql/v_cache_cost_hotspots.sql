-- Most expensive queries, how often each one misses the cache, and how slow it is.
-- Percentiles are real observed values (quantile_disc), not interpolated ones.
CREATE VIEW v_cache_cost_hotspots AS
WITH q AS (
    SELECT tenant_id, query_hash,
           count(*) AS requests,
           count(*) FILTER (NOT hit) AS misses,
           count(*) FILTER (hit) / nullif(count(hit), 0) AS hit_rate,
           coalesce(sum(cost_tokens), 0)::BIGINT AS cost_tokens,
           coalesce(sum(cost_tokens) FILTER (NOT hit), 0)::BIGINT AS miss_cost_tokens,
           quantile_disc(latency_us, 0.50) / 1000 AS p50_ms,
           quantile_disc(latency_us, 0.95) / 1000 AS p95_ms,
           quantile_disc(latency_us, 0.99) / 1000 AS p99_ms,
           utc_ms(max(ts_ms)) AS last_seen_at
    FROM usage_events
    WHERE event = 'query'
    GROUP BY ALL
)
SELECT tenant_id,
       rank() OVER (PARTITION BY tenant_id ORDER BY cost_tokens DESC, misses DESC) AS cost_rank,
       query_hash, requests, misses, hit_rate, cost_tokens, miss_cost_tokens,
       cost_tokens / nullif(sum(cost_tokens) OVER (PARTITION BY tenant_id), 0) AS cost_share,
       p50_ms, p95_ms, p99_ms, last_seen_at
FROM q
ORDER BY tenant_id, cost_rank, query_hash;
