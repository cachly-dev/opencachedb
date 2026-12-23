-- When did a cache miss most? One row per cache and interval between two counter readings, worst first.
-- Counters run since process start; if one falls, the process restarted and the new value counts from zero.
CREATE VIEW v_cache_miss_windows AS
WITH steps AS (
    SELECT *,
           lag(observed_at_ms) OVER w AS prev_ms,
           hits < lag(hits) OVER w OR misses < lag(misses) OVER w OR evictions < lag(evictions) OVER w
               OR invalidations < lag(invalidations) OVER w AS restarted,
           lag(hits) OVER w AS prev_hits, lag(misses) OVER w AS prev_misses,
           lag(evictions) OVER w AS prev_evictions, lag(invalidations) OVER w AS prev_invalidations
    FROM cache_telemetry
    WINDOW w AS (PARTITION BY tenant_id, cache ORDER BY observed_at_ms)
), deltas AS (
    SELECT tenant_id, cache, utc_ms(prev_ms) AS window_start, utc_ms(observed_at_ms) AS window_end, restarted,
           (hits - CASE WHEN restarted THEN 0 ELSE prev_hits END)::BIGINT AS hits,
           (misses - CASE WHEN restarted THEN 0 ELSE prev_misses END)::BIGINT AS misses,
           (evictions - CASE WHEN restarted THEN 0 ELSE prev_evictions END)::BIGINT AS evictions,
           (invalidations - CASE WHEN restarted THEN 0 ELSE prev_invalidations END)::BIGINT AS invalidations
    FROM steps
    WHERE prev_ms IS NOT NULL  -- One reading alone has no interval.
)
SELECT tenant_id, rank() OVER (PARTITION BY tenant_id ORDER BY misses DESC) AS miss_rank,
       cache, window_start, window_end, hits, misses, hits / nullif(hits + misses, 0) AS hit_rate,
       evictions, invalidations, restarted
FROM deltas
ORDER BY tenant_id, miss_rank, cache, window_start;
