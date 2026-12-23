-- One row per day up to the snapshot: open conflicts (Edge20) and expired facts at the end of that day.
-- Conflict: contradicting claims valid together, none outranked by role (user, system, assistant, unknown).
-- Expired: the validity ended and no newer version replaced the lesson.
CREATE VIEW v_stale_and_conflict_audit AS
WITH contested AS (
    SELECT tenant_id, src_id, src, dst_id, relation_id, scope, lower(trim(predicate)) AS predicate,
           coalesce(utc_s(valid_from), '-infinity'::TIMESTAMP) AS valid_from,
           coalesce(utc_s(valid_until), 'infinity'::TIMESTAMP) AS valid_until,
           CASE lower(role) WHEN 'user' THEN 3 WHEN 'system' THEN 2 WHEN 'assistant' THEN 1 ELSE 0 END AS rank,
           -- Several predicates share a relation only for attitudes such as likes / dislikes.
           min(lower(trim(predicate))) OVER r <> max(lower(trim(predicate))) OVER r AS is_stance
    FROM temporal_edges
    WHERE contested AND enabled
    WINDOW r AS (PARTITION BY tenant_id, src_id, relation_id)
), claims AS (
    -- Same grouping as temporal-dag: attitudes contradict per target, all else by a different target.
    SELECT tenant_id, src_id, relation_id, CASE WHEN is_stance THEN dst_id END AS target, valid_from, valid_until, rank,
           CASE WHEN NOT is_stance THEN dst_id::VARCHAR
                WHEN predicate IN ('likes', 'prefers') THEN '+'
                WHEN predicate IN ('dislikes', 'deprefers') THEN '-'
                ELSE predicate END AS content,
           scope || ': ' || src || ' / ' || CASE WHEN is_stance THEN 'attitude' ELSE predicate END AS subject
    FROM contested
), expired AS (
    SELECT l.tenant_id, l.key, t.at AS expired_at
    FROM lessons l
    JOIN snapshot s USING (tenant_id),
    LATERAL (SELECT CASE s.lesson_time_unit WHEN 'ms' THEN utc_ms(l.valid_until) ELSE utc_s(l.valid_until) END AS at) t
    WHERE t.at IS NOT NULL AND l.superseded_by IS NULL
), marks AS (
    SELECT tenant_id, valid_from AS at FROM claims WHERE isfinite(valid_from)
    UNION ALL SELECT tenant_id, expired_at FROM expired
), days AS (
    -- One day extra at the start, so that the first visible day can tell new from old.
    SELECT s.tenant_id, s.as_of,
           unnest(generate_series(least(coalesce(min(m.at), s.as_of), s.as_of)::DATE - INTERVAL 1 DAY,
                                  s.as_of::DATE::TIMESTAMP, INTERVAL 1 DAY)) AS day_start
    FROM snapshot s
    LEFT JOIN marks m USING (tenant_id)
    GROUP BY s.tenant_id, s.as_of
), ends AS (
    -- The last day ends at the snapshot, not at midnight: nothing later is known.
    SELECT tenant_id, day_start, least(day_start + INTERVAL 1 DAY - INTERVAL 1 MICROSECOND, as_of) AS day_end,
           day_start = min(day_start) OVER (PARTITION BY tenant_id) AS is_extra
    FROM days
), held AS (
    SELECT e.tenant_id, e.day_start, c.src_id, c.relation_id, c.target, c.subject, c.content, c.rank,
           max(c.rank) OVER (PARTITION BY e.tenant_id, e.day_start, c.src_id, c.relation_id, c.target) AS top_rank
    FROM ends e
    JOIN claims c ON c.tenant_id = e.tenant_id AND c.valid_from <= e.day_end AND c.valid_until > e.day_end
), open_groups AS (
    SELECT tenant_id, day_start, src_id, relation_id, target, min(subject) AS subject
    FROM held
    WHERE rank = top_rank
    GROUP BY ALL
    HAVING count(DISTINCT content) > 1
), c AS (
    SELECT tenant_id, day_start, count(*) AS open_conflicts, count(*) FILTER (is_new) AS new_conflicts,
           list(DISTINCT subject ORDER BY subject) AS conflict_subjects
    FROM (SELECT *, coalesce(lag(day_start) OVER (PARTITION BY tenant_id, src_id, relation_id, target ORDER BY day_start)
                             <> day_start - INTERVAL 1 DAY, true) AS is_new
          FROM open_groups)
    GROUP BY ALL
), x AS (
    SELECT e.tenant_id, e.day_start, count(*) AS expired_facts,
           count(*) FILTER (x.expired_at >= e.day_start) AS newly_expired,
           list(x.key ORDER BY x.key) FILTER (x.expired_at >= e.day_start) AS newly_expired_keys
    FROM ends e
    JOIN expired x ON x.tenant_id = e.tenant_id AND x.expired_at <= e.day_end
    GROUP BY ALL
)
SELECT e.tenant_id, e.day_start::DATE AS day,
       coalesce(open_conflicts, 0) AS open_conflicts, coalesce(new_conflicts, 0) AS new_conflicts,
       coalesce(expired_facts, 0) AS expired_facts, coalesce(newly_expired, 0) AS newly_expired,
       coalesce(conflict_subjects, []) AS conflict_subjects, coalesce(newly_expired_keys, []) AS newly_expired_keys
FROM ends e
LEFT JOIN c USING (tenant_id, day_start)
LEFT JOIN x USING (tenant_id, day_start)
WHERE NOT e.is_extra
ORDER BY e.tenant_id, day DESC;
