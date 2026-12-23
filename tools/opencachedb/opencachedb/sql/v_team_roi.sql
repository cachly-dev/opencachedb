-- Which lessons prevent the most errors and save the most tokens? Net = prevented - injected.
-- Credits are reported by the agents themselves; they are not a controlled measurement.
CREATE VIEW v_team_roi AS
WITH per_lesson AS (
    SELECT t.tenant_id,
           -- All versions of a lesson count as one. Events without a known lesson stay visible.
           coalesce(l.key, '(unattributed)') AS lesson_key,
           count(*) FILTER (t.event = 'recall') AS recalls,
           count(*) FILTER (t.event = 'credit') AS credits,
           count(*) FILTER (coalesce(t.prevented_error, false)) AS errors_prevented,
           coalesce(sum(t.injected_tokens), 0)::BIGINT AS injected_tokens,
           coalesce(sum(t.prevented_tokens), 0)::BIGINT AS prevented_tokens,
           utc_ms(max(t.ts_ms)) AS last_used_at
    FROM usage_events t
    LEFT JOIN lessons l ON l.tenant_id = t.tenant_id AND l.row_id = t.lesson_row_id
    WHERE t.event IN ('recall', 'credit')
    GROUP BY ALL
)
SELECT tenant_id,
       rank() OVER (PARTITION BY tenant_id
                    ORDER BY errors_prevented DESC, prevented_tokens - injected_tokens DESC) AS roi_rank,
       lesson_key, recalls, credits, errors_prevented, injected_tokens, prevented_tokens,
       prevented_tokens - injected_tokens AS net_tokens,
       prevented_tokens / nullif(injected_tokens, 0) AS return_per_token,
       last_used_at
FROM per_lesson
ORDER BY tenant_id, roi_rank, lesson_key;
