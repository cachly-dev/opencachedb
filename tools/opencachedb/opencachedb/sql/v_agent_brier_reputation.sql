-- How well do a writer's stated probabilities match what happened, per model family and error class?
-- brier: 0 = perfect, 0.25 = coin toss, 1 = always confidently wrong; computed from the exported votes
-- and the latest proof or refutation. ledger_brier and reputation_weight come from cortex-epistemic itself.
CREATE VIEW v_agent_brier_reputation AS
WITH votes AS (
    SELECT *,
           CASE WHEN NOT coalesce(isfinite(vote_confidence), false) THEN 0.5
                WHEN vote_pro THEN least(greatest(vote_confidence, 0), 1)
                ELSE 1 - least(greatest(vote_confidence, 0), 1) END AS forecast,
           -- On equal times the refutation wins, as in the ledger.
           CASE WHEN last_proof IS NOT NULL OR last_refute IS NOT NULL
                THEN coalesce(last_proof > last_refute, last_refute IS NULL)::INT END AS outcome
    FROM claims_and_reputation
    WHERE voter_principal IS NOT NULL
)
SELECT tenant_id, voter_principal AS agent_principal, voter_family AS model_family, domain,
       count(outcome) AS decided_votes,
       count(*) FILTER (outcome IS NULL) AS open_votes,
       -- A vote that is not independent can hurt but never help.
       avg(greatest(pow(forecast - outcome, 2), CASE WHEN vote_independent THEN 0 ELSE 0.25 END))
           FILTER (outcome IS NOT NULL) AS brier,
       any_value(voter_brier) AS ledger_brier,
       any_value(voter_weight) AS reputation_weight,
       avg(forecast) FILTER (outcome IS NOT NULL) AS mean_forecast,
       avg(outcome) AS success_rate,
       avg(forecast) FILTER (outcome IS NOT NULL) - avg(outcome) AS overconfidence,
       bool_or(voter_established) AS established
FROM votes
GROUP BY ALL
ORDER BY tenant_id, reputation_weight DESC, agent_principal, model_family, domain;
