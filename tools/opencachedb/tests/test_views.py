import datetime as dt

import pytest

from opencachedb import db
from opencachedb.demo import write_snapshot

T0 = dt.datetime(2026, 11, 1, tzinfo=dt.timezone.utc)


def day(n):
    return int((T0 + dt.timedelta(days=n)).timestamp())


@pytest.fixture
def query(tmp_path):
    def run(sql, created=10, as_of=None, unit="s", **tables):
        write_snapshot(tmp_path / "s", tables, tenant="t1", created=T0 + dt.timedelta(days=created))
        con, _ = db.load(tmp_path / "s", as_of, unit)
        with con:
            cur = con.execute(sql)
            cols = [c[0] for c in cur.description]
            return [dict(zip(cols, r)) for r in cur.fetchall()]

    return run


def lesson(id, key, start=0, until=None, by=None, scale=1):
    return {"row_id": id, "key": key, "valid_from": day(start) * scale, "recorded_at": day(start) * scale,
            "valid_until": None if until is None else day(until) * scale, "superseded_by": by}


def test_roi_counts_versions_together_and_keeps_unknown_lessons(query):
    recall = {"event": "recall", "ts_ms": day(1) * 1000}
    credit = {"event": "credit", "ts_ms": day(2) * 1000}
    rows = query(
        "SELECT * FROM v_team_roi",
        lessons=[lesson(1, "a", by=2), lesson(2, "a"), lesson(3, "b")],
        usage_events=[
            {**recall, "lesson_row_id": 1, "injected_tokens": 100},
            {**recall, "lesson_row_id": 2, "injected_tokens": 100},
            {**credit, "lesson_row_id": 2, "prevented_tokens": 1000, "prevented_error": True},
            {**recall, "lesson_row_id": 3, "injected_tokens": 50},
            {**credit, "lesson_row_id": 3, "prevented_tokens": 9000, "prevented_error": False},
            {**recall, "lesson_row_id": 99, "injected_tokens": 7},
            {"event": "query", "ts_ms": 0, "query_hash": "q", "hit": True, "latency_us": 1, "cost_tokens": 5},
        ],
    )
    got = [(r["roi_rank"], r["lesson_key"], r["recalls"], r["errors_prevented"], r["net_tokens"]) for r in rows]
    # Prevented errors rank before tokens.
    assert got == [(1, "a", 2, 1, 800), (2, "b", 1, 0, 8950), (3, "(unattributed)", 1, 0, -7)]
    assert rows[0]["return_per_token"] == 5
    assert rows[0]["last_used_at"] == dt.datetime(2026, 11, 3)


def vote(confidence, proof=None, refute=None, pro=True, independent=True, **more):
    return {"claim_id": "c", "domain": "db", "last_proof": proof, "last_refute": refute, "voter_principal": 7,
            "voter_family": 1, "vote_pro": pro, "vote_confidence": confidence, "vote_independent": independent,
            "voter_brier": 0.2, "voter_weight": 0.45, "voter_established": False, **more}


@pytest.mark.parametrize(("row", "brier"), [
    (vote(0.9, proof=5), 0.01),
    (vote(0.9, refute=5), 0.81),
    (vote(0.9, refute=5, pro=False), 0.01),  # Voting against a false claim was right.
    (vote(0.9, proof=6, refute=5), 0.01),  # A newer proof lifts the refutation.
    (vote(0.9, proof=5, refute=5), 0.81),  # On equal times the refutation wins.
    (vote(0.9, proof=5, independent=False), 0.25),  # A copied vote cannot help ...
    (vote(0.9, refute=5, independent=False), 0.81),  # ... but it can hurt.
    (vote(None, proof=5), 0.25),
    (vote(1.7, proof=5), 0),
    (vote(0.9), None),
])
def test_brier_of_one_vote(query, row, brier):
    [r] = query("SELECT * FROM v_agent_brier_reputation", claims_and_reputation=[row])
    assert r["brier"] == (None if brier is None else pytest.approx(brier))
    assert (r["decided_votes"], r["open_votes"]) == ((0, 1) if brier is None else (1, 0))


def test_reputation_groups_and_keeps_the_ledger_values(query):
    rows = query(
        "SELECT * FROM v_agent_brier_reputation",
        claims_and_reputation=[
            vote(0.8, proof=1), vote(0.8, refute=1), vote(0.8),
            vote(0.9, proof=1, voter_family=2, voter_brier=0.1, voter_weight=0.67, voter_established=True),
            # A claim nobody voted on has no voter.
            {"claim_id": "x", "domain": "db", "last_proof": 1},
        ],
    )
    assert [(r["model_family"], r["reputation_weight"], r["ledger_brier"], r["established"]) for r in rows] == [
        (2, 0.67, 0.1, True), (1, 0.45, 0.2, False)]
    r = rows[1]
    assert (r["agent_principal"], r["decided_votes"], r["open_votes"], r["success_rate"]) == (7, 2, 1, 0.5)
    assert r["brier"] == pytest.approx((0.04 + 0.64) / 2)
    assert r["overconfidence"] == pytest.approx(0.3)


def edge(dst, start, until=None, src=1, role="user", predicate="runs_on", relation=0, contested=True, enabled=True):
    return {"src_id": src, "src": f"s{src}", "dst_id": dst, "dst": f"n{dst}", "scope": "prod",
            "predicate": predicate, "relation_id": relation, "role": role, "contested": contested, "enabled": enabled,
            "valid_from": None if start is None else day(start), "valid_until": None if until is None else day(until)}


def timeline(rows, *columns):
    first = T0.date()
    return [((r["day"] - first).days, *(r[c] for c in columns)) for r in reversed(rows)]


def test_audit_follows_conflicts_and_expiry_over_time(query):
    rows = query(
        "SELECT * FROM v_stale_and_conflict_audit",
        created=5.5,
        lessons=[lesson(1, "old", until=2.5), lesson(2, "replaced", until=1, by=3), lesson(3, "replaced", 1),
                 lesson(4, "future", until=8)],
        temporal_edges=[
            edge(1, 0), edge(2, 1.5, 4.5),  # Conflict from day 1.5 to 4.5.
            edge(1, 0, 2, src=2), edge(2, 2, src=2),  # The end is exclusive: no overlap.
            edge(1, 0, src=3), edge(2, 0, src=3, enabled=False),
            edge(1, 0, src=4), edge(2, 0, src=4, contested=False),
        ],
    )
    assert timeline(rows, "open_conflicts", "new_conflicts", "expired_facts", "newly_expired") == [
        (0, 0, 0, 0, 0), (1, 1, 1, 0, 0), (2, 1, 0, 1, 1), (3, 1, 0, 1, 0), (4, 0, 0, 1, 0), (5, 0, 0, 1, 0)]
    by_day = {d: (c, k) for d, c, k in timeline(rows, "conflict_subjects", "newly_expired_keys")}
    assert by_day[2] == (["prod: s1 / runs_on"], ["old"])


@pytest.mark.parametrize(("edges", "open_conflicts"), [
    ([edge(1, 0, role="user"), edge(2, 0, role="assistant")], 0),  # The stronger role decides.
    ([edge(1, 0, role="user"), edge(2, 0, role="assistant"), edge(3, 0, role="user")], 1),
    ([edge(1, 0, 3, role="user"), edge(2, 0, role="unknown"), edge(3, 0, role="unknown")], 1),  # User claim ended.
    ([edge(1, 0), edge(1, 0)], 0),  # Two sources that agree.
    ([edge(1, None), edge(2, None)], 1),
    # Attitudes contradict per target, and "likes" and "prefers" mean the same.
    ([edge(1, 0, predicate="likes"), edge(1, 0, predicate="dislikes"),
      edge(2, 0, predicate="likes"), edge(2, 0, predicate="deprefers")], 2),
    ([edge(1, 0, predicate="likes"), edge(1, 0, predicate="prefers"), edge(1, 0, 3, predicate="dislikes")], 0),
])
def test_conflict_rule_is_the_one_of_temporal_dag(query, edges, open_conflicts):
    rows = query("SELECT * FROM v_stale_and_conflict_audit", created=5, temporal_edges=edges)
    assert rows[0]["open_conflicts"] == open_conflicts
    assert rows[0]["new_conflicts"] == 0


def test_audit_reference_time_can_be_moved(query):
    rows = query("SELECT * FROM v_stale_and_conflict_audit", as_of=T0 + dt.timedelta(days=1),
                 lessons=[lesson(1, "old", until=2.5)])
    assert timeline(rows, "expired_facts") == [(1, 0)]


def test_lesson_times_in_milliseconds(query):
    ms = [lesson(1, "old", until=2, scale=1000)]
    [last, *_] = query("SELECT * FROM v_stale_and_conflict_audit", unit="ms", lessons=ms)
    assert last["expired_facts"] == 1
    with pytest.raises(ValueError, match="--lesson-time-unit ms"):
        query("SELECT 1", lessons=ms)
    with pytest.raises(ValueError, match="--lesson-time-unit s"):
        query("SELECT 1", unit="ms", lessons=[lesson(1, "old")])


def test_hotspots_percentiles_and_cost(query):
    events = [{"event": "query", "ts_ms": 0, "query_hash": "slow", "hit": i > 40, "latency_us": i * 1000,
               "cost_tokens": 10 if i <= 40 else 0} for i in range(1, 101)]
    events.append({"event": "query", "ts_ms": 0, "query_hash": "dear", "hit": False, "latency_us": 500,
                   "cost_tokens": 1200})
    rows = query("SELECT * FROM v_cache_cost_hotspots", usage_events=events)
    assert [(r["cost_rank"], r["query_hash"], r["cost_share"]) for r in rows] == [(1, "dear", 0.75), (2, "slow", 0.25)]
    slow = rows[1]
    assert (slow["p50_ms"], slow["p95_ms"], slow["p99_ms"]) == (50, 95, 99)
    assert (slow["requests"], slow["misses"], slow["hit_rate"], slow["miss_cost_tokens"]) == (100, 40, 0.6, 400)


def test_miss_windows_are_differences_and_survive_a_restart(query):
    def reading(hour, hits, misses, cache="l1"):
        return {"observed_at_ms": hour * 3_600_000, "cache": cache, "hits": hits, "misses": misses,
                "evictions": 0, "invalidations": 0}

    rows = query("SELECT * FROM v_cache_miss_windows", cache_telemetry=[
        reading(3, 5, 20), reading(1, 100, 10), reading(2, 130, 20),  # Order in the file does not matter.
        reading(4, 5, 20), reading(1, 0, 999, cache="other"),
    ])
    got = [(r["miss_rank"], r["window_end"].hour, r["hits"], r["misses"], r["hit_rate"], r["restarted"]) for r in rows]
    assert got == [(1, 3, 5, 20, 0.2, True), (2, 2, 30, 10, 0.75, False), (3, 4, 0, 0, None, False)]


@pytest.mark.parametrize("view", db.VIEWS)
def test_empty_tables(query, view):
    rows = query(f"SELECT * FROM {view}", lessons=[])
    # The audit still says "nothing open" for the day of the snapshot.
    assert len(rows) == (view == "v_stale_and_conflict_audit")
