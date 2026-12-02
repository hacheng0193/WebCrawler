"""Backfill sweep over domain_score = 0 domains: SQL, partitioning, chunk bookkeeping."""
import json
import os
from collections import deque

import pytest

from containers.scheduler_control.scorer import service

T = "2026-12-01T06:54:00+00:00"


def sweeper(tmp_path, worker_id=200, workers=16, batch=3, total_shards=2, **kw):
    cfg = dict(total_shards=total_shards, num_workers=400, worker_id=worker_id, batch_size=batch,
               scan_interval_sec=60, max_batches_per_shard=4, domain_priority_steering_enabled=True,
               rescore_ttl_days=5, min_age_days=0, rescore_before=T, zero_sweep_enabled=True,
               zero_sweep_first_worker_id=200, zero_sweep_workers=workers,
               zero_sweep_state_dir=str(tmp_path))
    cfg.update(kw)
    return service.GoldenDiscoveryRankerService(service.GoldenDiscoveryRankerConfig(**cfg), Session=None, scorer=None)


class Cursor:
    def __init__(self, responses):
        self.responses = deque(responses)
        self.executed = []

    def execute(self, query, params):
        self.executed.append((query, params))

    def fetchall(self):
        return self.responses.popleft()


def test_search_is_a_hash_bounded_pk_scan_without_locks_and_claim_rechecks(tmp_path):
    svc = sweeper(tmp_path)
    row = ("a", 1, 0, "x", 0, None, 0.2, True)
    cur = Cursor([[("a",), ("b",)], [row]])
    assert svc._claim_zero_sweep(cur, 7, 32, 48) == [row]
    (find, fp), (claim, cp) = cur.executed
    assert "FROM url_state_current_007 u" in find
    assert "yb_hash_code(u.url) >= %s AND yb_hash_code(u.url) < %s" in find
    assert "FOR UPDATE" not in find
    assert fp == (32, 48, 0, T, 3)
    assert "u.url = ANY(%s::text[])" in claim and "FOR UPDATE OF u SKIP LOCKED" in claim
    assert "yb_hash_code" not in claim
    assert cp == (0, T, ["a", "b"], 3)
    for q in (find, claim):
        for rule in ("u.should_crawl = TRUE", "u.first_seen < NOW() - make_interval(days => %s)",
                     "url_score <= 1.0", "u.url_score_updated_at IS NULL OR u.url_score_updated_at < %s::timestamptz",
                     "COALESCE(d.domain_score, 0) = 0", "LEFT JOIN domain_state d ON d.domain_id = u.domain_id"):
            assert rule in q
    # One of two candidates was skipped (locked or changed): the chunk is not finished.
    assert svc._zero_sweep_short is True


def test_empty_slice_issues_no_claim(tmp_path):
    cur = Cursor([[]])
    assert sweeper(tmp_path)._claim_zero_sweep(cur, 0, 0, 16) == []
    assert len(cur.executed) == 1


@pytest.mark.parametrize("workers", [1, 3, 16, 32])
def test_chunks_partition_the_hash_space(tmp_path, workers):
    seen = []
    for i in range(workers):
        seen += sweeper(tmp_path, worker_id=200 + i, workers=workers)._zero_sweep_chunks()
    assert sorted(seen) == list(range(65536 // 64))


@pytest.mark.parametrize("kw,msg", [
    ({"rescore_before": None}, "rescore_before"),
    ({"zero_sweep_state_dir": ""}, "state_dir"),
    ({"zero_sweep_chunk_width": 40}, "widths"),
    ({"zero_sweep_hash_width": 0}, "widths"),
    ({"worker_id": 216}, "outside zero_sweep workers"),
    ({"worker_id": 199}, "outside zero_sweep workers"),
])
def test_invalid_sweep_config_fails_fast(tmp_path, kw, msg):
    with pytest.raises(ValueError, match=msg):
        sweeper(tmp_path, **kw)


def test_disabled_by_default_keeps_the_steering_loop(tmp_path, monkeypatch):
    svc = sweeper(tmp_path, zero_sweep_enabled=False)
    calls = []
    monkeypatch.setattr(svc, "_score_batch", lambda shard, hash_range=None: calls.append((shard, hash_range)) or 0)
    svc.run_once()
    assert calls and all(r is None for _, r in calls)


def _fake_batches(svc, monkeypatch, plan):
    """plan: {(shard, lo): [counts per call] or exception}; default 0."""
    calls = []

    def score(shard, hash_range):
        calls.append((shard, hash_range))
        todo = plan.get((shard, hash_range[0]))
        if isinstance(todo, Exception):
            raise todo
        if todo:
            return todo.pop(0)
        return 0

    monkeypatch.setattr(svc, "_score_batch", score)
    return calls


def test_chunk_covers_every_shard_and_slice_and_repeats_full_slices(tmp_path, monkeypatch):
    svc = sweeper(tmp_path, workers=1024)          # worker 200 owns only chunk 0
    calls = _fake_batches(svc, monkeypatch, {(1, 32): [3, 3, 1]})
    totals = svc.run_once()
    expected = [(s, (lo, lo + 16)) for s in (0, 1) for lo in (0, 16, 32, 48)]
    # slice (1, 32) returned full batches twice, then a partial one
    assert [c for c in calls if c != (1, (32, 48))] == [c for c in expected if c != (1, (32, 48))]
    assert calls.count((1, (32, 48))) == 3
    assert totals["scored_urls"] == 7 and totals["chunks_done"] == 1
    done = json.load(open(os.path.join(tmp_path, "chunk_0000.done")))
    assert done["clean"] and done["scored_urls"] == 7 and done["worker_id"] == 200


def test_timeout_leaves_chunk_unmarked_and_next_pass_retries(tmp_path, monkeypatch):
    svc = sweeper(tmp_path, workers=1024)
    calls = _fake_batches(svc, monkeypatch, {(0, 16): service.QueryCanceled("statement timeout")})
    assert svc.run_once()["chunks_left"] == 1
    assert not os.path.exists(os.path.join(tmp_path, "chunk_0000.done"))
    assert len(calls) == 8                          # the timeout skips one slice, the rest still run
    calls.clear()
    _fake_batches(svc, monkeypatch, {})
    assert svc.run_once()["chunks_done"] == 1


def test_skipped_candidates_leave_chunk_unmarked(tmp_path, monkeypatch):
    svc = sweeper(tmp_path, workers=1024)

    def score(shard, hash_range):
        svc._zero_sweep_short = (shard, hash_range[0]) == (0, 0)
        return 1 if svc._zero_sweep_short else 0

    monkeypatch.setattr(svc, "_score_batch", score)
    assert svc.run_once()["chunks_left"] == 1
    assert not os.listdir(tmp_path)


def test_finished_chunks_are_skipped_after_restart_and_resize(tmp_path, monkeypatch):
    first = sweeper(tmp_path, worker_id=200, workers=16)
    _fake_batches(first, monkeypatch, {})
    first.run_once()
    owned16 = set(first._zero_sweep_chunks())
    assert {int(f[6:10]) for f in os.listdir(tmp_path)} == owned16
    # 32 workers: worker 200 now owns chunks 0, 32, 64...; those it already finished are skipped.
    again = sweeper(tmp_path, worker_id=200, workers=32)
    calls = _fake_batches(again, monkeypatch, {})
    again.run_once()
    assert calls == []
    # Index 16 of 32 owns 16, 48, ...: all multiples of 16, finished by index 0 of 16.
    moved = sweeper(tmp_path, worker_id=216, workers=32)
    calls = _fake_batches(moved, monkeypatch, {})
    moved.run_once()
    assert calls == []
    # Index 1 of 32 owns 1, 33, ...: never finished, so every chunk is swept (2 shards x 4 slices).
    fresh = sweeper(tmp_path, worker_id=201, workers=32)
    calls = _fake_batches(fresh, monkeypatch, {})
    fresh.run_once()
    assert len(calls) == len(fresh._zero_sweep_chunks()) * 2 * 4


def test_score_batch_logs_zero_sweep_variant(tmp_path, monkeypatch, caplog):
    import logging
    from contextlib import contextmanager
    from types import SimpleNamespace

    row = ("a", 1, 0, "anchor", 0, None, 0.2, True)
    cur = Cursor([[("a",)], [row]])

    @contextmanager
    def cursor():
        yield cur

    sess = SimpleNamespace(connection=lambda: SimpleNamespace(connection=SimpleNamespace(cursor=cursor)))

    @contextmanager
    def begin():
        yield sess

    class Mgl:
        def score_many_rows(self, rows): return [0.9] * len(rows)

    svc = sweeper(tmp_path)
    svc.Session = SimpleNamespace(begin=begin)
    svc.shadow_scorer, svc.mgl_live = Mgl(), True
    writes = []
    monkeypatch.setattr(service, "execute_values", lambda c, q, rows, **kw: writes.append(rows))
    with caplog.at_level(logging.INFO):
        assert svc._score_batch(3, (0, 16)) == 1
    assert writes == [[("a", 0.9)]]
    rec = [r for r in caplog.records if getattr(r, "event", "") == "golden_discovery_ranker_v1.score_batch"][0]
    assert rec.query_variant == "zero_sweep_v1" and rec.model == "mgl"


# --- zero_sweep_recent_before: rows first seen after T still holding a pre-MGL score ----------

T2 = "2026-12-02T07:25:00+00:00"


def test_recent_window_adds_an_any_domain_branch(tmp_path):
    svc = sweeper(tmp_path, zero_sweep_recent_before=T2)
    cur = Cursor([[("a",)], []])
    svc._claim_zero_sweep(cur, 7, 32, 48)
    (find, fp), (claim, cp) = cur.executed
    for q in (find, claim):
        assert "u.first_seen >= %s::timestamptz AND u.first_seen < %s::timestamptz" in q
        assert "u.url_score_updated_at IS NULL OR u.url_score_updated_at < %s::timestamptz)" in q
        # domain_score = 0 only constrains the old-score branch, not the recent window
        assert "AND COALESCE(d.domain_score, 0) = 0)\n             OR (" in q
        assert "u.should_crawl = TRUE" in q and "url_score <= 1.0" in q
    assert fp == (32, 48, 0, T, T, T2, T2, 3)
    assert cp == (0, T, T, T2, T2, ["a"], 3)


def test_recent_window_unset_keeps_the_original_gate(tmp_path):
    cur = Cursor([[("a",)], []])
    sweeper(tmp_path)._claim_zero_sweep(cur, 7, 32, 48)
    for q, _ in cur.executed:
        assert "u.first_seen >= %s" not in q and " OR (" not in q
    assert cur.executed[0][1] == (32, 48, 0, T, 3)


@pytest.mark.parametrize("t2", [T, "2026-11-30T00:00:00+00:00"])
def test_recent_window_must_end_after_the_cutoff(tmp_path, t2):
    with pytest.raises(ValueError, match="recent_before must be later"):
        sweeper(tmp_path, zero_sweep_recent_before=t2)


def test_recent_window_accepts_z_suffix(tmp_path):
    sweeper(tmp_path, zero_sweep_recent_before="2026-12-02T07:25:00Z")


def test_shard_filter_limits_the_chunk_to_those_shards(tmp_path, monkeypatch):
    svc = sweeper(tmp_path, workers=1024, total_shards=4, zero_sweep_shards=(2,))
    calls = _fake_batches(svc, monkeypatch, {})
    totals = svc.run_once()
    assert calls == [(2, (lo, lo + 16)) for lo in (0, 16, 32, 48)]
    assert totals["chunks_done"] == 1


def test_shard_filter_unset_visits_every_shard(tmp_path, monkeypatch):
    svc = sweeper(tmp_path, workers=1024, total_shards=3)
    calls = _fake_batches(svc, monkeypatch, {})
    svc.run_once()
    assert sorted({s for s, _ in calls}) == [0, 1, 2]


@pytest.mark.parametrize("shards", [(), (5,), (-1,)])
def test_shard_filter_rejects_empty_or_out_of_range(tmp_path, shards):
    with pytest.raises(ValueError, match="zero_sweep_shards"):
        sweeper(tmp_path, total_shards=4, zero_sweep_shards=shards)


@pytest.mark.parametrize("raw,want", [("", None), ("117", (117,)), ("117, 121", (117, 121)),
                                      ("[117,121]", (117, 121))])
def test_parse_shards(raw, want):
    from containers.scheduler_control.scorer.main import _parse_shards
    assert _parse_shards(raw) == want
