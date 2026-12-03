from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Optional

import numpy as np

from psycopg2.errors import QueryCanceled
from psycopg2.extras import execute_values
from sqlalchemy.orm import sessionmaker

from libs.scoring.golden_discovery_runtime import GoldenDiscoveryRuntimeScorer
from libs.scoring.score_update import should_write


logger = logging.getLogger("golden_discovery_ranker_v1")


class MglScoringUnavailable(Exception):
    """MGL-only mode (no legacy scorer) and MGL scoring failed: the batch's transaction is rolled back."""

# Ranker scores are clipped to [0, 1]; url_score > 1 is a manually assigned
# priority (golden_inject = 3.0, wiki_pageview_inject = 1 + views/max) that the
# ranker must not overwrite. Both inject scripts stamp url_score_updated_at, so
# without this the steering TTL refresh would rescore them after a few days.
MANUAL_PRIORITY_EXCLUDED = "(url_score IS NULL OR url_score <= 1.0)"
YB_HASH_SPACE = 65536  # yb_hash_code() range is [0, 65535]


@dataclass(frozen=True)
class GoldenDiscoveryRankerConfig:
    total_shards: int
    num_workers: int
    worker_id: int
    batch_size: int
    scan_interval_sec: int
    max_batches_per_shard: int
    # Domain-priority steering: when enabled, each batch only picks URLs from
    # domains with `domain_state.domain_score > 0` (i.e. domains that have
    # appeared in a golden batch). Ordered by domain_score DESC so higher-tier
    # golden domains are scored first. When disabled, the scorer keeps the
    # legacy first_seen-ASC behavior.
    domain_priority_steering_enabled: bool = False
    # v2 continuous re-scoring (steering path only). The v2 ranker's features
    # (inlink_count_*, anchor_text) change over time, so url_score is no longer
    # a write-once value — it must be refreshed.
    #   rescore_ttl_days: re-pick a URL once its score is older than this many
    #     days (in addition to never-scored rows). Sized so one full pass over
    #     the steering-eligible pool finishes well inside the TTL; see deploy
    #     notes. 0 disables TTL refresh (write-once, never re-score).
    #   min_age_days: do NOT score a URL until it has been in the DB this long,
    #     letting inlinks/anchors accumulate first. Younger rows keep their v1
    #     inline score until they age in. 0 disables the gate.
    rescore_ttl_days: int = 5
    min_age_days: int = 3
    #   rescore_before: one-shot backfill cutoff (ISO timestamp, e.g. the MGL v2
    #     switch time). When set it replaces the TTL clause: re-pick never-scored
    #     rows or rows scored before this instant, so each row is rescored once
    #     and then drops out. None = use rescore_ttl_days.
    rescore_before: Optional[str] = None
    #   rescore_cursor_reset_sec: backfill only (rescore_before set). Each worker
    #     remembers, per (shard, domain), the oldest url_score_updated_at still
    #     pending and seeks past it, instead of re-reading the index entries the
    #     backfill already deleted (YB keeps them as tombstones until compaction;
    #     every batch would skip all of them again). Forgotten after this many
    #     seconds, so rows that newly pass the gates below a cursor (aging past
    #     min_age_days, should_crawl or url_score changes) are picked up on the
    #     next pass. 0 = off (plain claim query).
    rescore_cursor_reset_sec: int = 0
    #   score_change_min_dlogit: keep the stored url_score when the new score is
    #     within this many log-odds of it (only url_score_updated_at advances, so
    #     the offerer's url_score index entry is not rewritten). 0 = always write.
    score_change_min_dlogit: float = 0.0
    # Per SQL statement, local to the scoring transaction.
    statement_timeout_sec: int = 30
    #   zero_sweep_*: backfill-only hash sweep (needs rescore_before = T). The name predates the
    #     post-cutoff window; with zero_sweep_recent_before set the sweep covers two scopes:
    #       1. domains with domain_score = 0 (or no domain_state row): rows scored before T.
    #          There are ~10^8 such domains, out of reach of the per-domain steering claim.
    #       2. ANY domain (domain_score > 0 included): rows first seen in [T, T2) whose score
    #          was written before T2 (zero_sweep_recent_before = T2).
    #     Rows first seen before T in domain_score > 0 domains stay with the steering backfill.
    #     The sweep walks each shard's primary key in yb_hash_code(url) slices of
    #     zero_sweep_hash_width values. The hash space is cut into chunks of
    #     zero_sweep_chunk_width; chunk c belongs to sweep worker c % zero_sweep_workers (sweep
    #     index = worker_id - zero_sweep_first_worker_id) and covers all shards. A chunk finished
    #     without timeouts, errors or skipped candidates leaves
    #     <zero_sweep_state_dir>/chunk_NNNN.done, so restarts and a changed worker count skip
    #     finished chunks (markers do not record T2: clear them when the scopes change).
    #     Off by default; YugabyteDB only (yb_hash_code).
    zero_sweep_enabled: bool = False
    zero_sweep_hash_width: int = 16
    zero_sweep_chunk_width: int = 64
    zero_sweep_first_worker_id: int = 0
    zero_sweep_workers: int = 1
    zero_sweep_state_dir: str = ""
    #   zero_sweep_recent_before: optional ISO timestamp T2 > T that turns on scope 2 above.
    zero_sweep_recent_before: Optional[str] = None
    #   zero_sweep_shards: optional shard ids the sweep visits (default: all total_shards). Lets a
    #     separate container with its own zero_sweep_state_dir clear one hot shard ahead of the
    #     full sweep; its chunk markers then cover only these shards.
    zero_sweep_shards: Optional[tuple[int, ...]] = None
    #   zero_sweep_all_domains: drop the domain_score = 0 condition from scope 1, so the sweep also
    #     rescores rows of domain_score > 0 domains scored before T (the steering backfill's scope).
    #     For the backfill tail: the steering claim is serialized per shard (all workers race for the
    #     same top candidates), while hash slices give every sweep worker disjoint rows.
    zero_sweep_all_domains: bool = False


def _parse_ts(value: str) -> datetime:
    ts = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)


def _ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="stable")
    r = np.empty(len(x), dtype=np.float64)
    r[order] = np.arange(len(x))
    return r


def shadow_stats(current: np.ndarray, shadow: np.ndarray) -> dict[str, float]:
    """Agreement between the live score and the MGL shadow on one batch.

    expected_golden is the sum of calibrated P_self, i.e. how many next-batch
    golden URLs the shadow expects in this batch.
    """
    n = len(shadow)
    if n == 0:
        return {"n": 0}
    k = max(1, n // 10)
    top_cur = set(np.argsort(-current, kind="stable")[:k].tolist())
    top_sh = set(np.argsort(-shadow, kind="stable")[:k].tolist())
    if n > 1 and np.ptp(current) > 0 and np.ptp(shadow) > 0:
        spearman = float(np.corrcoef(_ranks(current), _ranks(shadow))[0, 1])
    else:
        spearman = 0.0
    return {
        "n": n,
        "spearman": round(spearman, 4),
        "top10_overlap": round(len(top_cur & top_sh) / k, 4),
        "expected_golden": round(float(shadow.sum()), 6),
        "shadow_p50": float(np.percentile(shadow, 50)),
        "shadow_p90": float(np.percentile(shadow, 90)),
        "shadow_max": float(shadow.max()),
    }


class GoldenDiscoveryRankerService:
    def __init__(
        self,
        cfg: GoldenDiscoveryRankerConfig,
        Session: sessionmaker,
        scorer: Optional[GoldenDiscoveryRuntimeScorer],
        shadow_scorer: Optional[Any] = None,
        mgl_live: bool = False,
    ):
        if cfg.statement_timeout_sec <= 0:
            raise ValueError("statement_timeout_sec must be positive")
        if cfg.zero_sweep_enabled:
            if not cfg.rescore_before:
                raise ValueError("zero_sweep_enabled needs rescore_before (backfill only)")
            if not cfg.zero_sweep_state_dir:
                raise ValueError("zero_sweep_enabled needs zero_sweep_state_dir")
            if cfg.zero_sweep_recent_before and not (
                    _parse_ts(cfg.zero_sweep_recent_before) > _parse_ts(cfg.rescore_before)):
                raise ValueError("zero_sweep_recent_before must be later than rescore_before")
            w, c = cfg.zero_sweep_hash_width, cfg.zero_sweep_chunk_width
            if w <= 0 or c <= 0 or c % w or YB_HASH_SPACE % c:
                raise ValueError("zero_sweep widths must be positive, chunk a multiple of hash width, "
                                 f"and divide {YB_HASH_SPACE}")
            if cfg.zero_sweep_shards is not None and (
                    not cfg.zero_sweep_shards
                    or any(not 0 <= sh < cfg.total_shards for sh in cfg.zero_sweep_shards)):
                raise ValueError(f"zero_sweep_shards must be non-empty ids in [0, {cfg.total_shards})")
            idx = cfg.worker_id - cfg.zero_sweep_first_worker_id
            if not (0 <= idx < cfg.zero_sweep_workers):
                raise ValueError(f"worker_id {cfg.worker_id} outside zero_sweep workers "
                                 f"[{cfg.zero_sweep_first_worker_id}, "
                                 f"{cfg.zero_sweep_first_worker_id + cfg.zero_sweep_workers - 1}]")
        self.cfg = cfg
        self.Session = Session
        self.scorer = scorer
        # MGL P_self shadow (fable-crawl-selection DESIGN.md, step R1): scores the
        # same batch with the candidate model and logs how it would re-rank it.
        # Never written to the DB; None = off.
        self.shadow_scorer = shadow_scorer
        # Step R2: write the MGL score to url_score instead of the v2 score.
        # Needs shadow_scorer; a batch whose MGL scoring fails falls back to v2.
        self.mgl_live = mgl_live and shadow_scorer is not None
        # scorer=None with mgl_live is MGL-only mode (legacy artifact absent, see main.load_scorers):
        # a failed MGL batch is rolled back and retried later instead of writing a legacy score.
        self._cursors: dict[tuple[int, int], Any] = {}
        self._zero_sweep_short = False
        self._cursors_since = time.monotonic()

    @property
    def seek_cursor_enabled(self) -> bool:
        return bool(self.cfg.rescore_before) and self.cfg.rescore_cursor_reset_sec > 0

    @staticmethod
    def _table(shard_id: int) -> str:
        return f"url_state_current_{shard_id:03d}"

    def _shard_ids(self) -> list[int]:
        """Order in which this worker visits shards on each run_once.

        Every worker visits every shard. Workers stagger their starting
        offset by `total_shards // num_workers` so the four (or N) of
        them don't all queue up on shard 0 first — but the static
        partition is gone, so a worker that finishes its starting
        section keeps walking and picks up shards that another worker
        would previously have owned. URL-level FOR UPDATE SKIP LOCKED
        inside `_score_batch` handles the resulting concurrent claims
        on the same shard.

        Replaces the prior static partition (worker N saw shards
        [N, N + num_workers, ...]) which could not reassign work when
        one worker drew a disproportionate share of the very large
        (256M-row) shards while other workers sat idle after draining
        their own assignment.
        """
        if self.cfg.num_workers <= 0:
            return list(range(self.cfg.total_shards))
        step = max(1, self.cfg.total_shards // self.cfg.num_workers)
        offset = (self.cfg.worker_id * step) % self.cfg.total_shards
        return [
            (offset + i) % self.cfg.total_shards
            for i in range(self.cfg.total_shards)
        ]

    def _claim_steering_batch(self, cur, shard_id: int) -> list:
        """Find candidates without locks, then claim only this batch's rows.

        Keep the indexed per-domain candidate search. Its global Sort may read
        many candidates, so FOR UPDATE must run in a separate, bounded query.
        Claim once and score even a partial batch: never run another candidate
        search while retaining row locks. Scoring and the update remain in the
        claiming transaction.
        """
        table = self._table(shard_id)
        gates = f"""
            u.should_crawl = TRUE
            AND u.first_seen < NOW() - make_interval(days => %s)
            AND {MANUAL_PRIORITY_EXCLUDED}
        """
        gate_params = [self.cfg.min_age_days]
        base_gates, base_params = gates, list(gate_params)
        if self.cfg.rescore_before:
            gates += """ AND (u.url_score_updated_at IS NULL
                OR u.url_score_updated_at < %s::timestamptz)"""
            gate_params.append(self.cfg.rescore_before)
        elif self.cfg.rescore_ttl_days > 0:
            gates += """ AND (u.url_score_updated_at IS NULL
                OR u.url_score_updated_at < NOW() - make_interval(days => %s))"""
            gate_params.append(self.cfg.rescore_ttl_days)
        else:
            gates += " AND u.url_score_updated_at IS NULL"

        if self.seek_cursor_enabled:
            candidates = self._find_candidates_with_cursor(cur, shard_id, table, base_gates, base_params)
        else:
            cur.execute(
                f"""
                SELECT u.url
                FROM domain_state d
                CROSS JOIN LATERAL (
                    SELECT u.url, u.url_score_updated_at
                    FROM {table} u
                    WHERE u.domain_id = d.domain_id AND {gates}
                    ORDER BY u.url_score_updated_at ASC NULLS FIRST
                    LIMIT %s
                ) u
                WHERE d.shard_id = %s AND d.domain_score > 0
                ORDER BY d.domain_score DESC,
                         u.url_score_updated_at ASC NULLS FIRST
                LIMIT %s
                """,
                tuple(gate_params + [self.cfg.batch_size, shard_id, self.cfg.batch_size]),
            )
            candidates = [row[0] for row in cur.fetchall()]
        if not candidates:
            return []

        # Recheck all gates on the live base rows, and return their current
        # feature values. Concurrent workers skip each other's claims;
        # rows changed between discovery and locking are not blindly scored.
        cur.execute(
            f"""
            SELECT u.url, u.inlink_count_approx, u.inlink_count_external, u.anchor_text,
                   u.discovery_source_type, u.discovered_from,
                   u.url_score, u.url_score_updated_at IS NOT NULL
            FROM {table} u
            JOIN domain_state d ON d.domain_id = u.domain_id
            WHERE {gates}
              AND u.url = ANY(%s::text[])
              AND d.shard_id = %s AND d.domain_score > 0
            ORDER BY d.domain_score DESC,
                     u.url_score_updated_at ASC NULLS FIRST
            LIMIT %s
            FOR UPDATE OF u SKIP LOCKED
            """,
            tuple(gate_params + [candidates, shard_id, self.cfg.batch_size]),
        )
        return cur.fetchall()

    def _find_candidates_with_cursor(self, cur, shard_id: int, table: str, base: str,
                                     base_params: list) -> list[str]:
        """Backfill candidate search that seeks past already-rescored index entries.

        Same candidates as the plain search, in the same order. Rows are rescored oldest
        url_score_updated_at first, so the deleted index entries pile up at the front of each
        domain's range in the rescore index. A bound `url_score_updated_at >= cursor` lets the
        scan start at the first live entry. The cursor is the oldest pending row seen in the
        last search, so every committed row below it is already rescored. A domain with nothing
        left gets cursor = rescore_before and is skipped until the cursors are reset.
        """
        if time.monotonic() - self._cursors_since >= self.cfg.rescore_cursor_reset_sec:
            self._cursors.clear()
            self._cursors_since = time.monotonic()
        known = [(d, lo) for (s, d), lo in self._cursors.items() if s == shard_id]
        cutoff = self.cfg.rescore_before
        # base = every gate except the rescore clause, which is split into a NULL branch
        # (never-scored rows, no cursor) and a bounded range branch.
        cur.execute(
            f"""
            WITH dom AS (
                SELECT d.domain_id, d.domain_score, c.lo
                FROM domain_state d
                LEFT JOIN unnest(%s::bigint[], %s::timestamptz[]) AS c(domain_id, lo)
                  ON c.domain_id = d.domain_id
                WHERE d.shard_id = %s AND d.domain_score > 0
                  AND (c.lo IS NULL OR c.lo < %s::timestamptz)
            ), cand AS (
                SELECT d.domain_id, d.domain_score, u.url, u.url_score_updated_at
                FROM dom d
                CROSS JOIN LATERAL (
                    (SELECT u.url, u.url_score_updated_at
                     FROM {table} u
                     WHERE u.domain_id = d.domain_id AND {base}
                       AND u.url_score_updated_at IS NULL
                     LIMIT %s)
                    UNION ALL
                    (SELECT u.url, u.url_score_updated_at
                     FROM {table} u
                     WHERE u.domain_id = d.domain_id AND {base}
                       AND u.url_score_updated_at >= COALESCE(d.lo, '-infinity'::timestamptz)
                       AND u.url_score_updated_at < %s::timestamptz
                     -- NULLS FIRST matches the rescore index; without it the planner sorts
                     -- the whole domain range.
                     ORDER BY u.url_score_updated_at ASC NULLS FIRST
                     LIMIT %s)
                    LIMIT %s
                ) u
            )
            SELECT p.url, NULL::bigint, NULL::bigint, NULL::timestamptz
            FROM (SELECT url FROM cand
                  ORDER BY domain_score DESC, url_score_updated_at ASC NULLS FIRST
                  LIMIT %s) p
            UNION ALL
            SELECT NULL, d.domain_id, COALESCE(a.n, 0), a.lo
            FROM dom d
            LEFT JOIN (SELECT domain_id, count(*) AS n, min(url_score_updated_at) AS lo
                       FROM cand GROUP BY domain_id) a ON a.domain_id = d.domain_id
            """,
            tuple([[d for d, _ in known], [lo for _, lo in known], shard_id, cutoff]
                  + base_params + [self.cfg.batch_size]
                  + base_params + [cutoff, self.cfg.batch_size, self.cfg.batch_size,
                                   self.cfg.batch_size]),
        )
        candidates = []
        for url, domain_id, n, lo in cur.fetchall():
            if url is not None:
                candidates.append(url)
            elif n == 0:
                self._cursors[(shard_id, domain_id)] = cutoff
            elif lo is not None:
                self._cursors[(shard_id, domain_id)] = lo
        return candidates

    def _zero_sweep_gates(self) -> tuple[str, list]:
        """(SQL gates, params) of the zero sweep; `u` = url table, `d` = LEFT JOINed domain_state."""
        base = f"""
            u.should_crawl = TRUE
            AND u.first_seen < NOW() - make_interval(days => %s)
            AND {MANUAL_PRIORITY_EXCLUDED}
        """
        zero = """(u.url_score_updated_at IS NULL OR u.url_score_updated_at < %s::timestamptz)"""
        if not self.cfg.zero_sweep_all_domains:
            zero += """
            AND COALESCE(d.domain_score, 0) = 0"""
        params = [self.cfg.min_age_days, self.cfg.rescore_before]
        if not self.cfg.zero_sweep_recent_before:
            domain_gate = ("" if self.cfg.zero_sweep_all_domains
                           else "\n            AND COALESCE(d.domain_score, 0) = 0")
            return f"""
            u.should_crawl = TRUE
            AND u.first_seen < NOW() - make_interval(days => %s)
            AND {MANUAL_PRIORITY_EXCLUDED}
            AND (u.url_score_updated_at IS NULL OR u.url_score_updated_at < %s::timestamptz){domain_gate}
        """, params
        recent = """u.first_seen >= %s::timestamptz AND u.first_seen < %s::timestamptz
                AND (u.url_score_updated_at IS NULL OR u.url_score_updated_at < %s::timestamptz)"""
        t2 = self.cfg.zero_sweep_recent_before
        return (f"{base} AND (({zero})\n             OR ({recent}))\n",
                params + [self.cfg.rescore_before, t2, t2])

    def _claim_zero_sweep(self, cur, shard_id: int, lo: int, hi: int) -> list:
        """Claim the sweep's pending rows (both scopes, see GoldenDiscoveryRankerConfig) in one
        hash slice [lo, hi) of a shard.

        The search is a primary-key range scan bounded by yb_hash_code(url) and takes no
        locks; the claim rechecks every gate (including the domain score) and locks only
        the found rows, as the steering claim does.
        """
        table = self._table(shard_id)
        gates, gate_params = self._zero_sweep_gates()
        cur.execute(
            f"""
            SELECT u.url
            FROM {table} u
            LEFT JOIN domain_state d ON d.domain_id = u.domain_id
            WHERE yb_hash_code(u.url) >= %s AND yb_hash_code(u.url) < %s
              AND {gates}
            LIMIT %s
            """,
            tuple([lo, hi] + gate_params + [self.cfg.batch_size]),
        )
        candidates = [row[0] for row in cur.fetchall()]
        if not candidates:
            return []
        cur.execute(
            f"""
            SELECT u.url, u.inlink_count_approx, u.inlink_count_external, u.anchor_text,
                   u.discovery_source_type, u.discovered_from,
                   u.url_score, u.url_score_updated_at IS NOT NULL
            FROM {table} u
            LEFT JOIN domain_state d ON d.domain_id = u.domain_id
            WHERE {gates}
              AND u.url = ANY(%s::text[])
            LIMIT %s
            FOR UPDATE OF u SKIP LOCKED
            """,
            tuple(gate_params + [candidates, self.cfg.batch_size]),
        )
        fetched = cur.fetchall()
        # Locked or changed candidates are skipped; the chunk must then be swept again.
        self._zero_sweep_short = len(fetched) < len(candidates)
        return fetched

    def _zero_sweep_stagger(self, items: list) -> list:
        """Rotate `items` so sweep worker idx starts at position idx * len / workers.

        Without it every worker walks the shards in the same order and starts in the same corner
        of the hash space, so all of them write to one shard's tablet at a time (12/03: 64 workers,
        one shard, 6.6 s batches while every node idled at load ~45).
        """
        if not items:
            return items
        idx = self.cfg.worker_id - self.cfg.zero_sweep_first_worker_id
        k = (idx * len(items)) // self.cfg.zero_sweep_workers % len(items)
        return items[k:] + items[:k]

    def _zero_sweep_chunks(self) -> list[int]:
        """Chunks owned by this sweep worker, in hash order rotated by the worker's stagger."""
        n_chunks = YB_HASH_SPACE // self.cfg.zero_sweep_chunk_width
        idx = self.cfg.worker_id - self.cfg.zero_sweep_first_worker_id
        return self._zero_sweep_stagger(
            [c for c in range(n_chunks) if c % self.cfg.zero_sweep_workers == idx])

    def _zero_sweep_marker(self, chunk: int) -> str:
        return os.path.join(self.cfg.zero_sweep_state_dir, f"chunk_{chunk:04d}.done")

    def _zero_sweep_mark_done(self, chunk: int, info: dict) -> None:
        path = self._zero_sweep_marker(chunk)
        tmp = f"{path}.tmp.{os.getpid()}"
        with open(tmp, "w") as f:
            json.dump(info, f)
        os.replace(tmp, path)

    def _run_zero_sweep_chunk(self, chunk: int) -> tuple[dict[str, int], bool]:
        """Sweep one chunk over all shards. Returns (totals, clean); clean = no timeout/error."""
        totals = {"scored_urls": 0, "scored_batches": 0}
        clean = True
        w = self.cfg.zero_sweep_hash_width
        start = chunk * self.cfg.zero_sweep_chunk_width
        shards = self._zero_sweep_stagger(list(self.cfg.zero_sweep_shards or range(self.cfg.total_shards)))
        for shard_id in shards:
            for lo in range(start, start + self.cfg.zero_sweep_chunk_width, w):
                while True:
                    self._zero_sweep_short = False
                    try:
                        count = self._score_batch(shard_id, (lo, lo + w))
                    except QueryCanceled:
                        logger.warning(
                            "golden_discovery_ranker_v1.statement_timeout",
                            extra={"event": "golden_discovery_ranker_v1.statement_timeout",
                                   "worker_id": self.cfg.worker_id, "shard_id": shard_id,
                                   "hash_lo": lo, "statement_timeout_sec": self.cfg.statement_timeout_sec},
                        )
                        clean = False
                        break
                    except MglScoringUnavailable:
                        clean = False
                        break
                    if self._zero_sweep_short:
                        clean = False
                    if count:
                        totals["scored_batches"] += 1
                        totals["scored_urls"] += count
                    # A full batch may leave more pending rows in this slice.
                    if count < self.cfg.batch_size:
                        break
        return totals, clean

    def _run_zero_sweep_once(self) -> dict[str, int]:
        totals = {"scored_urls": 0, "scored_batches": 0, "chunks_done": 0, "chunks_left": 0}
        for chunk in self._zero_sweep_chunks():
            if os.path.exists(self._zero_sweep_marker(chunk)):
                continue
            started = time.monotonic()
            try:
                got, clean = self._run_zero_sweep_chunk(chunk)
            except Exception as e:  # leave the chunk unmarked; the next pass retries it
                logger.error(
                    "golden_discovery_ranker_v1.error",
                    extra={"event": "golden_discovery_ranker_v1.error", "worker_id": self.cfg.worker_id,
                           "chunk": chunk, "error": str(e)},
                )
                totals["chunks_left"] += 1
                continue
            totals["scored_urls"] += got["scored_urls"]
            totals["scored_batches"] += got["scored_batches"]
            info = {"chunk": chunk, "worker_id": self.cfg.worker_id, "clean": clean,
                    "scored_urls": got["scored_urls"], "duration_s": round(time.monotonic() - started, 1)}
            if clean:
                self._zero_sweep_mark_done(chunk, {**info, "finished_at": time.time()})
                totals["chunks_done"] += 1
            else:
                totals["chunks_left"] += 1
            logger.info("golden_discovery_ranker_v1.zero_sweep_chunk",
                        extra={"event": "golden_discovery_ranker_v1.zero_sweep_chunk", **info})
        logger.info(
            "golden_discovery_ranker_v1.run_once",
            extra={"event": "golden_discovery_ranker_v1.run_once", "worker_id": self.cfg.worker_id,
                   "mode": "zero_sweep", **totals},
        )
        return totals

    def _score_batch(self, shard_id: int, hash_range: Optional[tuple[int, int]] = None) -> int:
        started = time.monotonic()
        table = self._table(shard_id)

        with self.Session.begin() as sess:
            with sess.connection().connection.cursor() as cur:
                cur.execute(
                    "SELECT set_config('statement_timeout', %s, true)",
                    (f"{self.cfg.statement_timeout_sec}s",),
                )
                if hash_range is not None:
                    fetched = self._claim_zero_sweep(cur, shard_id, *hash_range)
                elif self.cfg.domain_priority_steering_enabled:
                    fetched = self._claim_steering_batch(cur, shard_id)
                else:
                    cur.execute(
                        f"""
                        SELECT url, inlink_count_approx, inlink_count_external, anchor_text,
                               discovery_source_type, discovered_from,
                               url_score, url_score_updated_at IS NOT NULL
                        FROM {table}
                        WHERE should_crawl = TRUE
                          AND url_score_updated_at IS NULL
                          AND {MANUAL_PRIORITY_EXCLUDED}
                        ORDER BY first_seen ASC NULLS LAST
                        FOR UPDATE SKIP LOCKED
                        LIMIT %s
                        """,
                        (self.cfg.batch_size,),
                    )
                    fetched = cur.fetchall()
                if not fetched:
                    return 0
                urls = [row[0] for row in fetched]

                scores = self._mgl_live_scores(shard_id, fetched) if self.mgl_live else None
                model = "mgl" if scores is not None else "legacy"
                if scores is None and self.scorer is None and self.mgl_live:
                    # Raising inside Session.begin() rolls back the claim: no row is touched.
                    raise MglScoringUnavailable(f"shard {shard_id}: MGL scoring failed, batch rolled back")
                if scores is None:
                    scores = self._legacy_scores(fetched, urls)
                    # Shadow compare only when MGL is not live: a live batch
                    # skips v2, and a failed live batch would just fail again.
                    if self.shadow_scorer is not None and not self.mgl_live:
                        self._log_shadow(shard_id, fetched, scores)
                rows, touch = [], []
                for row, score in zip(fetched, scores):
                    old = row[6] if len(row) > 6 else None
                    old_scored = bool(row[7]) if len(row) > 7 else False
                    if should_write(old, old_scored, score, self.cfg.score_change_min_dlogit):
                        rows.append((row[0], score))
                    else:
                        touch.append((row[0],))

                # Keep score history compact: the ranker refreshes
                # current.url_score in place and uses url_score_updated_at as
                # the only completion bit.
                if rows:
                    execute_values(
                        cur,
                        f"""
                        UPDATE {table} AS u
                        SET
                            url_score = v.score::double precision,
                            url_score_updated_at = CURRENT_TIMESTAMP
                        FROM (VALUES %s) AS v(url, score)
                        WHERE u.url = v.url
                        """,
                        rows,
                        page_size=len(rows),
                    )
                # Score barely moved: advance only the completion bit, leave
                # url_score (and its offerer index entry) untouched.
                if touch:
                    execute_values(
                        cur,
                        f"""
                        UPDATE {table} AS u
                        SET url_score_updated_at = CURRENT_TIMESTAMP
                        FROM (VALUES %s) AS v(url)
                        WHERE u.url = v.url
                        """,
                        touch,
                        page_size=len(touch),
                    )
                scored = len(rows) + len(touch)

        logger.info(
            "golden_discovery_ranker_v1.score_batch",
            extra={
                "event": "golden_discovery_ranker_v1.score_batch",
                "worker_id": self.cfg.worker_id,
                "shard_id": shard_id,
                "scored_urls": scored,
                "score_writes": len(rows),
                "score_unchanged": len(touch),
                "duration_s": round(time.monotonic() - started, 3),
                "query_variant": ("zero_sweep_v1" if hash_range is not None
                                  else "bounded_claim_cursor_v1" if self.seek_cursor_enabled
                                  else "bounded_claim_once_v2"),
                "model": model,
            },
        )
        return scored

    def _legacy_scores(self, fetched: list, urls: list[str]) -> list[float]:
        # v2 ranker consumes prefetch features (inlink/anchor) via
        # score_many_rows; v1 only needs the URL string. Detect by
        # capability so this path stays drop-in for both.
        if hasattr(self.scorer, "score_many_rows"):
            recs = [
                {
                    "url": row[0],
                    "inlink_count_approx": row[1],
                    "inlink_count_external": row[2],
                    "anchor_text": row[3],
                }
                for row in fetched
            ]
            return self.scorer.score_many_rows(recs)
        return self.scorer.score_many(urls)

    @staticmethod
    def _mgl_recs(fetched: list) -> list[dict]:
        return [
            {
                "url": row[0],
                "inlink_count_approx": row[1],
                "inlink_count_external": row[2],
                "anchor_text": row[3],
                "discovery_source_type": row[4],
                "discovered_from": row[5],
            }
            for row in fetched
        ]

    def _mgl_live_scores(self, shard_id: int, fetched: list) -> Optional[list[float]]:
        """MGL scores to write, or None so the batch falls back to the legacy scorer."""
        try:
            return self.shadow_scorer.score_many_rows(self._mgl_recs(fetched))
        except Exception as e:
            logger.error(
                "golden_discovery_ranker_v1.mgl_live_error",
                extra={
                    "event": "golden_discovery_ranker_v1.mgl_live_error",
                    "worker_id": self.cfg.worker_id,
                    "shard_id": shard_id,
                    "error": str(e),
                    "action": "fallback_legacy" if self.scorer is not None else "rollback",
                },
            )
            return None

    def _log_shadow(self, shard_id: int, fetched: list, scores: list[float]) -> None:
        """Log how the MGL P_self model would rank this batch. Failures are logged, never raised."""
        try:
            recs = self._mgl_recs(fetched)
            shadow = np.asarray(self.shadow_scorer.score_many_rows(recs), dtype=np.float64)
            stats = shadow_stats(np.asarray(scores, dtype=np.float64), shadow)
        except Exception as e:
            logger.error(
                "golden_discovery_ranker_v1.mgl_shadow_error",
                extra={
                    "event": "golden_discovery_ranker_v1.mgl_shadow_error",
                    "worker_id": self.cfg.worker_id,
                    "shard_id": shard_id,
                    "error": str(e),
                },
            )
            return
        logger.info(
            "golden_discovery_ranker_v1.mgl_shadow",
            extra={
                "event": "golden_discovery_ranker_v1.mgl_shadow",
                "worker_id": self.cfg.worker_id,
                "shard_id": shard_id,
                **stats,
            },
        )

    def run_once(self) -> dict[str, int]:
        if self.cfg.zero_sweep_enabled:
            return self._run_zero_sweep_once()
        totals = {"scored_urls": 0, "scored_batches": 0}

        for shard_id in self._shard_ids():
            batches = 0
            while batches < self.cfg.max_batches_per_shard:
                try:
                    count = self._score_batch(shard_id)
                except QueryCanceled:
                    # _score_batch has rolled back before visiting another shard.
                    logger.warning(
                        "golden_discovery_ranker_v1.statement_timeout",
                        extra={"event": "golden_discovery_ranker_v1.statement_timeout",
                               "worker_id": self.cfg.worker_id, "shard_id": shard_id,
                               "statement_timeout_sec": self.cfg.statement_timeout_sec},
                    )
                    break
                except MglScoringUnavailable:
                    # Already logged as mgl_live_error (action=rollback). Move on to the next shard
                    # instead of retrying the same rows in a tight loop.
                    break
                if count == 0:
                    break
                batches += 1
                totals["scored_batches"] += 1
                totals["scored_urls"] += count

        logger.info(
            "golden_discovery_ranker_v1.run_once",
            extra={
                "event": "golden_discovery_ranker_v1.run_once",
                "worker_id": self.cfg.worker_id,
                **totals,
            },
        )
        return totals

    def run_forever(self) -> None:
        while True:
            try:
                self.run_once()
            except Exception as e:
                logger.error(
                    "golden_discovery_ranker_v1.error",
                    extra={
                        "event": "golden_discovery_ranker_v1.error",
                        "worker_id": self.cfg.worker_id,
                        "error": str(e),
                    },
                )
            time.sleep(self.cfg.scan_interval_sec)
