"""Opt-in YugabyteDB tests for the domain_score = 0 sweep, in a private disposable schema.

Set RANKER_CLAIM_TEST_DSN to a YugabyteDB YSQL DSN (yb_hash_code). No production table is touched.
"""
import os
import tempfile
import unittest
import uuid
from datetime import datetime, timedelta, timezone

import psycopg2
from psycopg2 import sql
from psycopg2.extras import execute_values
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from containers.scheduler_control.scorer.service import (
    GoldenDiscoveryRankerConfig, GoldenDiscoveryRankerService,
)

NOW = datetime.now(timezone.utc)
T = (NOW - timedelta(days=1)).isoformat()


@unittest.skipUnless(os.environ.get("RANKER_CLAIM_TEST_DSN"), "set RANKER_CLAIM_TEST_DSN")
class ZeroSweepDatabaseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dsn = os.environ["RANKER_CLAIM_TEST_DSN"]
        cls.admin = psycopg2.connect(cls.dsn)
        cls.admin.autocommit = True
        with cls.admin.cursor() as cur:
            cur.execute("SELECT to_regproc('yb_hash_code') IS NOT NULL")
            if not cur.fetchone()[0]:
                cls.admin.close()
                raise unittest.SkipTest("YugabyteDB only (yb_hash_code)")
            cls.schema = "zero_sweep_test_" + uuid.uuid4().hex[:16]
            cur.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(cls.schema)))
            cls.addClassCleanup(cls._remove_schema)
            cur.execute(sql.SQL("SET search_path TO {}").format(sql.Identifier(cls.schema)))
            cur.execute("""CREATE TABLE domain_state (
                domain_id BIGINT PRIMARY KEY, shard_id INT, domain_score DOUBLE PRECISION)""")
            cur.execute("""CREATE TABLE url_state_current_000 (
                url TEXT PRIMARY KEY, domain_id BIGINT, should_crawl BOOLEAN,
                first_seen TIMESTAMPTZ, url_score DOUBLE PRECISION,
                url_score_updated_at TIMESTAMPTZ, inlink_count_approx BIGINT,
                inlink_count_external BIGINT, anchor_text TEXT,
                discovery_source_type SMALLINT NOT NULL DEFAULT 0,
                discovered_from VARCHAR)""")

    @classmethod
    def _remove_schema(cls):
        try:
            assert cls.schema.startswith("zero_sweep_test_")
            with cls.admin.cursor() as cur:
                cur.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(cls.schema)))
        finally:
            cls.admin.close()

    def setUp(self):
        self.conns = []
        self.state = tempfile.mkdtemp(prefix="zero-sweep-")
        old, new = NOW - timedelta(days=10), NOW - timedelta(hours=1)
        with self.admin.cursor() as cur:
            cur.execute("DELETE FROM url_state_current_000"); cur.execute("DELETE FROM domain_state")
            # 1: golden domain (steering backfill), 2: score 0, 3: no domain_state row
            execute_values(cur, "INSERT INTO domain_state VALUES %s", [(1, 0, 0.8), (2, 0, 0.0)])
            rows = []
            for d in (1, 2, 3):
                for i in range(40):
                    rows.append((f"https://zs.invalid/{d}/{i:03d}", d, True, NOW - timedelta(days=30), .2, old, i, 0, f"a{d}{i}"))
            execute_values(cur, "INSERT INTO url_state_current_000 VALUES %s", rows)
            # Ineligible variants in the score-0 domains
            cur.execute("UPDATE url_state_current_000 SET url_score_updated_at=%s WHERE url LIKE 'https://zs.invalid/2/00%%'", (new,))  # rescored after T: 2/000-009
            cur.execute("UPDATE url_state_current_000 SET should_crawl=FALSE WHERE url='https://zs.invalid/2/010'")
            cur.execute("UPDATE url_state_current_000 SET url_score=3.0 WHERE url='https://zs.invalid/2/011'")
            cur.execute("UPDATE url_state_current_000 SET first_seen=NOW() WHERE url='https://zs.invalid/3/000'")  # younger than min_age
            cur.execute("UPDATE url_state_current_000 SET url_score_updated_at=NULL WHERE url='https://zs.invalid/3/001'")  # never scored: eligible
        self.expected = ({f"https://zs.invalid/2/{i:03d}" for i in range(12, 40)}
                         | {f"https://zs.invalid/3/{i:03d}" for i in range(1, 40)})

    def tearDown(self):
        for c in self.conns:
            c.rollback(); c.close()

    def conn(self):
        c = psycopg2.connect(self.dsn)
        c.set_session(isolation_level="READ COMMITTED", autocommit=True)
        with c.cursor() as cur:
            cur.execute(sql.SQL("SET search_path TO {}").format(sql.Identifier(self.schema)))
        c.autocommit = False
        self.conns.append(c)
        return c

    def svc(self, batch=1000, **kw):
        cfg = dict(total_shards=1, num_workers=400, worker_id=200, batch_size=batch, scan_interval_sec=60,
                   max_batches_per_shard=4, domain_priority_steering_enabled=True, rescore_ttl_days=5,
                   min_age_days=3, rescore_before=T, zero_sweep_enabled=True, zero_sweep_first_worker_id=200,
                   zero_sweep_workers=1, zero_sweep_state_dir=self.state)
        cfg.update(kw)
        return GoldenDiscoveryRankerService(GoldenDiscoveryRankerConfig(**cfg), Session=None, scorer=None)

    def claim(self, lo, hi, batch=1000):
        c = self.conn()
        with c.cursor() as cur:
            rows = self.svc(batch)._claim_zero_sweep(cur, 0, lo, hi)
        c.rollback()
        return [r[0] for r in rows]

    def test_claims_exactly_the_pending_score_zero_rows(self):
        got = self.claim(0, 65536)
        self.assertEqual(len(got), len(set(got)))
        self.assertEqual(set(got), self.expected)

    def test_hash_slices_cover_the_range_without_gaps_or_overlap(self):
        got = []
        for lo in range(0, 65536, 1024):
            got += self.claim(lo, lo + 1024)
        self.assertEqual(len(got), len(set(got)))
        self.assertEqual(set(got), self.expected)

    def test_disjoint_from_the_steering_backfill(self):
        c = self.conn()
        with c.cursor() as cur:
            steering = {r[0] for r in GoldenDiscoveryRankerService(GoldenDiscoveryRankerConfig(
                total_shards=1, num_workers=1, worker_id=0, batch_size=1000, scan_interval_sec=60,
                max_batches_per_shard=1, domain_priority_steering_enabled=True, rescore_ttl_days=5,
                min_age_days=3, rescore_before=T), Session=None, scorer=None)._claim_steering_batch(cur, 0)}
        c.rollback()
        self.assertEqual(steering, {f"https://zs.invalid/1/{i:03d}" for i in range(40)})
        self.assertFalse(steering & set(self.claim(0, 65536)))

    def test_locked_rows_are_skipped_and_reported_short(self):
        blocker = self.conn()
        with blocker.cursor() as cur:
            cur.execute("SELECT url FROM url_state_current_000 WHERE url='https://zs.invalid/2/020' FOR UPDATE")
        c = self.conn(); svc = self.svc()
        with c.cursor() as cur:
            got = {r[0] for r in svc._claim_zero_sweep(cur, 0, 0, 65536)}
        self.assertEqual(got, self.expected - {"https://zs.invalid/2/020"})
        self.assertTrue(svc._zero_sweep_short)

    def test_full_sweep_scores_every_pending_row_once_and_marks_chunks(self):
        class Mgl:
            def score_many_rows(self, rows): return [.9] * len(rows)
        engine = create_engine(self.dsn.replace("postgresql://", "postgresql+psycopg2://", 1),
                               connect_args={"options": f"-c search_path={self.schema}"})
        try:
            svc = self.svc(batch=10, zero_sweep_chunk_width=16384, zero_sweep_hash_width=1024)
            svc.Session = sessionmaker(bind=engine); svc.shadow_scorer = Mgl(); svc.mgl_live = True
            first = svc.run_once()
            self.assertEqual(first["scored_urls"], len(self.expected))
            self.assertEqual(first["chunks_done"], 4)
            self.assertEqual(sorted(os.listdir(self.state)), [f"chunk_{i:04d}.done" for i in range(4)])
            with self.admin.cursor() as cur:
                cur.execute("SELECT url FROM url_state_current_000 WHERE url_score = .9")
                self.assertEqual({r[0] for r in cur.fetchall()}, self.expected)
            # Marked chunks are skipped; with markers removed nothing is left to score.
            self.assertEqual(svc.run_once()["scored_urls"], 0)
            for f in os.listdir(self.state):
                os.remove(os.path.join(self.state, f))
            self.assertEqual(svc.run_once()["scored_urls"], 0)
        finally:
            engine.dispose()


@unittest.skipUnless(os.environ.get("RANKER_CLAIM_TEST_DSN"), "set RANKER_CLAIM_TEST_DSN")
class ZeroSweepRecentWindowDatabaseTest(ZeroSweepDatabaseTest):
    """zero_sweep_recent_before = T2: also rows first seen in [T, T2) scored before T2, any domain."""

    def setUp(self):
        super().setUp()
        self.t2 = (NOW - timedelta(hours=2)).isoformat()
        t_plus = NOW - timedelta(hours=20)          # between T (now-1d) and T2 (now-2h)
        late = NOW - timedelta(hours=1)             # after T2
        rows = []
        for d in (1, 2, 3):
            for i in range(10):
                rows.append((f"https://zs.invalid/new{d}/{i:03d}", d, True, t_plus, .2, t_plus, i, 0, f"n{d}{i}"))
        with self.admin.cursor() as cur:
            execute_values(cur, "INSERT INTO url_state_current_000 VALUES %s", rows)
            # rescored with MGL after T2 -> skip
            cur.execute("UPDATE url_state_current_000 SET url_score_updated_at=%s WHERE url=%s", (late, "https://zs.invalid/new1/000"))
            # first seen after T2 -> skip
            cur.execute("UPDATE url_state_current_000 SET first_seen=%s WHERE url=%s", (late, "https://zs.invalid/new1/001"))
            # manual priority / not crawlable -> skip
            cur.execute("UPDATE url_state_current_000 SET url_score=3.0 WHERE url=%s", ("https://zs.invalid/new1/002",))
            cur.execute("UPDATE url_state_current_000 SET should_crawl=FALSE WHERE url=%s", ("https://zs.invalid/new2/000",))
            # first seen before T, scored after T (what the steering backfill writes) -> skip
            cur.execute("UPDATE url_state_current_000 SET url_score_updated_at=%s WHERE url=%s", (t_plus, "https://zs.invalid/1/000"))
            cur.execute("UPDATE url_state_current_000 SET url_score_updated_at=%s WHERE url=%s", (t_plus, "https://zs.invalid/2/039"))
            # never scored, first seen in the window -> claim
            cur.execute("UPDATE url_state_current_000 SET url_score_updated_at=NULL WHERE url=%s", ("https://zs.invalid/new1/003",))
        self.expected = (self.expected - {"https://zs.invalid/2/039"}) | {
            f"https://zs.invalid/new{d}/{i:03d}" for d in (1, 2, 3) for i in range(10)
        } - {"https://zs.invalid/new1/000", "https://zs.invalid/new1/001", "https://zs.invalid/new1/002",
             "https://zs.invalid/new2/000"}
        # Prod runs with min_age_days 0. url(3,0) (first seen after T2, unregistered domain,
        # score older than T) then passes the age gate and is claimed by the score-0 branch.
        self.expected |= {"https://zs.invalid/3/000"}

    def svc(self, batch=1000, **kw):
        kw.setdefault("zero_sweep_recent_before", self.t2)
        kw.setdefault("min_age_days", 0)
        return super().svc(batch, **kw)

    def test_disjoint_from_the_steering_backfill(self):
        # The steering backfill (rescore_before = T) only takes rows scored before T.
        c = self.conn()
        with c.cursor() as cur:
            steering = {r[0] for r in GoldenDiscoveryRankerService(GoldenDiscoveryRankerConfig(
                total_shards=1, num_workers=1, worker_id=0, batch_size=1000, scan_interval_sec=60,
                max_batches_per_shard=1, domain_priority_steering_enabled=True, rescore_ttl_days=5,
                min_age_days=0, rescore_before=T), Session=None, scorer=None)._claim_steering_batch(cur, 0)}
        c.rollback()
        self.assertEqual(steering, {f"https://zs.invalid/1/{i:03d}" for i in range(1, 40)} | {"https://zs.invalid/new1/003"})
        # Only the never-scored window row may be claimed by both; the claim's SKIP LOCKED and
        # recheck keep it from being scored twice.
        self.assertEqual(steering & set(self.claim(0, 65536)), {"https://zs.invalid/new1/003"})

    def test_without_window_the_new_rows_are_not_claimed(self):
        # Their scores were written after T, so only the window branch reaches them.
        c = self.conn()
        with c.cursor() as cur:
            got = {r[0] for r in self.svc(zero_sweep_recent_before=None)._claim_zero_sweep(cur, 0, 0, 65536)}
        c.rollback()
        self.assertFalse({u for u in got if "/new" in u})
        self.assertNotIn("https://zs.invalid/2/039", got)


@unittest.skipUnless(os.environ.get("RANKER_CLAIM_TEST_DSN"), "set RANKER_CLAIM_TEST_DSN")
class ZeroSweepAllDomainsDatabaseTest(ZeroSweepDatabaseTest):
    """zero_sweep_all_domains: rows scored before T in ANY domain, domain_score > 0 included."""

    def setUp(self):
        super().setUp()
        new = NOW - timedelta(hours=1)
        with self.admin.cursor() as cur:
            # Ineligible variants in the golden (domain_score 0.8) domain
            cur.execute("UPDATE url_state_current_000 SET url_score_updated_at=%s WHERE url LIKE 'https://zs.invalid/1/00%%'", (new,))  # rescored after T: 1/000-009
            cur.execute("UPDATE url_state_current_000 SET should_crawl=FALSE WHERE url='https://zs.invalid/1/010'")
            cur.execute("UPDATE url_state_current_000 SET url_score=3.0 WHERE url='https://zs.invalid/1/011'")
            cur.execute("UPDATE url_state_current_000 SET url_score_updated_at=NULL WHERE url='https://zs.invalid/1/012'")  # never scored: eligible
        self.golden = {f"https://zs.invalid/1/{i:03d}" for i in range(12, 40)}
        self.expected |= self.golden

    def svc(self, batch=1000, **kw):
        kw.setdefault("zero_sweep_all_domains", True)
        return super().svc(batch, **kw)

    def test_disjoint_from_the_steering_backfill(self):
        # Not disjoint by design: the sweep takes over the steering backfill's rows (minus the
        # never-scored one, which the steering claim leaves out without include_unscored).
        c = self.conn()
        with c.cursor() as cur:
            steering = {r[0] for r in GoldenDiscoveryRankerService(GoldenDiscoveryRankerConfig(
                total_shards=1, num_workers=1, worker_id=0, batch_size=1000, scan_interval_sec=60,
                max_batches_per_shard=1, domain_priority_steering_enabled=True, rescore_ttl_days=5,
                min_age_days=3, rescore_before=T), Session=None, scorer=None)._claim_steering_batch(cur, 0)}
        c.rollback()
        self.assertEqual(steering, self.golden)
        self.assertLessEqual(steering, set(self.claim(0, 65536)))

    def test_without_flag_golden_rows_are_not_claimed(self):
        c = self.conn()
        with c.cursor() as cur:
            got = {r[0] for r in self.svc(zero_sweep_all_domains=False)._claim_zero_sweep(cur, 0, 0, 65536)}
        c.rollback()
        self.assertFalse(got & self.golden)
        self.assertEqual(got, self.expected - self.golden)

    def test_row_locked_by_the_steering_backfill_is_skipped_and_chunk_left_unfinished(self):
        blocker = self.conn()
        with blocker.cursor() as cur:  # a steering worker holding its claim
            cur.execute("SELECT url FROM url_state_current_000 WHERE url='https://zs.invalid/1/020' FOR UPDATE")
        c = self.conn(); svc = self.svc()
        with c.cursor() as cur:
            got = {r[0] for r in svc._claim_zero_sweep(cur, 0, 0, 65536)}
        self.assertEqual(got, self.expected - {"https://zs.invalid/1/020"})
        self.assertTrue(svc._zero_sweep_short)
