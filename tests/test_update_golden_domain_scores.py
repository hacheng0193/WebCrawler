"""Unit tests for scripts.update_golden_domain_scores."""
import sys
from pathlib import Path

# Make scripts/ importable so the module's top-level `from constants` works
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import importlib.util

_MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "update_golden_domain_scores.py"
_spec = importlib.util.spec_from_file_location("update_golden_domain_scores", _MODULE_PATH)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

classify_tiers = _mod.classify_tiers
collapse_to_domain_keys = _mod.collapse_to_domain_keys


def test_classify_tiers_all_batches_goes_to_t0():
    t0, t1, t2 = classify_tiers(
        {"a.com": {1, 2, 3, 4, 5}},
        [1, 2, 3, 4, 5],
    )
    assert t0 == {"a.com"}
    assert t1 == set()
    assert t2 == set()


def test_classify_tiers_last_two_consecutive_goes_to_t1():
    t0, t1, t2 = classify_tiers(
        {"a.com": {4, 5}},  # last two only
        [1, 2, 3, 4, 5],
    )
    assert t0 == set()
    assert t1 == {"a.com"}
    assert t2 == set()


def test_classify_tiers_partial_history_goes_to_t2():
    t0, t1, t2 = classify_tiers(
        {"a.com": {2, 3}},  # not last two, not all
        [1, 2, 3, 4, 5],
    )
    assert t0 == set()
    assert t1 == set()
    assert t2 == {"a.com"}


def test_classify_tiers_t1_does_not_overlap_t0():
    # Domain in ALL batches qualifies for both, but goes to T0 (highest).
    t0, t1, t2 = classify_tiers(
        {"a.com": {1, 2, 3, 4, 5}, "b.com": {4, 5}},
        [1, 2, 3, 4, 5],
    )
    assert t0 == {"a.com"}
    assert t1 == {"b.com"}
    assert "a.com" not in t1
    assert "a.com" not in t2


def test_classify_tiers_t1_requires_both_last_two():
    # Has last batch only — not T1, goes to T2.
    t0, t1, t2 = classify_tiers(
        {"a.com": {5}},
        [1, 2, 3, 4, 5],
    )
    assert t0 == set()
    assert t1 == set()
    assert t2 == {"a.com"}


def test_classify_tiers_t1_when_t0_extended_subset():
    # 4 and 5 plus extras — still goes to T0 if it's ALL batches; else T1.
    t0, t1, t2 = classify_tiers(
        {"a.com": {3, 4, 5}, "b.com": {1, 3, 4, 5}},
        [1, 2, 3, 4, 5],
    )
    # a.com missing 1,2 -> not T0; has 4,5 -> T1
    # b.com missing 2 -> not T0; has 4,5 -> T1
    assert t0 == set()
    assert t1 == {"a.com", "b.com"}


def test_classify_tiers_empty_batch_history_returns_empty():
    t0, t1, t2 = classify_tiers({"a.com": {1}}, [])
    assert t0 == set()
    assert t1 == set()
    assert t2 == set()


def test_classify_tiers_single_batch_history():
    # Only batch [1] exists. last_two would be {1}, so T1 requires presence in {1}.
    # T0 also requires {1}. Both match, T0 wins.
    t0, t1, t2 = classify_tiers({"a.com": {1}}, [1])
    assert t0 == {"a.com"}
    assert t1 == set()


def test_classify_tiers_t3_implicit_not_in_any_set():
    # Empty presence: not in any returned set
    t0, t1, t2 = classify_tiers(
        {"a.com": set()},
        [1, 2, 3, 4, 5],
    )
    assert t0 == set()
    assert t1 == set()
    assert t2 == set()


def test_collapse_to_domain_keys_collapses_non_split_subdomains():
    # Without split_subdomains, en.wikipedia.org and ja.wikipedia.org both
    # collapse to wikipedia.org.
    raw = {
        "en.wikipedia.org": {1, 2},
        "ja.wikipedia.org": {3, 4},
        "wikipedia.org": {5},
    }
    out = collapse_to_domain_keys(raw, split_subdomains=set())
    assert out == {"wikipedia.org": {1, 2, 3, 4, 5}}


def test_collapse_to_domain_keys_preserves_split_subdomains():
    # When en.wikipedia.org is listed in split_subdomains it must be kept as-is.
    raw = {
        "en.wikipedia.org": {1, 2},
        "ja.wikipedia.org": {3, 4},
        "wikipedia.org": {5},
    }
    out = collapse_to_domain_keys(raw, split_subdomains={"en.wikipedia.org"})
    assert out == {
        "en.wikipedia.org": {1, 2},
        "wikipedia.org": {3, 4, 5},  # ja.* collapses since not in split set
    }


# --- empty metric batches (batch 22 on 2026-11-16, batches 10-17) ----------

nonempty_batch_ids = _mod.nonempty_batch_ids
include_empty_batches_from_env = _mod.include_empty_batches_from_env

# Real metricdb shape on 2026-11-22: batches 10-17 and 22 have no queries.
_PROD_BATCHES = list(range(1, 23))
_PROD_EMPTY = [10, 11, 12, 13, 14, 15, 16, 17, 22]
_PROD_NONEMPTY = [b for b in _PROD_BATCHES if b not in _PROD_EMPTY]


def _prod_like_domains():
    return {
        "wikipedia.org": set(_PROD_NONEMPTY),        # every non-empty batch
        "espn.com": {1, 5, 18, 19, 20, 21},          # last two non-empty
        "news.example": {3, 20},                      # only one of last two
        "old.example": {2, 4},                        # stale
    }


def test_nonempty_batch_ids_drops_batches_without_domains():
    kept, empty = nonempty_batch_ids(_PROD_BATCHES, _prod_like_domains())
    assert kept == _PROD_NONEMPTY
    assert empty == _PROD_EMPTY


def test_prod_shape_regression_empty_latest_batch_keeps_t0_t1():
    # Before the fix: batch 22 counted -> T0 and T1 impossible, all 0.8.
    domains = _prod_like_domains()
    t0, t1, _ = classify_tiers(domains, _PROD_BATCHES)
    assert t0 == set() and t1 == set()

    kept, _ = nonempty_batch_ids(_PROD_BATCHES, domains)
    t0, t1, t2 = classify_tiers(domains, kept)
    assert t0 == {"wikipedia.org"}
    assert t1 == {"espn.com"}                      # in b20 and b21
    assert t2 == {"news.example", "old.example"}


def test_empty_batch_cannot_change_any_tier():
    # Invariant: appending empty batches (anywhere, by id) leaves every
    # domain's tier exactly as if those batches did not exist.
    domains = _prod_like_domains()
    baseline = classify_tiers(domains, _PROD_NONEMPTY)
    for extra in ([22], [22, 23], [10, 11, 22], [0]):
        ids = sorted(set(_PROD_NONEMPTY) | set(extra))
        kept, empty = nonempty_batch_ids(ids, domains)
        assert set(empty) == set(extra)
        assert classify_tiers(domains, kept) == baseline


def test_single_nonempty_batch_puts_all_in_t0_and_none_in_t1():
    domains = {"a.com": {7}, "b.com": {7}}
    kept, empty = nonempty_batch_ids([6, 7, 8], domains)
    assert kept == [7] and empty == [6, 8]
    t0, t1, t2 = classify_tiers(domains, kept)
    assert t0 == {"a.com", "b.com"}
    assert t1 == set() and t2 == set()


def test_no_nonempty_batches_yields_no_tiers():
    kept, empty = nonempty_batch_ids([1, 2], {})
    assert kept == [] and empty == [1, 2]
    assert classify_tiers({}, kept) == (set(), set(), set())


def test_kill_switch_env(monkeypatch):
    monkeypatch.delenv("GOLDEN_TIER_INCLUDE_EMPTY_BATCHES", raising=False)
    assert include_empty_batches_from_env() is False
    for v in ("1", "true", "YES", "on"):
        monkeypatch.setenv("GOLDEN_TIER_INCLUDE_EMPTY_BATCHES", v)
        assert include_empty_batches_from_env() is True
    for v in ("", "0", "false", "no"):
        monkeypatch.setenv("GOLDEN_TIER_INCLUDE_EMPTY_BATCHES", v)
        assert include_empty_batches_from_env() is False
