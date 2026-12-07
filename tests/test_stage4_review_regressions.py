"""Regression checks for the Stage 4 review corrections.

Run from the repository root with either:
    python -m unittest discover -s tests -p 'test_stage4_review_regressions.py' -v
    python -m pytest tests/test_stage4_review_regressions.py -q

Only small constructed inputs are used; no Drive data are needed.
"""
from dataclasses import replace
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import pack, search
import stage4_pack_assembly as stage4


def config(random_starts=0):
    return search.SearchConfig(
        n_random_starts=random_starts, max_sweeps=30, sa_enabled=False,
    )


def toy_samples():
    """Six cells with three different, finite scenario trajectories."""
    rng = np.random.default_rng(74)
    rates = rng.uniform(.10, .20, size=(6, 3, 1))
    q = 2.05 - rates * np.arange(10)[None, None, :]
    q += rng.normal(0., .025, size=q.shape)
    q = np.minimum.accumulate(q, axis=2)
    q[:, :, -1] = .9
    return q.astype(np.float32)


def reference_values(q, cells, n_vec, threshold=1.44):
    """Slow pack-local finite-window oracle, independent of the scorer."""
    q = np.asarray(q, dtype=np.float32)
    starts = np.asarray(n_vec, dtype=int) // 5
    values = []
    for s in range(q.shape[1]):
        room = min(q.shape[2] - starts[i] for i in cells)
        total = 0.
        for k in range(room):
            minimum = min(float(q[i, s, starts[i] + k]) for i in cells)
            if minimum < threshold:
                break
            total += minimum
        values.append(5 * total)
    return np.asarray(values)


class PackHorizonRegressions(unittest.TestCase):
    def setUp(self):
        self.c = np.asarray([
            [2.] * 8 + [1.] * 4,
            [2.] * 8 + [1.] * 4,
            [1.] * 12,
        ])
        self.q = self.c[:, None, :]

    def test_sample_score_ignores_unused_cells_diagnostic_length(self):
        for unused_budget in (10, 40):
            with self.subTest(unused_budget=unused_budget):
                nv = np.asarray([10, 10, unused_budget])
                scorer = stage4.SampleScorer(self.q, nv, fast=False)
                self.assertEqual(scorer.pack([0, 1]), 60.)

    def test_common_fast_score_matches_plain_pack_with_heterogeneous_budgets(self):
        for unused_budget in (10, 40):
            with self.subTest(unused_budget=unused_budget):
                nv = np.asarray([10, 10, unused_budget])
                expected = pack.pack_value(self.c, [0, 1], nv, 1.44)
                self.assertEqual(expected, 60.)
                self.assertEqual(pack.PackScorer(self.c, nv, 1.44).pack([0, 1]), expected)

    def test_censored_sample_pack_uses_its_own_available_window(self):
        q = np.asarray([[2.] * 12, [2.] * 12, [1.] * 12])[:, None, :]
        nv = np.asarray([10, 10, 40])
        scorer = stage4.SampleScorer(q, nv, fast=False)
        # Used cells have 10 remaining columns, irrespective of the unused row.
        self.assertEqual(scorer.pack([0, 1]), 100.)

    def test_pack_with_different_member_windows_stops_at_shortest_member(self):
        q = np.full((2, 2, 6), 2., dtype=np.float32)
        scorer = stage4.SampleScorer(q, [0, 10], fast=False)
        np.testing.assert_array_equal(scorer.per_sample([0, 1]), [40., 40.])

    def test_common_scorer_still_raises_for_genuinely_censored_pack(self):
        c = np.full((2, 6), 2.)
        with self.assertRaises(ValueError):
            pack.PackScorer(c, [0, 10], 1.44).pack([0, 1])

    def test_small_scenario_values_match_pack_local_reference(self):
        q = toy_samples()
        nv = np.asarray([0, 5, 10, 0, 10, 5])
        scorer = stage4.SampleScorer(q, nv, fast=False)
        for cells in ([0, 1], [0, 3], [2, 4], [1, 5]):
            with self.subTest(cells=cells):
                np.testing.assert_allclose(
                    scorer.per_sample(cells), reference_values(q, cells, nv),
                    rtol=1e-12, atol=1e-12,
                )


class ScorerContractRegressions(unittest.TestCase):
    def setUp(self):
        self.q = np.tile([2., 2., 1.], (2, 1))[:, None, :].astype(np.float32)
        self.nv = np.zeros(2, dtype=int)

    def call_expected(self, q, nv, scorer, **kwargs):
        return stage4.assemble_expected(
            q, nv, 2, config(), np.random.default_rng(3),
            scorer=scorer, **kwargs,
        )

    def test_stale_capacity_array_is_rejected(self):
        scorer = stage4.SampleScorer(self.q, self.nv, fast=False)
        changed = np.tile([3., 3., 1.], (2, 1))[:, None, :]
        with self.assertRaises(ValueError):
            self.call_expected(changed, self.nv, scorer)

    def test_stale_diagnostic_lengths_are_rejected(self):
        scorer = stage4.SampleScorer(self.q, self.nv, fast=False)
        with self.assertRaises(ValueError):
            self.call_expected(self.q, np.full(2, 5), scorer)

    def test_stale_threshold_is_rejected(self):
        scorer = stage4.SampleScorer(self.q, self.nv, fast=False)
        with self.assertRaises(ValueError):
            self.call_expected(self.q, self.nv, scorer, thr=1.6)

    def test_same_contents_scorer_can_be_reused(self):
        scorer = stage4.SampleScorer(self.q, self.nv, fast=False)
        result = self.call_expected(self.q.copy(), self.nv.copy(), scorer)
        self.assertEqual(result.value, 20.)

    def test_nonfinite_inputs_are_rejected(self):
        for bad in (np.nan, np.inf, -np.inf):
            with self.subTest(bad=bad):
                changed = self.q.copy()
                changed[0, 0, 0] = bad
                with self.assertRaises(ValueError):
                    stage4.SampleScorer(changed, self.nv, fast=False)


class AssignmentAndDiagnosticsRegressions(unittest.TestCase):
    def test_reported_censor_fraction_belongs_to_final_assignment(self):
        q = np.asarray([
            [2.] * 6, [2.] * 6,
            *([[2., 2., 1., 1., 1., 1.]] * 4),
        ], dtype=np.float32)[:, None, :]
        result = stage4.assemble_expected(
            q, np.zeros(6, int), 2, config(), np.random.default_rng(123),
            scorer=stage4.SampleScorer(q, np.zeros(6, int), fast=False),
        )
        self.assertAlmostEqual(result.value, 100.)
        self.assertAlmostEqual(result.censored_pack_frac, 1/3)

    def test_named_equal_value_starts_are_order_independent(self):
        q = np.tile([2., 2., 1.], (4, 1))[:, None, :]
        a = np.asarray([0, 0, 1, 1])
        b = np.asarray([0, 1, 0, 1])
        results = []
        for extras in ((('a', a), ('b', b)), (('b', b), ('a', a))):
            results.append(stage4.assemble_expected(
                q, np.zeros(4, int), 2, config(), np.random.default_rng(123),
                extra_starts=extras,
            ))
        self.assertEqual(results[0].value, results[1].value)
        np.testing.assert_array_equal(results[0].labels, results[1].labels)

    def test_warm_stream_does_not_change_when_random_starts_are_added(self):
        q = toy_samples()
        warm = np.asarray([0, 1, 2, 0, 1, 2])
        results = [stage4.assemble_expected(
            q, np.zeros(6, int), 2, config(count), np.random.default_rng(123),
            extra_starts=(("warm", warm),),
        ) for count in (0, 2)]
        self.assertEqual(results[0].search.seed, results[1].search.seed)
        first = {r.kind: r for r in results[0].search.starts}
        second = {r.kind: r for r in results[1].search.starts}
        for name in ("warm", "sorted_teol"):
            with self.subTest(start=name):
                np.testing.assert_array_equal(first[name].labels, second[name].labels)
                self.assertEqual(first[name].value, second[name].value)
        self.assertGreaterEqual(results[1].value, results[0].value)

    def test_explicit_annealing_is_rejected(self):
        q = np.tile([2., 2., 1.], (2, 1))[:, None, :]
        with self.assertRaises(ValueError):
            stage4.assemble_expected(
                q, [0, 0], 2, replace(config(), sa_enabled=True),
                np.random.default_rng(3),
            )

    def test_omitted_config_uses_safe_no_annealing_default(self):
        q = np.tile([2., 2., 1.], (2, 1))[:, None, :]
        original = search.best_of

        def check(starts, objective, pack_size, cfg=None, *args, **kwargs):
            self.assertIsNotNone(cfg)
            self.assertFalse(cfg.sa_enabled)
            return original(starts, objective, pack_size, cfg, *args, **kwargs)

        with patch.object(search, "best_of", side_effect=check):
            result = stage4.assemble_expected(q, [0, 0], 2, rng=np.random.default_rng(3))
        self.assertEqual(result.value, 20.)


class PerScenarioRegressions(unittest.TestCase):
    def setUp(self):
        self.q = toy_samples()
        self.nv = np.zeros(6, int)
        self.a_star = np.asarray([0, 0, 1, 1, 2, 2])

    def test_scenario_search_never_worsens_a_star(self):
        result = stage4.assemble_per_sample(
            self.q, self.nv, 2, self.a_star, config(), np.random.default_rng(6),
            workers=1,
        )
        self.assertEqual(result.labels.shape, (3, 6))
        self.assertTrue(np.all(result.v_best >= result.v_star - 1e-10))
        scorer = stage4.SampleScorer(self.q, self.nv, fast=False)
        np.testing.assert_allclose(result.v_star, scorer.labels_per_sample(self.a_star))
        for labels in result.labels:
            pack.check_labels(labels, 2, n_cells=6)

    def test_oracle_including_method_never_worsens_true_value(self):
        truth = self.q[:, 0, :]
        n_vec = np.array([0, 5, 10, 0, 5, 10])
        oracle = stage4.assemble_oracle(
            truth, n_vec, 2, config(), np.random.default_rng(17),
            extra_starts=(("method", self.a_star),),
        )
        actual = pack.labels_value(truth, self.a_star, n_vec, 1.44)
        self.assertGreaterEqual(oracle.value, actual - 1e-10)
        for candidate in oracle.candidates:
            pack.check_labels(candidate, 2, n_cells=6)

    def test_absolute_and_relative_regret_have_explicit_units(self):
        result = stage4.PerSampleResult(
            labels=np.empty((3, 0), dtype=int),
            v_best=np.array([10., 20., 0.]), v_star=np.array([8., 10., 0.]),
        )
        np.testing.assert_array_equal(result.regret, [2., 10., 0.])
        np.testing.assert_array_equal(result.relative_regret, [.2, .5, 0.])

    def test_worker_count_does_not_change_results(self):
        self.nv = np.array([0, 5, 10, 0, 5, 10])
        a = stage4.assemble_per_sample(
            self.q, self.nv, 2, self.a_star, config(), np.random.default_rng(6),
            workers=1,
        )
        b = stage4.assemble_per_sample(
            self.q, self.nv, 2, self.a_star, config(), np.random.default_rng(6),
            workers=2,
        )
        np.testing.assert_array_equal(a.labels, b.labels)
        np.testing.assert_array_equal(a.v_best, b.v_best)
        np.testing.assert_array_equal(a.v_star, b.v_star)

    def test_invalid_scenario_counts_are_rejected(self):
        for count in (0, -1, 4):
            with self.subTest(count=count):
                with self.assertRaises(ValueError):
                    stage4.assemble_per_sample(
                        self.q, self.nv, 2, self.a_star, config(),
                        np.random.default_rng(6), n_scenarios=count,
                    )

    @unittest.skipUnless(stage4._HAVE_NUMBA, "Numba is not installed")
    def test_numba_matches_numpy_with_heterogeneous_horizons(self):
        nv = np.asarray([0, 5, 10, 0, 10, 5])
        a = stage4.SampleScorer(self.q, nv, fast=False)
        b = stage4.SampleScorer(self.q, nv, fast=True)
        for cells in ([0, 1], [2, 4], [3, 5]):
            with self.subTest(cells=cells):
                np.testing.assert_allclose(a.per_sample(cells), b.per_sample(cells),
                                           rtol=1e-12, atol=1e-12)


if __name__ == "__main__":
    unittest.main()


class AstarLabelsRegression(unittest.TestCase):
    def test_per_sample_returns_astar_start_labels(self):
        q = toy_samples()
        a_star = np.asarray([0, 0, 1, 1, 2, 2])
        res = stage4.assemble_per_sample(q, np.zeros(6, int), 2, a_star, config(),
                                         np.random.default_rng(6), workers=1)
        self.assertEqual(res.astar_labels.shape, (3, 6))
        scorer = stage4.SampleScorer(q, np.zeros(6, int), fast=False)
        for s, lab in enumerate(res.astar_labels):
            pack.check_labels(lab, 2, n_cells=6)
            # A*에서 출발한 교환 탐색은 그 시나리오에서 A*보다 나빠지지 않는다
            one = stage4.SampleScorer(q[:, s:s + 1], np.zeros(6, int), fast=False)
            self.assertGreaterEqual(one.labels(lab), one.labels(a_star) - 1e-9)
            self.assertLessEqual(one.labels(lab), res.v_best[s] + 1e-9)
