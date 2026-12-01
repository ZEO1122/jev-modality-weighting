"""Unit tests for the synthetic weighting demo (standard library only)."""

import contextlib
import io
import os
import sys
import unittest

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'demo')
)

import weighting as w  # noqa: E402


class ExpectedScoreTests(unittest.TestCase):
    def test_probability_weighted_mean_of_indices(self):
        self.assertAlmostEqual(w.expected_score((0.05, 0.10, 0.35, 0.50)), 2.30)
        self.assertEqual(w.expected_score((1.0, 0.0, 0.0, 0.0)), 0.0)
        self.assertEqual(w.expected_score((0.0, 0.0, 0.0, 1.0)), 3.0)

    def test_rejects_invalid_distributions(self):
        with self.assertRaises(ValueError):
            w.expected_score((0.5, 0.5, 0.5, 0.5))
        with self.assertRaises(ValueError):
            w.expected_score((0.5, 0.5))
        with self.assertRaises(ValueError):
            w.expected_score((1.2, -0.2, 0.0, 0.0))


class ScoreMultiplierTests(unittest.TestCase):
    def test_multipliers_sum_to_three_and_stay_in_range(self):
        for slot in w.SYNTHETIC_SLOTS:
            scores = {m: w.expected_score(slot['criteria'][m]) for m in w.MODALITIES}
            multipliers, _ = w.gated_score_multipliers(
                scores, slot['sufficiency'], slot['eligible']
            )
            self.assertAlmostEqual(sum(multipliers.values()), 3.0)
            for value in multipliers.values():
                self.assertGreaterEqual(value, 0.0)
                self.assertLessEqual(value, 3.0)

    def test_first_synthetic_slot_values(self):
        slot = w.SYNTHETIC_SLOTS[0]
        scores = {m: w.expected_score(slot['criteria'][m]) for m in w.MODALITIES}
        multipliers, status = w.gated_score_multipliers(
            scores, slot['sufficiency'], slot['eligible']
        )
        self.assertEqual(status, w.WEIGHTED)
        self.assertAlmostEqual(multipliers['T'], 6.9 / 5.1)
        self.assertAlmostEqual(multipliers['A'], 1.0)
        self.assertAlmostEqual(multipliers['V'], 3.3 / 5.1)

    def test_equal_scores_give_unit_multipliers(self):
        result = w.scores_to_multipliers({'T': 1.7, 'A': 1.7, 'V': 1.7})
        for value in result.values():
            self.assertAlmostEqual(value, 1.0)

    def test_single_nonzero_score_reaches_upper_bound(self):
        result = w.scores_to_multipliers({'T': 2.0, 'A': 0.0, 'V': 0.0})
        self.assertEqual(result, {'T': 3.0, 'A': 0.0, 'V': 0.0})

    def test_quoted_case_study_values_match_equation_one(self):
        result, status = w.gated_score_multipliers(
            w.PUBLISHED_CASE_SCORES, w.PUBLISHED_CASE_SUFFICIENCY
        )
        self.assertEqual(status, w.WEIGHTED)
        for m in w.MODALITIES:
            self.assertEqual(round(result[m], 2), w.PUBLISHED_CASE_WEIGHTS[m])

    def test_zero_denominator(self):
        zeros = {'T': 0.0, 'A': 0.0, 'V': 0.0}
        with self.assertRaises(ZeroDivisionError):
            w.scores_to_multipliers(zeros)
        result, status = w.gated_score_multipliers(
            zeros, {'T': 0.9, 'A': 0.9, 'V': 0.9}
        )
        self.assertEqual(result, w.neutral_multipliers())
        self.assertEqual(status, w.ZERO_DENOMINATOR)

    def test_insufficient_information_fallback(self):
        result, status = w.gated_score_multipliers(
            {'T': 2.3, 'A': 1.7, 'V': 0.45}, {'T': 0.9, 'A': 0.8, 'V': 0.49}
        )
        self.assertEqual(result, w.neutral_multipliers())
        self.assertEqual(status, w.INSUFFICIENT)

    def test_threshold_is_strictly_below(self):
        _, status = w.gated_score_multipliers(
            {'T': 2.0, 'A': 1.0, 'V': 1.0}, {'T': 0.5, 'A': 0.5, 'V': 0.5}
        )
        self.assertEqual(status, w.WEIGHTED)

    def test_ineligible_fallback(self):
        result, status = w.gated_score_multipliers(
            {'T': 2.0, 'A': 1.0, 'V': 1.0},
            {'T': 0.9, 'A': 0.9, 'V': 0.9},
            eligible=False,
        )
        self.assertEqual(result, w.neutral_multipliers())
        self.assertEqual(status, w.INELIGIBLE)

    def test_rejects_bad_inputs(self):
        with self.assertRaises(ValueError):
            w.scores_to_multipliers({'T': 1.0, 'A': 1.0})
        with self.assertRaises(ValueError):
            w.scores_to_multipliers({'T': 3.5, 'A': 1.0, 'V': 1.0})
        with self.assertRaises(ValueError):
            w.gated_score_multipliers(
                {'T': 1.0, 'A': 1.0, 'V': 1.0}, {'T': 1.2, 'A': 0.9, 'V': 0.9}
            )


class PairwiseTests(unittest.TestCase):
    def test_synthetic_example_values(self):
        result = w.pairwise_multipliers(w.SYNTHETIC_PAIRWISE)
        self.assertAlmostEqual(result['T'], 1.425)
        self.assertAlmostEqual(result['A'], 0.900)
        self.assertAlmostEqual(result['V'], 0.675)
        self.assertAlmostEqual(sum(result.values()), 3.0)

    def test_range_bounds(self):
        wins = {'first': 1.0, 'second': 0.0, 'equal': 0.0, 'insufficient': 0.0}
        loses = {'first': 0.0, 'second': 1.0, 'equal': 0.0, 'insufficient': 0.0}
        tie = {'first': 0.0, 'second': 0.0, 'equal': 1.0, 'insufficient': 0.0}
        comparisons = {
            ('T', 'A'): wins,
            ('A', 'T'): loses,
            ('T', 'V'): wins,
            ('V', 'T'): loses,
            ('A', 'V'): tie,
            ('V', 'A'): tie,
        }
        result = w.pairwise_multipliers(comparisons)
        self.assertAlmostEqual(result['T'], 2.0)
        self.assertAlmostEqual(result['A'], 0.5)
        self.assertAlmostEqual(result['V'], 0.5)

    def test_all_insufficient_is_neutral(self):
        unknown = {'first': 0.0, 'second': 0.0, 'equal': 0.0, 'insufficient': 1.0}
        comparisons = {pair: unknown for pair in w.SYNTHETIC_PAIRWISE}
        for value in w.pairwise_multipliers(comparisons).values():
            self.assertAlmostEqual(value, 1.0)

    def test_gated_fallback(self):
        result, status = w.gated_pairwise_multipliers(
            w.SYNTHETIC_PAIRWISE, {'T': 0.9, 'A': 0.3, 'V': 0.9}
        )
        self.assertEqual(result, w.neutral_multipliers())
        self.assertEqual(status, w.INSUFFICIENT)

    def test_gated_weighted(self):
        result, status = w.gated_pairwise_multipliers(
            w.SYNTHETIC_PAIRWISE, {'T': 0.9, 'A': 0.8, 'V': 0.7}
        )
        self.assertEqual(status, w.WEIGHTED)
        self.assertAlmostEqual(sum(result.values()), 3.0)

    def test_requires_all_ordered_pairs(self):
        partial = dict(w.SYNTHETIC_PAIRWISE)
        del partial[('V', 'A')]
        with self.assertRaises(ValueError):
            w.pairwise_multipliers(partial)


class DemoScriptTests(unittest.TestCase):
    def test_main_runs_and_labels_output_as_synthetic(self):
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            w.main()
        self.assertIn('SYNTHETIC DEMO', buffer.getvalue())


if __name__ == '__main__':
    unittest.main()
