#!/usr/bin/env python3
"""Synthetic worked example of the score-to-multiplier weighting substep.

Unofficial companion code. Using the Python standard library only, it
demonstrates the arithmetic described in the manuscript subsection
'What Jev Assesses and How Scores Become Weights':

* the score of a modality is the probability-weighted mean of the four
  ordered criterion indices 0..3;
* Eq. (1): g_q^m = 3 * s_q^m / sum_n s_q^n for m in {T, A, V};
* the neutral fallback: all three multipliers become one when the response is
  ineligible, any sufficiency probability is below 0.5, or the scoring
  denominator is zero;
* the pairwise-comparison allocation (preference probability plus half of the
  'equal relevance' and 'insufficient information' probabilities, averaged
  over both presentation orders, summed over the two pairs of a modality).

Nothing here calls Jev, reads DAIC-WOZ, or trains a predictor. All inputs in
SYNTHETIC_SLOTS and SYNTHETIC_PAIRWISE are hand-written numbers, not model
outputs or data.
"""

from __future__ import annotations

import math
from itertools import permutations
from typing import Dict, Mapping, Sequence, Tuple, TypedDict

MODALITIES: Tuple[str, str, str] = ('T', 'A', 'V')
CRITERION_INDICES: Tuple[int, ...] = (0, 1, 2, 3)
SUFFICIENCY_THRESHOLD = 0.5
PAIR_OUTCOMES: Tuple[str, ...] = ('first', 'second', 'equal', 'insufficient')

WEIGHTED = 'weighted'
INELIGIBLE = 'fallback: ineligible response'
INSUFFICIENT = 'fallback: sufficiency probability below 0.5'
ZERO_DENOMINATOR = 'fallback: zero scoring denominator'


def neutral_multipliers() -> Dict[str, float]:
    """Return the neutral weighting (one for every modality)."""
    return {m: 1.0 for m in MODALITIES}


def _check_distribution(probabilities: Sequence[float], size: int) -> None:
    if len(probabilities) != size:
        raise ValueError('expected {} probabilities, got {}'.format(size, len(probabilities)))
    if any((not math.isfinite(p)) or p < 0.0 for p in probabilities):
        raise ValueError('probabilities must be finite and non-negative')
    if not math.isclose(sum(probabilities), 1.0, abs_tol=1e-9):
        raise ValueError('probabilities must sum to one')


def _check_modalities(mapping: Mapping[str, float], name: str) -> None:
    if set(mapping) != set(MODALITIES):
        raise ValueError('{} must have exactly the keys {}'.format(name, MODALITIES))


def expected_score(criterion_probabilities: Sequence[float]) -> float:
    """Probability-weighted mean of the criterion indices 0..3."""
    _check_distribution(criterion_probabilities, len(CRITERION_INDICES))
    return sum(i * p for i, p in zip(CRITERION_INDICES, criterion_probabilities))


def scores_to_multipliers(scores: Mapping[str, float]) -> Dict[str, float]:
    """Eq. (1): convert three scores into multipliers that sum to three.

    Raises ZeroDivisionError for a zero denominator; use
    gated_score_multipliers for the fallback behaviour.
    """
    _check_modalities(scores, 'scores')
    if any((not math.isfinite(s)) or s < 0.0 or s > 3.0 for s in scores.values()):
        raise ValueError('scores must lie in [0, 3]')
    denominator = sum(scores[m] for m in MODALITIES)
    if denominator == 0.0:
        raise ZeroDivisionError('scoring denominator is zero')
    return {m: 3.0 * scores[m] / denominator for m in MODALITIES}


def _fallback_reason(sufficiency: Mapping[str, float], eligible: bool) -> str:
    _check_modalities(sufficiency, 'sufficiency')
    if any((not math.isfinite(p)) or p < 0.0 or p > 1.0 for p in sufficiency.values()):
        raise ValueError('sufficiency probabilities must lie in [0, 1]')
    if not eligible:
        return INELIGIBLE
    if any(sufficiency[m] < SUFFICIENCY_THRESHOLD for m in MODALITIES):
        return INSUFFICIENT
    return ''


def gated_score_multipliers(
    scores: Mapping[str, float],
    sufficiency: Mapping[str, float],
    eligible: bool = True,
) -> Tuple[Dict[str, float], str]:
    """Scoring multipliers with the neutral fallback.

    Returns (multipliers, status). status is WEIGHTED or one of the fallback
    reasons, in which case all multipliers equal one.
    """
    reason = _fallback_reason(sufficiency, eligible)
    if reason:
        return neutral_multipliers(), reason
    _check_modalities(scores, 'scores')
    if sum(scores[m] for m in MODALITIES) == 0.0:
        return neutral_multipliers(), ZERO_DENOMINATOR
    return scores_to_multipliers(scores), WEIGHTED


def pairwise_multipliers(
    comparisons: Mapping[Tuple[str, str], Mapping[str, float]],
) -> Dict[str, float]:
    """Pairwise-comparison multipliers (each in [0, 2], summing to three).

    comparisons maps each of the six ordered pairs (first, second) to a
    probability distribution over PAIR_OUTCOMES. Representing one comparison
    as these four probabilities is this demo's reading of the manuscript
    sentence, not a specification of the Jev interface.
    """
    ordered_pairs = list(permutations(MODALITIES, 2))
    if set(comparisons) != set(ordered_pairs):
        raise ValueError('comparisons must cover all six ordered modality pairs')
    multipliers = {m: 0.0 for m in MODALITIES}
    for first, second in ordered_pairs:
        outcome = comparisons[(first, second)]
        if set(outcome) != set(PAIR_OUTCOMES):
            raise ValueError('each comparison needs the keys {}'.format(PAIR_OUTCOMES))
        _check_distribution([outcome[k] for k in PAIR_OUTCOMES], len(PAIR_OUTCOMES))
        shared = 0.5 * (outcome['equal'] + outcome['insufficient'])
        # Each presentation order contributes half of the order-averaged value.
        multipliers[first] += 0.5 * (outcome['first'] + shared)
        multipliers[second] += 0.5 * (outcome['second'] + shared)
    return multipliers


def gated_pairwise_multipliers(
    comparisons: Mapping[Tuple[str, str], Mapping[str, float]],
    sufficiency: Mapping[str, float],
    eligible: bool = True,
) -> Tuple[Dict[str, float], str]:
    """Pairwise multipliers with the eligibility and sufficiency fallback."""
    reason = _fallback_reason(sufficiency, eligible)
    if reason:
        return neutral_multipliers(), reason
    return pairwise_multipliers(comparisons), WEIGHTED


# --------------------------------------------------------------------------
# Synthetic inputs (hand-written; NOT Jev outputs and NOT DAIC-WOZ data).
# --------------------------------------------------------------------------
class SyntheticSlot(TypedDict):
    slot: str
    eligible: bool
    criteria: Mapping[str, Sequence[float]]
    sufficiency: Mapping[str, float]


SYNTHETIC_SLOTS: list[SyntheticSlot] = [
    {
        'slot': 'synthetic-1 (all sources judged sufficient)',
        'eligible': True,
        'criteria': {
            'T': (0.05, 0.10, 0.35, 0.50),
            'A': (0.10, 0.30, 0.40, 0.20),
            'V': (0.30, 0.40, 0.20, 0.10),
        },
        'sufficiency': {'T': 0.90, 'A': 0.80, 'V': 0.60},
    },
    {
        'slot': 'synthetic-2 (visual sufficiency below 0.5)',
        'eligible': True,
        'criteria': {
            'T': (0.05, 0.10, 0.35, 0.50),
            'A': (0.10, 0.30, 0.40, 0.20),
            'V': (0.70, 0.20, 0.05, 0.05),
        },
        'sufficiency': {'T': 0.90, 'A': 0.80, 'V': 0.40},
    },
    {
        'slot': 'synthetic-3 (ineligible response)',
        'eligible': False,
        'criteria': {
            'T': (0.25, 0.25, 0.25, 0.25),
            'A': (0.25, 0.25, 0.25, 0.25),
            'V': (0.25, 0.25, 0.25, 0.25),
        },
        'sufficiency': {'T': 0.90, 'A': 0.90, 'V': 0.90},
    },
    {
        'slot': 'synthetic-4 (all mass on criterion 0)',
        'eligible': True,
        'criteria': {
            'T': (1.0, 0.0, 0.0, 0.0),
            'A': (1.0, 0.0, 0.0, 0.0),
            'V': (1.0, 0.0, 0.0, 0.0),
        },
        'sufficiency': {'T': 0.70, 'A': 0.70, 'V': 0.70},
    },
]

SYNTHETIC_PAIRWISE = {
    ('T', 'A'): {'first': 0.60, 'second': 0.20, 'equal': 0.15, 'insufficient': 0.05},
    ('A', 'T'): {'first': 0.30, 'second': 0.50, 'equal': 0.15, 'insufficient': 0.05},
    ('T', 'V'): {'first': 0.70, 'second': 0.10, 'equal': 0.10, 'insufficient': 0.10},
    ('V', 'T'): {'first': 0.10, 'second': 0.60, 'equal': 0.20, 'insufficient': 0.10},
    ('A', 'V'): {'first': 0.45, 'second': 0.25, 'equal': 0.20, 'insufficient': 0.10},
    ('V', 'A'): {'first': 0.35, 'second': 0.35, 'equal': 0.20, 'insufficient': 0.10},
}

# Rounded values printed in the manuscript's case-study text (Slot 59). They
# are quoted from the paper to check the arithmetic of Eq. (1); they are not
# recomputed from data by this repository.
PUBLISHED_CASE_SCORES = {'T': 2.30, 'A': 1.69, 'V': 1.16}
PUBLISHED_CASE_SUFFICIENCY = {'T': 0.87, 'A': 0.73, 'V': 0.69}
PUBLISHED_CASE_WEIGHTS = {'T': 1.34, 'A': 0.98, 'V': 0.68}


def _fmt(values: Mapping[str, float], digits: int = 4) -> str:
    return '  '.join('{}={:.{}f}'.format(m, values[m], digits) for m in MODALITIES)


def main() -> None:
    rule = '=' * 72
    print('SYNTHETIC DEMO - hand-written inputs, not Jev outputs or paper results')
    print(rule)
    print('Part 1: scoring protocol, Eq. (1) with neutral fallback')
    for slot in SYNTHETIC_SLOTS:
        scores = {m: expected_score(slot['criteria'][m]) for m in MODALITIES}
        multipliers, status = gated_score_multipliers(
            scores, slot['sufficiency'], slot['eligible']
        )
        print()
        print(slot['slot'])
        print('  scores       ' + _fmt(scores))
        print('  sufficiency  ' + _fmt(slot['sufficiency'], 2))
        print('  multipliers  {}  (sum={:.4f})'.format(_fmt(multipliers), sum(multipliers.values())))
        print('  status       ' + status)

    print()
    print(rule)
    print('Part 2: pairwise protocol (synthetic comparison probabilities)')
    pairwise = pairwise_multipliers(SYNTHETIC_PAIRWISE)
    print('  multipliers  {}  (sum={:.4f})'.format(_fmt(pairwise), sum(pairwise.values())))

    print()
    print(rule)
    print('Part 3: arithmetic check against the rounded case-study values')
    print('        quoted in the manuscript text (not recomputed from data)')
    case, status = gated_score_multipliers(
        PUBLISHED_CASE_SCORES, PUBLISHED_CASE_SUFFICIENCY
    )
    print('  quoted scores    ' + _fmt(PUBLISHED_CASE_SCORES, 2))
    print('  Eq. (1) weights  {}  ({})'.format(_fmt(case, 2), status))
    print('  quoted weights   ' + _fmt(PUBLISHED_CASE_WEIGHTS, 2))


if __name__ == '__main__':
    main()
