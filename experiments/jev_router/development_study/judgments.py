"""Offline Jev question contracts and gain arithmetic; no transport or model calls.

Q0 preserves the completed study's questions. Q1 changes the judgment target.
Q2 uses that same target but changes both decision format and aggregation.
The existing state serializer is external to this module and is not rewritten.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math

from experiments.jev_router.serialization_study import jev_adapter as v1

PROTOCOLS = ('Q0', 'Q1', 'Q2')
MODEL = 'jev-1.13.0'
MODALITIES = ('audio', 'visual', 'text')
PAIRS = (('audio', 'visual'), ('audio', 'text'), ('visual', 'text'))
CHOICES = ('left', 'right', 'equal', 'insufficient')
VERSION = 'jev_v2_offline_judgments_v1'
TARGET = 'grounded reliable relevance of supplied modality evidence for depression-related interview assessment'
LIMITS = (
    'Use only supplied observations and their documented limitations. '
    'Rate evidence relevance, not symptom severity, truthfulness, diagnosis, PHQ score, or classifier correctness. '
    'An explicit symptom denial can be useful evidence. Missing observations do not establish normality or symptom absence. '
    'Do not transfer evidence from one modality to another or invent vocal or facial behavior. '
    'Read the entire joint question, text, audio, visual and shared_limits state. '
    'Do not assume the answers to any other questions in this request.'
)
LEVELS = (
    'The supplied target-modality evidence has no usable, grounded relevance to this interview assessment; '
    'it is unrelated, unavailable, or too limited to support an interpretation. This is not a finding of symptom absence.',
    'The supplied target-modality evidence has limited grounded relevance; its connection to this interview assessment '
    'is weak or materially constrained by the documented observations.',
    'The supplied target-modality evidence provides a grounded, relevant contribution to interpreting this interview '
    'response, with some documented limitations.',
    'The supplied target-modality evidence provides a clear, grounded and directly relevant contribution to interpreting '
    'this interview response, including explicit presence or denial when actually stated; it does not require invented observations.',
)


def _check_protocol(protocol):
    if protocol not in PROTOCOLS:
        raise ValueError('Unknown judgment protocol: ' + str(protocol))


def _baseline_questions():
    return json.loads(v1.CONTRACT.read_text())['request_template']['questions']


def build_questions(protocol):
    """One shared state, six Q0/Q1 questions or nine order-symmetric Q2 questions."""
    _check_protocol(protocol)
    original = _baseline_questions()
    if protocol == 'Q0':
        return original
    nouls = {name: copy.deepcopy(question) for name, question in original.items()
             if question['type'] == 'noul'}
    if protocol == 'Q1':
        scores = {m + '_use': {'type': 'score',
                    'instructions': 'For the ' + m.upper() + ' modality, assess the ' + TARGET + '. ' + LIMITS,
                    'criteria': list(LEVELS)} for m in MODALITIES}
        return {name: scores[name] if name in scores else nouls[name] for name in original}
    comparisons = {}
    for first, second in PAIRS:
        for left, right in ((first, second), (second, first)):
            comparisons[left + '_vs_' + right] = {
                'type': 'choice',
                'instructions': 'Compare the ' + TARGET + '. The LEFT modality is ' + left.upper()
                    + ' and the RIGHT modality is ' + right.upper() + '. ' + LIMITS,
                'criteria': {
                    'left': 'The supplied ' + left.upper() + ' evidence has stronger grounded reliable relevance '
                        'than the supplied ' + right.upper() + ' evidence.',
                    'right': 'The supplied ' + right.upper() + ' evidence has stronger grounded reliable relevance '
                        'than the supplied ' + left.upper() + ' evidence.',
                    'equal': 'There is enough supplied evidence to compare; the two modalities have comparable '
                        'grounded reliable relevance, whether that relevance is high or low.',
                    'insufficient': 'The supplied observations do not support a reliable comparison. '
                        'Do not infer symptom absence or prefer a modality merely because information is missing.',
                },
            }
    return {**comparisons, **nouls}


def make_request(state, protocol):
    """Construct a payload only; this helper never reads keys or sends anything."""
    payload = {'model': MODEL, 'state': copy.deepcopy(state), 'questions': build_questions(protocol)}
    v1.canonical(payload)  # Reject non-JSON/nonfinite inputs before a future caller uses it.
    return payload


def _working_choice_probabilities(answer):
    if not isinstance(answer, dict) or answer.get('type') != 'choice':
        raise ValueError('Expected Choice answer')
    probabilities = answer.get('probabilities')
    if not isinstance(probabilities, dict) or set(probabilities) != set(CHOICES):
        raise ValueError('Unexpected Choice probability keys')
    if not all(v1.finite(value, 0., 1.) for value in probabilities.values()):
        raise ValueError('Invalid Choice probabilities')
    choice = answer.get('choice')
    if choice not in CHOICES or not v1.finite(answer.get('confidence'), 0., 1.):
        raise ValueError('Invalid Choice selection or confidence')
    values = [float(probabilities[name]) for name in CHOICES]
    selected = CHOICES.index(choice)
    rounded = all(abs(value * 100 - round(value * 100)) <= 1e-8 for value in values)
    total = math.fsum(values)
    if rounded:
        lower = [max(0., value - .005) for value in values]
        upper = [min(1., value + .005) for value in values]
        if math.fsum(lower) > 1. + 1e-9 or math.fsum(upper) < 1. - 1e-9:
            raise ValueError('Choice probability mass is infeasible under two-decimal rounding')
        # Test whether some distribution in the rounding intervals can both sum
        # to one and make the returned choice a (possibly tied) maximum.
        others = [i for i in range(len(values)) if i != selected]
        chosen_upper = min(upper[selected], 1. - math.fsum(lower[i] for i in others))
        chosen_lower = max(lower)
        maximum_mass = chosen_upper + math.fsum(min(upper[i], chosen_upper) for i in others)
        if chosen_upper < chosen_lower - 1e-9 or maximum_mass < 1. - 1e-9:
            raise ValueError('Selected Choice cannot be a probability maximum under rounding')
    elif abs(total - 1.) > 1e-6 or values[selected] < max(values) - 1e-6:
        raise ValueError('Choice probability sum or selected maximum differs')
    if total <= 0:
        raise ValueError('Empty Choice probability mass')
    # A separate working copy only; raw provider answers are never rewritten.
    return {name: float(probabilities[name]) / total for name in CHOICES}


def _validated(response, protocol):
    _check_protocol(protocol)
    if not isinstance(response, dict) or response.get('model') != MODEL:
        raise ValueError('Unexpected returned model revision')
    questions = build_questions(protocol)
    answers = response.get('answers')
    if not isinstance(answers, dict) or set(answers) != set(questions):
        raise ValueError('Unexpected response question IDs')
    if protocol != 'Q2':
        v1.validate_response(response, 'typesafe', questions)
        return answers, {}
    nouls = {name: question for name, question in questions.items() if question['type'] == 'noul'}
    v1.validate_response({'model': MODEL, 'answers': {name: answers[name] for name in nouls}}, 'typesafe', nouls)
    working = {name: _working_choice_probabilities(answers[name])
               for name, question in questions.items() if question['type'] == 'choice'}
    return answers, working


def _left_share(probabilities):
    return probabilities['left'] + .5 * (probabilities['equal'] + probabilities['insufficient'])


def response_to_gains(response, protocol, eligible=True):
    """Return (AVT gains, active, fallback_reason), or reject invalid responses.

    A future transport caller must retain the existing neutral-on-validation-
    failure policy. Here invalid schemas/model IDs raise ValueError explicitly.
    Q2 averages each pair's two orientations after mapping them to modalities.
    Each pair contributes one unit in total, so all three pairs sum to three.
    """
    answers, working = _validated(response, protocol)
    if protocol != 'Q2':
        return v1.scores_to_gains(answers, eligible)
    if not eligible:
        return [1., 1., 1.], False, 'ineligible'
    if min(answers[m + '_assessable']['noul'] for m in MODALITIES) < .5:
        return [1., 1., 1.], False, 'not_assessable'
    gains = {modality: 0. for modality in MODALITIES}
    for first, second in PAIRS:
        forward = _left_share(working[first + '_vs_' + second])
        reverse = 1. - _left_share(working[second + '_vs_' + first])
        first_share = .5 * (forward + reverse)
        gains[first] += first_share
        gains[second] += 1. - first_share
    return [gains[m] for m in MODALITIES], True, None


def pairwise_diagnostics(response):
    """Order disagreement is diagnostic metadata, not grounds to invent a choice."""
    _, working = _validated(response, 'Q2')
    result = {}
    for first, second in PAIRS:
        forward = _left_share(working[first + '_vs_' + second])
        reverse = 1. - _left_share(working[second + '_vs_' + first])
        result[first + '_vs_' + second] = {
            'first_modality': first, 'second_modality': second,
            'forward_first_share': forward, 'reverse_mapped_first_share': reverse,
            'absolute_orientation_difference': abs(forward - reverse),
            'opposing_preferences': ((forward > .5 + 1e-6 and reverse < .5 - 1e-6)
                                    or (forward < .5 - 1e-6 and reverse > .5 + 1e-6)),
        }
    return {'pairs': result,
            'opposing_pair_count': sum(pair['opposing_preferences'] for pair in result.values()),
            'interpretation': 'Cross-orientation consistency only; not judgment correctness or clinical validity.'}


def contract_metadata(protocol):
    questions = build_questions(protocol)
    return {
        'version': VERSION, 'protocol': protocol, 'model': MODEL,
        'questions_sha256': hashlib.sha256(v1.canonical(questions).encode()).hexdigest(),
        'q0_questions_sha256': hashlib.sha256(v1.canonical(_baseline_questions()).encode()).hexdigest(),
        'q0_contract_sha256': hashlib.sha256(v1.CONTRACT.read_bytes()).hexdigest(),
        'question_count': len(questions), 'joint_state_payloads': 1, 'offline_only': True,
        'gain_order': ['A', 'V', 'T'], 'gain_sum': 3., 'gain_range': [0., 2.] if protocol == 'Q2' else [0., 3.],
        'normalization': ('bidirectional pair expected wins; equal and insufficient each allocate one half; sum three pairs'
                          if protocol == 'Q2' else '3 * score / sum of three modality scores'),
        'assessability': 'unchanged Q0 Nouls; any below0.5 gives neutral gains',
        'confidence_used_for_gain': False,
        'pair_order': [list(pair) for pair in PAIRS] if protocol == 'Q2' else [],
        'both_orientations': protocol == 'Q2',
        'working_probability_policy': ('validate exact or feasible two-decimal mass and selection; normalize copy only'
                                       if protocol == 'Q2' else 'reuse v1 Score/Noul validation; keep reported Scores unchanged'),
        'comparison_caveat': 'Q1 versus Q2 changes decision format, aggregation and attainable gain range; not a wording-only ablation.',
        'documentation': ['https://docs.typesafe.ai/primitives/choice', 'https://docs.typesafe.ai/api'],
    }
