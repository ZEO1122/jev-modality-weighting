"""Invented responses only: no provider transport, credentials, or patient data."""
from __future__ import annotations

import copy
import hashlib
import unittest
from unittest.mock import patch

from experiments.jev_router.development_study import judgments as module


def fixture(protocol, choice='equal'):
    answers = {}
    for name, question in module.build_questions(protocol).items():
        if question['type'] == 'noul':
            answers[name] = {'type': 'noul', 'noul': .9}
        elif question['type'] == 'score':
            level = {'audio_use': 1, 'visual_use': 2, 'text_use': 3}[name]
            answers[name] = {'type': 'score', 'score': level, 'confidence': 1.,
                             'probabilities': {str(i): float(i == level) for i in range(4)}}
        else:
            answers[name] = {'type': 'choice', 'choice': choice, 'confidence': 1.,
                             'probabilities': {key: float(key == choice) for key in module.CHOICES}}
    return {'model': module.MODEL, 'answers': answers}


def preference(response, first, second, prefer_first):
    for left, right in ((first, second), (second, first)):
        winner = first if prefer_first else second
        selected = 'left' if left == winner else 'right'
        answer = response['answers'][left + '_vs_' + right]
        answer.update(choice=selected, probabilities={key: float(key == selected) for key in module.CHOICES})


class JudgmentTests(unittest.TestCase):
    def test_q0_preserves_exact_payload_and_question_hash(self):
        state = module.v1.synthetic_state()
        with patch.object(module.v1, 'read_key', side_effect=AssertionError('No credentials')):
            with patch.object(module.v1, 'request_json', side_effect=AssertionError('No network')):
                actual = module.make_request(state, 'Q0')
        expected = module.v1.make_request(state, 'typesafe')
        self.assertEqual(module.v1.canonical(actual), module.v1.canonical(expected))
        metadata = module.contract_metadata('Q0')
        self.assertEqual(metadata['questions_sha256'], metadata['q0_questions_sha256'])
        self.assertEqual(metadata['questions_sha256'], hashlib.sha256(module.v1.canonical(expected['questions']).encode()).hexdigest())
        actual['state']['scope'] = 'changed local copy'
        self.assertNotEqual(state['scope'], actual['state']['scope'])

    def test_q1_changes_only_scores_preserves_nouls_and_has_required_limits(self):
        base, changed = module.build_questions('Q0'), module.build_questions('Q1')
        self.assertEqual(list(base), list(changed))
        for name, question in changed.items():
            if question['type'] == 'noul':
                self.assertEqual(question, base[name])
            else:
                self.assertEqual(len(question['criteria']), 4)
                self.assertIn(module.TARGET, question['instructions'])
                self.assertIn('explicit symptom denial', question['instructions'])
                self.assertIn('Missing observations do not establish normality', question['instructions'])
        for protocol in ('Q0', 'Q1'):
            self.assertEqual(module.response_to_gains(fixture(protocol), protocol), ([.5, 1., 1.5], True, None))

    def test_q2_questions_share_state_and_explicit_both_orientations(self):
        payload = module.make_request({'text': {}, 'audio': {}, 'visual': {}}, 'Q2')
        self.assertEqual(len(payload['questions']), 9)
        self.assertEqual(sum(q['type'] == 'choice' for q in payload['questions'].values()), 6)
        for first, second in module.PAIRS:
            for left, right in ((first, second), (second, first)):
                question = payload['questions'][left + '_vs_' + right]
                self.assertIn('LEFT modality is ' + left.upper(), question['instructions'])
                self.assertIn('RIGHT modality is ' + right.upper(), question['instructions'])
                self.assertEqual(tuple(question['criteria']), module.CHOICES)
        self.assertTrue(module.contract_metadata('Q2')['both_orientations'])
        self.assertEqual(module.contract_metadata('Q2')['gain_range'], [0., 2.])

    def test_q2_ties_insufficient_and_cycles_are_neutral_without_fabricated_winner(self):
        for selection in ('equal', 'insufficient'):
            self.assertEqual(module.response_to_gains(fixture('Q2', selection), 'Q2'), ([1., 1., 1.], True, None))
        response = fixture('Q2')
        preference(response, 'audio', 'visual', True)
        preference(response, 'audio', 'text', False)
        preference(response, 'visual', 'text', True)
        self.assertEqual(module.response_to_gains(response, 'Q2'), ([1., 1., 1.], True, None))
        self.assertEqual(module.pairwise_diagnostics(response)['opposing_pair_count'], 0)

    def test_q2_ranking_has_correct_avt_orientation_and_range(self):
        response = fixture('Q2')
        preference(response, 'audio', 'visual', True)
        preference(response, 'audio', 'text', True)
        preference(response, 'visual', 'text', True)
        self.assertEqual(module.response_to_gains(response, 'Q2'), ([2., 1., 0.], True, None))

    def test_bidirectional_aggregation_is_orientation_swap_invariant(self):
        response = fixture('Q2', 'left')
        # Deliberately inconsistent judgments are diagnosed, not rejected.
        self.assertEqual(module.response_to_gains(response, 'Q2'), ([1., 1., 1.], True, None))
        self.assertEqual(module.pairwise_diagnostics(response)['opposing_pair_count'], 3)
        response['answers']['audio_vs_visual'].update(choice='right', probabilities={'left': .1, 'right': .7, 'equal': .1, 'insufficient': .1})
        swapped = copy.deepcopy(response)
        for first, second in module.PAIRS:
            for left, right in ((first, second), (second, first)):
                old = response['answers'][right + '_vs_' + left]
                new = swapped['answers'][left + '_vs_' + right]
                new['probabilities'] = {**old['probabilities'], 'left': old['probabilities']['right'], 'right': old['probabilities']['left']}
                new['choice'] = {'left': 'right', 'right': 'left'}.get(old['choice'], old['choice'])
        expected = module.response_to_gains(response, 'Q2')[0]
        actual = module.response_to_gains(swapped, 'Q2')[0]
        for left, right in zip(expected, actual):
            self.assertAlmostEqual(left, right, places=14)
        self.assertAlmostEqual(sum(actual), 3.)

    def test_rounded_probabilities_normalize_working_copy_only(self):
        response = fixture('Q2')
        answer = response['answers']['audio_vs_visual']
        answer.update(choice='equal', probabilities={'left': .33, 'right': .33, 'equal': .34, 'insufficient': .01})
        before = copy.deepcopy(response)
        gains, active, reason = module.response_to_gains(response, 'Q2')
        self.assertTrue(active)
        self.assertIsNone(reason)
        self.assertAlmostEqual(sum(gains), 3.)
        self.assertEqual(response, before)
        answer.update(choice='right', probabilities={'left': .5, 'right': .49, 'equal': .01, 'insufficient': 0.})
        module.response_to_gains(response, 'Q2')  # A maximum tie is feasible within rounding intervals.
        answer['probabilities'] = {'left': .52, 'right': .47, 'equal': .01, 'insufficient': 0.}
        with self.assertRaisesRegex(ValueError, 'maximum'):
            module.response_to_gains(response, 'Q2')

    def test_invalid_model_ids_keys_probabilities_and_selections_are_rejected(self):
        for case in ('model', 'question', 'nan', 'mass', 'unknown_choice', 'choice_keys', 'negative', 'precise_mass'):
            response = fixture('Q2')
            answer = response['answers']['audio_vs_visual']
            if case == 'model':
                response['model'] = 'jev-latest'
            elif case == 'question':
                response['answers']['unknown'] = response['answers'].pop('audio_vs_visual')
            elif case == 'nan':
                answer['probabilities']['left'] = float('nan')
            elif case == 'mass':
                answer['probabilities'] = dict.fromkeys(module.CHOICES, .4)
            elif case == 'unknown_choice':
                answer['choice'] = 'audio'
            elif case == 'choice_keys':
                answer['probabilities']['other'] = answer['probabilities'].pop('left')
            elif case == 'negative':
                answer['probabilities']['left'] = -.1
            else:
                answer['probabilities'] = {'left': .12345, 'right': .12345, 'equal': .12345, 'insufficient': .12345}
            with self.subTest(case=case), self.assertRaises(ValueError):
                module.response_to_gains(response, 'Q2')

    def test_fallbacks_confidence_irrelevance_and_score_validation_reuse(self):
        for protocol in module.PROTOCOLS:
            response = fixture(protocol, 'left')
            before = module.response_to_gains(response, protocol)
            for answer in response['answers'].values():
                if 'confidence' in answer:
                    answer['confidence'] = 0.
            self.assertEqual(module.response_to_gains(response, protocol), before)
            self.assertEqual(module.response_to_gains(response, protocol, eligible=False), ([1., 1., 1.], False, 'ineligible'))
            response['answers']['visual_assessable']['noul'] = .49
            self.assertEqual(module.response_to_gains(response, protocol), ([1., 1., 1.], False, 'not_assessable'))
            response['answers']['visual_assessable']['noul'] = float('nan')
            with self.assertRaises(ValueError):
                module.response_to_gains(response, protocol)
        response = fixture('Q1')
        for name in ('audio_use', 'visual_use', 'text_use'):
            response['answers'][name].update(score=0., probabilities={'0': 1., '1': 0., '2': 0., '3': 0.})
        self.assertEqual(module.response_to_gains(response, 'Q1'), ([1., 1., 1.], False, 'zero_score_sum'))
        response['answers']['audio_use']['score'] = 2.
        with self.assertRaises(ValueError):
            module.response_to_gains(response, 'Q1')


if __name__ == '__main__':
    unittest.main(verbosity=2)
