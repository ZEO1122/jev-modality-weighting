"""Typed Jev calls with explicit provider credentials and private replay caches.

Network access is opt-in at the CLI. Training consumes saved gains, not this API.
Both transports call Jev itself; OpenRouter chat-completions is never used.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[3]
CONTRACT = ROOT / 'experiments/jev_router/jev_contract_2026-10-10.json'
PROVIDERS = {
    'typesafe': {'endpoint': 'https://api.typesafe.ai/v1/systemone',
                 'request_model': 'jev-1.13.0', 'response_model': 'jev-1.13.0'},
    'openrouter': {'endpoint': 'https://openrouter.ai/api/alpha/decisions',
                   'request_model': 'typesafe/jev-1.13',
                   'response_model': 'typesafe/jev-1.13-20260917'},
}
ORDER = ('audio', 'visual', 'text')
VALIDATION_POLICY = 'exact_or_two_decimal_interval_consistent_v1'


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def private_output(path):
    path = Path(path).resolve()
    data = (ROOT / 'Data').resolve()
    if path != data and data not in path.parents:
        raise ValueError('Provider artifacts must remain under private Data/')
    return path


def write_json(path, value):
    path = private_output(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    os.chmod(temporary, 0o600)
    temporary.replace(path)


def read_key(provider, env_file=None):
    """Read the named provider key without executing dotenv or echoing values."""
    if provider not in PROVIDERS:
        raise ValueError('Unknown provider')
    values = {}
    path = Path(env_file) if env_file is not None else ROOT / '.env'
    if path.is_file():
        for line in path.read_text().splitlines():
            match = re.match(r'^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$', line)
            if match:
                values[match.group(1)] = match.group(2).strip().strip('\"\'')
    names = ('TYPESAFE_API_KEY', 'JEV_API_KEY') if provider == 'typesafe' else ('OPENROUTER_API_KEY', 'JEV_API_KEY')
    for name in names:
        key = os.environ.get(name) or values.get(name)
        if not key:
            continue
        if provider == 'typesafe' and key.startswith('sk-or-'):
            continue
        if provider == 'openrouter' and name == 'JEV_API_KEY' and not key.startswith('sk-or-'):
            continue
        return key
    raise ValueError('No matching credential for ' + provider + '; key values were not logged')


def finite(value, low, high):
    return (not isinstance(value, bool) and isinstance(value, (int, float))
            and math.isfinite(value) and low <= value <= high)


def rounded_score_consistent(probabilities, score):
    """Check whether two-decimal API values can describe one true distribution.

    Each reported probability and expectation has rounding error at most .005.
    Bound the possible expectation subject to sum(p)=1; never renormalize or
    rewrite the provider's raw answers. More precise answers use strict checks.
    """
    values = [probabilities[str(i)] for i in range(len(probabilities))]
    if not all(abs(v * 100 - round(v * 100)) <= 1e-8 for v in values + [score]):
        return False
    lower = [max(0., p - .005) for p in values]
    upper = [min(1., p + .005) for p in values]
    if sum(lower) > 1. + 1e-9 or sum(upper) < 1. - 1e-9:
        return False

    def bound(order):
        result = sum(i * value for i, value in enumerate(lower))
        remaining = 1. - sum(lower)
        for i in order:
            added = min(remaining, upper[i] - lower[i])
            result += i * added
            remaining -= added
        return result

    least = bound(range(len(values)))
    most = bound(reversed(range(len(values))))
    return score + .005 >= least - 1e-9 and score - .005 <= most + 1e-9


def validate_response(response, provider, questions):
    if response.get('model') != PROVIDERS[provider]['response_model']:
        raise ValueError('Provider returned a different model revision')
    answers = response.get('answers')
    if not isinstance(answers, dict) or set(answers) != set(questions):
        raise ValueError('Unexpected response question IDs')
    for name, question in questions.items():
        answer = answers[name]
        if not isinstance(answer, dict) or answer.get('type') != question['type']:
            raise ValueError('Response type mismatch: ' + name)
        if question['type'] == 'noul':
            if not finite(answer.get('noul'), 0., 1.):
                raise ValueError('Invalid Noul: ' + name)
        elif question['type'] == 'score':
            levels = len(question['criteria'])
            probabilities = answer.get('probabilities', {})
            expected = {str(i) for i in range(levels)}
            if not isinstance(probabilities, dict) or set(probabilities) != expected:
                raise ValueError('Invalid Score probability keys: ' + name)
            if not all(finite(p, 0., 1.) for p in probabilities.values()):
                raise ValueError('Invalid Score probabilities: ' + name)
            score = answer.get('score')
            if not finite(score, 0., float(levels - 1)):
                raise ValueError('Invalid Score value: ' + name)
            exact = (abs(sum(probabilities.values()) - 1.) <= 1e-6
                     and abs(score - sum(i * probabilities[str(i)] for i in range(levels))) <= 1e-6)
            if not exact and not rounded_score_consistent(probabilities, score):
                raise ValueError('Score and probabilities disagree beyond rounding: ' + name)
            if not finite(answer.get('confidence'), 0., 1.):
                raise ValueError('Invalid confidence: ' + name)
        else:
            raise ValueError('Study permits Score and Noul only')
    return answers


def scores_to_gains(answers, eligible=True):
    """AVT order; neutral fallback preserves the original attention update."""
    neutral = [1., 1., 1.]
    if not eligible:
        return neutral, False, 'ineligible'
    scores = [answers[m + '_use']['score'] for m in ORDER]
    assessable = [answers[m + '_assessable']['noul'] for m in ORDER]
    if not all(finite(s, 0., 3.) for s in scores) or not all(finite(p, 0., 1.) for p in assessable):
        raise ValueError('Unvalidated study answers')
    if min(assessable) < .5:
        return neutral, False, 'not_assessable'
    if sum(scores) <= 0:
        return neutral, False, 'zero_score_sum'
    return [3. * score / sum(scores) for score in scores], True, None


class FatalProviderError(RuntimeError):
    """Authentication/schema configuration errors stop the batch."""


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise FatalProviderError('Refusing a credential-bearing API redirect')


def request_json(payload, provider, key):
    body = canonical(payload).encode('utf8')
    opener = urllib.request.build_opener(NoRedirect())
    deadline = time.monotonic() + 60.
    for attempt in range(3):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        request = urllib.request.Request(PROVIDERS[provider]['endpoint'], data=body,
            headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'}, method='POST')
        delay = float(2 ** attempt)
        try:
            with opener.open(request, timeout=min(30., remaining)) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            if error.code in (401, 403, 422):
                raise FatalProviderError('Provider HTTP ' + str(error.code)) from None
            if error.code != 429 and not 500 <= error.code <= 599:
                raise RuntimeError('Provider HTTP ' + str(error.code)) from None
            retry = error.headers.get('Retry-After', '') if error.headers else ''
            if retry.isdigit():
                delay = float(retry)
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        if attempt == 2 or delay >= deadline - time.monotonic():
            break
        time.sleep(delay)
    raise RuntimeError('Provider retry budget exhausted')


def make_request(state, provider, contract=None):
    contract = contract or json.loads(CONTRACT.read_text())
    return {'model': PROVIDERS[provider]['request_model'], 'state': state,
            'questions': contract['request_template']['questions']}


def evaluate_state(state, provider, cache_directory, eligible=True, live=False, env_file=None):
    payload = make_request(state, provider)
    digest = hashlib.sha256(canonical(payload).encode()).hexdigest()
    path = private_output(cache_directory) / (digest + '.json')
    if path.exists():
        record = json.loads(path.read_text())
        if record.get('request_hash') != digest or record.get('request') != payload:
            raise ValueError('Provider cache provenance mismatch')
        if 'response' in record:
            try:
                answers = validate_response(record['response'], provider, payload['questions'])
                gains, active, reason = scores_to_gains(answers, eligible)
            except (ValueError, TypeError, KeyError) as error:
                return {**record, 'status': 'failure', 'gains': [1., 1., 1.], 'active': False,
                        'fallback_reason': type(error).__name__, 'validation_policy': VALIDATION_POLICY}
            return {**record, 'status': 'success', 'original_cache_status': record.get('status'),
                    'validation_policy': VALIDATION_POLICY,
                    'gains': gains, 'active': active, 'fallback_reason': reason}
        return record
    if not live:
        raise FileNotFoundError('No provider cache; live network access not enabled')
    key = read_key(provider, env_file)
    record = {'request_hash': digest, 'request': payload, 'provider_transport': provider,
              'validation_policy': VALIDATION_POLICY,
              'timestamp_utc': dt.datetime.now(dt.timezone.utc).isoformat()}
    started = time.monotonic()
    try:
        response = request_json(payload, provider, key)
        record['response'] = response
        answers = validate_response(response, provider, payload['questions'])
        gains, active, reason = scores_to_gains(answers, eligible)
        record.update(status='success', gains=gains, active=active, fallback_reason=reason)
    except FatalProviderError:
        raise
    except (RuntimeError, ValueError, TypeError, KeyError) as error:
        # Do not log response bodies or arbitrary transport exception messages.
        record.update(status='failure', gains=[1., 1., 1.], active=False,
                      fallback_reason=type(error).__name__)
    record['elapsed_seconds'] = time.monotonic() - started
    write_json(path, record)
    return record


def synthetic_state():
    """No patient content: concrete sample for transport and six-question schema."""
    return {
        'scope': 'Synthetic software test fixture, not a real participant.',
        'question': {'text': 'Which activity did you do this morning?', 'type': 'primary', 'root_topic': 'daily activity'},
        'text': {'available': True, 'answer': 'I watered the plants.', 'transcription_source': 'synthetic'},
        'audio': {'available': True, 'measurements': {'pitch_level': 'typical relative to a hypothetical training reference'}, 'observed_coverage': 1.0},
        'visual': {'available': True, 'landmark_dispersion': 1.0, 'observed_coverage': 1.0, 'selected_sample_count': 4,
                   'limits': ['Coordinate dispersion is not facial emotion.']},
        'shared_limits': ['All observations are invented for API verification.', 'Do not infer a diagnosis or the accuracy of a classifier.'],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['probe'])
    parser.add_argument('--provider', choices=PROVIDERS, required=True)
    parser.add_argument('--output', type=Path, default=ROOT / 'Data/runs/hique_jev_serialization_v1/provider_probe')
    parser.add_argument('--live', action='store_true')
    args = parser.parse_args()
    result = evaluate_state(synthetic_state(), args.provider, args.output / args.provider, live=args.live)
    response = result.get('response', {})
    report = {'synthetic_only': True, 'patient_data_sent': False, 'status': result['status'],
              'transport': args.provider, 'model': response.get('model'),
              'usage': response.get('usage'), 'answers': response.get('answers'),
              'gains': result['gains'], 'active': result['active'], 'fallback_reason': result['fallback_reason'],
              'validation_policy': VALIDATION_POLICY,
              'original_cache_status': result.get('original_cache_status')}
    write_json(args.output / (args.provider + '_probe_result.json'), report)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
