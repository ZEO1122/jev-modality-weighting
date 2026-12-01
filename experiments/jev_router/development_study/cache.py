"""Bounded TypeSafe cache generation for the approved v2 study.

Network access requires --live. Training reads immutable exported gains, never
this transport. Errors and raw responses remain in private caches; neither
credentials nor interview contents appear in progress or exception messages.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import threading
import time

import numpy as np

from . import common, judgments
from experiments.jev_router.serialization_study import jev_adapter as transport

PROFILES = ('E0', 'EA', 'EV', 'EAV', 'EAVC')
PROVIDER = {'transport': 'typesafe', **transport.PROVIDERS['typesafe']}
SEED = 20261010
MINIMUM_TRAIN_SUCCESS = .95
ATTEMPT_COUNT_VERSION = 'stdlib_urllib_audit_exact_endpoint_thread_local_v1'
_AUDIT_LOCAL = threading.local()
_AUDIT_INSTALL_LOCK = threading.Lock()
_AUDIT_INSTALLED = False
STATE_ROOTS = {'scope', 'question', 'text', 'audio', 'visual', 'shared_limits', 'alignment'}
FORBIDDEN_KEYS = {'id', 'participant_id', 'patient_id', 'subject_id', 'split', 'label',
                  'labels', 'diagnosis', 'prediction', 'predictions', 'private_provenance',
                  'provenance', 'source_path', 'path', 'file_path', 'filename'}


class CacheContractError(ValueError):
    """Only constant, non-sensitive explanations cross the public CLI boundary."""


def _provider_audit_hook(event, args):
    """Count only; never inspect/retain body, headers, method or arbitrary URLs.

    CPython's OpenerDirector.open emits urllib.Request before _open. This is a
    local attempt, not proof of delivery, server processing or provider billing.
    The permanent hook is dormant outside the scoped thread-local counter.
    """
    try:
        if event == 'urllib.Request' and type(args[0]) is str and args[0] == PROVIDER['endpoint']:
            counter = getattr(_AUDIT_LOCAL, 'counter', None)
            if counter is not None:
                counter[0] += 1
    except BaseException:
        # Observability must never change transport behavior or expose data.
        return


@contextmanager
def provider_attempts(counter):
    global _AUDIT_INSTALLED
    with _AUDIT_INSTALL_LOCK:
        if not _AUDIT_INSTALLED:
            sys.addaudithook(_provider_audit_hook)
            _AUDIT_INSTALLED = True
    previous = getattr(_AUDIT_LOCAL, 'counter', None)
    _AUDIT_LOCAL.counter = counter
    try:
        yield
    finally:
        if previous is None:
            del _AUDIT_LOCAL.counter
        else:
            _AUDIT_LOCAL.counter = previous


def _record_attempts(record, counter):
    record['attempted_provider_requests'] = counter[0]
    record['provider_retries'] = max(0, counter[0] - 1)


def _first_issued_attempts(responses):
    unique = {record['request_hash']: record for record in responses}
    return {'unique_request_hashes': len(unique),
            'attempted_provider_requests': sum(r['attempted_provider_requests'] for r in unique.values()),
            'provider_retries': sum(r['provider_retries'] for r in unique.values()),
            'meaning': 'Original locally issued attempts for these unique cached requests; not this-run traffic or billing.'}


def _hash_json(value):
    return hashlib.sha256(common.canonical(value).encode('utf8')).hexdigest()


def parse_sets(value):
    entries = value.split(',') if isinstance(value, str) else value
    result = []
    for entry in entries:
        parts = entry.split(':') if isinstance(entry, str) else tuple(entry)
        if len(parts) != 2 or parts[0] not in PROFILES or parts[1] not in judgments.PROTOCOLS:
            raise CacheContractError('Unregistered profile or judgment')
        pair = tuple(parts)
        if pair in result:
            raise CacheContractError('Repeated request set')
        result.append(pair)
    if not result:
        raise CacheContractError('At least one request set is required')
    return result


def validate_state(state):
    """Reject identifying metadata and filesystem references before transport.

    This validates structural metadata, not whether an interview's wording is
    personally identifying; the original release/de-identification rules still
    govern the dataset. PHQ mentions in ordinary text are not clinical labels.
    """
    if not isinstance(state, dict) or not set(state).issubset(STATE_ROOTS):
        raise CacheContractError('Provider state must use the flat approved schema')
    if not {'question', 'text', 'audio', 'visual'}.issubset(state):
        raise CacheContractError('Provider state lacks a required modality')

    def visit(value):
        if isinstance(value, dict):
            for key, item in value.items():
                lowered = key.lower()
                if (lowered in FORBIDDEN_KEYS or lowered.startswith('phq')
                        or lowered.endswith(('_path', '_sha256'))):
                    raise CacheContractError('Private metadata is forbidden in provider state')
                visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)
        elif isinstance(value, str):
            if any(marker in value for marker in ('/home/', '/tmp/', 'file://', 'Data/runs/', 'Data/DAIC-WOZ/')):
                raise CacheContractError('Filesystem references are forbidden in provider state')
    visit(state)
    try:
        common.canonical(state)
    except (TypeError, ValueError):
        raise CacheContractError('Provider state contains non-JSON or nonfinite values') from None


def _bound_path(path, expected, directory):
    resolved = Path(path)
    if not resolved.is_absolute():
        resolved = Path(directory) / resolved
    resolved = resolved.resolve()
    if not resolved.is_file() or common.digest(resolved) != expected:
        raise CacheContractError('Bound input artifact is missing or changed')
    return resolved


def load_roster():
    """Use the frozen v1 sidecar only for cohort/eligibility and E0 parity."""
    base = common.V1_OUTPUT
    manifest_path = base / 'sidecar_manifest.json'
    manifest = common.read_json(manifest_path)
    if manifest.get('status') != 'complete':
        raise CacheContractError('Frozen eligibility is not complete')
    eligibility_path = _bound_path(manifest['eligible_path'], manifest['eligible_sha256'], base)
    records_path = _bound_path(manifest['records_path'], manifest['records_sha256'], base)
    with np.load(eligibility_path, allow_pickle=False) as arrays:
        ids = arrays['participant_ids'].copy()
        splits = arrays['split'].astype(str)
        eligible = arrays['eligible'].copy()
    if (ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer)
            or len(set(map(int, ids))) != len(ids)
            or splits.shape != ids.shape or eligible.shape != (len(ids), 85)
            or not set(map(str, splits)).issubset({'train', 'dev'})
            or not np.isin(eligible, [False, True]).all()):
        raise CacheContractError('Frozen roster or eligibility shape is invalid')
    baseline = {}
    for line in records_path.read_text().splitlines():
        row = json.loads(line)
        key = (int(row['participant_id']), int(row['slot']))
        if key in baseline:
            raise CacheContractError('Duplicate frozen QA identity')
        baseline[key] = row
    return ids, splits, eligible.astype(bool), baseline, manifest


def load_profile(output, profile, roster):
    if profile not in PROFILES:
        raise CacheContractError('Unregistered profile')
    manifest_path = output / 'states' / (profile + '.manifest.json')
    manifest = common.read_json(manifest_path)
    if manifest.get('status') != 'complete' or manifest.get('profile') != profile:
        raise CacheContractError('State materialization is incomplete or has the wrong profile')
    path = output / 'states' / (profile + '.jsonl')
    _bound_path(path, manifest['records_sha256'], output)
    ids, splits, eligible, baseline, frozen_manifest = roster
    if (Path(manifest.get('records_path', '')).resolve() != path.resolve()
            or manifest.get('eligibility_sha256') != frozen_manifest['eligible_sha256']
            or manifest.get('feature_sha256') != frozen_manifest['source_hashes']['features']):
        raise CacheContractError('Profile source bindings differ from frozen predictor inputs')
    index = {int(pid): i for i, pid in enumerate(ids)}
    rows, seen = [], set()
    for line in path.read_text().splitlines():
        row = json.loads(line)
        pid, slot = row.get('participant_id'), row.get('slot')
        if type(pid) is not int or pid not in index or type(slot) is not int or not 0 <= slot < 85:
            raise CacheContractError('State QA identity is outside the frozen roster')
        key, i = (pid, slot), index[pid]
        if key in seen or key not in baseline:
            raise CacheContractError('Repeated or unknown state QA identity')
        seen.add(key)
        if (row.get('split') != str(splits[i]) or type(row.get('eligible')) is not bool
                or row['eligible'] != bool(eligible[i, slot])):
            raise CacheContractError('State eligibility or split differs from the frozen roster')
        count = row.get('state_content_tokens')
        if type(count) is not int or count < 1 or (row['eligible'] and count > 4096):
            raise CacheContractError('State token budget is invalid')
        validate_state(row.get('state'))
        if profile == 'E0' and common.canonical(row['state']) != common.canonical(baseline[key]['DESC']):
            raise CacheContractError('E0 state differs from the frozen DESC payload')
        rows.append(row)
    expected = {(int(ids[i]), int(slot)) for i, slot in np.argwhere(eligible)}
    if not expected.issubset(seen) or seen != set(baseline):
        raise CacheContractError('State profile omits frozen selected QA')
    if (manifest.get('row_count') != len(rows)
            or manifest.get('eligible_count') != int(eligible.sum())):
        raise CacheContractError('State manifest record count differs')
    return manifest_path, sorted(rows, key=lambda row: (row['participant_id'], row['slot']))


def _source_bindings():
    return {'response_validation_version': judgments.VERSION,
            'judgments_source_sha256': common.digest(judgments.__file__),
            'transport_source_sha256': common.digest(transport.__file__),
            'attempt_count_version': ATTEMPT_COUNT_VERSION}


def _normalize_response(record, protocol):
    if 'response' not in record:
        if record.get('status') != 'failure':
            raise CacheContractError('Cached request lacks its response or failure status')
        return [1., 1., 1.], False, record.get('fallback_reason', 'transport_failure')
    try:
        result = judgments.response_to_gains(record['response'], protocol)
    except (ValueError, TypeError, KeyError, AttributeError):
        if record.get('status') != 'failure':
            raise CacheContractError('Invalid cached response is not marked as a failure') from None
        return [1., 1., 1.], False, 'invalid_response'
    if record.get('status') != 'success':
        raise CacheContractError('Valid cached response is not marked as a success')
    return result


def evaluate_request(payload, protocol, cache_directory, live=False, key=None, attempt_counter=None):
    """Cache the first response/failure; never resample an invalid/low score."""
    request_hash = _hash_json(payload)
    path = cache_directory / (request_hash + '.json')
    binding = _source_bindings()
    if path.exists():
        record = common.read_json(path)
        if (record.get('request_hash') != request_hash or record.get('request') != payload
                or record.get('provider') != PROVIDER
                or any(record.get(name) != value for name, value in binding.items())):
            raise CacheContractError('Cached response provenance differs from this request')
        attempts = record.get('attempted_provider_requests')
        if (type(attempts) is not int or attempts < 0
                or type(record.get('provider_retries')) is not int
                or record['provider_retries'] != max(0, attempts - 1)):
            raise CacheContractError('Cached attempt counts are missing or inconsistent')
        if record.get('status') == 'fatal':
            raise transport.FatalProviderError('A cached response changed the pinned model revision')
        gains, active, reason = _normalize_response(record, protocol)
        if (record.get('gains') != gains or record.get('active') != active
                or record.get('fallback_reason') != reason):
            raise CacheContractError('Cached gain validation differs from the bound response')
        return record
    if not live:
        raise CacheContractError('A required v2 response is absent and live calls are disabled')
    if not key:
        raise CacheContractError('Explicit TypeSafe credentials are required for live calls')
    record = {'request_hash': request_hash, 'request': payload, 'provider': PROVIDER,
              'model': judgments.MODEL, 'timestamp_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
              **binding}
    counter = [0] if attempt_counter is None else attempt_counter
    start = time.monotonic()
    try:
        with provider_attempts(counter):
            response = transport.request_json(payload, 'typesafe', key)
        try:
            common.canonical(response)
        except (ValueError, TypeError):
            # Preserve malformed provider values as a JSON string, without
            # putting NaN/non-JSON values into the strict cache envelope.
            record['invalid_response_json'] = json.dumps(response, ensure_ascii=False)
            raise ValueError('Nonfinite provider JSON') from None
        record['response'] = response
        if isinstance(response, dict) and response.get('model') not in (None, judgments.MODEL):
            # A silently changed model is a batch configuration failure. Do
            # not populate the whole corpus with neutral substituted results.
            raise transport.FatalProviderError('The provider returned an unexpected model revision')
        gains, active, reason = judgments.response_to_gains(response, protocol)
        record.update(status='success', gains=gains, active=bool(active), fallback_reason=reason,
                      model=response['model'], usage=response.get('usage', {}))
    except transport.FatalProviderError:
        if 'response' in record:
            record.update(status='fatal', gains=None, active=False,
                          fallback_reason='unexpected_model_revision',
                          model=record['response'].get('model'),
                          usage=record['response'].get('usage', {}),
                          elapsed_seconds=time.monotonic() - start)
            _record_attempts(record, counter)
            common.write_json(path, record)
        raise
    except (RuntimeError, ValueError, TypeError, KeyError, AttributeError) as error:
        record.update(status='failure', gains=[1., 1., 1.], active=False,
                      fallback_reason='invalid_response' if ('response' in record or 'invalid_response_json' in record)
                      else type(error).__name__, usage={})
    record['elapsed_seconds'] = time.monotonic() - start
    _record_attempts(record, counter)
    common.write_json(path, record)
    return record


def _selected(rows, pilot):
    rows = [row for row in rows if row['eligible'] and (not pilot or row['split'] == 'train')]
    if pilot:
        selected = random.Random(SEED).sample(range(len(rows)), min(50, len(rows)))
        rows = [rows[i] for i in sorted(selected)]
    return rows


def interleaved_jobs(sets, rows_by_profile, pilot=False):
    """Deterministic balanced interleaving and exact-payload deduplication."""
    rng = random.Random(SEED)
    by_set, queues = {}, {}
    for pair in sorted(sets):
        profile, protocol = pair
        items = []
        for row in _selected(rows_by_profile[profile], pilot):
            payload = judgments.make_request(row['state'], protocol)
            items.append((row, _hash_json(payload), payload))
        by_set[pair] = items
        queues[pair] = items[:]
        rng.shuffle(queues[pair])
    jobs, seen = [], set()
    while any(queues.values()):
        order = [pair for pair in sorted(sets) if queues[pair]]
        rng.shuffle(order)
        for pair in order:
            _, request_hash, payload = queues[pair].pop()
            if request_hash not in seen:
                seen.add(request_hash)
                jobs.append((request_hash, payload, pair[1]))
    return by_set, jobs


def _statistics(items, responses):
    result = {}
    for split in ('train', 'dev'):
        selected = [responses[request_hash] for row, request_hash, _ in items if row['split'] == split]
        successes = sum(value['status'] == 'success' for value in selected)
        result[split] = {'requests': len(selected), 'schema_successes': successes,
                         'schema_success_rate': successes / len(selected) if selected else None,
                         'active': sum(bool(value['active']) for value in selected),
                         'nonneutral': sum(any(abs(g - 1.) > 1e-6 for g in value['gains']) for value in selected)}
    return result


def _export(output, pair, manifest_path, items, responses, roster, pilot):
    profile, protocol = pair
    ids, splits, eligible, _, _ = roster
    stats = _statistics(items, responses)
    train_rate = stats['train']['schema_success_rate']
    complete = train_rate is not None and train_rate >= MINIMUM_TRAIN_SUCCESS
    entries = [{'participant_id': row['participant_id'], 'slot': row['slot'],
                'request_hash': request_hash, 'status': responses[request_hash]['status'],
                'fallback_reason': responses[request_hash]['fallback_reason']}
               for row, request_hash, _ in items]
    metadata = {'status': 'complete' if complete else 'blocked', 'profile': profile,
                'judgment': protocol, 'provider': PROVIDER,
                'records_manifest_sha256': common.digest(manifest_path),
                'questions_sha256': _hash_json(judgments.build_questions(protocol)),
                **_source_bindings(), 'entries': entries, 'per_split': stats,
                'first_issued_attempts': _first_issued_attempts(responses[request_hash] for _, request_hash, _ in items),
                'schema_success_threshold': MINIMUM_TRAIN_SUCCESS,
                'release_ready': bool(complete and not pilot), 'pilot': bool(pilot)}
    if pilot:
        common.write_once(output / 'pilot' / (profile + '_' + protocol + '.json'), metadata)
        return metadata
    gains = np.ones((len(ids), 85, 3), dtype=np.float32)
    active = np.zeros((len(ids), 85), dtype=bool)
    index = {int(pid): i for i, pid in enumerate(ids)}
    for row, request_hash, _ in items:
        i, slot = index[row['participant_id']], row['slot']
        gains[i, slot] = responses[request_hash]['gains']
        active[i, slot] = responses[request_hash]['active']
    destination = common.private_output(output / 'gains') / (profile + '_' + protocol + '.npz')
    meta_path = destination.with_suffix('.json')
    if meta_path.exists():
        existing = common.read_json(meta_path)
        if not destination.exists() or existing.get('npz_sha256') != common.digest(destination):
            raise CacheContractError('Previously exported gains are missing or changed')
        if {name: value for name, value in existing.items() if name != 'npz_sha256'} != metadata:
            raise CacheContractError('Refusing to replace a different gains export')
        with np.load(destination, allow_pickle=False) as arrays:
            for name, expected in {'participant_ids': ids, 'split': splits, 'eligible': eligible,
                                   'active': active, 'gains': gains}.items():
                if not np.array_equal(arrays[name], expected):
                    raise CacheContractError('Exported array differs from cached judgments')
        return existing
    temporary = destination.with_name(destination.name + '.tmp')
    with temporary.open('wb') as stream:
        os.chmod(temporary, 0o600)
        np.savez_compressed(stream, participant_ids=ids, split=splits, eligible=eligible,
                            active=active, gains=gains)
    temporary.replace(destination)
    metadata['npz_sha256'] = common.digest(destination)
    common.write_json(meta_path, metadata)
    return metadata


def run_cache(output=common.OUTPUT, sets='E0:Q0', pilot=False, live=False, workers=4):
    if type(workers) is not int or not 1 <= workers <= 4:
        raise CacheContractError('Worker count must be between one and four')
    output = Path(output).resolve()
    if output == common.V1_OUTPUT.resolve() or common.V1_OUTPUT.resolve() in output.parents:
        raise CacheContractError('The completed v1 output cannot be used as a v2 cache')
    output = common.private_output(output)
    sets = parse_sets(sets)
    roster = load_roster()
    manifests, rows = {}, {}
    for profile in sorted({pair[0] for pair in sets}):
        manifests[profile], rows[profile] = load_profile(output, profile, roster)
    by_set, jobs = interleaved_jobs(sets, rows, pilot)
    cache = common.private_output(output / 'api_cache' / judgments.MODEL)
    pending = any(not (cache / (request_hash + '.json')).exists() for request_hash, _, _ in jobs)
    if pending and not live:
        raise CacheContractError('Required v2 responses are absent and live calls are disabled')
    key = transport.read_key('typesafe') if pending and live else None
    responses = {}
    run_counts = {'attempted_provider_requests': 0, 'provider_retries': 0,
                  'unique_requests_with_attempts': 0,
                  'meaning': 'New locally issued attempts in this invocation; cache replays contribute zero. Not a billing count.'}
    count_lock = threading.Lock()

    def call(job):
        request_hash, payload, protocol = job
        counter = [0]
        try:
            return request_hash, evaluate_request(payload, protocol, cache, live=live, key=key,
                                                   attempt_counter=counter)
        finally:
            with count_lock:
                run_counts['attempted_provider_requests'] += counter[0]
                run_counts['provider_retries'] += max(0, counter[0] - 1)
                run_counts['unique_requests_with_attempts'] += int(counter[0] > 0)

    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for offset in range(0, len(jobs), workers):
                futures = [pool.submit(call, job) for job in jobs[offset:offset + workers]]
                for future in as_completed(futures):
                    request_hash, result = future.result()
                    responses[request_hash] = result
                if len(responses) % 100 < workers or len(responses) == len(jobs):
                    print(common.canonical({'event': 'jev_v2_cache_progress', 'completed': len(responses),
                                            'total_unique_requests': len(jobs), 'pilot': bool(pilot),
                                            'new_attempts_this_run': run_counts['attempted_provider_requests']}), flush=True)
    except Exception as error:
        # The pool has waited for this small in-flight batch. Attach only safe
        # aggregate counters; main never emits the exception's message/body.
        error.cache_new_attempts_this_run = dict(run_counts)
        raise
    reports = [_export(output, pair, manifests[pair[0]], by_set[pair], responses, roster, pilot)
               for pair in sets]
    return {'status': 'complete' if all(r['status'] == 'complete' for r in reports) else 'blocked',
            'pilot': bool(pilot), 'sets': [{'profile': r['profile'], 'judgment': r['judgment'],
                'status': r['status'], 'per_split': r['per_split'], 'release_ready': r['release_ready']}
                for r in reports], 'logical_requests': sum(len(items) for items in by_set.values()),
            'unique_requests': len(jobs),
            'first_issued_attempts': _first_issued_attempts(responses.values()),
            'new_attempts_this_run': run_counts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=common.OUTPUT)
    parser.add_argument('--sets', required=True, help='Comma-separated PROFILE:Q0/Q1/Q2 pairs')
    parser.add_argument('--pilot', action='store_true')
    parser.add_argument('--live', action='store_true')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    try:
        report = run_cache(args.output, args.sets, args.pilot, args.live, args.workers)
    except (CacheContractError, transport.FatalProviderError, ValueError, KeyError, OSError) as error:
        print(common.canonical({'status': 'blocked', 'error_type': type(error).__name__,
                                'new_attempts_this_run': getattr(error, 'cache_new_attempts_this_run', None),
                                'detail': 'Cache preparation or provider operation failed; inspect private bound artifacts.'}))
        return 2
    print(common.canonical(report))
    return 0 if report['status'] == 'complete' else 2


if __name__ == '__main__':
    raise SystemExit(main())
