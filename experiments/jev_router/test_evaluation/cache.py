"""Test-only cache adapter reusing the frozen provider and judgment contracts."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import threading

import numpy as np

from experiments.jev_router.development_study import cache as frozen
from experiments.jev_router.development_study import judgments
from . import common

ALLOWED_SETS = ('E0:Q0', 'NUM:Q0', 'EA:Q0', 'EV:Q0', 'EAV:Q0', 'EAV:Q1', 'EAV:Q2')


def parse_sets(value):
    entries = value.split(',')
    if not entries or len(set(entries)) != len(entries) or any(x not in ALLOWED_SETS for x in entries):
        raise ValueError('Unregistered or repeated test request set')
    return [tuple(x.split(':')) for x in entries]


def load_roster(output):
    path = output / 'eligibility.npz'
    with np.load(path, allow_pickle=False) as source:
        ids, splits, eligible = (source[k].copy() for k in ('participant_ids', 'split', 'eligible'))
    if (ids.shape != (46,) or len(set(map(int, ids))) != 46 or splits.shape != (46,)
            or not np.all(splits == 'test') or eligible.shape != (46, 85)
            or eligible.dtype != np.dtype(bool)):
        raise ValueError('Test roster differs from the frozen cohort')
    return ids, splits, eligible


def load_profile(output, profile, roster):
    path = output / 'states' / (profile + '.jsonl')
    manifest_path = path.with_suffix('.manifest.json')
    manifest = common.read_json(manifest_path)
    if (manifest.get('status') != 'complete' or manifest.get('profile') != profile
            or manifest.get('records_sha256') != common.digest(path)
            or manifest.get('eligibility_sha256') != common.digest(output / 'eligibility.npz')
            or manifest.get('feature_sha256') != common.digest(output / 'features/test_LAST.npz')):
        raise ValueError('Test serialized state bindings are invalid')
    ids, _, eligible = roster
    index = {int(pid): i for i, pid in enumerate(ids)}
    rows, seen = [], set()
    for line in path.read_text().splitlines():
        row = json.loads(line)
        pid, slot = row['participant_id'], row['slot']
        identity = (pid, slot)
        if (pid not in index or type(slot) is not int or not 0 <= slot < 85
                or identity in seen or row.get('split') != 'test'):
            raise ValueError('Invalid test state identity or alignment')
        seen.add(identity)
        if bool(row['eligible']) != bool(eligible[index[pid], slot]):
            raise ValueError('Test state eligibility differs from frozen eligibility')
        frozen.validate_state(row['state'])
        if row['eligible']:
            if not 0 < row['state_content_tokens'] <= 4096:
                raise ValueError('Eligible test payload violates the frozen token budget')
            rows.append(row)
    if len(seen) != 1798 or len(rows) != int(eligible.sum()):
        raise ValueError('Missing test states or eligible requests')
    return manifest_path, rows


def export_gains(output, pair, manifest_path, items, responses, roster):
    profile, protocol = pair
    ids, splits, eligible = roster
    gains = np.ones((len(ids), 85, 3), dtype=np.float32)
    active = np.zeros((len(ids), 85), dtype=bool)
    index = {int(pid): i for i, pid in enumerate(ids)}
    entries = []
    selected = []
    for row, request_hash, _ in items:
        result = responses[request_hash]
        i, slot = index[row['participant_id']], row['slot']
        gains[i, slot], active[i, slot] = result['gains'], result['active']
        entries.append({'participant_id': row['participant_id'], 'slot': slot,
                        'request_hash': request_hash, 'status': result['status'],
                        'fallback_reason': result['fallback_reason']})
        selected.append(result)
    if (not np.isfinite(gains).all() or not np.allclose(gains.sum(-1), 3., atol=1e-6)
            or np.any(gains < 0) or np.any(gains > (2 if protocol == 'Q2' else 3))
            or np.any(active & ~eligible) or not np.all(gains[~eligible] == 1)):
        raise ValueError('Invalid exported test gains')
    successes = sum(row['status'] == 'success' for row in selected)
    metadata = {
        'status': 'complete', 'profile': profile, 'judgment': protocol,
        'provider': frozen.PROVIDER, 'records_manifest_sha256': common.digest(manifest_path),
        'questions_sha256': frozen._hash_json(judgments.build_questions(protocol)),
        **frozen._source_bindings(), 'entries': entries,
        'statistics': {'requests': len(selected), 'schema_successes': successes,
                       'schema_failures': len(selected) - successes,
                       'active': int(active.sum()), 'eligible': int(eligible.sum())},
        'first_issued_attempts': frozen._first_issued_attempts(selected),
        'test_filtering': 'No test-based exclusions or quality-threshold selection; retain neutral fallbacks.',
    }
    destination = common.private_output(output / 'gains') / (profile + '_' + protocol + '.npz')
    arrays = {'participant_ids': ids, 'split': splits, 'eligible': eligible,
              'active': active, 'gains': gains}
    meta_path = destination.with_suffix('.json')
    if meta_path.exists():
        previous = common.read_json(meta_path)
        if (previous.get('npz_sha256') != common.digest(destination)
                or {k: v for k, v in previous.items() if k != 'npz_sha256'} != metadata):
            raise ValueError('Previously bound test gains differ')
        with np.load(destination, allow_pickle=False) as saved:
            if any(not np.array_equal(saved[k], v) for k, v in arrays.items()):
                raise ValueError('Cached test gains differ from exported arrays')
        return previous
    temporary = destination.with_name(destination.name + '.tmp')
    with temporary.open('wb') as stream:
        os.chmod(temporary, 0o600)
        np.savez_compressed(stream, **arrays)
    temporary.replace(destination)
    metadata['npz_sha256'] = common.digest(destination)
    common.write_once(meta_path, metadata)
    return metadata


def run_cache(output=common.OUTPUT, sets=','.join(ALLOWED_SETS), live=False):
    output = common.private_output(output)
    pairs = parse_sets(sets)
    roster = load_roster(output)
    manifests, rows = {}, {}
    for profile in sorted({p[0] for p in pairs}):
        manifests[profile], rows[profile] = load_profile(output, profile, roster)
    by_set, jobs = frozen.interleaved_jobs(pairs, rows)
    cache = common.private_output(output / 'api_cache' / judgments.MODEL)
    pending = any(not (cache / (request_hash + '.json')).exists() for request_hash, _, _ in jobs)
    if pending and not live:
        raise ValueError('Required test judgments are absent and live calls are disabled')
    key = frozen.transport.read_key('typesafe') if pending and live else None
    responses, attempts, lock = {}, [0], threading.Lock()

    def call(job):
        request_hash, payload, protocol = job
        counter = [0]
        try:
            result = frozen.evaluate_request(payload, protocol, cache, live, key, counter)
            return request_hash, result
        finally:
            with lock:
                attempts[0] += counter[0]

    with ThreadPoolExecutor(max_workers=4) as pool:
        for offset in range(0, len(jobs), 4):
            futures = [pool.submit(call, job) for job in jobs[offset:offset + 4]]
            for future in as_completed(futures):
                request_hash, result = future.result()
                responses[request_hash] = result
            if len(responses) % 100 < 4 or len(responses) == len(jobs):
                print(common.canonical({'event': 'paper_test_jev_progress',
                    'completed': len(responses), 'total': len(jobs), 'new_attempts': attempts[0]}), flush=True)
    reports = [export_gains(output, pair, manifests[pair[0]], by_set[pair], responses, roster) for pair in pairs]
    result = {'status': 'complete', 'sets': [':'.join(pair) for pair in pairs],
              'unique_requests': len(jobs), 'new_attempts': attempts[0],
              'first_issued_attempts': frozen._first_issued_attempts(responses.values()),
              'statistics': {r['profile'] + ':' + r['judgment']: r['statistics'] for r in reports}}
    common.write_json(output / 'receipts' / ('judgments_' + '_'.join(p + q for p, q in pairs) + '.json'), result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=common.OUTPUT)
    parser.add_argument('--sets', default=','.join(ALLOWED_SETS))
    parser.add_argument('--live', action='store_true')
    args = parser.parse_args()
    try:
        result = run_cache(args.output, args.sets, args.live)
    except Exception as error:
        print(common.canonical({'status': 'failed', 'error_type': type(error).__name__}), flush=True)
        raise SystemExit(1) from None
    print(common.canonical(result), flush=True)


if __name__ == '__main__':
    main()
