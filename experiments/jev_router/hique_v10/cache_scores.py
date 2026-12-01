"""Create private, provenance-bound Jev gain arrays outside model training."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path

import numpy as np

from .jev_adapter import (CONTRACT, PROVIDERS, VALIDATION_POLICY, canonical, evaluate_state,
                          private_output, read_key, write_json)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_records(output):
    output = private_output(output)
    manifest = json.loads((output / 'sidecar_manifest.json').read_text())
    for kind in ('records', 'eligible', 'reference'):
        if digest(manifest[kind + '_path']) != manifest[kind + '_sha256']:
            raise ValueError('Sidecar provenance mismatch: ' + kind)
    rows = [json.loads(line) for line in Path(manifest['records_path']).read_text().splitlines()]
    with np.load(manifest['eligible_path'], allow_pickle=False) as saved:
        ids, splits, eligible = saved['participant_ids'], saved['split'], saved['eligible']
    keys = [(int(row['participant_id']), int(row['slot'])) for row in rows]
    if len(set(keys)) != len(keys):
        raise ValueError('Repeated sidecar keys')
    id_index = {int(pid): i for i, pid in enumerate(ids)}
    for row in rows:
        i, slot = id_index[int(row['participant_id'])], int(row['slot'])
        if str(splits[i]) != row['split'] or bool(eligible[i, slot]) != row['eligible']:
            raise ValueError('Record/array alignment differs')
    return manifest, rows, ids, splits, eligible


def run_scores(output, provider, variant='DESC', pilot=False, live=False, workers=4):
    if variant not in ('NUM', 'DESC'):
        raise ValueError('Unknown serialization')
    output = private_output(output)
    if live:
        read_key(provider)  # Fail before starting a batch, never silently switch providers.
    manifest, rows, ids, splits, eligible = load_records(output)
    candidates = [row for row in rows if row['eligible'] and (not pilot or row['split'] == 'train')]
    if pilot:
        rng = np.random.default_rng(20261010)
        chosen = rng.choice(len(candidates), min(50, len(candidates)), replace=False)
        candidates = [candidates[int(i)] for i in sorted(chosen)]
    contract_hash = digest(CONTRACT)
    run_key = {'provider': provider, 'variant': variant, 'pilot': bool(pilot),
               'records_sha256': manifest['records_sha256'], 'contract_sha256': contract_hash,
               'validation_policy': VALIDATION_POLICY,
               'response_model': PROVIDERS[provider]['response_model']}
    name = ('pilot_' if pilot else 'corpus_') + provider + '_' + variant
    audit_path = output / (name + '.json')
    if audit_path.exists():
        existing = json.loads(audit_path.read_text())
        if existing.get('contract') != run_key:
            raise ValueError('Existing judgment batch has a different contract')
        if existing.get('status') == 'complete':
            if not pilot:
                gain_path = Path(existing['gains_path'])
                if digest(gain_path) != existing['gains_sha256']:
                    raise ValueError('Completed gain artifact changed')
                gain_meta = json.loads(gain_path.with_suffix('.json').read_text())
                if gain_meta['contract'] != run_key or gain_meta['npz_sha256'] != existing['gains_sha256']:
                    raise ValueError('Completed gain metadata changed')
            return existing
    cache = output / 'api_cache' / provider
    results = []

    def call(row):
        value = evaluate_state(row[variant], provider, cache, eligible=True, live=live)
        return row, value

    # Small bounded batches allow fail-fast cancellation without scheduling the corpus.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(candidates), workers):
            futures = [pool.submit(call, row) for row in candidates[start:start + workers]]
            for future in as_completed(futures):
                row, result = future.result()
                results.append((row, result))
            if len(results) % 100 < workers or len(results) == len(candidates):
                print(json.dumps({'event': 'jev_cache_progress', 'provider': provider,
                                  'variant': variant, 'completed': len(results), 'total': len(candidates)}), flush=True)
    ordered = sorted(results, key=lambda pair: (pair[0]['participant_id'], pair[0]['slot']))
    gains_values = np.asarray([value['gains'] for _, value in ordered], dtype=float).reshape(-1, 3)
    successes = sum(value['status'] == 'success' for _, value in ordered)
    active_count = sum(bool(value['active']) for _, value in ordered)
    nonneutral = int(np.any(np.abs(gains_values - 1.) > 1e-6, axis=1).sum())
    report = {'status': 'complete', 'contract': run_key, 'requests': len(ordered),
              'schema_successes': successes, 'schema_success_rate': successes / len(ordered) if ordered else 0.,
              'joint_assessable_and_nonzero': active_count, 'nonneutral_gains': nonneutral,
              'gain_mean_AVT': gains_values.mean(axis=0).tolist() if ordered else [1.] * 3,
              'gain_variance_AVT': gains_values.var(axis=0).tolist() if ordered else [0.] * 3,
              'label_accessed': False, 'pilot_selection_seed': 20261010 if pilot else None,
              'usage_input_tokens': sum(value.get('response', {}).get('usage', {}).get('input_tokens', 0) for _, value in ordered),
              'gain_intervention_present': nonneutral > 0,
              'cache_location': str(cache), 'per_modality_assessable': {}}
    for modality in ('audio', 'visual', 'text'):
        report['per_modality_assessable'][modality] = sum(
            value['status'] == 'success' and value['response']['answers'][modality + '_assessable']['noul'] >= .5
            for _, value in ordered)
    if not pilot:
        indexed = {int(pid): i for i, pid in enumerate(ids)}
        gains = np.ones((len(ids), 85, 3), dtype=np.float32)
        active = np.zeros((len(ids), 85), dtype=bool)
        request_keys = []
        for row, value in ordered:
            i, slot = indexed[int(row['participant_id'])], int(row['slot'])
            gains[i, slot], active[i, slot] = value['gains'], bool(value['active'])
            request_keys.append({'participant_id': int(row['participant_id']), 'slot': slot,
                                 'request_hash': value['request_hash'], 'status': value['status'],
                                 'fallback_reason': value['fallback_reason']})
        path = output / ('gains_' + variant + '.npz')
        # Refuse mixing providers or versions in a shared array filename.
        meta_path = path.with_suffix('.json')
        if meta_path.exists():
            old = json.loads(meta_path.read_text())
            if old['contract'] != run_key:
                raise ValueError('Gain output already belongs to another provider/contract')
        np.savez_compressed(path, participant_ids=ids, split=splits, gains=gains,
                            eligible=eligible, active=active)
        write_json(meta_path, {'contract': run_key, 'npz_sha256': digest(path),
                    'provider_metadata': {'transport': provider, **PROVIDERS[provider]},
                    'entries': request_keys})
        report.update(gains_path=str(path), gains_sha256=digest(path),
                      train_nonneutral_gains=int(np.any(np.abs(gains[splits == 'train'] - 1.) > 1e-6, axis=2).sum()))
    write_json(audit_path, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--provider', choices=PROVIDERS, required=True)
    parser.add_argument('--variant', choices=['NUM', 'DESC'], default='DESC')
    parser.add_argument('--pilot', action='store_true')
    parser.add_argument('--live', action='store_true')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.workers <= 8:
        raise ValueError('Worker count must be between1 and8')
    report = run_scores(args.output, args.provider, args.variant, args.pilot, args.live, args.workers)
    print(canonical({key: value for key, value in report.items() if key != 'cache_location'}))


if __name__ == '__main__':
    main()
