"""Release training only after current artifacts and baseline parity pass."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import experiment
from .model import build_model, build_reference_model, prediction_parity_report


def verify(output):
    import tensorflow as tf
    output = Path(output).resolve()
    config = experiment.read_json(output / 'frozen_config.json')
    experiment.verify_contract(config)
    provider = config['provider_metadata']['transport']
    corpus = {}
    for variant in ('DESC', 'NUM'):
        report = experiment.read_json(output / ('corpus_' + provider + '_' + variant + '.json'))
        if report['schema_success_rate'] < .95 or report['train_nonneutral_gains'] < 1:
            raise ValueError('Full-corpus response/gain readiness failed')
        corpus[variant] = {key: report[key] for key in ('requests', 'schema_success_rate', 'train_nonneutral_gains')}
    data = experiment._archive(config['features_npz'])
    baseline = experiment.read_json(config['baseline_manifest'])
    ns, _ = experiment.audited_v9(output)
    parity = []
    for record in baseline['runs']:
        seed = record['seed']
        original = build_reference_model(seed)
        original.load_weights(str(experiment.ROOT / record['checkpoint']))
        adapted = build_model('H_IDENTITY', seed)
        adapted.load_weights(str(experiment.ROOT / record['checkpoint']))
        for split in ('train', 'dev'):
            take = data['split'] == split
            inputs = [data[m][take].astype(np.float32) for m in 'AVT'] + [data['position_ids'][take].astype(np.int32)]
            saved_path = experiment.ROOT / record['run_directory'] / (split + '_predictions.npz')
            with np.load(saved_path, allow_pickle=False) as saved:
                reference = ns['infer_probabilities'](original, inputs, 8)
                np.testing.assert_array_equal(reference, saved['probabilities'])
            gains = np.ones((len(inputs[0]), 85, 3), np.float32)
            predicted = ns['infer_probabilities'](adapted, inputs + [gains], 8)
            result = prediction_parity_report(reference, predicted)
            if not result['passes_amended_target'] or not result['argmax_identical']:
                raise ValueError('Identity-gain baseline parity failed')
            parity.append({'seed': seed, 'split': split, **result})
        del original, adapted
        tf.keras.backend.clear_session()
    release = {'status': 'passed', 'config_sha256': experiment.digest(output / 'frozen_config.json'),
               'conditions': list(experiment.CONDITIONS), 'corpus_checks': corpus,
               'identity_parity': parity, 'baseline_retained': True,
               'clinical_validation': False, 'test_evaluated': False}
    experiment.write_once(output / 'verification/release.json', release)
    return release


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.output)
    print(json.dumps({'event': 'preflight_released', 'status': result['status'],
                     'conditions': result['conditions'], 'corpus_checks': result['corpus_checks'],
                     'parity_max_error': max(p['max_absolute_error'] for p in result['identity_parity'])}), flush=True)


if __name__ == '__main__':
    main()
