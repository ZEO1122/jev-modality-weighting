"""Check real saved R0 predictions before any new placement comparison."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import placements
from .common import OUTPUT, ROOT, V1_OUTPUT, digest, private_output, read_json, write_once
from experiments.jev_router.serialization_study import experiment as legacy


def verify(output=OUTPUT):
    import tensorflow as tf

    output = private_output(output)
    target = output / 'verification/baseline_parity.json'
    original_config = read_json(V1_OUTPUT / 'frozen_config.json')
    legacy.verify_contract(original_config)
    inputs, _, _ = legacy.load_split_inputs(original_config, 'R0')
    ns, _ = legacy.audited_v9(output / 'verification/baseline_source')
    proofs, artifacts = [], {str(V1_OUTPUT / 'frozen_config.json'): digest(V1_OUTPUT / 'frozen_config.json')}
    for seed in (101, 211, 307, 401, 503):
        directory = V1_OUTPUT / 'runs' / ('R0_seed' + str(seed))
        checkpoint = directory / 'best.weights.h5'
        artifacts[str(checkpoint)] = digest(checkpoint)
        for placement in ('query_row', 'final_representation'):
            model = placements.build_model(placement, seed)
            model.load_weights(str(checkpoint))
            for split in ('train', 'dev'):
                saved_path = directory / (split + '_predictions.npz')
                artifacts[str(saved_path)] = digest(saved_path)
                with np.load(saved_path, allow_pickle=False) as saved:
                    expected = saved['probabilities']
                actual = ns['infer_probabilities'](model, inputs[split], 8)
                np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-7)
                if not np.array_equal(np.argmax(actual, axis=-1), np.argmax(expected, axis=-1)):
                    raise ValueError('Neutral-gain placement changes saved R0 decisions')
                proofs.append({'seed': seed, 'placement': placement, 'split': split,
                               'participants': len(actual), 'maximum_absolute_error': float(np.max(np.abs(actual - expected))),
                               'argmax_equal': True, 'absolute_tolerance': 2e-7})
            del model
            tf.keras.backend.clear_session()
    paths = ['experiments/jev_router/development_study/' + name for name in
             ('baseline_parity.py', 'placements.py', 'common.py')]
    result = {'status': 'passed', 'reference': 'v1 saved R0 no-cross checkpoints and train/dev predictions',
              'proofs': proofs, 'artifact_hashes': artifacts,
              'source_hashes': {relative: digest(ROOT / relative) for relative in paths},
              'test_evaluated': False, 'trained': False}
    write_once(target, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    result = verify(args.output)
    print(json.dumps({'event': 'saved_prediction_parity', 'status': result['status'],
                     'comparisons': len(result['proofs']),
                     'max_error': max(row['maximum_absolute_error'] for row in result['proofs'])}), flush=True)


if __name__ == '__main__':
    main()
