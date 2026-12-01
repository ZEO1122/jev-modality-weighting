"""Registered V2 participant contrasts and fixed-checkpoint routing diagnostics."""
from __future__ import annotations

import argparse
import gc
import os
from pathlib import Path

import numpy as np

from experiments.jev_router.serialization_study import evaluate as prior
from . import common, experiment, registry


def linear_contrast(metric_values, bootstrap_values, terms):
    """Use paired seed metrics and shared participant draws, not ensembles."""
    if not terms or sum(terms.values()) != 0 or not set(terms).issubset(metric_values):
        raise ValueError('Invalid or unavailable registered contrast')
    seed_delta = sum(coefficient * np.asarray(metric_values[name], float) for name, coefficient in terms.items())
    draws = sum(coefficient * np.asarray(bootstrap_values[name], float) for name, coefficient in terms.items())
    return {'terms': terms, 'paired_seed_differences': seed_delta.tolist(),
        'mean_difference': float(seed_delta.mean()), 'sample_sd': float(seed_delta.std(ddof=1)),
        'positive_seed_count': int((seed_delta > 0).sum()),
        'participant_bootstrap_95ci': np.percentile(draws, [2.5, 97.5]).tolist()}


def summarize(output, allow_partial=False):
    output = Path(output)
    rows, bootstraps, values, missing, configs = [], {}, {}, [], []
    reference_ids = reference_truth = indices = None
    for condition in experiment.CONDITIONS:
        paths = [experiment.run_directory(output, condition, seed) for seed in experiment.SEEDS]
        if not all((path / 'complete.json').exists() for path in paths):
            missing.append(condition)
            continue
        config = common.read_json(experiment.config_path(output, condition))
        experiment.verify_contract(config)
        records = [experiment.validate_run(path, config) for path in paths]
        ids, truth = config['participants']['dev'], config['labels']['dev']
        if reference_ids is None:
            reference_ids, reference_truth = ids, truth
            indices = prior.bootstrap_indices(truth, replicates=10000, seed=20261010)
        elif reference_ids != ids or reference_truth != truth:
            raise ValueError('Contrasted conditions have different participants/labels')
        row = {'condition': condition, 'definition': config['condition'], 'seeds': list(experiment.SEEDS),
               'train': {}, 'dev': {}, 'parameters': records[0]['parameters']}
        for split in ('train', 'dev'):
            for name in prior.METRICS:
                scores = np.asarray([record[split][name] for record in records], float)
                if not np.isfinite(scores).all():
                    raise ValueError('Missing/nonfinite registered metric')
                row[split][name] = {'values': scores.tolist(), 'mean': float(scores.mean()),
                                    'sample_sd': float(scores.std(ddof=1))}
        probability = [experiment.archive(path / 'dev_predictions.npz')['probability'] for path in paths]
        bootstraps[condition] = prior.bootstrap_macro_f1(truth, probability, indices)
        values[condition] = row['dev']['macro_f1']['values']
        row['macro_f1_participant_bootstrap_95ci'] = np.percentile(bootstraps[condition], [2.5, 97.5]).tolist()
        rows.append(row)
        configs.append({'condition': condition, 'config_sha256': common.digest(experiment.config_path(output, condition))})
    if missing and not allow_partial:
        raise ValueError('The full registered 120-fit matrix is not complete')
    if not rows:
        raise ValueError('No condition has all five completed registered seeds')
    contrasts, unavailable = {}, []
    for definition in registry.contrasts():
        if set(definition['terms']).issubset(values):
            contrasts[definition['id']] = {**linear_contrast(values, bootstraps, definition['terms']),
                                            'primary': definition['primary']}
        else:
            unavailable.append(definition['id'])
    result = {'status': 'complete' if not missing else 'partial_registered_matrix',
        'completed_fits': len(rows) * 5, 'registered_fits': 120, 'conditions': rows,
        'contrasts': contrasts, 'missing_conditions': missing, 'unavailable_contrasts': unavailable,
        'configuration_hashes': configs, 'test_used': False, 'ensemble': False, 'std_ddof': 1,
        'bootstrap': {'replicates': 10000, 'seed': 20261010, 'unit': 'participant', 'stratified': True},
        'claim_boundary': 'Exploratory repeated-dev comparison after historical exposure. Bootstrap conditions on fitted models; seeds are not independent participants. No clinical validity or fresh-test claim.'}
    destination = common.private_output(output / 'evaluation')
    experiment.legacy.save_array_once(destination / 'participant_bootstrap_indices.npy', indices)
    filename = 'results.json' if not missing else 'results_' + str(len(rows)) + '_conditions.json'
    common.write_once(destination / filename, result)
    return result


def build_layer_probe(model, arm):
    """Reuse existing layers/weights to inspect where gain effects survive.

    Nested block computation is replayed at training=False and compared against
    the block's original output before any interpretation of the readout.
    """
    import tensorflow as tf
    blocks = [layer for layer in model.layers if type(layer).__name__ == 'TransformerBlock']
    if len(blocks) != 6:
        raise ValueError('Expected the fixed six unimodal blocks')
    before = [(weight.name, tuple(weight.shape)) for weight in model.weights]
    gains = model.get_layer('router_gain').output if arm['gate'] == 'learned' else model.inputs[-1]
    outputs = {}
    for index, modality in enumerate('AVT'):
        # Functional model.layers is topological, not modality creation order.
        # The audited builder creates blocks 0/1 for A, 2/3 for V, 4/5 for T.
        block = model.get_layer('transformer_block_' + str(2 * index + 1))
        hidden = block.input
        gain = gains[:, :, index] if arm['placement'] == 'query_row' else None
        attention = block.att(hidden, hidden, gain=gain, training=False)
        normalized = block.layernorm1(hidden + attention)
        replayed = block.layernorm2(normalized + block.ffn(normalized, training=False))
        outputs['attention_update_' + modality] = attention
        outputs['first_layernorm_' + modality] = normalized
        outputs['replayed_unimodal_' + modality] = replayed
        outputs['original_unimodal_' + modality] = block.output
        outputs['final_unimodal_' + modality] = (model.get_layer('final_gain_' + modality).output
            if arm['placement'] == 'final_representation' else block.output)
    pools = [layer for layer in model.layers if isinstance(layer, tf.keras.layers.GlobalAveragePooling1D)]
    if len(pools) != 1:
        raise ValueError('Expected one 12-dimensional pooled representation')
    outputs['pooled_representation'] = pools[0].output
    outputs['prediction'] = model.output
    probe = tf.keras.Model(model.inputs, outputs)
    if before != [(weight.name, tuple(weight.shape)) for weight in model.weights]:
        raise ValueError('Diagnostic probe unexpectedly added weights')
    return probe


def probe_values(probe, inputs):
    return {key: np.asarray(value) for key, value in probe(inputs, training=False).items()}


def verify_probe_replay(values):
    maximum = 0.
    for modality in 'AVT':
        original, replayed = values['original_unimodal_' + modality], values['replayed_unimodal_' + modality]
        np.testing.assert_allclose(original, replayed, rtol=0, atol=2e-7)
        maximum = max(maximum, float(np.max(np.abs(original - replayed))))
    return maximum


def layer_change(clean, changed):
    result = {}
    for name, value in clean.items():
        if name.startswith(('replayed_', 'original_')):
            continue
        difference = np.asarray(changed[name], float) - value
        norm = float(np.linalg.norm(value))
        result[name] = {'mean_absolute_change': float(np.abs(difference).mean()),
            'maximum_absolute_change': float(np.abs(difference).max()),
            'relative_l2_change': float(np.linalg.norm(difference) / norm) if norm > 1e-12 else None}
    return result


def diagnose(output, condition, seed, layer_readouts=False):
    import tensorflow as tf
    output = Path(output)
    arm = experiment.CONDITIONS[condition]
    if arm['gate'] != 'jev' or seed not in experiment.SEEDS:
        raise ValueError('Routing diagnostics require a registered dynamic Jev fit')
    config = common.read_json(experiment.config_path(output, condition))
    experiment.verify_contract(config)
    directory = experiment.run_directory(output, condition, seed)
    completed = experiment.validate_run(directory, config)
    destination = directory / ('routing_diagnostics_with_layers' if layer_readouts else 'routing_diagnostics')
    if (destination / 'complete.json').exists():
        result = common.read_json(destination / 'complete.json')
        if result['checkpoint_sha256'] != common.digest(directory / 'best.weights.h5'):
            raise ValueError('Diagnostic checkpoint changed')
        for name, expected in result['artifact_hashes'].items():
            if common.digest(destination / name) != expected:
                raise ValueError('Diagnostic artifact changed')
        return result
    if destination.exists() and any(destination.iterdir()):
        raise ValueError('Archive incomplete diagnostics before retry')
    common.private_output(destination)
    ns, _ = experiment.legacy.audited_v9(destination)
    model = experiment.build_model(arm, seed)
    model.load_weights(str(directory / 'best.weights.h5'))
    inputs, truth, auxiliary = experiment.load_split_inputs(config)
    clean = ns['infer_probabilities'](model, inputs['dev'], 8)
    np.testing.assert_allclose(clean, experiment.archive(directory / 'dev_predictions.npz')['probabilities'], rtol=0, atol=1e-7)
    # V2 deliberately moves fallback vectors too, using deterministic common
    # eligibility rather than per-provider active status.
    eligible = auxiliary['dev']['eligible']
    predictions, maps, reports, layer_variants = {}, {}, {}, {}
    for mode in ('QA', 'TOPIC'):
        rng = np.random.default_rng(20261010)
        prediction_rows, source_rows, report_rows = [], [], []
        for repeat in range(100):
            gains, sources, movement = prior.shuffle_gains(inputs['dev'][-1], eligible, mode, rng)
            adjusted = [*inputs['dev'][:-1], gains]
            probability = ns['infer_probabilities'](model, adjusted, 8)
            prediction_rows.append(probability)
            source_rows.append(sources)
            movement['common_eligible_slots'] = movement.pop('active_slots')
            report_rows.append({**movement, **prior.prediction_change(truth['dev'], clean, probability)})
            if repeat == 0:
                layer_variants[mode + '_first_prespecified_shuffle'] = gains
        predictions[mode] = np.asarray(prediction_rows)
        maps[mode] = np.asarray(source_rows)
        reports[mode] = report_rows
    replacements = {'uniform': np.ones_like(inputs['dev'][-1]),
                    'train_global_mean': auxiliary['dev']['global_gain'],
                    'train_slot_mean': auxiliary['dev']['slot_gain']}
    replacement_metrics = {}
    for name, gains in replacements.items():
        value = ns['infer_probabilities'](model, [*inputs['dev'][:-1], gains], 8)
        predictions[name] = value
        replacement_metrics[name] = prior.prediction_change(truth['dev'], clean, value)
    np.savez_compressed(destination / 'predictions.npz', participant_ids=config['participants']['dev'],
        truth=truth['dev'], clean=clean, **predictions)
    np.savez_compressed(destination / 'shuffle_sources.npz', common_eligible=eligible, **maps)
    common.write_once(destination / 'permutations.json', reports)
    result = {'status': 'complete', 'condition': condition, 'seed': seed, 'retrained': False,
        'config_sha256': completed['config_sha256'], 'checkpoint_sha256': common.digest(directory / 'best.weights.h5'),
        'shuffle_population': 'common eligible QA including neutral fallback; no data/availability changes',
        'replicates_per_mode': 100, 'permutation_seed': 20261010,
        'replacements': replacement_metrics, 'permutation_summary': {}}
    for mode, items in reports.items():
        result['permutation_summary'][mode] = {}
        for name in ('macro_f1_delta_from_clean', 'mean_absolute_probability_change', 'label_flip_fraction',
                     'source_moved_fraction', 'numerically_changed_fraction'):
            values = np.asarray([item[name] for item in items])
            result['permutation_summary'][mode][name] = {'mean': float(values.mean()),
                'permutation_percentiles_2_5_97_5': np.percentile(values, [2.5, 97.5]).tolist()}
    names = ['predictions.npz', 'shuffle_sources.npz', 'permutations.json']
    if layer_readouts:
        probe = build_layer_probe(model, arm)
        baseline_readout = probe_values(probe, inputs['dev'])
        proof = verify_probe_replay(baseline_readout)
        observations = {}
        for name, gains in {**layer_variants, **replacements}.items():
            changed = probe_values(probe, [*inputs['dev'][:-1], gains])
            proof = max(proof, verify_probe_replay(changed))
            observations[name] = layer_change(baseline_readout, changed)
        common.write_once(destination / 'layer_influence.json', {'replay_maximum_absolute_error': proof,
            'readouts': observations, 'new_weights_added': False,
            'interpretation': 'Readout sensitivity only, not clinical validity or evidence that a gain is correct.'})
        names.append('layer_influence.json')
    result['artifact_hashes'] = {name: common.digest(destination / name) for name in names}
    common.write_once(destination / 'complete.json', result)
    del model
    tf.keras.backend.clear_session()
    gc.collect()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('summarize', 'diagnose'))
    parser.add_argument('--output', type=Path, default=common.OUTPUT)
    parser.add_argument('--condition', choices=tuple(experiment.CONDITIONS))
    parser.add_argument('--seed', type=int, choices=experiment.SEEDS)
    parser.add_argument('--allow-partial', action='store_true')
    parser.add_argument('--layer-readouts', action='store_true')
    args = parser.parse_args()
    os.environ.update({'CUDA_VISIBLE_DEVICES': '-1', 'TF_NUM_INTRAOP_THREADS': '2',
        'TF_NUM_INTEROP_THREADS': '2', 'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '1', 'TF_CPP_MIN_LOG_LEVEL': '2'})
    if args.command == 'summarize':
        result = summarize(args.output, args.allow_partial)
        print(common.canonical({'status': result['status'], 'completed_fits': result['completed_fits']}))
    else:
        if args.condition is None or args.seed is None:
            parser.error('diagnose requires --condition and --seed')
        result = diagnose(args.output, args.condition, args.seed, args.layer_readouts)
        print(common.canonical({'status': result['status'], 'condition': args.condition, 'seed': args.seed}))


if __name__ == '__main__':
    main()
