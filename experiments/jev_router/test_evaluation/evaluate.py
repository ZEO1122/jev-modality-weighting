"""Frozen-checkpoint test extension; no training or model selection is performed.

The historical train/dev sources remain unchanged. All 130 saved checkpoints
must reproduce their saved dev predictions before any test inference is run.
Research execution belongs in an immutable ORX snapshot, not this source tree.
"""
from __future__ import annotations

import argparse
import csv
import gc
import os
from pathlib import Path

import numpy as np

from experiments.jev_router.serialization_study import evaluate as metrics_api
from experiments.jev_router.serialization_study import experiment as v1
from experiments.jev_router.serialization_study import model as v1_model
from experiments.jev_router.development_study import evaluate as v2_evaluation
from experiments.jev_router.development_study import experiment as v2
from experiments.jev_router.development_study import cache as frozen_cache
from experiments.jev_router.development_study import registry
from . import common

PARITY_TOLERANCE = 2e-7
PERMUTATION_SEED = 20261010
BOOTSTRAP_REPLICATES = 10000
CLAIM_BOUNDARY = (
    'Exploratory fixed-checkpoint test evaluation after historical test exposure; '
    'no fresh held-out or clinical-validity claim. Participant bootstrap is '
    'conditional on fitted models; seeds are not additional participants.'
)


def specifications():
    """The fixed 26-condition matrix, independent of any test outcomes."""
    rows = [{'family': 'hique_v10', 'condition': 'LAST', 'definition': {'policy': 'LAST'}}]
    rows += [{'family': 'jev_v1', 'condition': name, 'definition': {'condition': name}}
             for name in v1.CONDITIONS]
    rows += [{'family': 'jev_v2', 'condition': arm['id'], 'definition': arm}
             for arm in registry.conditions() if arm['profile'] != 'EAVC']
    return [{**row, 'seed': seed} for row in rows for seed in common.SEEDS]


def selected_specifications(family=None, condition=None, seed=None):
    selected = [row for row in specifications()
                if (family is None or row['family'] == family)
                and (condition is None or row['condition'] == condition)
                and (seed is None or row['seed'] == seed)]
    if not selected:
        raise ValueError('No registered checkpoint matches the requested selection')
    return selected


def key(spec):
    return spec['family'] + '/' + spec['condition'] + '_seed' + str(spec['seed'])


def frozen_paths(spec):
    if spec['family'] == 'hique_v10':
        root = common.V10_OUTPUT
        config = root / 'frozen_config.json'
    elif spec['family'] == 'jev_v1':
        root = common.V1_OUTPUT
        config = root / 'frozen_config.json'
    elif spec['family'] == 'jev_v2':
        root = common.V2_OUTPUT
        config = root / 'conditions' / spec['condition'] / 'frozen_config.json'
    else:
        raise ValueError('Unknown frozen model family')
    directory = root / 'runs' / (spec['condition'] + '_seed' + str(spec['seed']))
    return config, directory


def source_bindings():
    paths = [Path(__file__), Path(common.__file__), Path(v1.__file__),
             Path(v1_model.__file__), Path(metrics_api.__file__), Path(v2.__file__),
             Path(v2_evaluation.__file__), Path(registry.__file__), Path(v2.placements.__file__),
             Path(frozen_cache.__file__), Path(v2.judgments.__file__),
             Path(frozen_cache.transport.__file__), common.HERE / 'protocol.json']
    return {str(path.relative_to(common.ROOT)): common.digest(path) for path in paths}


def verify_frozen(spec, verified_configs=None):
    """Validate the original training contract and its completed run artifacts."""
    config_path, directory = frozen_paths(spec)
    config = common.read_json(config_path)
    if verified_configs is None or config_path not in verified_configs:
        if spec['family'] == 'hique_v10':
            module = v1.load_module('paper_test_v10_contract', v1.V10_SOURCE)
            module.verify_contract(config)
        elif spec['family'] == 'jev_v1':
            v1.verify_contract(config)
        else:
            v2.verify_contract(config)
        if verified_configs is not None:
            verified_configs.add(config_path)
    record = common.read_json(directory / 'complete.json')
    if (record.get('status') != 'complete' or record.get('seed') != spec['seed']
            or record.get('config_sha256') != common.digest(config_path)):
        raise ValueError('Frozen checkpoint completion/configuration mismatch')
    field = 'policy' if spec['family'] == 'hique_v10' else 'condition'
    if record.get(field) != spec['condition']:
        raise ValueError('Frozen checkpoint condition differs')
    for name, expected in record['artifact_hashes'].items():
        if common.digest(directory / name) != expected:
            raise ValueError('Frozen training artifact changed: ' + name)
    with (directory / 'history.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    losses = np.asarray([float(row['val_loss']) for row in rows])
    if (len(losses) != 100 or not np.isfinite(losses).all()
            or int(np.argmin(losses)) + 1 != record['best_epoch']):
        raise ValueError('Checkpoint no longer matches first minimum dev loss')
    binding = {'specification': spec, 'config_path': str(config_path),
               'config_sha256': common.digest(config_path),
               'completion_sha256': common.digest(directory / 'complete.json'),
               'checkpoint_path': str(directory / 'best.weights.h5'),
               'checkpoint_sha256': common.digest(directory / 'best.weights.h5'),
               'dev_predictions_sha256': common.digest(directory / 'dev_predictions.npz')}
    return config, directory, binding


def archive(path):
    with np.load(path, allow_pickle=False) as saved:
        return {name: saved[name] for name in saved.files}


def validated_sidecar(path, bindings, expected=None):
    path = Path(path)
    metadata_path = path.with_suffix('.json')
    metadata = common.read_json(metadata_path)
    actual = common.digest(path)
    if metadata.get('npz_sha256') != actual or metadata.get('status', 'complete') != 'complete':
        raise ValueError('Incomplete or changed test sidecar')
    if expected and any(metadata.get(name) != value for name, value in expected.items()):
        raise ValueError('Test sidecar semantic contract differs')
    bindings[str(path)] = actual
    bindings[str(metadata_path)] = common.digest(metadata_path)
    return archive(path)


def save_archive(path, **arrays):
    path = Path(path)
    if path.exists():
        old = archive(path)
        if set(old) != set(arrays) or any(not np.array_equal(old[name], value)
                                        for name, value in arrays.items()):
            raise ValueError('Existing immutable array artifact differs')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.writing')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)
    os.chmod(path, 0o600)


def build_model(spec):
    import tensorflow as tf
    tf.keras.backend.clear_session()
    if spec['family'] == 'hique_v10':
        return v1_model.build_reference_model(spec['seed'], cross_modal=True)
    if spec['family'] == 'jev_v1':
        return v1_model.build_model(spec['condition'], spec['seed'])
    return v2.build_model(spec['definition'], spec['seed'])


def release_model(model):
    import tensorflow as tf
    del model
    tf.keras.backend.clear_session()
    gc.collect()


def dev_inputs(spec, config):
    if spec['family'] == 'jev_v1':
        return v1.load_split_inputs(config, spec['condition'])[0]['dev']
    if spec['family'] == 'jev_v2':
        return v2.load_split_inputs(config)[0]['dev']
    data = archive(common.V10_OUTPUT / 'features/LAST.npz')
    selected = data['split'] == 'dev'
    if data['participant_ids'][selected].tolist() != config['participants']['dev']:
        raise ValueError('Original V10 dev cohort order differs')
    return [data[m][selected].astype(np.float32) for m in 'AVT'] + [
        data['position_ids'][selected].astype(np.int32)]


def dev_parity(output=common.OUTPUT):
    output = common.private_output(output)
    destination = output / 'verification'
    destination.mkdir(parents=True, exist_ok=True)
    infer, sources = v1.audited_v9(destination)[0]['infer_probabilities'], source_bindings()
    completed, verified_configs = [], set()
    for spec in specifications():
        config, directory, binding = verify_frozen(spec, verified_configs)
        path = destination / 'dev_parity' / key(spec) / 'complete.json'
        identity = {'binding': binding, 'sources': sources, 'tolerance': PARITY_TOLERANCE}
        if path.exists():
            proof = common.read_json(path)
            if (any(proof.get(name) != value for name, value in identity.items())
                    or proof.get('status') != 'passed'):
                raise ValueError('Saved dev replay proof no longer matches frozen inputs')
        else:
            model = build_model(spec)
            try:
                model.load_weights(str(directory / 'best.weights.h5'))
                actual = infer(model, dev_inputs(spec, config), 8)
                expected = archive(directory / 'dev_predictions.npz')['probabilities']
                np.testing.assert_allclose(actual, expected, rtol=0, atol=PARITY_TOLERANCE)
                argmax_equal = bool(np.array_equal(np.argmax(actual, axis=1), np.argmax(expected, axis=1)))
                if not argmax_equal:
                    raise ValueError('Dev class decisions differ despite numeric tolerance')
                proof = {'status': 'passed', **identity, 'argmax_equal': argmax_equal,
                         'maximum_absolute_error': float(np.max(np.abs(actual - expected)))}
                common.write_once(path, proof)
            finally:
                release_model(model)
        completed.append({'key': key(spec), 'path': str(path), 'sha256': common.digest(path),
                          'checkpoint_sha256': binding['checkpoint_sha256'],
                          'maximum_absolute_error': proof['maximum_absolute_error']})
        print('Dev replay verified ' + key(spec), flush=True)
    result = {'status': 'passed', 'comparisons': len(completed), 'sources': sources,
              'tolerance': PARITY_TOLERANCE, 'all_argmax_equal': True, 'records': completed,
              'maximum_absolute_error': max(row['maximum_absolute_error'] for row in completed)}
    common.write_once(destination / 'dev_parity.json', result)
    return result


def require_dev_parity(output, spec):
    path = Path(output) / 'verification/dev_parity.json'
    proof = common.read_json(path)
    if (proof.get('status') != 'passed' or proof.get('comparisons') != 130
            or proof.get('sources') != source_bindings() or not proof.get('all_argmax_equal')):
        raise ValueError('All 130 frozen checkpoints require successful dev replay first')
    keys = [row['key'] for row in proof['records']]
    if len(set(keys)) != 130 or set(keys) != {key(row) for row in specifications()}:
        raise ValueError('The dev replay proof does not cover the registered matrix')
    selected = next(row for row in proof['records'] if row['key'] == key(spec))
    if common.digest(selected['path']) != selected['sha256']:
        raise ValueError('The individual dev replay proof changed')
    _, directory = frozen_paths(spec)
    if common.digest(directory / 'best.weights.h5') != selected['checkpoint_sha256']:
        raise ValueError('Checkpoint changed after dev replay')
    return common.digest(path)


def load_features(output):
    output = Path(output)
    path = output / 'features/test_LAST.npz'
    data = archive(path)
    cohort_path, segments_path = output / 'cohort.json', output / 'segments_LAST.jsonl'
    manifest_path = output / 'feature_manifest.json'
    cohort, manifest = common.read_json(cohort_path), common.read_json(manifest_path)
    protocol = common.read_json(common.HERE / 'protocol.json')['cohort']
    bindings = {str(source): common.digest(source)
                for source in (path, cohort_path, segments_path, manifest_path)}
    if (manifest.get('status') != 'complete'
            or manifest.get('features_sha256') != bindings[str(path)]
            or manifest.get('cohort_sha256') != bindings[str(cohort_path)]
            or manifest.get('segments_sha256') != bindings[str(segments_path)]
            or cohort.get('segments_sha256') != bindings[str(segments_path)]):
        raise ValueError('Test feature manifest does not match prepared artifacts')
    ids, splits = data['participant_ids'], data['split']
    n = len(ids)
    if (n != protocol['test_count'] or cohort['participant_ids'] != ids.tolist()
            or cohort.get('participant_count') != n or manifest.get('participant_count') != n
            or len(set(ids.tolist())) != n
            or splits.shape != (n,) or not np.all(splits == 'test')):
        raise ValueError('Expected the fixed common 46-person test cohort')
    if (data['position_ids'].shape != (n, 85)
            or data['position_ids'].dtype.kind not in 'iu'
            or np.any((data['position_ids'] < 0) | (data['position_ids'] > 84))):
        raise ValueError('Invalid frozen question positions')
    presence = data['question_presence']
    if presence.shape != (n, 85) or presence.dtype != np.dtype(bool):
        raise ValueError('Invalid question presence')
    if (int(presence.sum()) != protocol['selected_qa_expected']
            or cohort.get('selected_qa_count') != protocol['selected_qa_expected']
            or manifest.get('selected_qa_count') != protocol['selected_qa_expected']):
        raise ValueError('Test selected QA count differs from the fixed protocol')
    for modality, dimension in zip('AVT', (88, 272, 768)):
        mask, values = data['mask_' + modality], data[modality]
        if (values.shape != (n, 85, dimension) or not np.isfinite(values).all()
                or mask.shape != (n, 85) or mask.dtype != np.dtype(bool)
                or np.any(mask & ~presence)):
            raise ValueError('Invalid test modality feature/mask')
    truth = np.asarray(cohort['labels'], dtype=np.int64)
    if truth.shape != (n,) or not np.isin(truth, [0, 1]).all():
        raise ValueError('Test labels must align with the frozen test cohort')
    if (int(truth.sum()) != protocol['positive_count']
            or n - int(truth.sum()) != protocol['negative_count']
            or cohort.get('positive_count') != protocol['positive_count']
            or cohort.get('negative_count') != protocol['negative_count']):
        raise ValueError('Test class counts differ from the fixed protocol')
    inputs = [data[m].astype(np.float32, copy=True) for m in 'AVT'] + [
        data['position_ids'].astype(np.int32, copy=True)]
    return data, inputs, truth, bindings


def sidecar_expectations(output, profile, bindings, judgment=None):
    """Bind the output to the frozen state, model, and judgment semantics."""
    output = Path(output)
    state = output / 'states' / (profile + '.jsonl')
    manifest_path = output / 'states' / (profile + '.manifest.json')
    manifest = common.read_json(manifest_path)
    state_hash, eligible_hash = common.digest(state), common.digest(output / 'eligibility.npz')
    if (manifest.get('status') != 'complete' or manifest.get('profile') != profile
            or manifest.get('records_sha256') != state_hash
            or manifest.get('eligibility_sha256') != eligible_hash
            or manifest.get('feature_sha256') != common.digest(output / 'features/test_LAST.npz')):
        raise ValueError('Test state provenance differs before evaluation')
    bindings[str(state)], bindings[str(manifest_path)] = state_hash, common.digest(manifest_path)
    expected = {'profile': profile, 'records_manifest_sha256': bindings[str(manifest_path)]}
    if judgment is not None:
        expected.update(judgment=judgment, provider=frozen_cache.PROVIDER,
                        questions_sha256=frozen_cache._hash_json(v2.judgments.build_questions(judgment)),
                        **frozen_cache._source_bindings())
    else:
        original_path = common.V1_OUTPUT / 'sidecar_manifest.json'
        original = common.read_json(original_path)
        bindings[str(original_path)] = common.digest(original_path)
        expected.update(records_sha256=state_hash, eligible_sha256=eligible_hash,
                        representation=v2.DESCRIPTOR_REPRESENTATION,
                        frozen_model_files=original['model_files'], test_used=True, fitting=False,
                        standardization='none; raw frozen CLS exactly as learned-gate training',
                        source_sha256=common.digest(common.HERE / 'descriptors.py'))
    return expected


def test_priors(config, eligible):
    """Apply original train-only priors to test eligibility, without refitting."""
    data = archive(config['features_npz'])
    mask = archive(config['eligibility_npz'])
    saved = archive(config['judgments']['path'])
    v1.validate_sidecar_alignment(data, mask, 'frozen train eligibility')
    gains, _ = v1.validate_gains(data, mask['eligible'], saved, 'frozen training gains')
    prior = v2.fixed_gain_controls(gains, mask['eligible'], data['split'])
    return {
        'global_gain': np.where(eligible[..., None], prior['global_vector'], 1.).astype(np.float32),
        'slot_gain': np.where(eligible[..., None], prior['slot_vectors'][None], 1.).astype(np.float32),
    }


def load_test_inputs(output, spec, config):
    output = Path(output)
    data, inputs, truth, bindings = load_features(output)
    if spec['family'] == 'hique_v10':
        return inputs, truth, data['participant_ids'], {}, bindings
    eligibility_path = output / 'eligibility.npz'
    mask = archive(eligibility_path)
    v1.validate_sidecar_alignment(data, mask, 'test eligibility')
    eligible = mask['eligible']
    observed = data['question_presence'].copy()
    for modality in 'AVT':
        observed &= data['mask_' + modality]
    if (eligible.shape != observed.shape or eligible.dtype != np.dtype(bool)
            or np.any(eligible & ~observed)):
        raise ValueError('Test serialization eligibility includes unobserved modalities')
    bindings[str(eligibility_path)] = common.digest(eligibility_path)
    if spec['family'] == 'jev_v1':
        profile, judgment = ('NUM' if spec['condition'] == 'RJ_NUM' else 'E0'), 'Q0'
        gate = 'learned' if spec['condition'] == 'RL_DESC' else 'uniform' if spec['condition'] == 'R0' else 'jev'
    else:
        arm = spec['definition']
        profile, judgment, gate = arm['profile'], arm['judgment'], arm['gate']
    auxiliary = {'eligible': eligible, 'active': np.zeros_like(eligible)}
    if gate == 'uniform':
        extra = [np.ones(eligible.shape + (3,), np.float32)]
    elif gate == 'learned':
        path = output / 'descriptors' / (profile + '.npz')
        descriptor = validated_sidecar(path, bindings, sidecar_expectations(output, profile, bindings))
        v1.validate_sidecar_alignment(data, descriptor, 'test descriptor')
        if not np.array_equal(descriptor.get('eligible'), eligible):
            raise ValueError('Test descriptor eligibility differs')
        values = np.asarray(descriptor['descriptor'], np.float32)
        if values.shape != eligible.shape + (768,) or not np.isfinite(values).all():
            raise ValueError('Invalid frozen RoBERTa test descriptor')
        # Frozen training used raw length-weighted CLS embeddings, with no scaler.
        extra = [np.where(eligible[..., None], values, 0.).astype(np.float32), eligible.astype(np.float32)]
    else:
        path = output / 'gains' / (profile + '_' + judgment + '.npz')
        expected = sidecar_expectations(output, profile, bindings, judgment)
        gains, active = v1.validate_gains(data, eligible, validated_sidecar(path, bindings, expected), 'test gains')
        auxiliary['active'] = active
        if spec['family'] == 'jev_v2':
            auxiliary.update(test_priors(config, eligible))
            if gate in ('global_mean', 'slot_mean'):
                gains = auxiliary['global_gain' if gate == 'global_mean' else 'slot_gain']
            for field in ('features_npz', 'eligibility_npz'):
                bindings[config[field]] = common.digest(config[field])
            bindings[config['judgments']['path']] = common.digest(config['judgments']['path'])
        extra = [gains]
    return inputs + extra, truth, data['participant_ids'], auxiliary, bindings


def validate_saved_prediction(directory, binding):
    record = common.read_json(Path(directory) / 'complete.json')
    if record.get('binding') != binding or record.get('status') != 'complete':
        raise ValueError('Saved test inference has stale provenance')
    path = Path(directory) / 'test_predictions.npz'
    if common.digest(path) != record['prediction_sha256']:
        raise ValueError('Saved test predictions changed')
    arrays = archive(path)
    if metrics_api.metrics(arrays['truth'], arrays['probabilities']) != record['test']:
        raise ValueError('Saved test metrics differ from probabilities')
    np.testing.assert_array_equal(arrays['probability'], arrays['probabilities'][:, 1])
    return record, arrays


def evaluate(output=common.OUTPUT, family=None, condition=None, seed=None):
    output = common.private_output(output)
    infer = v1.audited_v9(output)[0]['infer_probabilities']
    completed, verified_configs = [], set()
    for spec in selected_specifications(family, condition, seed):
        parity_sha = require_dev_parity(output, spec)
        config, original, frozen = verify_frozen(spec, verified_configs)
        inputs, truth, ids, _, artifacts = load_test_inputs(output, spec, config)
        binding = {'frozen': frozen, 'test_artifacts': artifacts, 'sources': source_bindings(),
                   'dev_parity_sha256': parity_sha, 'threshold': .5, 'tie_rule': 'class_zero'}
        destination = output / 'predictions' / key(spec)
        if (destination / 'complete.json').exists():
            result, arrays = validate_saved_prediction(destination, binding)
            np.testing.assert_array_equal(arrays['participant_ids'], ids)
            np.testing.assert_array_equal(arrays['truth'], truth)
        else:
            model = build_model(spec)
            try:
                model.load_weights(str(original / 'best.weights.h5'))
                probability = infer(model, inputs, 8)
                metric = metrics_api.metrics(truth, probability)
                save_archive(destination / 'test_predictions.npz', participant_ids=ids,
                             truth=truth, probabilities=probability, probability=probability[:, 1])
                result = {'status': 'complete', 'binding': binding, 'test': metric,
                          'parameters': int(model.count_params()), 'retrained': False,
                          'test_informs_model_choice': False, 'prior_test_exposure': True,
                          'prediction_sha256': common.digest(destination / 'test_predictions.npz')}
                common.write_once(destination / 'complete.json', result)
            finally:
                release_model(model)
        completed.append({'key': key(spec), 'test': result['test']})
        print('Test inference complete ' + key(spec), flush=True)
    return completed


def diagnostic_specifications():
    return [spec for spec in specifications()
            if (spec['family'] == 'jev_v1' and spec['condition'] == 'RJ_DESC')
            or (spec['family'] == 'jev_v2' and spec['definition']['gate'] == 'jev')]


def diagnose(output=common.OUTPUT, family=None, condition=None, seed=None):
    output = common.private_output(output)
    candidates = [spec for spec in diagnostic_specifications()
                  if (family is None or spec['family'] == family)
                  and (condition is None or spec['condition'] == condition)
                  and (seed is None or spec['seed'] == seed)]
    if not candidates:
        raise ValueError('Diagnostics require V1 RJ_DESC or a V2 dynamic Jev checkpoint')
    infer = v1.audited_v9(output)[0]['infer_probabilities']
    results, verified_configs = [], set()
    for spec in candidates:
        require_dev_parity(output, spec)
        config, original, frozen = verify_frozen(spec, verified_configs)
        inputs, truth, ids, auxiliary, artifacts = load_test_inputs(output, spec, config)
        prediction_dir = output / 'predictions' / key(spec)
        baseline = common.read_json(prediction_dir / 'complete.json')
        _, saved = validate_saved_prediction(prediction_dir, baseline['binding'])
        if (baseline['binding']['frozen'] != frozen or baseline['binding']['test_artifacts'] != artifacts
                or baseline['binding']['sources'] != source_bindings()):
            raise ValueError('Diagnostics require the current frozen test prediction')
        np.testing.assert_array_equal(saved['participant_ids'], ids)
        np.testing.assert_array_equal(saved['truth'], truth)
        destination = output / 'diagnostics' / key(spec)
        binding = {'prediction_completion_sha256': common.digest(prediction_dir / 'complete.json'),
                   'frozen': frozen, 'sources': source_bindings(), 'replicates': 100,
                   'permutation_seed': PERMUTATION_SEED, 'layer_readouts': spec['family'] == 'jev_v2'}
        if (destination / 'complete.json').exists():
            result = common.read_json(destination / 'complete.json')
            if result.get('binding') != binding or result.get('status') != 'complete':
                raise ValueError('Diagnostic completion identity differs')
            for name, expected in result['artifact_hashes'].items():
                if common.digest(destination / name) != expected:
                    raise ValueError('Saved diagnostic artifact changed')
            results.append(result)
            continue
        model = build_model(spec)
        try:
            model.load_weights(str(original / 'best.weights.h5'))
            clean = infer(model, inputs, 8)
            np.testing.assert_allclose(clean, saved['probabilities'], rtol=0, atol=PARITY_TOLERANCE)
            mask = auxiliary['active'] if spec['family'] == 'jev_v1' else auxiliary['eligible']
            predictions, maps, reports, first_shuffles = {}, {}, {}, {}
            for mode in ('QA', 'TOPIC'):
                rng = np.random.default_rng(PERMUTATION_SEED)
                probability_rows, source_rows, report_rows = [], [], []
                for repeat in range(100):
                    gains, sources, movement = metrics_api.shuffle_gains(inputs[-1], mask, mode, rng)
                    probability = infer(model, [*inputs[:-1], gains], 8)
                    probability_rows.append(probability)
                    source_rows.append(sources)
                    if spec['family'] == 'jev_v2':
                        movement['common_eligible_slots'] = movement.pop('active_slots')
                    report_rows.append({**movement, **metrics_api.prediction_change(truth, clean, probability)})
                    if repeat == 0:
                        first_shuffles[mode + '_first_prespecified_shuffle'] = gains
                predictions[mode], maps[mode], reports[mode] = np.asarray(probability_rows), np.asarray(source_rows), report_rows
            replacements = {'uniform': np.ones_like(inputs[-1])}
            if spec['family'] == 'jev_v2':
                replacements.update(train_global_mean=auxiliary['global_gain'], train_slot_mean=auxiliary['slot_gain'])
            replacement_metrics = {}
            for name, gains in replacements.items():
                probability = infer(model, [*inputs[:-1], gains], 8)
                predictions[name] = probability
                replacement_metrics[name] = metrics_api.prediction_change(truth, clean, probability)
            save_archive(destination / 'predictions.npz', participant_ids=ids, truth=truth, clean=clean, **predictions)
            save_archive(destination / 'shuffle_sources.npz', eligible_mask=mask, **maps)
            common.write_once(destination / 'permutations.json', reports)
            result = {'status': 'complete', 'specification': spec, 'binding': binding,
                      'retrained': False, 'replacements': replacement_metrics, 'permutation_summary': {},
                      'shuffle_population': 'API-active QA only' if spec['family'] == 'jev_v1'
                      else 'Common eligible QA including neutral fallback'}
            for mode, items in reports.items():
                result['permutation_summary'][mode] = {}
                for name in ('macro_f1_delta_from_clean', 'mean_absolute_probability_change',
                             'label_flip_fraction', 'source_moved_fraction', 'numerically_changed_fraction'):
                    values = np.asarray([row[name] for row in items])
                    result['permutation_summary'][mode][name] = {
                        'mean': float(values.mean()), 'permutation_percentiles_2_5_97_5': np.percentile(values, [2.5, 97.5]).tolist()}
            names = ['predictions.npz', 'shuffle_sources.npz', 'permutations.json']
            if spec['family'] == 'jev_v2':
                probe = v2_evaluation.build_layer_probe(model, spec['definition'])
                baseline_layers = v2_evaluation.probe_values(probe, inputs)
                maximum = v2_evaluation.verify_probe_replay(baseline_layers)
                readouts = {}
                for name, gains in {**first_shuffles, **replacements}.items():
                    changed = v2_evaluation.probe_values(probe, [*inputs[:-1], gains])
                    maximum = max(maximum, v2_evaluation.verify_probe_replay(changed))
                    readouts[name] = v2_evaluation.layer_change(baseline_layers, changed)
                common.write_once(destination / 'layer_influence.json', {
                    'replay_maximum_absolute_error': maximum, 'readouts': readouts,
                    'new_weights_added': False, 'scope': 'First prespecified shuffle only, plus fixed replacements'})
                names.append('layer_influence.json')
                del probe
            result['artifact_hashes'] = {name: common.digest(destination / name) for name in names}
            common.write_once(destination / 'complete.json', result)
            results.append(result)
            print('Test diagnostics complete ' + key(spec), flush=True)
        finally:
            release_model(model)
    return results


def contrast_definitions():
    definitions = []
    for left, right in v1.CONTRASTS:
        definitions.append({'id': 'jev_v1/' + left + '_minus_' + right,
                            'origin': 'historical_v1_contrast',
                            'terms': {'jev_v1/' + left: 1, 'jev_v1/' + right: -1}})
    available = {arm['id'] for arm in registry.conditions() if arm['profile'] != 'EAVC'}
    for row in registry.contrasts():
        if set(row['terms']).issubset(available):
            definitions.append({'id': 'jev_v2/' + row['id'], 'origin': 'historical_v2_secondary_contrast',
                                'terms': {'jev_v2/' + name: value for name, value in row['terms'].items()}})
    for dynamic, fixed in [('S_EAV_JEV', 'S_EAV_GLOBAL_MEAN'), ('S_EAV_JEV', 'S_EAV_SLOT_MEAN'),
                           ('J_EAV_Q2', 'J_EAV_Q2_GLOBAL_MEAN'), ('J_EAV_Q2', 'J_EAV_Q2_SLOT_MEAN')]:
        definitions.append({'id': 'jev_v2/' + dynamic + '_minus_' + fixed,
                            'origin': 'test_extension_dynamic_vs_train_prior',
                            'terms': {'jev_v2/' + dynamic: 1, 'jev_v2/' + fixed: -1}})
    return definitions


def summarize(output=common.OUTPUT, require_diagnostics=True):
    output = common.private_output(output)
    rows, values, draws, bindings = [], {}, {}, {}
    reference_ids = reference_truth = indices = None
    for prototype in specifications()[::len(common.SEEDS)]:
        family, condition = prototype['family'], prototype['condition']
        records, probabilities = [], []
        for spec in selected_specifications(family, condition):
            directory = output / 'predictions' / key(spec)
            record = common.read_json(directory / 'complete.json')
            record, arrays = validate_saved_prediction(directory, record['binding'])
            if record['binding']['sources'] != source_bindings():
                raise ValueError('Summary contains predictions from different evaluation code')
            ids, truth = arrays['participant_ids'], arrays['truth']
            if reference_ids is None:
                reference_ids, reference_truth = ids, truth
                indices = metrics_api.bootstrap_indices(truth, BOOTSTRAP_REPLICATES, PERMUTATION_SEED)
            else:
                np.testing.assert_array_equal(reference_ids, ids)
                np.testing.assert_array_equal(reference_truth, truth)
            records.append(record)
            probabilities.append(arrays['probability'])
            bindings[key(spec)] = common.digest(directory / 'complete.json')
        label = family + '/' + condition
        row = {'family': family, 'condition': condition, 'definition': prototype['definition'],
               'seeds': list(common.SEEDS), 'parameters': records[0]['parameters'], 'test': {}}
        for name in metrics_api.METRICS:
            scores = np.asarray([record['test'][name] for record in records], float)
            if not np.isfinite(scores).all():
                raise ValueError('Nonfinite registered metric')
            row['test'][name] = {'values': scores.tolist(), 'mean': float(scores.mean()),
                                 'sample_sd': float(scores.std(ddof=1))}
        row['confusion_matrices'] = [record['test']['confusion_matrix'] for record in records]
        draws[label] = metrics_api.bootstrap_macro_f1(reference_truth, probabilities, indices)
        row['macro_f1_participant_bootstrap_95ci'] = np.percentile(draws[label], [2.5, 97.5]).tolist()
        values[label] = row['test']['macro_f1']['values']
        rows.append(row)
    contrasts = {row['id']: {**v2_evaluation.linear_contrast(values, draws, row['terms']),
                              'origin': row['origin'], 'primary': False, 'multiplicity_adjusted': False}
                 for row in contrast_definitions()}
    diagnostics, missing_diagnostics = [], []
    for spec in diagnostic_specifications():
        directory = output / 'diagnostics' / key(spec)
        if not (directory / 'complete.json').exists():
            missing_diagnostics.append(key(spec))
            continue
        record = common.read_json(directory / 'complete.json')
        if (record.get('status') != 'complete' or record['binding']['sources'] != source_bindings()
                or record['binding']['prediction_completion_sha256'] != bindings[key(spec)]):
            raise ValueError('Summary contains stale diagnostic results')
        for name, expected in record['artifact_hashes'].items():
            if common.digest(directory / name) != expected:
                raise ValueError('Diagnostic artifact changed before summary')
        row = {'family': spec['family'], 'condition': spec['condition'], 'seed': spec['seed'],
               'shuffle_population': record['shuffle_population'],
               'permutation_summary': record['permutation_summary'], 'replacements': record['replacements']}
        if spec['family'] == 'jev_v2':
            row['layer_influence'] = common.read_json(directory / 'layer_influence.json')
        diagnostics.append(row)
    if require_diagnostics and missing_diagnostics:
        raise ValueError('The registered 40 test routing diagnostic runs are incomplete')
    destination = output / 'evaluation'
    destination.mkdir(parents=True, exist_ok=True)
    v1.save_array_once(destination / 'participant_bootstrap_indices.npy', indices)
    result = {'status': 'complete' if not missing_diagnostics else 'predictions_complete_diagnostics_pending',
              'completed_fits_evaluated': 130, 'conditions': rows, 'contrasts': contrasts,
              'diagnostics': diagnostics, 'missing_diagnostics': missing_diagnostics,
              'participants': int(len(reference_truth)), 'positive_participants': int(reference_truth.sum()),
              'seeds': list(common.SEEDS), 'test_used': True, 'retrained': False,
              'prior_test_exposure': True, 'test_informs_model_choice': False, 'ensemble': False,
              'bootstrap': {'replicates': BOOTSTRAP_REPLICATES, 'seed': PERMUTATION_SEED,
                            'unit': 'participant', 'stratified': True, 'shared_across_conditions_and_seeds': True},
              'std_ddof': 1, 'claim_boundary': CLAIM_BOUNDARY,
              'unavailable_conditions': [arm['id'] for arm in registry.conditions() if arm['profile'] == 'EAVC'],
              'unavailable_original_primary': 'C_JEV_Q2 minus C_LEARNED',
              'source_hashes': source_bindings(), 'prediction_completion_hashes': bindings}
    filename = 'results.json' if not missing_diagnostics else 'predictions_only_results.json'
    common.write_once(destination / filename, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('dev-parity', 'evaluate', 'diagnose', 'summarize'))
    parser.add_argument('--output', type=Path, default=common.OUTPUT)
    parser.add_argument('--family', choices=('hique_v10', 'jev_v1', 'jev_v2'))
    parser.add_argument('--condition')
    parser.add_argument('--seed', type=int, choices=common.SEEDS)
    parser.add_argument('--predictions-only', action='store_true')
    args = parser.parse_args()
    if args.stage == 'dev-parity':
        dev_parity(args.output)
    elif args.stage == 'evaluate':
        evaluate(args.output, args.family, args.condition, args.seed)
    elif args.stage == 'diagnose':
        diagnose(args.output, args.family, args.condition, args.seed)
    else:
        result = summarize(args.output, require_diagnostics=not args.predictions_only)
        print('Test summary: ' + result['status'], flush=True)


if __name__ == '__main__':
    main()
