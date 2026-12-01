"""Per-condition frozen execution for the registered 24-arm V2 study.

Training consumes immutable local arrays only. Each condition binds its own
required evidence, so E0 can run without depending on future caption outputs.
The historical preparation protocol is not modified or treated as permission.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import gc
import os
from pathlib import Path
import platform
import re
import time

import numpy as np

from experiments.jev_router.serialization_study import experiment as legacy
from experiments.jev_router.serialization_study import evaluate as legacy_evaluation
from . import common, judgments, placements, registry

ROOT, HERE, OUTPUT, V1_OUTPUT = common.ROOT, common.HERE, common.OUTPUT, common.V1_OUTPUT
read_json, write_json, write_once, digest = common.read_json, common.write_json, common.write_once, common.digest
SEEDS, EPOCHS, BATCH_SIZE = legacy.SEEDS, legacy.EPOCHS, legacy.BATCH_SIZE
CONDITIONS = {row['id']: row for row in registry.conditions()}
DESCRIPTOR_REPRESENTATION = 'frozen_CLS510_content_length_weighted_block_mean'


def array_hash(value):
    return legacy.array_hash(value)


def condition_directory(output, condition):
    if condition not in CONDITIONS:
        raise ValueError('Unregistered condition')
    return Path(output) / 'conditions' / condition


def config_path(output, condition):
    return condition_directory(output, condition) / 'frozen_config.json'


def run_directory(output, condition, seed):
    if condition not in CONDITIONS or seed not in SEEDS:
        raise ValueError('Unregistered condition or seed')
    return Path(output) / 'runs' / (condition + '_seed' + str(seed))


def archive(path):
    return legacy._archive(path)


def provider_identity(protocol):
    keys = ('transport', 'endpoint', 'request_model', 'response_model')
    identity = {key: protocol['provider'][key] for key in keys}
    if any(not isinstance(value, str) or not value for value in identity.values()):
        raise ValueError('Provider identity is incomplete')
    return identity


def training_contract(protocol):
    expected = {'seeds': list(SEEDS), 'epochs': 100, 'batch_size': 8,
                'learning_rate': .0002, 'dropout': .5, 'augmented_rows': 167,
                'joint_masked_slots': 10, 'decision_threshold': .5, 'classifier_head_dimension': 12}
    if any(protocol['training'].get(key) != value for key, value in expected.items()):
        raise ValueError('Registered training specification differs')
    if protocol['cohort']['test_evaluation'] is not False:
        raise ValueError('Only train/dev are permitted')
    if protocol['fixed_later_stage_placement'] != 'final_representation':
        raise ValueError('Later stages cannot select a placement from dev results')
    return {**expected, 'checkpoint': 'first minimum dev categorical cross entropy',
            'steps_per_epoch': 21, 'optimizer_updates': 2100,
            'augmentation': 'two positive copies, ten jointly removed AVT slots, retained positions, neutralized router evidence'}


def validate_state_manifest(output, profile, data, common_eligible, expected_feature_hash, expected_eligibility_hash):
    path = Path(output) / 'states' / (profile + '.manifest.json')
    manifest = read_json(path)
    records_path = Path(output) / 'states' / (profile + '.jsonl')
    if manifest.get('status') != 'complete' or manifest.get('profile') != profile:
        raise ValueError('State materialization is incomplete or has a different profile')
    if (manifest.get('records_sha256') != digest(records_path)
            or Path(manifest.get('records_path', '')).resolve() != records_path.resolve()
            or manifest.get('feature_sha256') != expected_feature_hash
            or manifest.get('eligibility_sha256') != expected_eligibility_hash):
        raise ValueError('State manifest provenance differs from frozen predictor inputs')
    indices = {int(pid): row for row, pid in enumerate(data['participant_ids'])}
    expected = {(int(data['participant_ids'][row]), int(slot))
                for row, slot in np.argwhere(data['question_presence'])}
    seen, eligible_keys = set(), set()
    with records_path.open() as stream:
        import json
        for line in stream:
            record = json.loads(line)
            pid, slot = record.get('participant_id'), record.get('slot')
            if type(pid) is not int or type(slot) is not int or (pid, slot) not in expected or (pid, slot) in seen:
                raise ValueError('State keys do not match the selected LAST occurrences')
            seen.add((pid, slot))
            row = indices[pid]
            if record.get('split') != str(data['split'][row]) or type(record.get('eligible')) is not bool:
                raise ValueError('State participant/split/eligibility metadata differs')
            if record['eligible'] != bool(common_eligible[row, slot]) or not isinstance(record.get('state'), dict):
                raise ValueError('State changes the common cohort or has an invalid payload')
            tokens = record.get('state_content_tokens')
            if type(tokens) is not int or tokens < 1 or (record['eligible'] and tokens > 4096):
                raise ValueError('State exceeds its fixed common token budget')
            if record['eligible']:
                eligible_keys.add((pid, slot))
    if seen != expected:
        raise ValueError('State materialization omits selected QA records')
    if (manifest.get('row_count') != len(expected) or manifest.get('eligible_count') != int(common_eligible.sum())):
        raise ValueError('State manifest counts disagree with complete records')
    return {'path': str(path.resolve()), 'records_path': str(records_path.resolve()),
            'sha256': digest(path), 'records_sha256': digest(records_path),
            'eligible_keys': eligible_keys}


def validate_descriptor(output, profile, state_binding, data, eligible, frozen_model_files):
    path = Path(output) / 'descriptors' / (profile + '.npz')
    meta_path = path.with_suffix('.json')
    meta = read_json(meta_path)
    if (meta.get('status') != 'complete' or meta.get('profile') != profile
            or meta.get('records_manifest_sha256') != state_binding['sha256']
            or meta.get('npz_sha256') != digest(path)
            or meta.get('representation') != DESCRIPTOR_REPRESENTATION
            or meta.get('frozen_model_files') != frozen_model_files):
        raise ValueError('Descriptor provenance/model/representation differs from shared evidence')
    saved = archive(path)
    legacy.validate_sidecar_alignment(data, saved, 'descriptor')
    if not np.array_equal(saved.get('eligible'), eligible):
        raise ValueError('Descriptor eligibility differs')
    value = np.asarray(saved.get('descriptor'))
    if value.shape != eligible.shape + (768,) or not np.isfinite(value).all():
        raise ValueError('Descriptor extraction is incomplete or nonfinite')
    return {'path': str(path.resolve()), 'metadata_path': str(meta_path.resolve())}


def validate_judgments(output, profile, question_set, state_binding, data, eligible, protocol):
    path = Path(output) / 'gains' / (profile + '_' + question_set + '.npz')
    meta_path = path.with_suffix('.json')
    meta = read_json(meta_path)
    expected_questions = judgments.contract_metadata(question_set)
    if (meta.get('status') != 'complete' or meta.get('profile') != profile
            or meta.get('judgment') != question_set
            or meta.get('provider') != provider_identity(protocol)
            or meta.get('records_manifest_sha256') != state_binding['sha256']
            or meta.get('questions_sha256') != expected_questions['questions_sha256']
            or meta.get('response_validation_version') != judgments.VERSION
            or meta.get('judgments_source_sha256') != digest(HERE / 'judgments.py')
            or meta.get('transport_source_sha256') != digest(ROOT / 'experiments/jev_router/serialization_study/jev_adapter.py')
            or meta.get('npz_sha256') != digest(path)):
        raise ValueError('Judgment provenance/questions/provider/hash differs')
    saved = archive(path)
    gains, active = legacy.validate_gains(data, eligible, saved, profile + '/' + question_set)
    if question_set == 'Q2' and np.any(gains > 2. + 1e-6):
        raise ValueError('Pairwise expected-win gain exceeds the registered Q2 range')
    entries = meta.get('entries')
    expected_keys = state_binding['eligible_keys']
    if not isinstance(entries, list) or len(entries) != len(expected_keys):
        raise ValueError('Judgment entries do not cover all eligible QA')
    lookup = {int(pid): row for row, pid in enumerate(data['participant_ids'])}
    seen, success = set(), np.zeros_like(eligible)
    for entry in entries:
        pid, slot = entry.get('participant_id'), entry.get('slot')
        if type(pid) is not int or type(slot) is not int or (pid, slot) not in expected_keys or (pid, slot) in seen:
            raise ValueError('Duplicate, missing or out-of-cohort judgment entry')
        seen.add((pid, slot))
        request_hash = entry.get('request_hash')
        if not isinstance(request_hash, str) or re.fullmatch(r'[0-9a-f]{64}', request_hash) is None:
            raise ValueError('Invalid request hash')
        status, reason = entry.get('status'), entry.get('fallback_reason')
        if status not in ('success', 'failure') or 'fallback_reason' not in entry:
            raise ValueError('Unregistered judgment status')
        if status == 'success' and reason not in (None, 'not_assessable', 'zero_score_sum'):
            raise ValueError('Unregistered successful fallback')
        if status == 'failure' and (not isinstance(reason, str) or not reason):
            raise ValueError('Failed judgment requires a fallback reason')
        row = lookup[pid]
        if bool(active[row, slot]) != (status == 'success' and reason is None):
            raise ValueError('Judgment status/fallback disagrees with the active mask')
        success[row, slot] = status == 'success'
    if seen != expected_keys:
        raise ValueError('Judgment entry coverage differs')
    summary = {}
    nonneutral = np.max(np.abs(gains - 1.), axis=-1) > 1e-6
    for split in ('train', 'dev', 'all'):
        take = np.ones(len(eligible), bool) if split == 'all' else data['split'] == split
        count = int(eligible[take].sum())
        successful = int(success[take].sum())
        summary[split] = {'eligible': count, 'schema_successes': successful,
            'schema_success_rate': successful / count if count else 0.,
            'active': int(active[take].sum()), 'nonneutral': int(nonneutral[take].sum())}
    if summary['train']['schema_success_rate'] < protocol['provider']['schema_minimum_success_rate']:
        raise ValueError('Full train judgment success rate is below the registered minimum')
    # A valid all-neutral Q2 corpus is a scientific no-intervention outcome.
    # It is retained, not retried/tuned or dropped from the registered matrix.
    return {'path': str(path.resolve()), 'metadata_path': str(meta_path.resolve()),
            'summary': summary, 'all_train_gains_neutral': summary['train']['nonneutral'] == 0,
            'questions_sha256': expected_questions['questions_sha256']}


def fixed_gain_controls(gains, eligible, splits, minimum_slot_count=5):
    """Training-only priors include valid neutral fallbacks, never labels/dev."""
    gains, eligible, splits = np.asarray(gains), np.asarray(eligible, bool), np.asarray(splits)
    if gains.shape != eligible.shape + (3,) or len(splits) != len(eligible):
        raise ValueError('Invalid fixed-gain control alignment')
    selected = eligible & (splits == 'train')[:, None]
    if not selected.any():
        raise ValueError('A global gain requires eligible training observations')
    global_vector = gains[selected].astype(np.float64).mean(axis=0).astype(np.float32)
    slot_counts = selected.sum(axis=0)
    slot_vectors = np.tile(global_vector, (eligible.shape[1], 1))
    for slot, count in enumerate(slot_counts):
        if count >= minimum_slot_count:
            slot_vectors[slot] = gains[selected[:, slot], slot].astype(np.float64).mean(axis=0)
    global_values = np.where(eligible[..., None], global_vector, 1.).astype(np.float32)
    slot_values = np.where(eligible[..., None], slot_vectors[None], 1.).astype(np.float32)
    return {'global': global_values, 'slot': slot_values, 'global_vector': global_vector,
            'slot_vectors': slot_vectors, 'slot_counts': slot_counts.astype(np.int64)}


def load_split_inputs(config):
    data = archive(config['features_npz'])
    common_mask = archive(config['eligibility_npz'])
    legacy.validate_sidecar_alignment(data, common_mask, 'common eligibility')
    eligible = np.asarray(common_mask['eligible'], dtype=bool)
    arm = config['condition']
    fixed = None
    active = np.zeros_like(eligible)
    if arm['gate'] == 'learned':
        saved = archive(config['descriptor']['path'])
        legacy.validate_sidecar_alignment(data, saved, 'descriptor')
        if not np.array_equal(saved['eligible'], eligible):
            raise ValueError('Learned gate eligibility differs')
        descriptor = np.asarray(saved['descriptor'], np.float32)
        if descriptor.shape != eligible.shape + (768,) or not np.isfinite(descriptor).all():
            raise ValueError('Invalid learned-gate evidence')
        extra = [np.where(eligible[..., None], descriptor, 0).astype(np.float32), eligible.astype(np.float32)]
    elif arm['gate'] == 'uniform':
        extra = [np.ones(eligible.shape + (3,), np.float32)]
    else:
        saved = archive(config['judgments']['path'])
        gains, active = legacy.validate_gains(data, eligible, saved, arm['id'])
        fixed = fixed_gain_controls(gains, eligible, data['split'])
        if arm['gate'] == 'global_mean':
            gains = fixed['global']
        elif arm['gate'] == 'slot_mean':
            gains = fixed['slot']
        extra = [gains]
    inputs, labels, auxiliary = {}, {}, {}
    for split in ('train', 'dev'):
        take = data['split'] == split
        if data['participant_ids'][take].tolist() != config['participants'][split]:
            raise ValueError('Frozen participant ordering differs')
        inputs[split] = [data[m][take].astype(np.float32, copy=True) for m in 'AVT']
        inputs[split] += [data['position_ids'][take].astype(np.int32, copy=True)]
        inputs[split] += [value[take].copy() for value in extra]
        labels[split] = np.asarray(config['labels'][split], np.int64)
        if any(not np.isfinite(value).all() for value in inputs[split]):
            raise ValueError('Nonfinite model evidence')
        auxiliary[split] = {'eligible': eligible[take], 'active': active[take]}
        if fixed is not None:
            auxiliary[split].update(global_gain=fixed['global'][take], slot_gain=fixed['slot'][take])
    return inputs, labels, auxiliary


def augment_inputs(inputs, labels, seed, gate):
    alias = 'RL_DESC' if gate == 'learned' else 'RJ_DESC'
    return legacy.augment_inputs(inputs, labels, seed, alias)


def build_model(arm, seed):
    return placements.build_model(arm['placement'], seed,
        gate='learned' if arm['gate'] == 'learned' else 'supplied', descriptor_dim=768)


def validate_baseline_parity(output):
    """Require saved-checkpoint parity evidence without running any inference."""
    path = (Path(output) / 'verification/baseline_parity.json').resolve()
    report = read_json(path)
    if (report.get('status') != 'passed' or report.get('test_evaluated') is not False
            or report.get('trained') is not False
            or report.get('reference') != 'v1 saved R0 no-cross checkpoints and train/dev predictions'):
        raise ValueError('Saved R0 baseline parity has not passed the required scope')
    expected_keys = {(seed, placement, split) for seed in SEEDS
                     for placement in ('query_row', 'final_representation') for split in ('train', 'dev')}
    proofs = report.get('proofs')
    if not isinstance(proofs, list) or len(proofs) != len(expected_keys):
        raise ValueError('Saved baseline parity requires all twenty comparisons')
    seen, maximum = set(), 0.
    for proof in proofs:
        key = (proof.get('seed'), proof.get('placement'), proof.get('split'))
        if key not in expected_keys or key in seen:
            raise ValueError('Saved baseline parity comparison is missing or duplicated')
        seen.add(key)
        error = proof.get('maximum_absolute_error')
        if (not isinstance(error, (int, float)) or isinstance(error, bool) or not np.isfinite(error)
                or not 0 <= error <= 2e-7 or proof.get('absolute_tolerance') != 2e-7
                or proof.get('argmax_equal') is not True
                or proof.get('participants') != {'train': 107, 'dev': 32}[key[2]]):
            raise ValueError('Saved baseline parity numerical/participant invariant failed')
        maximum = max(maximum, float(error))
    source_hashes = report.get('source_hashes', {})
    required_sources = {'experiments/jev_router/development_study/' + name
                        for name in ('baseline_parity.py', 'placements.py', 'common.py')}
    if not required_sources.issubset(source_hashes):
        raise ValueError('Saved baseline parity source bindings are incomplete')
    for relative, expected in source_hashes.items():
        if Path(relative).is_absolute() or '..' in Path(relative).parts or digest(ROOT / relative) != expected:
            raise ValueError('Saved baseline parity source changed')
    artifacts = {}
    for name, expected in report.get('artifact_hashes', {}).items():
        if not Path(name).is_absolute():
            raise ValueError('Saved baseline parity artifact paths must be absolute')
        resolved = Path(name).resolve()
        if str(resolved) in artifacts or digest(resolved) != expected:
            raise ValueError('Saved baseline parity artifact changed or was duplicated')
        artifacts[str(resolved)] = expected
    required_artifacts = {str((V1_OUTPUT / 'frozen_config.json').resolve())}
    for seed in SEEDS:
        directory = V1_OUTPUT / 'runs' / ('R0_seed' + str(seed))
        required_artifacts.update(str((directory / name).resolve()) for name in
                                  ('best.weights.h5', 'train_predictions.npz', 'dev_predictions.npz'))
    if set(artifacts) != required_artifacts:
        raise ValueError('Saved baseline parity does not bind every original R0 checkpoint/prediction')
    return {'path': str(path), 'sha256': digest(path), 'comparisons': len(proofs),
            'maximum_absolute_error': maximum, 'argmax_equal': True,
            'source_hashes': source_hashes, 'artifact_hashes': artifacts}


def verify_contract(config):
    if config['condition'] != CONDITIONS.get(config['condition']['id']) or config.get('test_used') is not False:
        raise ValueError('Condition registry or evaluation scope changed')
    if (config['training']['seeds'] != list(SEEDS) or config['training']['epochs'] != EPOCHS
            or config['training']['batch_size'] != BATCH_SIZE or config['training']['augmented_rows'] != 167):
        raise ValueError('Training contract differs')
    parity = config.get('baseline_parity', {})
    if (not isinstance(parity.get('path'), str) or not isinstance(parity.get('sha256'), str)
            or re.fullmatch(r'[0-9a-f]{64}', parity.get('sha256', '')) is None
            or parity.get('comparisons') != 20 or parity.get('argmax_equal') is not True
            or config['artifact_hashes'].get(parity.get('path')) != parity.get('sha256')):
        raise ValueError('Condition is not bound to the mandatory saved-checkpoint parity report')
    for relative, expected in config['source_hashes'].items():
        if digest(ROOT / relative) != expected:
            raise ValueError('Frozen training/model source changed: ' + relative)
    for path, expected in config['artifact_hashes'].items():
        if digest(path) != expected:
            raise ValueError('Frozen condition input/control artifact changed')


def prepare(output, condition):
    """Freeze only this condition's dependencies; no training or API execution."""
    import tensorflow as tf
    output = common.private_output(output)
    if output == V1_OUTPUT.resolve():
        raise ValueError('The completed V1 study cannot be an output')
    destination = condition_directory(output, condition)
    frozen = config_path(output, condition)
    if frozen.exists():
        config = read_json(frozen)
        verify_contract(config)
        return config
    baseline_parity = validate_baseline_parity(output)
    protocol = read_json(HERE / 'protocol.json')
    registry.validate(protocol)
    baseline_manifest_path = ROOT / 'experiments/predictor/baseline_manifest.json'
    baseline = read_json(baseline_manifest_path)
    for relative, expected in baseline['frozen_baseline_artifact_sha256'].items():
        if digest(ROOT / relative) != expected:
            raise ValueError('Frozen baseline artifact changed')
    base = (ROOT / baseline['baseline_output']).resolve()
    original = read_json(base / 'frozen_config.json')
    v1_config_path = (V1_OUTPUT / 'frozen_config.json').resolve()
    legacy.verify_contract(read_json(v1_config_path))
    features = base / 'features/LAST.npz'
    eligibility_path = (V1_OUTPUT / 'eligibility.npz').resolve()
    data, mask = archive(features), archive(eligibility_path)
    legacy.validate_sidecar_alignment(data, mask, 'legacy eligibility')
    eligible = mask['eligible']
    if eligible.dtype != np.dtype(bool) or eligible.shape != (139, 85) or int(eligible.sum()) != 5364:
        raise ValueError('The frozen common routing population changed')
    arm = CONDITIONS[condition]
    state = validate_state_manifest(output, arm['profile'], data, eligible, digest(features), digest(eligibility_path))
    config = {'schema_version': 2, 'output': str(output), 'condition': arm,
        'training': training_contract(protocol), 'provider': provider_identity(protocol),
        'baseline_manifest': str(baseline_manifest_path.resolve()),
        'features_npz': str(features), 'eligibility_npz': str(eligibility_path),
        'participants': original['participants'], 'labels': original['labels'],
        'state': {key: value for key, value in state.items() if key != 'eligible_keys'},
        'test_used': False, 'fresh_v2_fit_required': True,
        'judgments': None, 'descriptor': None,
        'baseline_parity': baseline_parity,
        'bootstrap': {'replicates': 10000, 'seed': 20261010},
        'diagnostics': {'replicates': 100, 'seed': 20261010, 'shuffle_mask': 'common_eligibility_including_fallback'},
        'historical_protocol_sha256': digest(HERE / 'protocol.json'),
        'condition_matrix': registry.conditions(), 'contrasts': registry.contrasts(),
        'exploratory_repeated_dev_after_historical_test_exposure': True}
    # The baseline manifest is a protected relocatable source below, not an
    # absolute artifact in a potentially temporary ORX code snapshot.
    artifacts = [base / 'frozen_config.json', v1_config_path, features,
                 eligibility_path, Path(state['path']), Path(state['records_path'])]
    if arm['gate'] == 'learned':
        v1_manifest = (V1_OUTPUT / 'sidecar_manifest.json').resolve()
        config['descriptor'] = validate_descriptor(output, arm['profile'], state, data, eligible,
                                                   read_json(v1_manifest)['model_files'])
        artifacts += [v1_manifest] + [Path(config['descriptor'][key]) for key in ('path', 'metadata_path')]
    elif arm['judgment'] is not None:
        config['judgments'] = validate_judgments(output, arm['profile'], arm['judgment'], state, data, eligible, protocol)
        artifacts += [Path(config['judgments'][key]) for key in ('path', 'metadata_path')]
    ns, definition_hashes = legacy.audited_v9(destination)
    config['definition_hashes'] = definition_hashes
    config['versions'] = {'python': platform.python_version(), **ns['library_versions']()}
    config['runtime_environment'] = {key: os.environ.get(key) for key in
        ('CUDA_VISIBLE_DEVICES', 'TF_NUM_INTRAOP_THREADS', 'TF_NUM_INTEROP_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS')}
    sources = ['experiments/jev_router/development_study/' + name for name in
        ('experiment.py', 'evaluate.py', 'placements.py', 'registry.py', 'common.py', 'judgments.py', '__init__.py')]
    # Future evidence/caption implementation files are intentionally not bound.
    sources += list(protocol['protected_sources'])
    config['source_hashes'] = {relative: digest(ROOT / relative) for relative in sources}
    config['source_hashes'].update(baseline_parity['source_hashes'])
    config['artifact_hashes'] = {str(path): digest(path) for path in artifacts}
    config['artifact_hashes'].update(baseline_parity['artifact_hashes'])
    config['artifact_hashes'][baseline_parity['path']] = baseline_parity['sha256']
    inputs, labels, _ = load_split_inputs(config)
    if len(labels['train']) != 107 or labels['train'].sum() != 30 or len(labels['dev']) != 32:
        raise ValueError('Frozen 107/32 cohort changed')
    controls = destination / 'controls'
    for seed in SEEDS:
        x, y, augmentation = augment_inputs(inputs['train'], labels['train'], seed, arm['gate'])
        if len(y) != 167 or augmentation != read_json(base / 'runs' / ('LAST_seed' + str(seed)) / 'augmentation.json'):
            raise ValueError('V10 augmentation identity changed')
        expected, target, metadata = ns['training_inputs_with_augmentation'](inputs['train'][:4], labels['train'], seed, True)
        if metadata != augmentation or not np.array_equal(target, y):
            raise ValueError('Augmentation semantics differ from the frozen baseline')
        for a, b in zip(x[:4], expected):
            np.testing.assert_array_equal(a, b)
        model = build_model(arm, seed)
        initialized = legacy.weight_records(model)
        expected_shared = placements.v1._initial_weights(seed, .0002, .5)[1]
        actual_shared = placements.v1.shared_weight_map(model)
        if set(expected_shared) != set(actual_shared):
            raise ValueError('Shared backbone/head parameter names changed')
        for key in actual_shared:
            np.testing.assert_array_equal(actual_shared[key], expected_shared[key])
        write_once(controls / ('seed' + str(seed) + '.json'), {
            'augmentation': augmentation, 'initial_weights': initialized,
            'parameters': placements.placement_report(model),
            'predictor_input_hashes': [array_hash(value) for value in x[:4]],
            'sidecar_hashes': [array_hash(value) for value in x[4:]],
            'sample_schedule_sha256': array_hash(legacy.sample_schedule(seed, 167)),
            'common_initialization_matches_v1_no_cross': True})
        legacy.save_array_once(controls / ('seed' + str(seed) + '_schedule.npy'), legacy.sample_schedule(seed, 167))
        del model
        tf.keras.backend.clear_session()
        gc.collect()
    config['artifact_hashes'].update({str(path.resolve()): digest(path) for path in controls.iterdir() if path.is_file()})
    write_once(frozen, config)
    verify_contract(config)
    return config


def release(output, condition):
    """Root-launched numerical preflight; never fits a participant model."""
    import tensorflow as tf
    config = read_json(config_path(output, condition))
    verify_contract(config)
    arm = config['condition']
    proof = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        common_inputs = [rng.normal(size=(2, 85, dim)).astype(np.float32) for dim in (88, 272, 768)]
        common_inputs += [np.tile(np.arange(85, dtype=np.int32), (2, 1))]
        reference = placements.v1.build_model('RJ_DESC', seed)
        expected = np.asarray(reference([*common_inputs, np.ones((2, 85, 3), np.float32)], training=False))
        model = build_model(arm, seed)
        extra = ([np.ones((2, 85, 768), np.float32), np.zeros((2, 85), np.float32)]
                 if arm['gate'] == 'learned' else [np.ones((2, 85, 3), np.float32)])
        actual = np.asarray(model([*common_inputs, *extra], training=False))
        if actual.shape != (2, 2) or expected.shape != (2, 2):
            raise ValueError('Parity preflight must cover both synthetic participants and classes')
        np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-7)
        if not np.array_equal(actual.argmax(axis=-1), expected.argmax(axis=-1)):
            raise ValueError('Neutral-gain preflight changes class predictions')
        proof.append({'seed': seed, 'maximum_absolute_error': float(np.max(np.abs(actual - expected))),
                      'argmax_equal': True, 'absolute_tolerance': 2e-7})
        del model, reference
        tf.keras.backend.clear_session()
        gc.collect()
    result = {'status': 'passed', 'condition': condition,
        'config_sha256': digest(config_path(output, condition)), 'neutral_gain_synthetic_parity': proof,
        'participant_training_performed': False, 'runtime': 'TensorFlow2.6 CPU',
        'gain_corpus_validation': config['judgments']['summary'] if config['judgments'] else None}
    write_once(condition_directory(output, condition) / 'release.json', result)
    return result


def validate_release(path, config):
    release_record = read_json(path)
    if (release_record.get('status') != 'passed'
            or release_record.get('condition') != config['condition']['id']
            or release_record.get('config_sha256') != digest(config_path(config['output'], config['condition']['id']))):
        raise ValueError('Condition preflight release differs from the frozen run')


def validate_run(directory, config):
    directory = Path(directory)
    result = read_json(directory / 'complete.json')
    if (result.get('condition') != config['condition']['id'] or result.get('seed') not in SEEDS
            or result.get('config_sha256') != digest(config_path(config['output'], config['condition']['id']))
            or result.get('fresh_v2_fit') is not True):
        raise ValueError('Run is not a fresh fit from this condition contract')
    for name, expected in result['artifact_hashes'].items():
        if digest(directory / name) != expected:
            raise ValueError('Completed run artifact changed')
    for split in ('train', 'dev'):
        saved = archive(directory / (split + '_predictions.npz'))
        if saved['participant_ids'].tolist() != config['participants'][split] or saved['truth'].tolist() != config['labels'][split]:
            raise ValueError('Completed prediction participant/label identity changed')
        if legacy_evaluation.metrics(saved['truth'], saved['probabilities']) != result[split]:
            raise ValueError('Completed metrics differ from saved predictions')
        np.testing.assert_array_equal(saved['probability'], saved['probabilities'][:, 1])
    return result


def train_one(output, condition, seed, release_path):
    import tensorflow as tf
    config = read_json(config_path(output, condition))
    verify_contract(config)
    validate_release(release_path, config)
    directory = run_directory(output, condition, seed)
    if (directory / 'complete.json').exists():
        return validate_run(directory, config)
    if directory.exists() and any(directory.iterdir()):
        raise ValueError('Archive an incomplete attempt before retry; existing run will not be overwritten')
    ns, _ = legacy.audited_v9(directory)
    if config['versions'] != {'python': platform.python_version(), **ns['library_versions']()}:
        raise ValueError('Frozen numerical runtime changed')
    inputs, labels, _ = load_split_inputs(config)
    arm = config['condition']
    x, y, augmentation = augment_inputs(inputs['train'], labels['train'], seed, arm['gate'])
    controls = condition_directory(output, condition) / 'controls'
    control = read_json(controls / ('seed' + str(seed) + '.json'))
    if (augmentation != control['augmentation']
            or [array_hash(value) for value in x[:4]] != control['predictor_input_hashes']
            or [array_hash(value) for value in x[4:]] != control['sidecar_hashes']):
        raise ValueError('Augmented inputs or masked sidecars differ from preflight')
    schedule = np.load(controls / ('seed' + str(seed) + '_schedule.npy'), allow_pickle=False)
    if not np.array_equal(schedule, legacy.sample_schedule(seed, 167)):
        raise ValueError('Paired minibatch schedule changed')
    directory.mkdir(parents=True, exist_ok=True)
    state = {'status': 'running', 'condition': condition, 'seed': seed, 'started_unix': time.time(),
             'config_sha256': digest(config_path(output, condition))}
    write_json(directory / 'state.json', state)
    write_once(directory / 'augmentation.json', augmentation)
    write_once(directory / 'sample_order.json', {'schedule_sha256': array_hash(schedule),
        'samples': 167, 'epochs': 100, 'batch_size': 8, 'steps_per_epoch': 21})
    model = restored = None
    try:
        model = build_model(arm, seed)
        if legacy.weight_records(model) != control['initial_weights']:
            raise ValueError('Fit initialization differs from matched preflight')
        observer = ns['make_epoch_observer'](directory, inputs['train'], labels['train'], config['participants']['train'],
            inputs['dev'], labels['dev'], config['participants']['dev'], EPOCHS, BATCH_SIZE)
        checkpoint = directory / 'best.weights.h5'
        history = model.fit(legacy.make_dataset(x, y, schedule), steps_per_epoch=21,
            validation_data=(inputs['dev'], tf.keras.utils.to_categorical(labels['dev'], 2)),
            epochs=100, shuffle=False, verbose=0, callbacks=[
                tf.keras.callbacks.ModelCheckpoint(str(checkpoint), monitor='val_loss', save_best_only=True, save_weights_only=True),
                tf.keras.callbacks.CSVLogger(str(directory / 'history.csv')), observer])
        if len(history.history['loss']) != 100 or not all(np.isfinite(values).all() for values in history.history.values()):
            raise ValueError('Training was incomplete or nonfinite')
        updates = int(model.optimizer.iterations.numpy())
        if updates != 2100:
            raise ValueError('Optimizer update budget differs')
        model.load_weights(str(checkpoint))
        before = ns['infer_probabilities'](model, inputs['dev'], 8)
        del model
        model = None
        tf.keras.backend.clear_session()
        gc.collect()
        restored = build_model(arm, seed)
        restored.load_weights(str(checkpoint))
        after = ns['infer_probabilities'](restored, inputs['dev'], 8)
        np.testing.assert_allclose(before, after, rtol=0, atol=1e-7)
        write_once(directory / 'reload_proof.json', {'matched': True, 'checkpoint_sha256': digest(checkpoint),
            'maximum_absolute_error': float(np.max(np.abs(before - after)))})
        result = {'status': 'complete', 'condition': condition, 'seed': seed, 'fresh_v2_fit': True,
            'config_sha256': state['config_sha256'], 'epochs': 100, 'optimizer_updates': updates,
            'best_epoch': int(np.argmin(history.history['val_loss'])) + 1,
            'parameters': placements.placement_report(restored), 'sample_schedule_sha256': array_hash(schedule)}
        for split in ('train', 'dev'):
            probabilities = ns['infer_probabilities'](restored, inputs[split], 8)
            np.savez(directory / (split + '_predictions.npz'), participant_ids=config['participants'][split],
                truth=labels[split], probabilities=probabilities, probability=probabilities[:, 1])
            result[split] = legacy_evaluation.metrics(labels[split], probabilities)
        with (directory / 'history.csv').open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        proof = ns['verify_epoch_observations'](directory, {'runtime': {'epochs': 100},
            'participants': config['participants'], 'labels': config['labels']}, result, rows)
        observed = ns['read_jsonl'](directory / 'epoch_metrics.jsonl')
        error = max(abs(float(rows[index]['val_loss']) - observed[index]['dev']['categorical_cross_entropy']) for index in range(100))
        if error > 1e-5:
            raise ValueError('Checkpoint criterion disagrees with recomputed categorical CE')
        proof['maximum_dev_ce_error'] = error
        write_once(directory / 'epoch_verification.json', proof)
        verify_contract(config)
        names = ('best.weights.h5', 'history.csv', 'augmentation.json', 'sample_order.json',
            'reload_proof.json', 'train_predictions.npz', 'dev_predictions.npz',
            'epoch_predictions.npz', 'epoch_metrics.jsonl', 'epoch_verification.json')
        result['artifact_hashes'] = {name: digest(directory / name) for name in names}
        result['duration_seconds'] = time.time() - state['started_unix']
        write_once(directory / 'complete.json', result)
        write_json(directory / 'state.json', {**state, 'status': 'complete', 'finished_unix': time.time()})
        return validate_run(directory, config)
    except BaseException as error:
        write_json(directory / 'state.json', {**state, 'status': 'failed', 'error_type': type(error).__name__,
                                            'finished_unix': time.time()})
        raise
    finally:
        del model, restored
        tf.keras.backend.clear_session()
        gc.collect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'release', 'train', 'verify'))
    parser.add_argument('--condition', required=True, choices=tuple(CONDITIONS))
    parser.add_argument('--seed', type=int, choices=SEEDS)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--release', type=Path)
    args = parser.parse_args()
    os.environ.update({'CUDA_VISIBLE_DEVICES': '-1', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
        'TF_NUM_INTRAOP_THREADS': '2', 'TF_NUM_INTEROP_THREADS': '2', 'OMP_NUM_THREADS': '2',
        'OPENBLAS_NUM_THREADS': '1', 'TF_CPP_MIN_LOG_LEVEL': '2'})
    if args.command == 'prepare':
        config = prepare(args.output, args.condition)
        print(common.canonical({'prepared': args.condition, 'config_sha256': digest(config_path(config['output'], args.condition))}))
    elif args.command == 'release':
        print(common.canonical(release(args.output, args.condition)))
    elif args.command == 'train':
        if args.seed is None:
            parser.error('train requires --seed')
        lockdir = common.private_output(args.output / '.locks')
        with (lockdir / (args.condition + '_' + str(args.seed) + '.lock')).open('a') as stream:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            result = train_one(args.output, args.condition, args.seed,
                args.release or condition_directory(args.output, args.condition) / 'release.json')
        print(common.canonical({'completed': args.condition, 'seed': args.seed, 'dev_macro_f1': result['dev']['macro_f1']}))
    else:
        config = read_json(config_path(args.output, args.condition))
        verify_contract(config)
        completed = [validate_run(path.parent, config) for path in
                     (args.output / 'runs').glob(args.condition + '_seed*/complete.json')]
        print(common.canonical({'condition': args.condition, 'verified_fits': len(completed)}))


if __name__ == '__main__':
    main()
