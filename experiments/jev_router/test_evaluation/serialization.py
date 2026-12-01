"""Apply frozen training serializers to the separately authorized test cohort.

Only the parent launcher's immutable ORX snapshot may execute these actions.
No reference fitting, labels, exclusions, or provider calls occur in this module.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import numpy as np

from .common import (OUTPUT, ROOT, V1_OUTPUT, V2_OUTPUT, V10_OUTPUT, WORKSPACE, canonical,
                     digest, private_output, read_json, write_json, write_once)
from ..development_study import evidence
from ..development_study.cache import validate_state
from ..serialization_study.sidecar import load_allowed_events, load_tokenizer, span_key, validate_slot
from ..serialization_study.serialize import (ANSWER_PREFIX, CONTENT_BUDGET, common_eligibility,
                                  finite, named_audio, payload_hash, render_states)


def require_snapshot():
    if ROOT.resolve() == WORKSPACE.resolve() or WORKSPACE.resolve() in ROOT.resolve().parents:
        raise RuntimeError('Research compute requires an external committed ORX snapshot')


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def save_npz_once(path, **arrays):
    """Keep immutable arrays, including on repeat launches with fresh ZIP timestamps."""
    path = Path(path)
    private_output(path.parent)
    if path.exists():
        with np.load(path, allow_pickle=False) as prior:
            if set(prior.files) != set(arrays):
                raise ValueError('Existing array schema changed')
            for name, value in arrays.items():
                np.testing.assert_array_equal(prior[name], value)
    else:
        np.savez_compressed(path, **arrays)
        os.chmod(path, 0o600)


def frozen_legacy():
    path = V1_OUTPUT / 'sidecar_manifest.json'
    manifest = read_json(path)
    reference = Path(manifest['reference_path'])
    if digest(reference) != manifest['reference_sha256']:
        raise ValueError('Frozen training reference bins changed')
    references = read_json(reference)
    if references['fit_split'] != 'train':
        raise ValueError('Only original training reference bins are allowed')
    return manifest, references


def raw_record(selected, event, lookup, arrays, index, cached, metadata, tokenizer,
               serialized, text_plan, source_hashes):
    """V1 row construction, preserving its exact model-visible fields and precision."""
    validate_slot(selected, event)
    slot = int(selected['slot'])
    ak, vk = span_key(selected['audio_spans']), span_key(selected['visual_spans'])
    ai = {str(key): n for n, key in enumerate(cached['audio_keys'])}
    vi = {str(key): n for n, key in enumerate(cached['visual_keys'])}
    ia, iv = ai[ak], vi[vk]
    if (metadata['identity']['plan']['audio'][ak] != selected['audio_spans']
            or metadata['identity']['plan']['visual'][vk] != selected['visual_spans']):
        raise ValueError('Test cache span provenance mismatch')
    np.testing.assert_array_equal(cached['A'][ia], arrays['A'][index, slot])
    np.testing.assert_array_equal(cached['V'][iv], arrays['V'][index, slot])
    available = {m: bool(arrays['mask_' + m][index, slot]) for m in 'AVT'}
    if (available['A'] != bool(cached['mask_A'][ia])
            or available['V'] != bool(cached['mask_V'][iv])):
        raise ValueError('Test cache availability mismatch')
    content = tokenizer(selected['text'], add_special_tokens=False,
                        truncation=False, verbose=False)['input_ids']
    if content != serialized.encode(selected['text'], add_special_tokens=False).ids:
        raise ValueError('Selected answer tokenizer parity failed')
    plan = text_plan[selected['text']]
    if plan['retained'] != min(len(content), ANSWER_PREFIX) or plan['tokens'] != len(content):
        raise ValueError('Frozen text prefix coverage differs')
    prefix = tokenizer.decode(content[:ANSWER_PREFIX], clean_up_tokenization_spaces=False,
                              skip_special_tokens=False)
    measurements = named_audio(arrays['A'][index, slot], metadata['feature_names'], available['A'])
    measurements['landmark_dispersion'] = (finite(np.mean(arrays['V'][index, slot, 136:],
                                                        dtype=np.float64)) if available['V'] else None)
    parent = lookup.get(selected.get('root_primary_event_id'))
    topic = parent.get('canonical_question_id') if parent is not None else None
    return {'participant_id': int(arrays['participant_ids'][index]), 'split': 'test', 'slot': slot,
            'anchor_event_id': selected['anchor_event_id'], 'available': available,
            'question_present': bool(arrays['question_presence'][index, slot] and event['raw_question'].strip()),
            'question': {'text': event['raw_question'], 'type': event['type'],
                         'root_topic': topic if topic is not None else 'unknown'},
            'answer_prefix': prefix, 'measurements': measurements,
            'audio_coverage': finite(cached['audio_coverage'][ia]),
            'visual_coverage': finite(cached['visual_coverage'][iv]),
            'visual_sample_count': int(cached['visual_sample_count'][iv]),
            'span_duration': float(sum(stop - start for start, stop in selected['audio_spans'])),
            'provenance': {'audio_span_sha256': ak, 'visual_span_sha256': vk,
                           'answer_text_sha256': payload_hash(selected['text']),
                           'answer_token_prefix_sha256': payload_hash(content[:ANSWER_PREFIX]),
                           'answer_content_tokens': len(content),
                           'answer_retained_tokens': min(len(content), ANSWER_PREFIX),
                           'feature_sha256': source_hashes['features'],
                           'event_source_sha256': source_hashes['events']}}


def materialize_state(profile, legacy, tokenizer, audio=None, visual=None,
                      references=None, selected=None):
    state = legacy['NUM'] if profile == 'NUM' else evidence.render_state(
        profile, legacy, audio, visual, references, selected)
    validate_state(state)
    count = len(tokenizer(canonical(state), add_special_tokens=False,
                          truncation=False, verbose=False)['input_ids'])
    if count > CONTENT_BUDGET:
        raise ValueError(profile + ' test state exceeds frozen 4096-token budget; no truncation applied')
    if profile in ('E0', 'NUM'):
        original = 'DESC' if profile == 'E0' else 'NUM'
        if canonical(state) != canonical(legacy[original]) or count != legacy['state_content_tokens'][original]:
            raise ValueError('Frozen legacy state parity failed')
    return {'participant_id': legacy['participant_id'], 'split': 'test', 'slot': legacy['slot'],
            'eligible': legacy['eligible'], 'state': state, 'state_content_tokens': count}


def save_profile(output, profile, rows, source_hashes, eligible_sha256, feature_sha256):
    path = output / 'states' / (profile + '.jsonl')
    records_sha256 = evidence.write_records(path, rows)
    report = {'status': 'complete', 'profile': profile, 'records_path': str(path),
              'records_sha256': records_sha256, 'row_count': len(rows),
              'eligible_count': sum(row['eligible'] for row in rows),
              'max_state_content_tokens': max(row['state_content_tokens'] for row in rows),
              'eligibility_sha256': eligible_sha256, 'feature_sha256': feature_sha256,
              'source_hashes': source_hashes, 'label_accessed': False, 'test_used': True,
              'train_fitting': False, 'api_calls': 0}
    write_once(path.with_suffix('.manifest.json'), report)
    print(canonical({'event': 'test_state_profile_complete', 'profile': profile,
                     'rows': len(rows), 'eligible': report['eligible_count'],
                     'max_tokens': report['max_state_content_tokens']}), flush=True)
    return report


def basic(output=OUTPUT, events_path=None):
    output = private_output(output)
    events_path = Path(events_path) if events_path else V10_OUTPUT.parent / 'events_M10.jsonl'
    features_path, segments_path = output / 'features/test_LAST.npz', output / 'segments_LAST.jsonl'
    legacy, references = frozen_legacy()
    sources = {'features': digest(features_path), 'segments': digest(segments_path),
               'events': digest(events_path), 'serialize_source': digest(__file__),
               'v1_sidecar_manifest': digest(V1_OUTPUT / 'sidecar_manifest.json'),
               'reference': legacy['reference_sha256']}
    with np.load(features_path, allow_pickle=False) as data:
        arrays = {name: data[name] for name in data.files}
    ids, splits = arrays['participant_ids'], arrays['split']
    if Counter(map(str, splits)) != {'test': 46} or len(set(map(int, ids))) != 46:
        raise ValueError('The declared 46-participant test cohort changed')
    segments = read_rows(segments_path)
    if [row['participant_id'] for row in segments] != ids.tolist():
        raise ValueError('Test segment/feature order differs')
    events = load_allowed_events(events_path, ids)
    text_metadata = read_json(output / 'features/text_cache.json')
    if text_metadata['identity']['model_files'] != legacy['model_files']:
        raise ValueError('Test text features use different pretrained model files')
    tokenizer, serialized = load_tokenizer(legacy['model_dir'], legacy['model_files'])
    records, av_hashes = [], {}
    eligible = np.zeros((len(ids), 85), dtype=bool)
    token_counts = np.zeros((len(ids), 85, 2), dtype=np.int32)
    reasons = Counter()
    for index, row in enumerate(segments):
        pid = int(ids[index])
        if row['split'] != 'test' or events[pid]['split'] != 'test':
            raise ValueError('Test source split mismatch')
        lookup = {event['event_id']: event for event in events[pid]['events']}
        if len(lookup) != len(events[pid]['events']):
            raise ValueError('Duplicate test event IDs')
        meta_path = output / 'features/av_cache' / (str(pid) + '.json')
        av_path = meta_path.with_suffix('.npz')
        metadata = read_json(meta_path)
        if metadata['npz_sha256'] != digest(av_path):
            raise ValueError('Test A/V cache integrity failed')
        if metadata['feature_names'] != legacy['audio_feature_names']:
            raise ValueError('Named audio feature order differs from training')
        av_hashes[str(pid)] = {'npz': digest(av_path), 'metadata': digest(meta_path)}
        with np.load(av_path, allow_pickle=False) as data:
            cached = {name: data[name] for name in data.files}
        seen = set()
        for selected in row['slots']:
            slot = int(selected['slot'])
            if slot in seen or not 0 <= slot < 85:
                raise ValueError('Duplicate or invalid test LAST slot')
            seen.add(slot)
            raw = raw_record(selected, lookup[selected['anchor_event_id']], lookup, arrays, index,
                             cached, metadata, tokenizer, serialized, text_metadata['text_plan'], sources)
            num, desc = render_states(raw, references)
            for state in (num, desc):
                validate_state(state)
            counts = [len(tokenizer(canonical(state), add_special_tokens=False,
                                    truncation=False, verbose=False)['input_ids']) for state in (num, desc)]
            accepted, why = common_eligibility(raw['available'], raw['question_present'], *counts)
            eligible[index, slot], token_counts[index, slot] = accepted, counts
            reasons.update(why)
            result = {name: raw[name] for name in ('participant_id', 'split', 'slot', 'anchor_event_id', 'provenance')}
            result.update(eligible=accepted, eligibility_reasons=why, NUM=num, DESC=desc,
                          state_content_tokens={'NUM': counts[0], 'DESC': counts[1]})
            records.append(result)
        if seen != set(np.flatnonzero(arrays['question_presence'][index]).tolist()):
            raise ValueError('Test selected slots differ from feature presence')
    # Render all profiles before publishing any state so overflow cannot silently drop a QA.
    profiles = {profile: [materialize_state(profile, row, tokenizer) for row in records]
                for profile in ('NUM', 'E0')}
    records_path, eligible_path = output / 'records.jsonl', output / 'eligibility.npz'
    records_hash = evidence.write_records(records_path, records)
    save_npz_once(eligible_path, participant_ids=ids, split=splits, eligible=eligible,
                  question_presence=np.asarray(arrays['question_presence'], dtype=bool),
                  state_content_tokens=token_counts)
    manifest = {'status': 'complete', 'source_hashes': sources, 'records_path': str(records_path),
                'records_sha256': records_hash, 'eligible_path': str(eligible_path),
                'eligible_sha256': digest(eligible_path), 'reference_path': legacy['reference_path'],
                'reference_sha256': legacy['reference_sha256'], 'model_dir': legacy['model_dir'],
                'model_files': legacy['model_files'], 'av_cache_hashes': av_hashes,
                'participants': {'test': len(ids)}, 'selected_records': len(records),
                'eligible_records': int(eligible.sum()), 'ineligible_reasons': dict(reasons),
                'no_labels_used': True, 'test_used': True, 'reference_fit_split': 'train',
                'reference_refitted': False, 'state_budget': CONTENT_BUDGET}
    write_once(output / 'sidecar_manifest.json', manifest)
    for profile, rows in profiles.items():
        save_profile(output, profile, rows, sources, manifest['eligible_sha256'], sources['features'])
    return manifest


def rich(output=OUTPUT, workers=2):
    output = private_output(output)
    legacy, _ = frozen_legacy()
    manifest = read_json(output / 'sidecar_manifest.json')
    for name in ('records', 'eligible'):
        if digest(manifest[name + '_path']) != manifest[name + '_sha256']:
            raise ValueError('Test basic sidecar integrity failed')
    segments_path = output / 'segments_LAST.jsonl'
    if digest(segments_path) != manifest['source_hashes']['segments']:
        raise ValueError('Selected test segments changed before temporal extraction')
    records, segments = read_rows(manifest['records_path']), read_rows(segments_path)
    training = read_json(V2_OUTPUT / 'evidence/extraction.manifest.json')
    reference_path = Path(training['reference_path'])
    expected_reference = training['artifact_hashes'][str(reference_path)]
    if digest(reference_path) != expected_reference:
        raise ValueError('Frozen training temporal references changed')
    references = read_json(reference_path)
    # This legacy file has no fit_split field: its frozen extractor fits only train rows.
    if (set(references) != {'version', 'fields'} or set(references['fields']) != set(evidence.AUDIO_FIELDS)
            or any(field['fit_split'] != 'train' for field in references['fields'].values())):
        raise ValueError('Frozen temporal reference schema differs')
    spec_hash = payload_hash({'frozen_extractor': digest(evidence.__file__),
                             'frozen_spec': training['extractor_identity']['spec'],
                             'test_segments': digest(segments_path), 'reference_sha256': expected_reference})
    tasks = [(row, str(output), spec_hash) for row in segments]
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(evidence._extract_participant, tasks):
            results.append(result)
            print(canonical({'event': 'test_temporal_progress', 'complete': len(results),
                             'total': len(tasks)}), flush=True)
    audio = {(row['participant_id'], row['slot']): row for result in results for row in result['audio']}
    visual = {(row['participant_id'], row['slot']): row for result in results for row in result['visual']}
    selected = {(row['participant_id'], slot['slot']): slot for row in segments for slot in row['slots']}
    keys = [(row['participant_id'], row['slot']) for row in records]
    if len(keys) != len(set(keys)) or set(keys) != set(audio) or set(keys) != set(visual) or set(keys) != set(selected):
        raise ValueError('Temporal evidence failed to preserve every selected QA')
    tokenizer, _ = load_tokenizer(legacy['model_dir'], legacy['model_files'])
    profiles = {}
    for profile in ('EA', 'EV', 'EAV'):
        profiles[profile] = [materialize_state(profile, row, tokenizer,
                                              audio[(row['participant_id'], row['slot'])],
                                              visual[(row['participant_id'], row['slot'])], references,
                                              selected[(row['participant_id'], row['slot'])]) for row in records]
    sources = dict(manifest['source_hashes'], frozen_window_reference=expected_reference,
                   frozen_v2_extractor=digest(evidence.__file__), test_serializer=digest(__file__))
    artifacts = {result['path']: result['sha256'] for result in results}
    for name, values in (('audio_windows', audio), ('visual_bins', visual)):
        target = output / 'evidence' / (name + '.jsonl')
        artifacts[str(target)] = evidence.write_records(target, [values[key] for key in keys])
    extraction = {'status': 'complete', 'source_hashes': sources, 'artifact_hashes': artifacts,
                  'row_count': len(records), 'reference_path': str(reference_path),
                  'reference_sha256': expected_reference, 'reference_refitted': False,
                  'reference_fit_split': 'train', 'label_accessed': False, 'test_used': True}
    write_once(output / 'evidence/extraction.manifest.json', extraction)
    for profile, rows in profiles.items():
        save_profile(output, profile, rows, sources, manifest['eligible_sha256'], sources['features'])
    return extraction


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('basic', 'rich'))
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--events', type=Path)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    if not 1 <= args.workers <= 4:
        parser.error('workers must be 1..4')
    require_snapshot()
    result = basic(args.output, args.events) if args.action == 'basic' else rich(args.output, args.workers)
    print(canonical({'status': result['status'], 'action': args.action}), flush=True)


if __name__ == '__main__':
    main()
