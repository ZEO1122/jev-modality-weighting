#!/usr/bin/env python3
"""Label-blind transcript inventory and explicit, auditable HiQuE mapping updates.

Raw archives and previous studies are read-only. IDs are zero-based source row IDs;
public QIDs in policies are one-based. No PHQ values are parsed or persisted.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re
import wave
import zipfile
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT = ROOT / 'Data/runs/hique_v10_input_resolution_20261009'
TIMING_OFFSETS = {318: 34.319917, 321: 3.8379167, 341: 6.1892, 362: 16.8582}
EXCLUDED_444 = {'444:91': [92], '444:95': [96, 97, 98, 99, 101, 102]}


def normalize_question(text):
    match = re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*\s+\((.*)\)', text.strip())
    return (match.group(1) if match else text).strip()


def normalize(text):
    text = normalize_question(text).lower().replace('’', "'").replace('l_a', 'la')
    return ' '.join(re.sub(r'[^a-z0-9 ]', '', re.sub(r'<[^>]*>', ' ', text)).split())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')


def write_jsonl(path, rows):
    with Path(path).open('w') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')


def read_jsonl(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def read_roster(zip_dir):
    """Parse only Participant_ID cells; never construct dictionaries of PHQ values."""
    roster = {}
    evidence = []
    for split in ('train', 'dev', 'test'):
        name = 'full_test_split.csv' if split == 'test' else f'{split}_split_Depression_AVEC2017.csv'
        path = Path(zip_dir) / name
        with path.open(newline='') as stream:
            reader = csv.reader(stream)
            index = [cell.strip() for cell in next(reader)].index('Participant_ID')
            for cells in reader:
                if not cells or not cells[index].strip():
                    continue
                pid = int(cells[index])
                if pid in roster:
                    raise ValueError(f'Duplicate participant ID: {pid}')
                roster[pid] = split
        evidence.append({'split': split, 'path': str(path.resolve()), 'sha256': digest(path),
                         'accessed_column': 'Participant_ID'})
    return roster, evidence


def baseline_entry(key, mapping):
    return mapping.get(key, {'status': 'unknown', 'slot': None, 'reason': 'not in frozen TRAIN mapping'})


def source_row(row, index):
    return {'row_id': index, **row}


def interviewer_turns(rows):
    starts = [i for i, row in enumerate(rows) if row['speaker'] == 'Ellie']
    result = []
    for n, start in enumerate(starts):
        stop = starts[n + 1] if n + 1 < len(starts) else len(rows)
        result.append({'interviewer': source_row(rows[start], start),
                       'following_rows': [source_row(rows[i], i) for i in range(start + 1, stop)]})
    return result


def inventory(zip_dir, output, mapping_path, questions_path):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    mapping = json.loads(Path(mapping_path).read_text())['mapping']
    questions = json.loads(Path(questions_path).read_text())
    roster, roster_evidence = read_roster(zip_dir)
    records, unknowns, openings, unavailable = [], [], [], []
    unique = defaultdict(lambda: {'count': 0, 'split_counts': Counter(), 'event_ids': [], 'raw_variants': set()})
    for pid, split in sorted(roster.items()):
        path = Path(zip_dir) / f'{pid}_P.zip'
        try:
            with zipfile.ZipFile(path) as archive:
                name = f'{pid}_TRANSCRIPT.csv'
                blob = archive.read(name)
                member = archive.getinfo(name)
                with archive.open(f'{pid}_AUDIO.wav') as stream:
                    with wave.open(stream) as audio:
                        duration = audio.getnframes() / audio.getframerate()
            rows = list(csv.DictReader(io.StringIO(blob.decode('utf-8-sig')), delimiter='\t'))
        except (OSError, KeyError, zipfile.BadZipFile, EOFError, wave.Error) as error:
            unavailable.append({'participant_id': pid, 'split': split, 'archive': str(path.resolve()),
                                'error_type': type(error).__name__, 'error': str(error),
                                'recovery_attempted': False})
            continue
        evidence = {'archive': str(path.resolve()), 'archive_size': path.stat().st_size,
                    'transcript_member': name, 'transcript_sha256': hashlib.sha256(blob).hexdigest(),
                    'transcript_crc32': member.CRC, 'transcript_bytes': len(blob),
                    'archive_hash_scope': 'exact transcript member hashed; archive not modified or fully hashed'}
        record = {'participant_id': pid, 'split': split, 'audio_duration': duration,
                  'source_evidence': evidence, 'rows': rows}
        records.append(record)
        turns = interviewer_turns(rows)
        opening = True
        question_turns = [i for i, t in enumerate(turns)
                          if baseline_entry(normalize(t['interviewer']['value']), mapping)['status'] != 'ack']
        for n, turn in enumerate(turns):
            raw = turn['interviewer']
            key = normalize(raw['value'])
            entry = baseline_entry(key, mapping)
            event_id = f"{pid}:{raw['row_id']}"
            occurrence = {'event_id': event_id, 'participant_id': pid, 'split': split,
                          'question_row_id': raw['row_id'], 'raw_question': raw['value'],
                          'normalized_question': key, 'baseline_mapping': entry,
                          'source_evidence': evidence, 'opening_before_first_mapped_question': opening,
                          'previous_turn': turns[n - 1] if n else None, 'current_turn': turn,
                          'next_turn': turns[n + 1] if n + 1 < len(turns) else None}
            previous = [i for i in question_turns if i < n]
            following = [i for i in question_turns if i > n]
            occurrence['previous_question_turn'] = turns[previous[-1]] if previous else None
            occurrence['next_question_turn'] = turns[following[0]] if following else None
            if opening:
                openings.append(occurrence)
            if entry['status'] == 'mapped':
                opening = False
            if entry['status'] != 'unknown':
                continue
            unknowns.append(occurrence)
            item = unique[key]
            item['count'] += 1
            item['split_counts'][split] += 1
            item['event_ids'].append(event_id)
            item['raw_variants'].add(raw['value'])
    unique_rows = []
    for key, row in sorted(unique.items(), key=lambda item: (-item[1]['count'], item[0])):
        unique_rows.append({'normalized_question': key, **row,
                            'split_counts': dict(row['split_counts']), 'raw_variants': sorted(row['raw_variants'])})
    write_jsonl(output / 'source_records.jsonl', records)
    write_jsonl(output / 'all_unknown_occurrences.jsonl', unknowns)
    write_jsonl(output / 'opening_ellie_occurrences.jsonl', openings)
    write_json(output / 'unknown_unique_inventory.json', unique_rows)
    write_json(output / 'unavailable_sources.json', unavailable)
    summary = {'schema_version': 1, 'labels_accessed': False, 'roster_count': len(roster),
               'roster_by_split': dict(Counter(roster.values())), 'readable_count': len(records),
               'readable_by_split': dict(Counter(r['split'] for r in records)),
               'no_ellie_participants': [r['participant_id'] for r in records if not any(x['speaker'] == 'Ellie' for x in r['rows'])],
               'unknown_occurrences': len(unknowns), 'unknown_unique': len(unique_rows),
               'unknown_by_split': dict(Counter(x['split'] for x in unknowns)),
               'opening_ellie_occurrences': len(openings), 'unavailable': unavailable,
               'source_manifests': roster_evidence, 'mapping_sha256': digest(mapping_path),
               'questions_sha256': digest(questions_path), 'code_sha256': digest(__file__),
               'mapping_path': str(Path(mapping_path).resolve()), 'questions_path': str(Path(questions_path).resolve()),
               'input_file_hashes': {name: digest(output / name) for name in
                                    ('source_records.jsonl', 'all_unknown_occurrences.jsonl',
                                     'opening_ellie_occurrences.jsonl', 'unknown_unique_inventory.json')}}
    if len(questions) != 85 or [q['slot'] for q in questions] != list(range(85)):
        raise ValueError('Expected Appendix-order 85-question codebook')
    write_json(output / 'inventory_summary.json', summary)
    return summary


def validate_policy(policy, known_questions=None, known_events=None):
    if policy.get('schema_version') != 1:
        raise ValueError('Policy schema_version must be 1')
    for field in ('by_question', 'by_event'):
        values = policy.get(field, {})
        if not isinstance(values, dict):
            raise ValueError(f'{field} must be an object')
        for key, decision in values.items():
            if field == 'by_question' and normalize(key) != key:
                raise ValueError(f'Policy question must already be normalized: {key}')
            known = known_questions if field == 'by_question' else known_events
            if known is not None and key not in known:
                raise ValueError(f'Policy key not present in source: {key}')
            action = decision.get('action')
            if action not in ('map', 'ack', 'exclude_intro', 'keep_unknown'):
                raise ValueError(f'Unknown policy action: {action}')
            if not decision.get('reason', '').strip():
                raise ValueError('Each decision requires a reason')
            if action == 'map' and (type(decision.get('qid')) is not int or not 1 <= decision['qid'] <= 85):
                raise ValueError('map requires one-based qid in 1..85')
            if action != 'map' and 'qid' in decision:
                raise ValueError('qid allowed only for map')


def intro_content(key):
    return key == 'sync' or any(phrase in key for phrase in
               ('im ellie', 'i am ellie', 'created to talk to people', 'answers are totally confidential',
                'safe and secure environment', 'think of me as a friend', 'im not a therapist',
                'ill ask a few questions', 'would love to learn about you', 'are you ok with this',
                'are you okay with this', 'i dont judge i cant im a computer'))


def clean_answer(text):
    return ' '.join(re.sub(r'(?i)[\[<(]?\b(?:scrubbed_entry|xxx)\b[\])>]?', ' ', text).split())


def row_spans(row, duration):
    try:
        a, b = float(row['start_time']), float(row['stop_time'])
    except (ValueError, TypeError):
        return [], 'invalid_time'
    if not math.isfinite(a) or not math.isfinite(b) or b <= a:
        return [], 'invalid_time'
    span = [max(0., a), min(duration, b)]
    if span[1] <= span[0]:
        return [], 'outside_audio'
    return [span], 'clipped' if span != [a, b] else 'valid'


def union(spans):
    result = []
    for a, b in sorted(spans):
        if result and a <= result[-1][1]:
            result[-1][1] = max(result[-1][1], b)
        else:
            result.append([a, b])
    return result


def apply_record(record, mapping, questions, policy):
    """v9 boundaries with explicit opening exclusions; unknown always resets root."""
    pid, split = record['participant_id'], record['split']
    rows, duration = record['rows'], record['audio_duration']
    events, source, decisions = [], [], []
    current = previous = root = None
    depth = 0
    opening = True
    in_excluded_intro = False
    intro_exclusion = None
    for index, row in enumerate(rows):
        spans, time_status = row_spans(row, duration)
        item = {'row_id': index, 'raw': copy.deepcopy(row), 'time_status': time_status,
                'clipped_spans': spans, 'event_id': None}
        source.append(item)
        if row['speaker'] == 'Ellie':
            key, eid = normalize(row['value']), f'{pid}:{index}'
            baseline = baseline_entry(key, mapping)
            override = policy.get('by_event', {}).get(eid)
            provenance = 'by_event'
            if override is None:
                override = policy.get('by_question', {}).get(key)
                provenance = 'by_question'
            decision = override or {'action': {'mapped': 'map', 'ack': 'ack', 'unknown': 'keep_unknown'}[baseline['status']],
                                    'reason': baseline.get('reason', ''),
                                    **({'qid': baseline['slot'] + 1} if baseline['status'] == 'mapped' else {})}
            action = decision['action']
            if action == 'exclude_intro':
                continuation = in_excluded_intro and baseline['status'] == 'ack'
                if not opening or (not intro_content(key) and not continuation):
                    raise ValueError(f'{eid}: exclusion requires leading introduction content or attached opening acknowledgement')
                in_excluded_intro = True
                intro_exclusion = {'intro_event_id': eid, 'reason': decision['reason'],
                                   'decision_source': provenance if override else 'baseline'}
                current = None
                item['classification'] = 'excluded_intro'
                item['intro_exclusion'] = copy.deepcopy(intro_exclusion)
            elif action == 'ack':
                item['classification'] = 'excluded_intro_ack' if in_excluded_intro else 'ack'
                if in_excluded_intro:
                    item['intro_exclusion'] = copy.deepcopy(intro_exclusion)
                if current is not None:
                    event = events[current]
                    item['event_id'] = event['event_id']
                    event['ack_row_ids'].append(index)
                    event['source_row_ids'].append(index)
            else:
                in_excluded_intro = False
                slot = decision['qid'] - 1 if action == 'map' else None
                if slot is not None:
                    opening = False
                kind = questions[slot]['type'] if slot is not None else 'Unknown'
                follow = kind == 'Follow-up'
                previous_event = events[-1] if events else None
                if slot is None:
                    root, depth = None, 0
                elif not follow:
                    root, depth = eid, 0
                else:
                    depth += 1
                root_event = next((event for event in reversed(events) if event['event_id'] == root), None)
                pslot = previous_event['slot'] if previous_event and previous_event['slot'] is not None else slot
                rslot = root_event['slot'] if root_event else slot
                event = {'event_id': eid, 'participant_id': pid, 'split': split, 'source_row_ids': [index],
                         'question_row_id': index, 'raw_question': row['value'], 'normalized_question': key,
                         'canonical_question_id': slot, 'canonical_qid': slot + 1 if slot is not None else None,
                         'slot': slot, 'question_type': kind, 'type': kind,
                         'mapping_status': 'mapped' if slot is not None else 'unknown',
                         'mapping_reason': decision.get('reason', ''), 'baseline_mapping': baseline,
                         'preceding_question_event_id': previous, 'root_primary_event_id': root,
                         'followup_depth': depth, 'parent_unknown': bool(follow and root is None),
                         'position_P': pslot if follow else slot, 'position_R': rslot if follow else slot,
                         'parent_trace': {'preceding_event_id': previous, 'preceding_slot': previous_event['slot'] if previous_event else None,
                                          'root_primary_event_id': root, 'root_slot': root_event['slot'] if root_event else None,
                                          'fallback_to_own_slot_P': bool(follow and (not previous_event or previous_event['slot'] is None)),
                                          'fallback_to_own_slot_R': bool(follow and root_event is None)},
                         'answer_row_ids': [], 'answer_parts': [], 'answer_intervals': [], 'ack_row_ids': [],
                         'question_spans': spans}
                events.append(event)
                current = len(events) - 1
                previous = eid
                item.update(classification='question_' + event['mapping_status'], event_id=eid)
            decisions.append({'event_id': eid, 'participant_id': pid, 'split': split, 'row_id': index,
                              'raw_question': row['value'], 'normalized_question': key, 'baseline': baseline,
                              'decision': decision, 'decision_source': provenance if override else 'baseline',
                              'classification': item['classification']})
        elif row['speaker'] == 'Participant':
            text = clean_answer(row['value'])
            if in_excluded_intro:
                item['classification'] = 'excluded_intro_response'
                item['intro_exclusion'] = copy.deepcopy(intro_exclusion)
                continue
            if current is not None:
                event = events[current]
                item['event_id'] = event['event_id']
                event['source_row_ids'].append(index)
            if not text:
                item['classification'] = 'empty_or_scrubbed'
            elif not spans:
                item['classification'] = 'excluded_invalid_time'
            elif current is None:
                item['classification'] = 'prequestion'
            else:
                item['classification'] = 'answer_' + event['mapping_status']
                event['answer_row_ids'].append(index)
                event['answer_parts'].append({'row_id': index, 'text': text, 'spans': spans})
                event['answer_intervals'].extend(spans)
        else:
            item['classification'] = 'excluded_unknown_speaker'
    for event in events:
        event['answer_parts'].sort(key=lambda part: (part['spans'][0][0], part['row_id']))
        event['answer_text'] = ' '.join(part['text'] for part in event['answer_parts'])
        event['answer_intervals'] = union(event['answer_intervals'])
        if pid in TIMING_OFFSETS:
            event['preflight_original_times'] = {key: copy.deepcopy(event[key]) for key in
                                               ('answer_intervals', 'question_spans', 'answer_parts')}
            offset = TIMING_OFFSETS[pid]
            for key in ('answer_intervals', 'question_spans'):
                event[key] = [[a + offset, b + offset] for a, b in event[key]]
            for part in event['answer_parts']:
                part['spans'] = [[a + offset, b + offset] for a, b in part['spans']]
            if any(not 0 <= a < b <= duration for a, b in event['answer_intervals'] + event['question_spans']):
                raise ValueError(f'{event["event_id"]}: corrected event exceeds audio duration')
        if pid == 444 and event['event_id'] in EXCLUDED_444:
            if event['answer_row_ids'] != EXCLUDED_444[event['event_id']]:
                raise ValueError('Existing participant444 interruption exclusion no longer matches')
            event['preflight_original_answer'] = {key: copy.deepcopy(event[key]) for key in
                                                 ('answer_text', 'answer_parts', 'answer_intervals', 'answer_row_ids')}
            event['preflight_exclusion_reason'] = 'Existing v9 predeclared nonresponse exclusion'
            event.update(answer_text='', answer_parts=[], answer_intervals=[], answer_row_ids=[])
    return {'participant_id': pid, 'split': split, 'audio_duration': duration,
            'source_evidence': record['source_evidence'], 'transcript_sha256': record['source_evidence'].get('transcript_sha256'),
            'events': events, 'source_rows': source, 'audit': dict(Counter(r['classification'] for r in source)),
            'question_types': [q['type'] for q in questions], 'mapping_mode': 'M10',
            'preflight_offset_seconds': TIMING_OFFSETS.get(pid, 0)}, decisions


def apply_policy(output, policy_path):
    output = Path(output)
    manifest = json.loads((output / 'inventory_summary.json').read_text())
    for name, expected in manifest['input_file_hashes'].items():
        if digest(output / name) != expected:
            raise ValueError(f'Inventory source changed: {name}')
    mapping_path, questions_path = Path(manifest['mapping_path']), Path(manifest['questions_path'])
    if digest(mapping_path) != manifest['mapping_sha256'] or digest(questions_path) != manifest['questions_sha256']:
        raise ValueError('Frozen mapping/codebook changed after inventory')
    records = read_jsonl(output / 'source_records.jsonl')
    mapping = json.loads(mapping_path.read_text())['mapping']
    questions = json.loads(questions_path.read_text())
    policy = json.loads(Path(policy_path).read_text())
    known_questions = {normalize(row['value']) for r in records for row in r['rows'] if row['speaker'] == 'Ellie'}
    known_events = {f'{r["participant_id"]}:{i}' for r in records for i, row in enumerate(r['rows']) if row['speaker'] == 'Ellie'}
    validate_policy(policy, known_questions, known_events)
    applied, decisions, cleaned, excluded = [], [], [], []
    for record in records:
        result, audit = apply_record(record, mapping, questions, policy)
        applied.append(result)
        decisions.extend(audit)
        for row in result['source_rows']:
            if row['classification'].startswith('excluded_intro'):
                excluded.append({'participant_id': record['participant_id'], 'split': record['split'],
                                 'source_row_key': f"{record['participant_id']}:{row['row_id']}",
                                 **row, 'source_evidence': record['source_evidence']})
        cleaned.append({'participant_id': record['participant_id'], 'split': record['split'],
                        'source_evidence': record['source_evidence'],
                        'rows': [{'row_id': row['row_id'], **row['raw']} for row in result['source_rows']
                                 if not row['classification'].startswith('excluded_intro')]})
    write_jsonl(output / 'events_M10.jsonl', applied)
    write_jsonl(output / 'cleaned_transcripts.jsonl', cleaned)
    write_jsonl(output / 'excluded_intro_rows.jsonl', excluded)
    write_jsonl(output / 'all_mapping_decisions.jsonl', decisions)
    remaining = [e for r in applied for e in r['events'] if e['mapping_status'] == 'unknown']
    parents = [e for r in applied for e in r['events'] if e['parent_unknown']]
    write_jsonl(output / 'remaining_unknown_events.jsonl', remaining)
    write_jsonl(output / 'parent_fallback_events.jsonl', parents)
    summary = {'schema_version': 1, 'labels_accessed': False, 'policy_sha256': digest(policy_path),
               'policy_path': str(Path(policy_path).resolve()), 'code_sha256': digest(__file__),
               'records': len(applied), 'events': sum(len(r['events']) for r in applied),
               'decision_actions': dict(Counter(d['decision']['action'] for d in decisions)),
               'overrides': dict(Counter(d['decision']['action'] for d in decisions if d['decision_source'] != 'baseline')),
               'remaining_unknown_count': len(remaining), 'remaining_unknown_unique': len({e['normalized_question'] for e in remaining}),
               'parent_fallback_count': len(parents), 'parent_fallback_by_split': dict(Counter(e['split'] for e in parents)),
               'excluded_intro_by_speaker': dict(Counter(r['raw']['speaker'] for r in excluded)),
               'removed_rows': sum(len(r['rows']) - len(c['rows']) for r, c in zip(records, cleaned)),
               'classification_counts': dict(sum((Counter(r['audit']) for r in applied), Counter())),
               'output_hashes': {name: digest(output / name) for name in
                                 ('events_M10.jsonl', 'cleaned_transcripts.jsonl', 'excluded_intro_rows.jsonl', 'all_mapping_decisions.jsonl',
                                  'remaining_unknown_events.jsonl', 'parent_fallback_events.jsonl')}}
    write_json(output / 'application_summary.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('inventory', 'apply'))
    parser.add_argument('--zip-dir', type=Path, default=ROOT / 'Data/DAIC-WOZ')
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--mapping', type=Path, default=ROOT / 'Data/hique_input_study_v3/mapping.json')
    parser.add_argument('--questions', type=Path, default=ROOT / 'Data/hique_reproduction/questions.json')
    parser.add_argument('--policy', type=Path)
    args = parser.parse_args()
    if args.phase == 'apply' and args.policy is None:
        parser.error('--policy is required for apply')
    summary = inventory(args.zip_dir, args.output, args.mapping, args.questions) if args.phase == 'inventory' else apply_policy(args.output, args.policy)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
