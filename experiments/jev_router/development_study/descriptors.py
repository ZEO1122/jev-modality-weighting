"""Frozen same-information text features for the v2 learned-gate controls."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil

import numpy as np

from .common import OUTPUT, V1_OUTPUT, canonical, digest, private_output, read_json, write_json
from experiments.jev_router.serialization_study.sidecar import load_tokenizer
from experiments.jev_router.serialization_study.serialize import pool_blocks

REPRESENTATION = 'frozen_CLS510_content_length_weighted_block_mean'


def load_states(output, profile, participant_ids, splits, eligible):
    directory = Path(output) / 'states'
    path = directory / (profile + '.jsonl')
    manifest_path = directory / (profile + '.manifest.json')
    manifest = read_json(manifest_path)
    if (manifest.get('status') != 'complete' or manifest.get('profile') != profile
            or manifest.get('records_sha256') != digest(path)):
        raise ValueError('State manifest differs before descriptor extraction')
    expected = {(int(participant_ids[i]), int(q)): str(splits[i])
                for i, q in np.argwhere(eligible)}
    seen, selected = set(), []
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            key = (row['participant_id'], row['slot'])
            if key in seen:
                raise ValueError('Duplicate state row')
            seen.add(key)
            if row['eligible']:
                if key not in expected or row['split'] != expected[key]:
                    raise ValueError('Descriptor state roster differs')
                if not 0 < row['state_content_tokens'] <= 4096:
                    raise ValueError('Descriptor state token budget differs')
                selected.append(row)
    if {(r['participant_id'], r['slot']) for r in selected} != set(expected):
        raise ValueError('Descriptor states do not cover every eligible QA')
    return selected, manifest_path


def embed(output=OUTPUT, profile='E0', device='cuda', batch_size=8):
    output = private_output(output)
    if profile not in ('E0', 'EA', 'EV', 'EAV', 'EAVC') or batch_size < 1:
        raise ValueError('Invalid descriptor profile or batch size')
    old = read_json(V1_OUTPUT / 'sidecar_manifest.json')
    if digest(old['records_path']) != old['records_sha256']:
        raise ValueError('Frozen original states changed')
    if digest(old['eligible_path']) != old['eligible_sha256']:
        raise ValueError('Frozen eligibility changed')
    with np.load(old['eligible_path'], allow_pickle=False) as saved:
        ids, splits, eligible = saved['participant_ids'], saved['split'], saved['eligible']
    rows, state_manifest = load_states(output, profile, ids, splits, eligible)
    directory = private_output(output / 'descriptors')
    path, meta_path = directory / (profile + '.npz'), directory / (profile + '.json')
    binding = {'profile': profile, 'records_manifest_sha256': digest(state_manifest),
               'records_sha256': digest(output / 'states' / (profile + '.jsonl')),
               'representation': REPRESENTATION, 'frozen_model_files': old['model_files'],
               'eligible_sha256': old['eligible_sha256']}
    if meta_path.exists():
        prior = read_json(meta_path)
        if (prior.get('status') != 'complete' or any(prior.get(k) != v for k, v in binding.items())
                or digest(path) != prior['npz_sha256']):
            raise ValueError('Existing descriptor binding differs')
        return prior
    if profile == 'E0':
        original = {(row['participant_id'], row['slot']): row for row in
                    (json.loads(line) for line in (V1_OUTPUT / 'records.jsonl').open()) if row['eligible']}
        for row in rows:
            reference = original[(row['participant_id'], row['slot'])]
            if canonical(row['state']) != canonical(reference['DESC']):
                raise ValueError('E0 is not the exact original descriptor state')
        previous_meta = read_json(V1_OUTPUT / 'descriptor_DESC.json')
        previous = V1_OUTPUT / 'descriptor_DESC.npz'
        if (previous_meta['status'] != 'complete' or previous_meta['binding']['model_files'] != old['model_files']
                or previous_meta['binding']['records_sha256'] != old['records_sha256']
                or digest(previous) != previous_meta['npz_sha256']):
            raise ValueError('Original descriptor evidence changed')
        shutil.copyfile(previous, path)
        os.chmod(path, 0o600)
        metadata = {'status': 'complete', **binding, 'npz_sha256': digest(path),
                    'shape': previous_meta['shape'], 'frozen': True, 'device': previous_meta['device'],
                    'reuse': 'byte-identical frozen v1 descriptors for identical E0 states',
                    'source_descriptor_sha256': previous_meta['npz_sha256'], 'external_calls': 0}
        write_json(meta_path, metadata)
        return metadata
    import torch
    from transformers import RobertaModel

    tokenizer, _ = load_tokenizer(old['model_dir'], old['model_files'])
    index = {int(pid): i for i, pid in enumerate(ids)}
    sequences, plans = {}, []
    for row in rows:
        tokens = tokenizer(canonical(row['state']), add_special_tokens=False,
                           truncation=False, verbose=False)['input_ids']
        if len(tokens) != row['state_content_tokens'] or len(tokens) > 4096:
            raise ValueError('State token coverage changed')
        blocks = [tokens[start:start + 510] for start in range(0, len(tokens), 510)]
        block_ids = [sequences.setdefault((tokenizer.bos_token_id, *block, tokenizer.eos_token_id),
                                         len(sequences)) for block in blocks]
        plans.append((index[row['participant_id']], row['slot'], block_ids, list(map(len, blocks))))
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('Committed CUDA extraction requested but unavailable')
    torch.set_num_threads(4)
    options = {}
    model_dir = Path(old['model_dir'])
    if not hasattr(torch, 'frombuffer'):
        from safetensors.numpy import load_file
        options['state_dict'] = {name: torch.from_numpy(value) for name, value in
                                 load_file(str(model_dir / 'model.safetensors')).items()}
    model = RobertaModel.from_pretrained(str(model_dir), local_files_only=True,
                                         add_pooling_layer=False, **options).to(device).eval()
    options.clear()
    ordered = list(sequences)
    vectors = np.zeros((len(ordered), 768), dtype=np.float32)
    sorted_ids = sorted(range(len(ordered)), key=lambda i: (len(ordered[i]), i))
    batches = [sorted_ids[start:start + batch_size] for start in range(0, len(sorted_ids), batch_size)]
    with torch.no_grad():
        for number, batch in enumerate(batches):
            inputs = tokenizer.pad([{'input_ids': list(ordered[k]), 'attention_mask': [1] * len(ordered[k])}
                                    for k in batch], padding=True, return_tensors='pt').to(device)
            values = model(**inputs).last_hidden_state[:, 0].detach().cpu().numpy()
            if values.shape != (len(batch), 768) or not np.isfinite(values).all():
                raise ValueError('Invalid frozen descriptor values')
            vectors[batch] = values
            if number % 100 == 0 or number + 1 == len(batches):
                progress = {'profile': profile, 'completed_batches': number + 1,
                            'total_batches': len(batches), 'device': device}
                write_json(directory / (profile + '.progress.json'), progress)
                print(json.dumps(progress), flush=True)
    result = np.zeros((len(ids), 85, 768), dtype=np.float32)
    for i, slot, blocks, lengths in plans:
        result[i, slot] = pool_blocks(vectors[blocks], lengths)
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite pooled descriptors')
    np.savez_compressed(path, descriptor=result, participant_ids=ids, split=splits, eligible=eligible)
    os.chmod(path, 0o600)
    metadata = {'status': 'complete', **binding, 'npz_sha256': digest(path), 'shape': list(result.shape),
                'frozen': True, 'device': device, 'torch_version': torch.__version__,
                'unique_blocks': len(ordered), 'external_calls': 0}
    write_json(meta_path, metadata)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--profiles', default='E0')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    args = parser.parse_args()
    for profile in args.profiles.split(','):
        result = embed(args.output, profile, args.device)
        print(json.dumps({'status': result['status'], 'profile': profile, 'shape': result['shape']}), flush=True)


if __name__ == '__main__':
    main()
