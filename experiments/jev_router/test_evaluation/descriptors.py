"""Frozen CLS descriptors for the authorized test states, without fitting."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .common import OUTPUT, canonical, digest, private_output, read_json, write_json, write_once
from .serialization import frozen_legacy, read_rows, require_snapshot, save_npz_once
from ..development_study.descriptors import REPRESENTATION, load_states
from ..serialization_study.sidecar import load_tokenizer
from ..serialization_study.serialize import ANSWER_PREFIX, CONTENT_BUDGET, pool_blocks


def block_plan(rows, tokenizer, participant_ids):
    """Exactly the frozen canonical-JSON, content-length-weighted CLS recipe."""
    index = {int(pid): i for i, pid in enumerate(participant_ids)}
    sequences, plans = {}, []
    for row in rows:
        tokens = tokenizer(canonical(row['state']), add_special_tokens=False,
                           truncation=False, verbose=False)['input_ids']
        if not tokens or len(tokens) != row['state_content_tokens'] or len(tokens) > CONTENT_BUDGET:
            raise ValueError('Test descriptor state token coverage changed')
        blocks = [tokens[start:start + ANSWER_PREFIX] for start in range(0, len(tokens), ANSWER_PREFIX)]
        if [token for block in blocks for token in block] != tokens:
            raise ValueError('Descriptor block coverage differs')
        block_ids = [sequences.setdefault((tokenizer.bos_token_id, *block, tokenizer.eos_token_id),
                                         len(sequences)) for block in blocks]
        plans.append((index[row['participant_id']], row['slot'], block_ids, list(map(len, blocks))))
    return list(sequences), plans


def pool_plans(vectors, plans, participants):
    result = np.zeros((participants, 85, 768), dtype=np.float32)
    for index, slot, blocks, lengths in plans:
        result[index, slot] = pool_blocks(vectors[blocks], lengths)
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite pooled test descriptors')
    return result


def embed(output=OUTPUT, profile='E0', device='cuda', batch_size=8):
    output = private_output(output)
    if profile not in ('E0', 'EA', 'EV', 'EAV') or batch_size < 1:
        raise ValueError('Invalid test descriptor profile or batch size')
    old, _ = frozen_legacy()
    sidecar = read_json(output / 'sidecar_manifest.json')
    if digest(sidecar['eligible_path']) != sidecar['eligible_sha256']:
        raise ValueError('Test eligibility changed before descriptor extraction')
    with np.load(sidecar['eligible_path'], allow_pickle=False) as data:
        ids, splits, eligible = data['participant_ids'], data['split'], data['eligible']
    if len(ids) != 46 or set(map(str, splits)) != {'test'} or eligible.shape != (46, 85):
        raise ValueError('Test descriptor roster differs')
    rows, state_manifest = load_states(output, profile, ids, splits, eligible)
    states_metadata = read_json(state_manifest)
    if (states_metadata['eligibility_sha256'] != sidecar['eligible_sha256']
            or states_metadata['feature_sha256'] != sidecar['source_hashes']['features']):
        raise ValueError('Test descriptor state bindings differ')
    if profile == 'E0':
        originals = {(row['participant_id'], row['slot']): row for row in read_rows(sidecar['records_path'])}
        if digest(sidecar['records_path']) != sidecar['records_sha256']:
            raise ValueError('Legacy test serialization changed')
        for row in rows:
            if canonical(row['state']) != canonical(originals[(row['participant_id'], row['slot'])]['DESC']):
                raise ValueError('E0 must remain exact original DESC serialization')
    directory = private_output(output / 'descriptors')
    path, meta_path = directory / (profile + '.npz'), directory / (profile + '.json')
    binding = {'profile': profile, 'records_manifest_sha256': digest(state_manifest),
               'records_sha256': digest(output / 'states' / (profile + '.jsonl')),
               'representation': REPRESENTATION, 'frozen_model_files': old['model_files'],
               'eligible_sha256': sidecar['eligible_sha256'], 'test_used': True,
               'standardization': 'none; raw frozen CLS exactly as learned-gate training',
               'fitting': False, 'source_sha256': digest(__file__)}
    if meta_path.exists():
        prior = read_json(meta_path)
        if (prior.get('status') != 'complete' or any(prior.get(k) != v for k, v in binding.items())
                or digest(path) != prior['npz_sha256']):
            raise ValueError('Existing test descriptor binding differs')
        return prior
    import torch
    from transformers import RobertaModel

    tokenizer, _ = load_tokenizer(old['model_dir'], old['model_files'])
    ordered, plans = block_plan(rows, tokenizer, ids)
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
    result = pool_plans(vectors, plans, len(ids))
    if np.any(result[~eligible] != 0):
        raise ValueError('Ineligible test descriptors must remain zero')
    save_npz_once(path, descriptor=result, participant_ids=ids, split=splits, eligible=eligible)
    metadata = {'status': 'complete', **binding, 'npz_sha256': digest(path), 'shape': list(result.shape),
                'frozen': True, 'device': device, 'torch_version': torch.__version__,
                'unique_blocks': len(ordered), 'external_calls': 0}
    write_once(meta_path, metadata)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--profiles', default='E0')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--batch-size', type=int, default=8)
    args = parser.parse_args()
    require_snapshot()
    for profile in args.profiles.split(','):
        result = embed(args.output, profile, args.device, args.batch_size)
        print(canonical({'status': result['status'], 'profile': profile, 'shape': result['shape']}), flush=True)


if __name__ == '__main__':
    main()
