"""Prepare private V10 LAST serialization sidecars without API calls or fitting.

Run with the existing feature Python environment; never edits frozen artifacts.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re

import numpy as np

from .serialize import (ANSWER_PREFIX, AUDIO_FIELDS, CONTENT_BUDGET, VERSION,
                        canonical, common_eligibility, digest, finite,
                        fit_references, named_audio, payload_hash, pool_blocks,
                        render_states)

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_BASELINE = ROOT / "experiments/hique/paper_baseline_2026-10-10.json"
DEFAULT_MODEL = ROOT / ".tmp/hique_weights/roberta-base"
DEFAULT_OUTPUT = ROOT / "Data/runs/hique_jev_serialization_v1"


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    os.chmod(temp, 0o600)
    temp.replace(path)


def private_output(output):
    output = Path(output).resolve()
    allowed = (ROOT / "Data/runs").resolve()
    if allowed not in output.parents:
        raise ValueError("Patient sidecars must remain in private Data/runs")
    output.mkdir(parents=True, exist_ok=True)
    os.chmod(output, 0o700)
    return output


def baseline_sources(baseline_json):
    baseline = read_json(baseline_json)
    if baseline["baseline"] != "V10 LAST":
        raise ValueError("Expected the explicitly frozen V10 LAST baseline")
    for path, expected in baseline["frozen_baseline_artifact_sha256"].items():
        if digest(ROOT / path) != expected:
            raise ValueError("Frozen baseline artifact changed: " + path)
    base = ROOT / baseline["baseline_output"]
    config = read_json(base / "frozen_config.json")
    for path, expected in config["source_hashes"].items():
        if digest(path) != expected:
            raise ValueError("Frozen V10 source changed: " + path)
    event_paths = [Path(path) for path in config["source_hashes"] if Path(path).name == "events_M10.jsonl"]
    if len(event_paths) != 1:
        raise ValueError("Exactly one frozen M10 event source is required")
    return baseline, base, config, event_paths[0]


def load_tokenizer(model_dir, model_files):
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer

    for name, expected in model_files.items():
        if digest(Path(model_dir) / name) != expected:
            raise ValueError("Frozen RoBERTa file changed: " + name)
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, use_fast=True)
    serialized = Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))
    probe = "Hello world, this is a simple test."
    if tokenizer(probe)["input_ids"] != [0, 31414, 232, 6, 42, 16, 10, 2007, 1296, 4, 2]:
        raise ValueError("Frozen RoBERTa BPE parity failed")
    if tokenizer(probe, add_special_tokens=False)["input_ids"] != serialized.encode(probe, add_special_tokens=False).ids:
        raise ValueError("Tokenizer disagrees with frozen serialized tokenizer")
    return tokenizer, serialized


def load_allowed_events(path, participant_ids):
    """Skip noncohort lines using leading metadata; never parse their QA content."""
    allowed, result = set(map(int, participant_ids)), {}
    with Path(path).open() as stream:
        for line in stream:
            match = re.search(r'"participant_id"\s*:\s*(\d+)', line[:256])
            if not match:
                raise ValueError("Expected leading participant metadata in frozen JSONL")
            pid = int(match.group(1))
            if pid not in allowed:
                continue
            if pid in result:
                raise ValueError("Duplicate event participant")
            result[pid] = json.loads(line)
    if set(result) != allowed:
        raise ValueError("Missing cohort events")
    return result


def span_key(spans):
    values = np.asarray(spans, dtype=float).reshape(-1, 2)
    if (not len(values) or not np.isfinite(values).all() or np.any(values[:, 0] < 0)
            or np.any(values[:, 1] <= values[:, 0]) or np.any(values[1:, 0] < values[:-1, 1])):
        raise ValueError("Spans must be positive, ordered and disjoint")
    return payload_hash(values.tolist())


def validate_slot(slot, event):
    if (slot["anchor_event_id"] != event["event_id"] or slot["slot"] != event["slot"]
            or slot["event_ids"] != [event["event_id"]]):
        raise ValueError("LAST anchor/slot/occurrence mismatch")
    parts = sorted(event["answer_parts"], key=lambda part: (part["spans"][0][0], part["row_id"]))
    if slot["text"] != " ".join(part["text"] for part in parts):
        raise ValueError("Selected text differs from anchor event")
    if slot["answer_row_ids"] != [part["row_id"] for part in parts]:
        raise ValueError("Selected answer rows differ from anchor event")
    if span_key(slot["audio_spans"]) != span_key(event["answer_intervals"]):
        raise ValueError("Selected spans differ from anchor event")
    if slot["audio_spans"] != slot["visual_spans"]:
        raise ValueError("S0 requires matched audio and visual response intervals")


def prepare(output=DEFAULT_OUTPUT, baseline_json=DEFAULT_BASELINE, model_dir=DEFAULT_MODEL):
    output = private_output(output)
    baseline, base, config, events_path = baseline_sources(baseline_json)
    source_hashes = {"baseline": digest(baseline_json), "features": digest(base / "features/LAST.npz"),
                     "segments": digest(base / "segments_LAST.jsonl"), "events": digest(events_path),
                     "serialize_source": digest(Path(__file__).with_name("serialize.py")), "sidecar_source": digest(__file__)}
    manifest_path = output / "sidecar_manifest.json"
    if manifest_path.exists():
        old = read_json(manifest_path)
        if old["source_hashes"] != source_hashes:
            raise ValueError("Existing sidecar is bound to different code/source; use a new output version")
        for key in ("records", "eligible", "reference"):
            if digest(old[key + "_path"]) != old[key + "_sha256"]:
                raise ValueError("Existing sidecar output changed")
        return old
    with np.load(base / "features/LAST.npz", allow_pickle=False) as data:
        arrays = {name: data[name] for name in data.files}
    ids, splits = arrays["participant_ids"], arrays["split"]
    if Counter(map(str, splits)) != {"train": 107, "dev": 32} or len(set(map(int, ids))) != 139:
        raise ValueError("Frozen cohort shape mismatch")
    segments = [json.loads(line) for line in (base / "segments_LAST.jsonl").read_text().splitlines()]
    if [row["participant_id"] for row in segments] != ids.tolist():
        raise ValueError("Segment/feature order differs")
    events = load_allowed_events(events_path, ids)
    text_metadata = read_json(base / "features/text_cache.json")
    tokenizer, serialized = load_tokenizer(model_dir, text_metadata["identity"]["model_files"])
    raw, av_hashes, unknown_features = [], {}, set()
    expected_names = None
    for index, row in enumerate(segments):
        pid, split = int(ids[index]), str(splits[index])
        if row["split"] != split or events[pid]["split"] != split:
            raise ValueError("Split mismatch in source join")
        lookup = {event["event_id"]: event for event in events[pid]["events"]}
        if len(lookup) != len(events[pid]["events"]):
            raise ValueError("Duplicate event IDs")
        meta_path = base / "features/av_cache" / (str(pid) + ".json")
        av_path = meta_path.with_suffix(".npz")
        metadata = read_json(meta_path)
        if metadata["npz_sha256"] != digest(av_path):
            raise ValueError("Frozen A/V cache integrity failed")
        names = metadata["feature_names"]
        if expected_names is None:
            expected_names = names
        if names != expected_names:
            raise ValueError("A/V feature name order changes between participants")
        unknown_features.update(source for source, _ in AUDIO_FIELDS.values() if source not in names)
        av_hashes[str(pid)] = {"npz": metadata["npz_sha256"], "metadata": digest(meta_path)}
        with np.load(av_path, allow_pickle=False) as data:
            cached = {name: data[name] for name in data.files}
        ai = {str(key): n for n, key in enumerate(cached["audio_keys"])}
        vi = {str(key): n for n, key in enumerate(cached["visual_keys"])}
        seen = set()
        for selected in row["slots"]:
            slot = int(selected["slot"])
            if slot in seen or not 0 <= slot < 85:
                raise ValueError("Repeated/invalid LAST slot")
            seen.add(slot)
            event = lookup[selected["anchor_event_id"]]
            validate_slot(selected, event)
            ak, vk = span_key(selected["audio_spans"]), span_key(selected["visual_spans"])
            ia, iv = ai[ak], vi[vk]
            if (metadata["identity"]["plan"]["audio"][ak] != selected["audio_spans"]
                    or metadata["identity"]["plan"]["visual"][vk] != selected["visual_spans"]):
                raise ValueError("Cache span provenance mismatch")
            np.testing.assert_array_equal(cached["A"][ia], arrays["A"][index, slot])
            np.testing.assert_array_equal(cached["V"][iv], arrays["V"][index, slot])
            available = {modality: bool(arrays["mask_" + modality][index, slot]) for modality in "AVT"}
            if available["A"] != bool(cached["mask_A"][ia]) or available["V"] != bool(cached["mask_V"][iv]):
                raise ValueError("Cache/feature availability mismatch")
            content = tokenizer(selected["text"], add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
            if content != serialized.encode(selected["text"], add_special_tokens=False).ids:
                raise ValueError("Selected answer tokenizer parity failed")
            text_plan = text_metadata["text_plan"][selected["text"]]
            if text_plan["retained"] != min(len(content), ANSWER_PREFIX) or text_plan["tokens"] != len(content):
                raise ValueError("Frozen text prefix coverage differs")
            prefix = tokenizer.decode(content[:ANSWER_PREFIX], clean_up_tokenization_spaces=False,
                                      skip_special_tokens=False)
            measurements = named_audio(arrays["A"][index, slot], names, available["A"])
            measurements["landmark_dispersion"] = finite(np.mean(arrays["V"][index, slot, 136:], dtype=np.float64)) if available["V"] else None
            parent = lookup.get(selected.get("root_primary_event_id"))
            root_topic = parent.get("canonical_question_id") if parent is not None else None
            raw.append({"participant_id": pid, "split": split, "slot": slot,
                        "anchor_event_id": selected["anchor_event_id"], "available": available,
                        "question_present": bool(arrays["question_presence"][index, slot] and event["raw_question"].strip()),
                        "question": {"text": event["raw_question"], "type": event["type"],
                                     "root_topic": root_topic if root_topic is not None else "unknown"},
                        "answer_prefix": prefix, "measurements": measurements,
                        "audio_coverage": finite(cached["audio_coverage"][ia]),
                        "visual_coverage": finite(cached["visual_coverage"][iv]),
                        "visual_sample_count": int(cached["visual_sample_count"][iv]),
                        "span_duration": float(sum(stop - start for start, stop in selected["audio_spans"])),
                        "provenance": {"audio_span_sha256": ak, "visual_span_sha256": vk,
                                       "answer_text_sha256": payload_hash(selected["text"]),
                                       "answer_token_prefix_sha256": payload_hash(content[:ANSWER_PREFIX]),
                                       "answer_content_tokens": len(content), "answer_retained_tokens": min(len(content), ANSWER_PREFIX),
                                       "feature_sha256": source_hashes["features"], "event_source_sha256": source_hashes["events"]}})
        if seen != set(np.flatnonzero(arrays["question_presence"][index]).tolist()):
            raise ValueError("Selected slots disagree with frozen presence mask")
    references = fit_references(raw)
    reference_path = output / "reference_bins.json"
    write_json(reference_path, references)
    eligible = np.zeros((len(ids), 85), dtype=bool)
    present = np.asarray(arrays["question_presence"], dtype=bool)
    tokens = np.zeros((len(ids), 85, 2), dtype=np.int32)
    id_index = {int(pid): index for index, pid in enumerate(ids)}
    records_path = output / "records.jsonl"
    reasons, eligible_counts = Counter(), Counter()
    with records_path.open("w") as stream:
        os.chmod(records_path, 0o600)
        for record in raw:
            num, desc = render_states(record, references)
            counts = [len(tokenizer(canonical(state), add_special_tokens=False, truncation=False, verbose=False)["input_ids"])
                      for state in (num, desc)]
            accepted, why = common_eligibility(record["available"], record["question_present"], *counts)
            i, slot = id_index[record["participant_id"]], record["slot"]
            eligible[i, slot], tokens[i, slot] = accepted, counts
            reasons.update(why)
            eligible_counts[record["split"]] += int(accepted)
            result = {key: record[key] for key in ("participant_id", "split", "slot", "anchor_event_id", "provenance")}
            result.update(eligible=accepted, eligibility_reasons=why, NUM=num, DESC=desc,
                          state_content_tokens={"NUM": counts[0], "DESC": counts[1]})
            stream.write(canonical(result) + "\n")
    eligible_path = output / "eligibility.npz"
    np.savez_compressed(eligible_path, participant_ids=ids, split=splits, eligible=eligible,
                        question_presence=present, state_content_tokens=tokens)
    os.chmod(eligible_path, 0o600)
    manifest = {"status": "complete", "serializer_version": VERSION, "source_hashes": source_hashes,
                "records_path": str(records_path), "eligible_path": str(eligible_path),
                "reference_path": str(reference_path), "records_sha256": digest(records_path),
                "eligible_sha256": digest(eligible_path), "reference_sha256": digest(reference_path),
                "av_cache_hashes": av_hashes, "audio_feature_names": expected_names,
                "unknown_audio_features": sorted(unknown_features), "model_files": text_metadata["identity"]["model_files"],
                "model_dir": str(Path(model_dir).resolve()), "participants": dict(Counter(map(str, splits))),
                "selected_records": len(raw), "eligible_records": int(eligible.sum()),
                "eligible_by_split": dict(eligible_counts), "ineligible_reasons": dict(reasons),
                "maximum_state_tokens": {"NUM": int(tokens[..., 0].max()), "DESC": int(tokens[..., 1].max())},
                "state_budget": CONTENT_BUDGET, "modality_order": ["A", "V", "T"],
                "no_test_examples_loaded": True, "no_labels_used": True, "external_calls": 0}
    write_json(manifest_path, manifest)
    return manifest


def embed_descriptors(output=DEFAULT_OUTPUT, device="auto", batch_size=8):
    """Frozen RoBERTa CLS per 510-token block; length-weighted mean, no tuning."""
    import torch
    from transformers import RobertaModel

    output = private_output(output)
    manifest = read_json(output / "sidecar_manifest.json")
    for key in ("records", "eligible", "reference"):
        if digest(manifest[key + "_path"]) != manifest[key + "_sha256"]:
            raise ValueError("Sidecar integrity failed before embedding")
    target, meta_path = output / "descriptor_DESC.npz", output / "descriptor_DESC.json"
    binding = {"records_sha256": manifest["records_sha256"], "eligible_sha256": manifest["eligible_sha256"],
               "model_files": manifest["model_files"], "representation": "frozen_CLS510_content_length_weighted_block_mean",
               "serialize_sha256": digest(Path(__file__).with_name("serialize.py"))}
    if meta_path.exists():
        saved = read_json(meta_path)
        if saved["binding"] != binding or digest(target) != saved["npz_sha256"]:
            raise ValueError("Existing descriptor cache mismatch")
        return saved
    tokenizer, _ = load_tokenizer(manifest["model_dir"], manifest["model_files"])
    with np.load(manifest["eligible_path"], allow_pickle=False) as data:
        ids, splits, eligible = data["participant_ids"], data["split"], data["eligible"]
    index = {int(pid): i for i, pid in enumerate(ids)}
    plans, sequences = [], {}
    with Path(manifest["records_path"]).open() as stream:
        for line in stream:
            record = json.loads(line)
            if not record["eligible"]:
                continue
            content = tokenizer(canonical(record["DESC"]), add_special_tokens=False,
                                truncation=False, verbose=False)["input_ids"]
            if len(content) != record["state_content_tokens"]["DESC"] or len(content) > CONTENT_BUDGET:
                raise ValueError("Descriptor token coverage changed")
            blocks = [content[start:start + ANSWER_PREFIX] for start in range(0, len(content), ANSWER_PREFIX)]
            if [token for block in blocks for token in block] != content:
                raise ValueError("Descriptor block coverage error")
            block_ids = []
            for block in blocks:
                sequence = (tokenizer.bos_token_id, *block, tokenizer.eos_token_id)
                block_ids.append(sequences.setdefault(sequence, len(sequences)))
            plans.append((index[record["participant_id"]], record["slot"], block_ids, list(map(len, blocks))))
    device = "cuda" if device == "auto" and torch.cuda.is_available() else "cpu" if device == "auto" else device
    torch.set_num_threads(4)
    options = {}
    model_dir = Path(manifest["model_dir"])
    if not hasattr(torch, "frombuffer") and (model_dir / "model.safetensors").is_file():
        from safetensors.numpy import load_file
        options["state_dict"] = {name: torch.from_numpy(value) for name, value in load_file(str(model_dir / "model.safetensors")).items()}
    model = RobertaModel.from_pretrained(str(model_dir), local_files_only=True, add_pooling_layer=False, **options).to(device).eval()
    options.clear()
    ordered = list(sequences)
    vectors = np.zeros((len(ordered), 768), dtype=np.float32)
    sorted_indices = sorted(range(len(ordered)), key=lambda i: (len(ordered[i]), i))
    batches = [sorted_indices[start:start + batch_size] for start in range(0, len(ordered), batch_size)]
    with (torch.inference_mode() if hasattr(torch, "inference_mode") else torch.no_grad()):
        for number, batch in enumerate(batches):
            inputs = tokenizer.pad([{"input_ids": list(ordered[k]), "attention_mask": [1] * len(ordered[k])}
                                    for k in batch], padding=True, return_tensors="pt").to(device)
            value = model(**inputs).last_hidden_state[:, 0].detach().cpu().numpy()
            if value.shape != (len(batch), 768) or not np.isfinite(value).all():
                raise ValueError("Nonfinite/invalid frozen descriptor embedding")
            vectors[batch] = value
            if number % 25 == 0 or number + 1 == len(batches):
                write_json(output / "embedding_progress.json", {"completed_batches": number + 1,
                           "total_batches": len(batches), "device": device})
                print(f"Descriptor embedding batches {number + 1}/{len(batches)} ({device})", flush=True)
    result = np.zeros((len(ids), 85, 768), dtype=np.float32)
    for i, slot, block_ids, lengths in plans:
        result[i, slot] = pool_blocks(vectors[block_ids], lengths)
    if len(plans) != int(eligible.sum()) or not np.isfinite(result).all():
        raise ValueError("Descriptor participant/slot coverage mismatch")
    np.savez_compressed(target, descriptor=result, participant_ids=ids, split=splits, eligible=eligible)
    os.chmod(target, 0o600)
    metadata = {"status": "complete", "binding": binding, "npz_path": str(target), "npz_sha256": digest(target),
                "shape": list(result.shape), "unique_blocks": len(ordered), "eligible_slots": len(plans),
                "device": device, "torch_version": torch.__version__, "frozen": True, "external_calls": 0}
    write_json(meta_path, metadata)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "embed"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    result = prepare(args.output, model_dir=args.model_dir) if args.action == "prepare" else embed_descriptors(
        args.output, device=args.device, batch_size=args.batch_size)
    public_keys = ("status", "participants", "selected_records", "eligible_records", "eligible_by_split",
                   "ineligible_reasons", "maximum_state_tokens", "shape", "unique_blocks", "device")
    print(json.dumps({key: result[key] for key in public_keys if key in result}, indent=2))


if __name__ == "__main__":
    main()
