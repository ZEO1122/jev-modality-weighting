"""Frozen-cohort temporal evidence and flat E0/EA/EV/EAV provider states.

Real extraction is launched by the root agent in an immutable ORX snapshot.
This module has no provider client, label reader, predictor, or fitting loop.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import copy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import zipfile

import numpy as np

from .common import ROOT, OUTPUT, V1_OUTPUT, HERE, canonical, digest, read_json, write_json, private_output
from .inventory import AU_INTENSITY, AU_PRESENCE
from ..serialization_study.serialize import AUDIO_FIELDS

VERSION = "v2_temporal_evidence_1"
RENDER_VERSION = "v2_flat_compact_events_2"
EVIDENCE_SOURCE_KEY = "experiments/jev_router/development_study/evidence.py"
PORTABLE_SOURCE_KEYS = (
    EVIDENCE_SOURCE_KEY,
    "experiments/jev_router/development_study/protocol.json",
    "experiments/predictor/baseline_manifest.json",
)
# Private manifests written before the repository layout was renamed record
# these source paths; they resolve to the same portable keys.
PREVIOUS_SOURCE_KEYS = {
    "experiments/jev_router/development_v2/evidence.py": EVIDENCE_SOURCE_KEY,
    "experiments/jev_router/development_v2/protocol.json": PORTABLE_SOURCE_KEYS[1],
    "experiments/hique/paper_baseline_2026-10-10.json": PORTABLE_SOURCE_KEYS[2],
}
# The completed first ORX extraction used these exact bytes. Compatibility is
# restricted to source-key relocation/rendering; numerical AST must also match.
LEGACY_EVIDENCE_SHA256 = "bc4a7018eb525c4e99d350fa51916c0c17128481cf76252986fd877d2a1abc19"
PROFILES = ("E0", "EA", "EV", "EAV")
POSE_FIELDS = ("Rx", "Ry", "Rz")
AU_NAMES = {"01": "inner brow raiser", "02": "outer brow raiser", "04": "brow lowerer",
            "05": "upper lid raiser", "06": "cheek raiser", "09": "nose wrinkler",
            "10": "upper lip raiser", "12": "lip corner puller", "14": "dimpler",
            "15": "lip corner depressor", "17": "chin raiser", "20": "lip stretcher",
            "23": "lip tightener", "25": "lips part", "26": "jaw drop",
            "28": "lip suck", "45": "blink"}


def payload_hash(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def portable_source_key(path):
    value = str(path)
    for relative in PORTABLE_SOURCE_KEYS:
        if value == relative or value.endswith("/" + relative):
            return relative
    for previous, relative in PREVIOUS_SOURCE_KEYS.items():
        if value == previous or value.endswith("/" + previous):
            return relative
    return str(Path(value).resolve())


def portable_sources(bindings):
    result = {}
    for path, expected in bindings.items():
        key = portable_source_key(path)
        if key in result and result[key] != expected:
            raise ValueError("Source bindings collide after repository relocation")
        result[key] = expected
    return result


def verify_source_bindings(bindings):
    for path, expected in bindings.items():
        source = Path(path) if Path(path).is_absolute() else ROOT / path
        if digest(source) != expected:
            raise ValueError("Original extraction source binding changed")


def numerical_signature(source):
    functions = {"finite", "quantile", "checked_spans", "select_windows", "temporal_bins",
                 "stream_geometry", "supported_weights", "continuous_active_duration",
                 "angular_velocities", "visual_summary", "fit_window_reference", "category",
                 "_extract_participant"}
    constants = {"VERSION", "POSE_FIELDS", "AU_NAMES"}
    selected = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef) and node.name in functions:
            selected[node.name] = ast.dump(node, include_attributes=False)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in constants:
                    selected[target.id] = ast.dump(node, include_attributes=False)
    if set(selected) != functions | constants:
        raise ValueError("Numerical source declarations differ")
    return payload_hash(sorted(selected.items()))


def compatible_extraction_identity(prior, current):
    """Validate legacy sources before narrowly allowing the known metadata fix.

    Completed manifests only: legacy participant-only partial caches contain no
    recoverable source identity and are deliberately not guessed or migrated.
    """
    verify_source_bindings(prior["source_hashes"])
    verify_source_bindings(current["source_hashes"])
    old, new = copy.deepcopy(prior), copy.deepcopy(current)
    old["source_hashes"] = portable_sources(old["source_hashes"])
    new["source_hashes"] = portable_sources(new["source_hashes"])
    if old == new:
        return True
    if old["source_hashes"].get(EVIDENCE_SOURCE_KEY) != LEGACY_EVIDENCE_SHA256:
        return False
    original_path = next(path for path in prior["source_hashes"] if portable_source_key(path) == EVIDENCE_SOURCE_KEY)
    original_path = Path(original_path) if Path(original_path).is_absolute() else ROOT / original_path
    current_path = ROOT / EVIDENCE_SOURCE_KEY
    if numerical_signature(original_path.read_text()) != numerical_signature(current_path.read_text()):
        return False
    old["source_hashes"][EVIDENCE_SOURCE_KEY] = new["source_hashes"][EVIDENCE_SOURCE_KEY]
    return old == new


def extractor_identity(source_hashes, spec):
    sources = portable_sources(source_hashes)
    sources[EVIDENCE_SOURCE_KEY] = digest(__file__)
    return {"version": VERSION, "spec": spec, "source_hashes": sources, "python": platform.python_version()}


def finite(value):
    value = float(value)
    return value if math.isfinite(value) else None


def quantile(values, probabilities):
    try:
        return np.quantile(values, probabilities, method="linear")
    except TypeError:
        return np.quantile(values, probabilities, interpolation="linear")


def checked_spans(spans):
    result = np.asarray(spans, dtype=float).reshape(-1, 2)
    if (not len(result) or not np.isfinite(result).all() or np.any(result[:, 0] < 0)
            or np.any(result[:, 1] <= result[:, 0]) or np.any(result[1:, 0] < result[:-1, 1])):
        raise ValueError("Selected source spans must be finite, disjoint and ordered")
    return result


def select_windows(spans, seconds=2., minimum=.5):
    if seconds <= 0 or minimum <= 0 or minimum > seconds:
        raise ValueError("Window length/minimum must be positive and ordered")
    candidates = []
    for source_index, (start, stop) in enumerate(checked_spans(spans)):
        number = 0
        while start + number * seconds < stop:
            left = float(start + number * seconds)
            right = float(min(stop, left + seconds))
            if right - left + 1e-10 >= minimum:
                candidates.append({"source_span_index": source_index, "start": left, "end": right})
            number += 1
    if not candidates:
        return []
    return [candidates[index] for index in sorted({0, (len(candidates) - 1) // 2, len(candidates) - 1})]


def temporal_bins(spans):
    spans = checked_spans(spans)
    lengths = spans[:, 1] - spans[:, 0]
    starts = np.r_[0., np.cumsum(lengths)[:-1]]
    total = float(lengths.sum())
    bins = []
    for number in range(3):
        low, high = total * number / 3., total * (number + 1) / 3.
        pieces = []
        for index, ((start, _), length, offset) in enumerate(zip(spans, lengths, starts)):
            left, right = max(low, offset), min(high, offset + length)
            if right > left + 1e-12:
                pieces.append({"source_span_index": index, "start": float(start + left - offset),
                               "end": float(start + right - offset)})
        bins.append({"bin": number, "duration": high - low, "intersections": pieces})
    return bins


def stream_geometry(times):
    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Visual timestamps must be finite and strictly increasing")
    step = float(np.median(np.diff(times))) if len(times) > 1 else 0.
    ends = np.minimum(times + step, np.r_[times[1:], times[-1] + step]) if len(times) else times.copy()
    return times, ends, step


def supported_weights(times, ends, intersections):
    weights = np.zeros(len(times), dtype=float)
    inside = np.zeros(len(times), dtype=bool)
    for part in intersections:
        start, stop = part["start"], part["end"]
        weights += np.maximum(0., np.minimum(ends, stop) - np.maximum(times, start))
        inside |= (times >= start) & (times < stop)
    return weights, inside


def continuous_active_duration(times, ends, values, valid, intersections, step):
    """Longest >=3-frame active run; no failed-frame, source-span or gap bridge."""
    longest = 0.
    for part in intersections:
        selected = np.flatnonzero((times >= part["start"]) & (times < part["end"]))
        run, duration, previous = 0, 0., None
        for index in selected:
            adjacent = previous is not None and index == previous + 1 and times[index] - times[previous] <= 1.5 * step + 1e-12
            if not valid[index] or values[index] != 1:
                run, duration, previous = 0, 0., None
                continue
            if not adjacent:
                run, duration = 0, 0.
            run += 1
            duration += max(0., min(float(ends[index]), part["end"]) - max(float(times[index]), part["start"]))
            if run >= 3:
                longest = max(longest, duration)
            previous = index
    return longest


def angular_velocities(times, values, valid, intersections, step):
    results = []
    for part in intersections:
        selected = np.flatnonzero((times >= part["start"]) & (times < part["end"]) & valid)
        for previous, index in zip(selected[:-1], selected[1:]):
            dt = float(times[index] - times[previous])
            if index != previous + 1 or dt <= 0 or dt > 1.5 * step + 1e-12:
                continue
            delta = float(values[index] - values[previous])
            results.append(abs(math.atan2(math.sin(delta), math.cos(delta)) / dt))
    return results


def visual_summary(table, spans, kind):
    fields = (*AU_PRESENCE, *AU_INTENSITY) if kind == "au" else POSE_FIELDS
    times, ends, step = stream_geometry(table["timestamp"])
    success = np.asarray(table["success"]) == 1
    confidence = np.asarray(table["confidence"], dtype=float)
    summaries = []
    for local_bin in temporal_bins(spans):
        weights, inside = supported_weights(times, ends, local_bin["intersections"])
        output = {**local_bin, "fields": {}}
        for field in fields:
            values = np.asarray(table[field], dtype=float)
            valid = success & np.isfinite(values)
            if field.endswith("_c"):
                valid &= np.isin(values, [0., 1.])
            if field.endswith("_r"):
                valid &= (values >= 0) & (values <= 5)
            points = inside & valid
            n = int(points.sum())
            total_weight = float(weights[valid].sum())
            quality = valid & (weights > 0) & np.isfinite(confidence)
            conf = finite(np.average(confidence[quality], weights=weights[quality])) if quality.any() else None
            row = {"valid_frames": n, "coverage": min(1., total_weight / local_bin["duration"]),
                   "tracking_confidence": conf, "status": "observed" if n >= 3 and total_weight > 0 else "insufficient_samples"}
            enough = row["status"] == "observed"
            if field.endswith("_c"):
                row["presence_fraction"] = float(weights[valid & (values == 1)].sum() / total_weight) if enough else None
                row["longest_active_seconds"] = continuous_active_duration(
                    times, ends, values, valid, local_bin["intersections"], step) if enough else None
            elif field.endswith("_r"):
                row["time_weighted_mean"] = float(np.dot(values[valid], weights[valid]) / total_weight) if enough else None
            else:
                row["median"] = finite(np.median(values[points])) if enough else None
                row["interquartile_range"] = float(np.diff(quantile(values[points], [.25, .75]))[0]) if enough else None
                speeds = angular_velocities(times, values, valid, local_bin["intersections"], step)
                row["valid_adjacent_differences"] = len(speeds)
                row["median_absolute_angular_velocity"] = finite(np.median(speeds)) if enough and len(speeds) >= 3 else None
            output["fields"][field] = row
        summaries.append(output)
    return summaries


def fit_window_reference(audio_rows, minimum=20):
    values = {name: [] for name in AUDIO_FIELDS}
    keys = set()
    for row in audio_rows:
        if row["split"] not in ("train", "dev"):
            raise ValueError("Only the frozen train/dev cohort is permitted")
        key = (row["participant_id"], row["slot"])
        if key in keys:
            raise ValueError("Duplicate or augmented QA in window references")
        keys.add(key)
        if row["split"] != "train":
            continue
        for window in row["windows"]:
            for name in AUDIO_FIELDS:
                value = window["values"][name]
                if value is not None and math.isfinite(value):
                    values[name].append(float(value))
    fields = {}
    for name, samples in values.items():
        q25 = q75 = None
        status = "insufficient_reference"
        if len(samples) >= minimum:
            q25, q75 = map(float, quantile(samples, [.25, .75]))
            status = "constant_reference" if q25 == q75 else "resolved"
        fields[name] = {"fit_split": "train", "fit_population": "unaugmented_selected_contiguous_audio_windows",
                        "quantile_method": "linear", "minimum_count": minimum, "count": len(samples),
                        "q25": q25, "q75": q75, "status": status}
    return {"version": VERSION, "fields": fields}


def category(value, reference):
    if value is None:
        return "unknown"
    if reference["status"] != "resolved":
        return "unresolved"
    return "low" if value < reference["q25"] else "high" if value > reference["q75"] else "typical"


def load_sources():
    manifest = read_json(V1_OUTPUT / "sidecar_manifest.json")
    records_path = Path(manifest["records_path"])
    for key in ("records", "eligible", "reference"):
        if digest(manifest[key + "_path"]) != manifest[key + "_sha256"]:
            raise ValueError("Frozen V1 sidecar integrity mismatch")
    baseline_path = ROOT / "experiments/predictor/baseline_manifest.json"
    baseline = read_json(baseline_path)
    base = ROOT / baseline["baseline_output"]
    segments_path = base / "segments_LAST.jsonl"
    frozen = baseline["frozen_baseline_artifact_sha256"]
    if digest(segments_path) != frozen[str(segments_path.relative_to(ROOT))]:
        raise ValueError("Frozen LAST segments changed")
    if digest(base / "features/LAST.npz") != manifest["source_hashes"]["features"]:
        raise ValueError("Frozen LAST features changed")
    records = [json.loads(line) for line in records_path.read_text().splitlines()]
    segments = [json.loads(line) for line in segments_path.read_text().splitlines()]
    index = {(int(row["participant_id"]), int(slot["slot"])): (row, slot)
             for row in segments for slot in row["slots"]}
    if len(records) != 5387 or len(index) != len(records) or sum(row["eligible"] for row in records) != 5364:
        raise ValueError("Frozen selected QA counts changed")
    if Counter(row["split"] for row in segments) != {"train": 107, "dev": 32}:
        raise ValueError("Frozen participant cohort changed")
    for record in records:
        row, slot = index[(record["participant_id"], record["slot"])]
        if (row["split"] != record["split"] or slot["anchor_event_id"] != record["anchor_event_id"]
                or payload_hash(checked_spans(slot["audio_spans"]).tolist()) != record["provenance"]["audio_span_sha256"]
                or slot["audio_spans"] != slot["visual_spans"]):
            raise ValueError("Frozen QA identity or span join differs")
    source_hashes = {str(records_path.resolve()): digest(records_path), str(segments_path.resolve()): digest(segments_path),
                     str(baseline_path.resolve()): digest(baseline_path),
                     str(Path(manifest["eligible_path"]).resolve()): manifest["eligible_sha256"],
                     str((HERE / "protocol.json").resolve()): digest(HERE / "protocol.json")}
    return manifest, records, segments, index, portable_sources(source_hashes)


def _extract_participant(task):
    import importlib.metadata
    import opensmile
    import pandas as pd
    import soundfile as sf

    row, output, spec_hash = task
    output = Path(output)
    pid = int(row["participant_id"])
    path = output / "evidence/participants" / (str(pid) + ".json")
    archive_path = ROOT / "Data/DAIC-WOZ" / (str(pid) + "_P.zip")
    stat = archive_path.stat()
    identity = {"spec_hash": spec_hash, "selected_spans_hash": payload_hash(
        [{"slot": slot["slot"], "spans": slot["audio_spans"], "anchor": slot["anchor_event_id"]} for slot in row["slots"]]),
        "archive_size": stat.st_size, "archive_mtime_ns": stat.st_mtime_ns,
        "runtime": {name: importlib.metadata.version(name) for name in ("opensmile", "soundfile", "numpy", "pandas")}}
    if path.exists():
        prior = read_json(path)
        if prior["identity"] != identity or prior["status"] != "complete":
            raise ValueError("Participant evidence cache differs; do not overwrite")
        return {"path": str(path), "sha256": digest(path), "audio": prior["audio"], "visual": prior["visual"]}
    with zipfile.ZipFile(archive_path) as archive:
        audio_bytes = archive.read(str(pid) + "_AUDIO.wav")
        au_bytes = archive.read(str(pid) + "_CLNF_AUs.txt")
        pose_bytes = archive.read(str(pid) + "_CLNF_pose.txt")
    member_hashes = {name: hashlib.sha256(value).hexdigest() for name, value in
                     (("AUDIO", audio_bytes), ("CLNF_AUs", au_bytes), ("CLNF_pose", pose_bytes))}
    signal, rate = sf.read(io.BytesIO(audio_bytes), dtype="float32")
    if rate != 16000 or signal.ndim != 1 or not np.isfinite(signal).all():
        raise ValueError("Expected finite mono16kHz source waveform")
    tables = {}
    for kind, content, fields in (("au", au_bytes, (*AU_PRESENCE, *AU_INTENSITY)), ("pose", pose_bytes, POSE_FIELDS)):
        selected = {"timestamp", "success", "confidence", *fields}
        table = pd.read_csv(io.BytesIO(content), skipinitialspace=True, usecols=lambda name: name.strip() in selected)
        table.columns = table.columns.str.strip()
        if set(table.columns) != selected:
            raise ValueError("Required visual source field missing")
        tables[kind] = {name: table[name].to_numpy(dtype=float) for name in selected}
        stream_geometry(tables[kind]["timestamp"])
    del audio_bytes, au_bytes, pose_bytes
    smile = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02, feature_level=opensmile.FeatureLevel.Functionals)
    names = list(smile.feature_names)
    if len(names) != 88 or any(source not in names for source, _ in AUDIO_FIELDS.values()):
        raise ValueError("Frozen nine named eGeMAPSv02 functionals unavailable")
    positions = {name: names.index(source) for name, (source, _) in AUDIO_FIELDS.items()}
    audio_rows, visual_rows = [], []
    for slot in row["slots"]:
        spans = checked_spans(slot["audio_spans"])
        origin = float(spans[0, 0])
        key = {"participant_id": pid, "split": row["split"], "slot": slot["slot"],
               "anchor_event_id": slot["anchor_event_id"], "span_hash": payload_hash(spans.tolist())}
        windows = []
        for plan in select_windows(spans):
            left, right = int(math.ceil(plan["start"] * rate)), int(math.ceil(plan["end"] * rate))
            samples = signal[max(0, left):min(len(signal), right)]
            values = {name: None for name in AUDIO_FIELDS}
            coverage = len(samples) / (right - left) if right > left else 0.
            status = "insufficient_samples"
            if len(samples) >= int(.5 * rate):
                try:
                    features = smile.process_signal(samples, rate).to_numpy().reshape(-1)
                    if features.shape != (88,):
                        raise ValueError("Unexpected acoustic feature shape")
                    values = {name: finite(features[index]) for name, index in positions.items()}
                    status = "observed" if all(value is not None for value in values.values()) else "partially_nonfinite"
                except (ValueError, RuntimeError):
                    status = "extraction_failed"
            windows.append({"source_span_index": plan["source_span_index"], "start_s": plan["start"] - origin,
                            "end_s": plan["end"] - origin, "sample_count": len(samples), "coverage": coverage,
                            "status": status, "values": values, "aggregation": "window_functional"})
        audio_rows.append({**key, "windows": windows, "no_window_reason": None if windows else "no_contiguous_span_at_least_0_5_seconds"})
        visual = {"au": visual_summary(tables["au"], spans, "au"), "pose": visual_summary(tables["pose"], spans, "pose")}
        for local_bins in visual.values():
            for local_bin in local_bins:
                for part in local_bin["intersections"]:
                    part["start"] -= origin
                    part["end"] -= origin
        visual_rows.append({**key, **visual})
    result = {"status": "complete", "identity": identity, "member_sha256": member_hashes,
              "audio_feature_names": names, "audio": audio_rows, "visual": visual_rows}
    write_json(path, result)
    return {"path": str(path), "sha256": digest(path), "audio": audio_rows, "visual": visual_rows}


def write_records(path, records):
    path = Path(path)
    private_output(path.parent)
    temp = path.with_name(path.name + "." + str(os.getpid()) + ".writing")
    try:
        with temp.open("w") as stream:
            os.chmod(temp, 0o600)
            for record in records:
                stream.write(canonical(record) + "\n")
        result_hash = digest(temp)
        if path.exists():
            if digest(path) != result_hash:
                raise ValueError("Existing immutable evidence records differ")
            temp.unlink()
        else:
            temp.replace(path)
        return result_hash
    finally:
        if temp.exists():
            temp.unlink()


def extract(output=OUTPUT, workers=2):
    output = private_output(output)
    manifest, records, segments, _, source_hashes = load_sources()
    protocol = read_json(HERE / "protocol.json")
    spec = protocol["evidence_spec"]
    if (spec["audio_temporal"]["window_seconds"] != 2. or spec["audio_temporal"]["hop_seconds"] != 2.
            or spec["audio_temporal"]["minimum_window_seconds"] != .5
            or spec["visual_events"]["presence_AUs"] != list(AU_PRESENCE)
            or spec["visual_events"]["intensity_AUs"] != list(AU_INTENSITY)):
        raise ValueError("Frozen extractor specification differs")
    identity = extractor_identity(source_hashes, spec)
    source_hashes = identity["source_hashes"]
    identity_hash = payload_hash(identity)
    target = output / "evidence/extraction.manifest.json"
    if target.exists():
        old = read_json(target)
        if not compatible_extraction_identity(old["extractor_identity"], identity):
            raise ValueError("Existing extraction identity differs")
        for path, expected in old["artifact_hashes"].items():
            if digest(path) != expected:
                raise ValueError("Evidence extraction artifact changed")
        return old
    tasks = [(row, str(output), identity_hash) for row in segments]
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(_extract_participant, tasks):
            results.append(result)
            print(canonical({"event": "temporal_extraction_progress", "participants_complete": len(results), "total": len(tasks)}), flush=True)
    by_audio = {(row["participant_id"], row["slot"]): row for result in results for row in result["audio"]}
    by_visual = {(row["participant_id"], row["slot"]): row for result in results for row in result["visual"]}
    keys = [(row["participant_id"], row["slot"]) for row in records]
    if set(keys) != set(by_audio) or set(keys) != set(by_visual):
        raise ValueError("Extracted evidence did not preserve the complete frozen QA cohort")
    audio_rows, visual_rows = [by_audio[key] for key in keys], [by_visual[key] for key in keys]
    references = fit_window_reference(audio_rows)
    for row in audio_rows:
        for window in row["windows"]:
            window["window_reference"] = references["fields"]
            window["category"] = {name: category(value, references["fields"][name]) for name, value in window["values"].items()}
    reference_path = output / "evidence/window_reference.json"
    write_json(reference_path, references)
    audio_path, visual_path = output / "evidence/audio_windows.jsonl", output / "evidence/visual_bins.jsonl"
    artifacts = {str(audio_path): write_records(audio_path, audio_rows), str(visual_path): write_records(visual_path, visual_rows),
                 str(reference_path): digest(reference_path), **{result["path"]: result["sha256"] for result in results}}
    report = {"status": "complete", "row_count": len(records), "eligible_count": sum(row["eligible"] for row in records),
              "audio_path": str(audio_path), "visual_path": str(visual_path), "reference_path": str(reference_path),
              "audio_windows": sum(len(row["windows"]) for row in audio_rows),
              "qa_without_audio_windows": sum(not row["windows"] for row in audio_rows),
              "artifact_hashes": artifacts, "source_hashes": source_hashes, "extractor_identity": identity,
              "eligibility_sha256": manifest["eligible_sha256"], "feature_sha256": manifest["source_hashes"]["features"],
              "label_accessed": False, "test_used": False}
    write_json(target, report)
    return report


def number(value):
    """Fixed four significant digits for new provider observations, never legacy."""
    if isinstance(value, (int, np.integer)):
        return int(value)  # Sample/reference counts are exact, never rounded.
    return None if value is None else float(format(float(value), ".4g"))


def packed_quality(values):
    """Lossless repeated-value compression after declared numeric rendering."""
    rendered = [number(value) for value in values]
    counts = Counter(canonical(value) for value in rendered)
    common = max(counts, key=lambda key: (counts[key], key))
    base = json.loads(common)
    return {"default": base, "overrides": [[index, value] for index, value in enumerate(rendered) if value != base]}


def compact_quality(values):
    packed = packed_quality(values)
    return [packed["default"], *packed["overrides"]] if packed["overrides"] else packed["default"]


def audio_state(row, references):
    names = list(AUDIO_FIELDS)
    short = {"low": "L", "typical": "T", "high": "H", "unknown": "?", "unresolved": "U"}
    windows, categories = [], []
    for index, window in enumerate(row["windows"]):
        cats = [category(window["values"][name], references["fields"][name]) for name in names]
        windows.append([window["source_span_index"], number(window["start_s"]), number(window["end_s"] - window["start_s"]),
                        number(window["coverage"]), [number(window["values"][name]) for name in names],
                        "".join(short[item] for item in cats)])
        categories.append(cats)
    description = " ".join(label + ":" + "/".join(cats[index] for cats in categories) + "."
                           for index, label in ((1, "Pitch variation"), (2, "Loudness"))) if windows else "No qualifying window; temporal measurements unknown."
    return {"fields": names, "reference": "Train-window linearQ25/Q75,min20; legacy units; categories from full precision.",
            "q25": [number(references["fields"][name]["q25"]) for name in names],
            "q75": [number(references["fields"][name]["q75"]) for name in names],
            "reference_n": compact_quality([references["fields"][name]["count"] for name in names]),
            "row": "span,relative_start_s,duration_s,coverage,values,categories",
            "categories": "L/T/H=low/typical/high;?=unknown;U=unresolved. n:scalar=all,else[default,[i,value]...].",
            "windows": windows, "description": description,
            "limits": "Up to3 separate2s windows>=0.5s; no gap bridging or pause/word alignment."}


def visual_state(row):
    fields = [*AU_PRESENCE, *AU_INTENSITY, *POSE_FIELDS]
    bins, detected_counts = [], []
    for au, pose in zip(row["au"], row["pose"]):
        if au["intersections"] != pose["intersections"]:
            raise ValueError("AU and pose temporal bins disagree")
        combined = {**au["fields"], **pose["fields"]}
        presence = [number(combined[name]["presence_fraction"]) for name in AU_PRESENCE]
        durations = [number(combined[name]["longest_active_seconds"]) for name in AU_PRESENCE]
        intensities = [number(combined[name]["time_weighted_mean"]) for name in AU_INTENSITY]
        poses = [number(combined[name][metric]) for name in POSE_FIELDS
                 for metric in ("median", "interquartile_range", "median_absolute_angular_velocity")]
        source_spans = [part["source_span_index"] for part in au["intersections"]]
        if source_spans != list(range(source_spans[0], source_spans[-1] + 1)):
            raise ValueError("Temporal-bin source span indices must be contiguous")
        bins.append([[source_spans[0], source_spans[-1]], presence, durations, intensities, poses,
                     compact_quality([combined[name]["coverage"] for name in fields]),
                     compact_quality([combined[name]["valid_frames"] for name in fields]),
                     compact_quality([combined[name]["tracking_confidence"] for name in fields])])
        detected = [name[2:4] for name in AU_PRESENCE if combined[name]["presence_fraction"] is not None and combined[name]["presence_fraction"] > 0]
        detected_counts.append(str(len(detected)))
    return {"presence_AU": [name[2:4] + ":" + AU_NAMES[name[2:4]] for name in AU_PRESENCE],
            "intensity_AU": [name[2:4] + ":" + AU_NAMES[name[2:4]] for name in AU_INTENSITY],
            "row": "inclusive_span_range,presence_fraction,longest_active_s,intensity_mean,pose_median_IQR_speed,coverage,valid_frames,tracking_confidence",
            "legend": "3 equal answer-time bins excluding gaps. Intensity=time-weighted0..5. Pose Rx/Ry/Rz triples:median(rad),IQR(rad),wrapped_speed(rad/s). Quality order:presence,intensity,Rx,Ry,Rz; scalar=all,else[default,[i,value]...]. null=unknown.",
            "bins": bins, "description": "Active AU presence counts by third:" + "/".join(detected_counts) + "; individual observations above.",
            "limits": "Min3frames or3valid differences; no gap/failure bridging. Tracker confidence is not clinical reliability; AUs are actions. Exact intersections retained privately."}


def render_state(profile, legacy, audio=None, visual=None, references=None, slot=None):
    if profile not in PROFILES:
        raise ValueError("Unsupported evidence profile")
    state = copy.deepcopy(legacy["DESC"])
    if profile == "E0":
        return state
    if profile in ("EA", "EAV"):
        if audio is None or references is None:
            raise ValueError("Audio temporal evidence not prepared")
        state["audio"]["temporal"] = audio_state(audio, references)
    if profile in ("EV", "EAV"):
        if visual is None:
            raise ValueError("Visual event evidence not prepared")
        state["visual"]["events"] = visual_state(visual)
    state["alignment"] = {"origin": "first_answer_span_start;seconds",
                          "spans": len(slot["audio_spans"]), "text_tokens": legacy["provenance"]["answer_retained_tokens"],
                          "text_truncated": legacy["provenance"]["answer_content_tokens"] > 510,
                          "audio_visual": "full selected answer spans", "word_alignment": "unavailable"}
    return state


def _tokenizer(manifest):
    from ..serialization_study.sidecar import load_tokenizer
    return load_tokenizer(ROOT / ".tmp/hique_weights/roberta-base", manifest["model_files"])[0]


def render(output=OUTPUT, only_e0=False):
    output = private_output(output)
    manifest, records, _, selected, sources = load_sources()
    tokenizer = _tokenizer(manifest)
    profiles = ("E0",) if only_e0 else PROFILES
    extraction = None
    audio, visual, references = {}, {}, None
    if not only_e0:
        extraction_path = output / "evidence/extraction.manifest.json"
        extraction = read_json(extraction_path)
        if extraction["status"] != "complete" or extraction["feature_sha256"] != manifest["source_hashes"]["features"]:
            raise ValueError("Rich extraction is incomplete or feature binding differs")
        current_identity = extractor_identity(sources, read_json(HERE / "protocol.json")["evidence_spec"])
        if not compatible_extraction_identity(extraction["extractor_identity"], current_identity):
            raise ValueError("Completed extraction is not a verified compatible source/spec/runtime")
        for path, expected in extraction["artifact_hashes"].items():
            if digest(path) != expected:
                raise ValueError("Rich evidence artifact integrity mismatch")
        audio = {(row["participant_id"], row["slot"]): row for row in
                 map(json.loads, Path(extraction["audio_path"]).read_text().splitlines())}
        visual = {(row["participant_id"], row["slot"]): row for row in
                  map(json.loads, Path(extraction["visual_path"]).read_text().splitlines())}
        references = read_json(extraction["reference_path"])
        sources[str(extraction_path.resolve())] = digest(extraction_path)
    sources[EVIDENCE_SOURCE_KEY] = digest(__file__)
    renderer = {"version": RENDER_VERSION, "new_numbers": "four significant digits for new floats; counts exact; complete precision retained in private evidence; legacy numbers untouched",
                "quality_compression": "scalar broadcast or [default,[index,value]...] after common precision rendering",
                "visual_structure": "eight fixed row columns, every AU/pose measurement retained; source span indices losslessly stored as inclusive ranges; AU code+name column headers; exact relative intersections remain in private evidence",
                "technical_amendment": "uniform compaction after preflight overflow, before rich-profile API calls; no clinical outcome or case-dependent feature selection",
                "E0": "canonical legacyDESC byte identical",
                "budgets": {"content_tokens": 4096, "answer_prefix": 510}, "adaptive_feature_or_participant_selection": False}
    amendment_path = output / "evidence/rendering_spec.json"
    if amendment_path.exists() and read_json(amendment_path) != renderer:
        raise ValueError("Fixed rendering specification changed; amend version before any API calls")
    write_json(amendment_path, renderer)
    reports = []
    for profile in profiles:
        materialized, maximum = [], 0
        for legacy in records:
            key = (legacy["participant_id"], legacy["slot"])
            _, slot = selected[key]
            state = render_state(profile, legacy, audio.get(key), visual.get(key), references, slot)
            tokens = len(tokenizer(canonical(state), add_special_tokens=False, truncation=False, verbose=False)["input_ids"])
            if tokens > 4096:
                raise ValueError(profile + " state exceeds4096tokens; freeze a uniformly compact renderer before any calls")
            if profile == "E0" and (canonical(state) != canonical(legacy["DESC"]) or tokens != legacy["state_content_tokens"]["DESC"]):
                raise ValueError("E0 state or tokenizer parity failed")
            maximum = max(maximum, tokens)
            materialized.append({"participant_id": legacy["participant_id"], "split": legacy["split"],
                                 "slot": legacy["slot"], "eligible": legacy["eligible"], "state": state,
                                 "state_content_tokens": tokens})
        target = output / "states" / (profile + ".jsonl")
        records_hash = write_records(target, materialized)
        destination = target.with_suffix(".manifest.json")
        report = {"status": "complete", "profile": profile, "records_path": str(target), "records_sha256": records_hash,
                  "row_count": len(materialized), "eligible_count": sum(row["eligible"] for row in materialized),
                  "max_state_content_tokens": maximum, "source_hashes": sources,
                  "eligibility_sha256": manifest["eligible_sha256"], "feature_sha256": manifest["source_hashes"]["features"],
                  "extractor_identity": extraction["extractor_identity"] if extraction and profile != "E0" else {"source": "frozen_v1_DESC"},
                  "renderer_identity": renderer, "api_calls": 0, "test_used": False}
        if destination.exists():
            saved = read_json(destination)
            for field in ("profile", "records_sha256", "eligibility_sha256", "feature_sha256"):
                if saved[field] != report[field]:
                    raise ValueError("Existing state manifest differs")
            report = saved
        else:
            write_json(destination, report)
        reports.append(report)
        print(canonical({"event": "state_profile_complete", "profile": profile, "rows": len(materialized), "max_tokens": maximum}), flush=True)
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("extract", "render", "render-e0"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if not 1 <= args.workers <= 4:
        parser.error("workers must be1..4")
    if ROOT.resolve() == Path("/home/ubuntu/Desktop/UROP_Depressive_Dectection").resolve():
        raise RuntimeError("Real preparation must be launched from an immutable ORX snapshot")
    if args.action == "extract":
        result = extract(args.output, args.workers)
        print(canonical({"status": result["status"], "rows": result["row_count"], "audio_windows": result["audio_windows"]}))
    else:
        render(args.output, only_e0=args.action == "render-e0")


if __name__ == "__main__":
    main()
