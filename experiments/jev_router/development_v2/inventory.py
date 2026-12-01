"""Offline readiness inventory: frozen roster, ZIP names, and first header lines.

No waveform, transcript, feature rows, labels, model, or API client are read.
Public output contains aggregate counts and static schema names only. This is
preparation, not feature extraction or validation of the underlying recordings.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[3]
BASELINE = Path("experiments/hique/paper_baseline_2026-10-10.json")
EXPECTED_COHORT = {"train": 107, "dev": 32}
META_COLUMNS = ("frame", "timestamp", "confidence", "success")
AU_INTENSITY = tuple("AU" + value + "_r" for value in
                     ("01", "02", "04", "05", "06", "09", "10", "12", "14", "15", "17", "20", "25", "26"))
AU_PRESENCE = tuple("AU" + value + "_c" for value in ("04", "12", "15", "23", "28", "45"))
HEADER_SCHEMAS = {
    "CLNF_AUs.txt": META_COLUMNS + AU_INTENSITY + AU_PRESENCE,
    "CLNF_features.txt": META_COLUMNS + tuple(f"{axis}{n}" for axis in "xy" for n in range(68)),
    "CLNF_features3D.txt": META_COLUMNS + tuple(f"{axis}{n}" for axis in "XYZ" for n in range(68)),
    "CLNF_pose.txt": META_COLUMNS + ("Tx", "Ty", "Tz", "Rx", "Ry", "Rz"),
    "CLNF_gaze.txt": META_COLUMNS + tuple(f"{axis}_{eye}" for eye in range(2) for axis in "xyz")
        + tuple(f"{axis}_h{eye}" for eye in range(2) for axis in "xyz"),
}
STREAMS = ("AUDIO.wav", *HEADER_SCHEMAS)
MAX_HEADER_BYTES = 16384


class InventoryError(ValueError):
    """Only constant, non-sensitive error codes may cross the CLI boundary."""


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def inside_root(path, root):
    path = Path(path)
    resolved = (root / path).resolve() if not path.is_absolute() else path.resolve()
    if root != resolved and root not in resolved.parents:
        raise InventoryError("contract_path_outside_workspace")
    return resolved


def frozen_roster(root, baseline_json=BASELINE, expected_counts=None):
    """Read cohort IDs from the pre-existing contract, not clinical CSV files."""
    root = Path(root).resolve()
    expected_counts = EXPECTED_COHORT if expected_counts is None else expected_counts
    baseline_path = inside_root(baseline_json, root)
    try:
        baseline = json.loads(baseline_path.read_text())
        if baseline["baseline"] != "V10 LAST" or baseline["status"] != "confirmed_for_paper":
            raise InventoryError("unexpected_baseline_contract")
        prior = inside_root(baseline["baseline_output"], root) / "frozen_config.json"
        references = {inside_root(name, root): value for name, value in
                      baseline["frozen_baseline_artifact_sha256"].items()}
        if prior not in references or digest(prior) != references[prior]:
            raise InventoryError("baseline_config_hash_mismatch")
        config = json.loads(prior.read_text())
        participants = config["participants"]
        if set(participants) != {"train", "dev"} or config.get("test_labels_used") is not False:
            raise InventoryError("unexpected_cohort_scope")
        if {key: len(value) for key, value in participants.items()} != expected_counts:
            raise InventoryError("unexpected_cohort_counts")
        roster = {}
        for split, ids in participants.items():
            for pid in ids:
                if type(pid) is not int or pid <= 0 or pid in roster:
                    raise InventoryError("duplicate_or_invalid_cohort_identifier")
                roster[pid] = split
        source_counts = Counter()
        for name, expected in config["source_hashes"].items():
            path = inside_root(name, root)
            # Clinical CSVs and patient JSONL are intentionally not inspected.
            if path.suffix not in (".py", ".ipynb", ".json"):
                continue
            if digest(path) != expected:
                raise InventoryError("frozen_source_or_metadata_hash_mismatch")
            source_counts[path.suffix] += 1
        return roster, {
            "baseline": "V10 LAST", "metadata_integrity": "passed",
            "baseline_manifest_sha256": digest(baseline_path),
            "frozen_config_sha256": references[prior],
            "checked_source_or_metadata_counts": dict(sorted(source_counts.items())),
            "large_features_checkpoints_and_raw_members_rehashed": False,
            "clinical_labels_or_patient_jsonl_inspected": False,
        }
    except InventoryError:
        raise
    except (KeyError, TypeError, OSError, json.JSONDecodeError) as error:
        raise InventoryError("baseline_contract_unreadable_or_incomplete") from error


def inspect_archive(path, pid):
    """Return counters only. Read at most one first line for each CLNF stream."""
    presence, schemas, issues = Counter(), {}, Counter()
    try:
        with zipfile.ZipFile(path) as archive:
            counts = Counter(archive.namelist())
            raw_video = any(Path(name).suffix.lower() in (".mp4", ".avi", ".mov", ".mkv", ".webm")
                            for name in counts)
            for suffix in STREAMS:
                name = str(pid) + "_" + suffix
                if not counts[name]:
                    issues[(suffix, "missing_member")] += 1
                    continue
                presence[suffix] += 1
                if counts[name] != 1:
                    issues[(suffix, "duplicate_member")] += 1
                    continue
                if suffix == "AUDIO.wav":
                    continue  # Do not open even the WAV header.
                try:
                    with archive.open(name) as stream:
                        header = stream.readline(MAX_HEADER_BYTES + 1)
                    if not header:
                        issues[(suffix, "empty_header")] += 1
                        continue
                    if len(header) > MAX_HEADER_BYTES:
                        issues[(suffix, "oversize_header")] += 1
                        continue
                    text = header.decode("utf-8-sig").strip()
                    fields = tuple(field.strip() for field in next(csv.reader([text])))
                except (UnicodeError, csv.Error, StopIteration):
                    issues[(suffix, "unreadable_header")] += 1
                    continue
                expected = HEADER_SCHEMAS[suffix]
                if len(set(fields)) != len(fields):
                    issues[(suffix, "duplicate_header_column")] += 1
                if set(expected) - set(fields):
                    issues[(suffix, "missing_required_header")] += 1
                if set(fields) - set(expected):
                    issues[(suffix, "unexpected_header")] += 1
                # Hash the header in memory; never expose arbitrary header text.
                schemas[suffix] = hashlib.sha256(json.dumps(fields).encode()).hexdigest()
                if set(fields) == set(expected) and len(fields) == len(expected):
                    presence[suffix + ":valid_header"] += 1
            return presence, schemas, issues, raw_video
    except FileNotFoundError:
        issues[("archive", "missing_archive")] += 1
    except (zipfile.BadZipFile, OSError, RuntimeError, EOFError):
        issues[("archive", "unreadable_archive")] += 1
    return presence, schemas, issues, False


def inventory(root=ROOT, baseline_json=BASELINE, expected_counts=None):
    root = Path(root).resolve()
    roster, contract = frozen_roster(root, baseline_json, expected_counts)
    streams = {name: {"files_present": 0, "by_split": {"train": 0, "dev": 0},
                      "valid_headers": None if name == "AUDIO.wav" else 0}
               for name in STREAMS}
    schemas = {name: set() for name in HEADER_SCHEMAS}
    issues, raw_video, readable = Counter(), 0, 0
    for pid, split in sorted(roster.items()):
        found, observed_schemas, problems, has_video = inspect_archive(
            root / "Data/DAIC-WOZ" / (str(pid) + "_P.zip"), pid)
        readable += int(not any(kind == "archive" for kind, _ in problems))
        raw_video += int(has_video)
        for name in STREAMS:
            streams[name]["files_present"] += found[name]
            streams[name]["by_split"][split] += found[name]
            if name in HEADER_SCHEMAS:
                streams[name]["valid_headers"] += found[name + ":valid_header"]
                if name in observed_schemas:
                    schemas[name].add(observed_schemas[name])
        for (stream, code), count in problems.items():
            issues[(split, stream, code)] += count
    for name, values in schemas.items():
        streams[name]["distinct_header_schemas"] = len(values)
        if len(values) > 1:
            issues[("all", name, "heterogeneous_header_schemas")] += 1
    return {
        "schema_version": 1, "status": "ready_for_feature_design" if not issues else "blocked",
        "mode": "offline_names_and_headers_only", "cohort": dict(Counter(roster.values())),
        "archives_expected": len(roster), "archives_readable": readable,
        "frozen_contract": contract, "streams": streams,
        "au_schema": {"intensity_count": len(AU_INTENSITY), "presence_count": len(AU_PRESENCE),
                      "intensity_fields": list(AU_INTENSITY), "presence_fields": list(AU_PRESENCE),
                      "presence_cannot_be_assumed_for_every_intensity_field": True},
        "raw_video_archives": raw_video,
        "raw_video_captioning_readiness": "not_available" if not raw_video else "requires_separate_audit",
        "issues": [{"split": split, "stream": stream, "code": code, "count": count}
                   for (split, stream, code), count in sorted(issues.items())],
        "limits": ["File/header presence does not establish valid tracking, aligned timestamps, or audio quality.",
                   "No waveform, transcript, feature rows, or clinical labels were inspected.",
                   "No extractor, inference, API call, or experiment was run.",
                   "Header order is recorded as schema diversity; future readers must select by field names."],
    }


def write_private_report(root, destination, report):
    root = Path(root).resolve()
    destination = inside_root(destination, root)
    permitted = (root / "Data/runs/hique_jev_development_v2").resolve()
    if permitted not in destination.parents:
        raise InventoryError("report_output_must_be_private_v2_directory")
    if destination.exists():
        if json.loads(destination.read_text()) != report:
            raise InventoryError("refusing_to_replace_different_inventory_report")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x") as stream:
        destination.chmod(0o600)
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--baseline-json", type=Path, default=BASELINE)
    parser.add_argument("--output", type=Path, help="Optional aggregate JSON under private Data/runs/hique_jev_development_v2")
    args = parser.parse_args()
    try:
        report = inventory(args.root, args.baseline_json)
        if args.output:
            write_private_report(args.root, args.output, report)
    except InventoryError as error:
        print(json.dumps({"status": "blocked", "code": str(error), "mode": "offline_names_and_headers_only"}))
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if report["status"] == "ready_for_feature_design" else 2


if __name__ == "__main__":
    sys.exit(main())
