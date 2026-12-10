"""Strict JSON, dataset validation, and durable local records."""

import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

from jsonschema import Draft202012Validator


def strict_json(text):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    def number(text):
        value = float(text)
        if not math.isfinite(value):
            raise ValueError("Non-finite JSON number")
        return value

    def constant(text):
        raise ValueError(f"Invalid JSON constant: {text}")

    return json.loads(text, object_pairs_hook=pairs, parse_float=number, parse_constant=constant)


def read_json(path):
    return strict_json(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    temporary.replace(path)


def append_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def journal(path):
    path = Path(path)
    return (
        [strict_json(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    )


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def actions_hash(turns):
    return sha256(
        json.dumps(turns, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )


@dataclass
class Track:
    story_id: str
    track_id: str
    setup: dict
    turns: list
    references: list
    schema: dict


@dataclass
class Dataset:
    manifest: dict
    system: str
    tracks: list
    files: dict


def load_dataset(manifest_path, track_ids=None, story_ids=None):
    """Validate before spending inference time; selection never reaches the model."""
    manifest_path = Path(manifest_path).resolve()
    root = manifest_path.parent
    files = {"manifest.json": manifest_path.read_bytes()}
    manifest = strict_json(files["manifest.json"].decode("utf-8"))
    if manifest["format_version"] != "2.0":
        raise ValueError("Unsupported dataset format; expected 2.0")

    def read(relative):
        path = (root / relative).resolve()
        if Path(relative).is_absolute() or not path.is_relative_to(root):
            raise ValueError(f"Dataset path escapes its root: {relative}")
        if relative not in files:
            files[relative] = path.read_bytes()
        return strict_json(files[relative].decode("utf-8"))

    prompt = read(manifest["system_prompt_file"])
    system = prompt["content"]
    if prompt.get("role") != "system" or not isinstance(system, str) or not system:
        raise ValueError("The shared prompt must contain nonempty system-message text")
    tracks, all_ids, all_stories = [], set(), set()
    for story in manifest["stories"]:
        sid = story["story_id"]
        if sid in all_stories:
            raise ValueError(f"Duplicate story ID: {sid}")
        all_stories.add(sid)
        for entry in story["tracks"]:
            tid = entry["track_id"]
            # IDs are also directory names in the run; keep them unambiguous and safe.
            if (
                not tid
                or any(
                    c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in tid
                )
                or tid in all_ids
            ):
                raise ValueError(f"Unsafe or duplicate track ID: {tid}")
            all_ids.add(tid)
            if (track_ids and tid not in track_ids) or (story_ids and sid not in story_ids):
                continue
            scenario = read(story["scenario_file"])
            schema = read(story["state_schema_file"])
            initial = read(story["initial_state_file"])
            track = read(entry["track_file"])
            reference = read(entry["reference_file"])
            for document in (scenario, track, reference):
                if (
                    document["format_version"] != "2.0"
                    or document["story_id"] != sid
                    or document["scenario_version"] != story["scenario_version"]
                ):
                    raise ValueError(f"Scenario version/ID mismatch: {tid}")
            for document in (track, reference):
                if document["track_id"] != tid or document["track_version"] != entry["track_version"]:
                    raise ValueError(f"Track version/ID mismatch: {tid}")
            if (
                scenario["initial_state_file"] != story["initial_state_file"]
                or scenario["state_schema_file"] != story["state_schema_file"]
            ):
                raise ValueError(f"Conflicting state paths: {tid}")
            turns, expected = track["turns"], reference["expected_states"]
            count = len(turns)
            if (
                count == 0
                or any(document["turn_count"] != count for document in (entry, track, reference))
                or len(expected) != count
            ):
                raise ValueError(f"Turn count mismatch: {tid}")
            if [t["turn"] for t in turns] != list(range(1, count + 1)) or [
                t["turn"] for t in expected
            ] != list(range(1, count + 1)):
                raise ValueError(f"Nonconsecutive turn IDs: {tid}")
            if any(not isinstance(t["player_action"], str) or not t["player_action"] for t in turns):
                raise ValueError(f"Invalid player action: {tid}")
            if (
                actions_hash(turns) != entry["actions_sha256"]
                or actions_hash(turns) != reference["actions_sha256"]
            ):
                raise ValueError(f"Action/reference hash mismatch: {tid}")
            Draft202012Validator.check_schema(schema)
            validator = Draft202012Validator(schema)
            for state in [initial] + [t["state"] for t in expected]:
                validator.validate(state)
            setup = {
                **scenario["model_input"],
                "state_schema": schema,
                "initial_state": initial,
            }
            tracks.append(Track(sid, tid, setup, turns, expected, schema))
    if (set(track_ids or []) - all_ids) or (set(story_ids or []) - all_stories) or not tracks:
        raise ValueError("Unknown selection or no matching tracks")
    return Dataset(manifest, system, tracks, files)
