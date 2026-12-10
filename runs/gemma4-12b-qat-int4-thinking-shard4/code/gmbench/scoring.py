"""Whole-state scores, useful diagnostics, and story-weighted summaries."""

from collections import Counter, defaultdict
from math import ceil
from statistics import mean, median

from jsonschema import Draft202012Validator

from .data import journal, read_json
from .parsing import LEGACY_PARSER, RESPONSE_PARSER, parse_response


def differences(expected, actual, path=""):
    """JSON-pointer paths; booleans must never compare equal to 0 or 1."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        result = []
        for key in sorted(expected.keys() | actual.keys()):
            child = path + "/" + key.replace("~", "~0").replace("/", "~1")
            if key not in actual:
                result.append({"path": child, "kind": "missing", "expected": expected[key]})
            elif key not in expected:
                result.append({"path": child, "kind": "extra", "actual": actual[key]})
            else:
                result.extend(differences(expected[key], actual[key], child))
        return result
    if isinstance(expected, list) and isinstance(actual, list) and len(expected) == len(actual):
        return [
            d
            for i, (left, right) in enumerate(zip(expected, actual))
            for d in differences(left, right, path + f"/{i}")
        ]

    def numbers(value):
        return isinstance(value, (int, float)) and not isinstance(value, bool)

    same_type = type(expected) is type(actual) or (numbers(expected) and numbers(actual))
    if same_type and expected == actual:
        return []
    return [
        {
            "path": path or "/",
            "kind": "value" if same_type else "type",
            "expected": expected,
            "actual": actual,
        }
    ]


def grade(content, expected, validator, response_parser=RESPONSE_PARSER):
    result = {
        "score": 0,
        "status": "missing_response",
        "differences": [],
        "schema_errors": [],
        "response_parser": response_parser,
        "response_format": "unparsed",
        "format_compliant": False,
    }
    if not isinstance(content, str):
        return result
    try:
        value, response_format = parse_response(content, response_parser)
        result["response_format"] = response_format
    except (ValueError, RecursionError) as error:
        return {**result, "status": "invalid_json", "error": str(error)}
    if (
        not isinstance(value, dict)
        or set(value) != {"narration", "state"}
        or not isinstance(value["narration"], str)
        or not isinstance(value["state"], dict)
    ):
        return {
            **result,
            "status": "invalid_response",
            "error": "Expected exactly narration:string and state:object",
        }
    errors = [
        f"/{'/'.join(map(str, e.absolute_path))}: {e.message}" for e in validator.iter_errors(value["state"])
    ]
    delta = differences(expected, value["state"])
    status = "invalid_state" if errors else "state_mismatch" if delta else "correct"
    return {
        **result,
        "format_compliant": response_format == "plain_json",
        "score": int(status == "correct"),
        "status": status,
        "differences": delta,
        "schema_errors": errors,
    }


def latest_turns(directory):
    return {row["turn"]: row for row in journal(directory / "turns.jsonl")}


def timing_summary(rows):
    values = sorted(
        row["elapsed_s"]
        for row in rows
        if isinstance(row.get("assistant_message"), str) and isinstance(row.get("elapsed_s"), (int, float))
    )
    if not values:
        return {"count": 0}
    return {
        "count": len(values),
        "mean_s": mean(values),
        "median_s": median(values),
        "p95_s": values[ceil(0.95 * len(values)) - 1],
        "min_s": values[0],
        "max_s": values[-1],
    }


def summarize(dataset, run_dir):
    tracks, by_story, all_states = [], defaultdict(list), []
    for track in dataset.tracks:
        rows = latest_turns(run_dir / "tracks" / track.track_id)
        attempts = journal(run_dir / "tracks" / track.track_id / "responses.jsonl")
        states = [rows.get(turn["turn"], {"score": 0, "status": "not_run"}) for turn in track.turns]
        all_states.extend(states)
        count = len(states)
        received = sum(isinstance(row.get("assistant_message"), str) for row in states)
        summary = {
            "story_id": track.story_id,
            "track_id": track.track_id,
            "authored_turns": count,
            "recorded_turns": len(rows),
            "responses_received": received,
            "correct_turns": sum(row["score"] for row in states),
            "missing_responses": count - received,
            "not_run_turns": sum(row["status"] == "not_run" for row in states),
            "output_limit_hits": sum(row.get("finish_reason") == "length" for row in states),
            "http_attempts": len(attempts),
            "failed_http_attempts": sum(row["http_status"] != 200 for row in attempts),
            "first_incorrect_turn": next((i for i, row in enumerate(states, 1) if not row["score"]), None),
            "final_state_correct": bool(states[-1]["score"]),
            "status_counts": dict(Counter(row["status"] for row in states)),
            "complete": received == count,
            "response_formats": dict(Counter(row.get("response_format", "unrecorded") for row in states)),
            "turn_timing": timing_summary(states),
        }
        summary["accuracy"] = summary["correct_turns"] / count
        tracks.append(summary)
        by_story[track.story_id].append(summary["accuracy"])
    story_scores = {sid: sum(values) / len(values) for sid, values in by_story.items()}
    total = sum(track["authored_turns"] for track in tracks)
    return {
        "status": "complete" if all(t["complete"] for t in tracks) else "incomplete",
        "authored_turns": total,
        "responses_received": sum(t["responses_received"] for t in tracks),
        "correct_turns": sum(t["correct_turns"] for t in tracks),
        "average_story_accuracy": sum(story_scores.values()) / len(story_scores),
        "average_track_accuracy": sum(t["accuracy"] for t in tracks) / len(tracks),
        "pooled_turn_accuracy": sum(t["correct_turns"] for t in tracks) / total,
        "perfect_track_rate": sum(t["correct_turns"] == t["authored_turns"] for t in tracks) / len(tracks),
        "final_state_accuracy": sum(t["final_state_correct"] for t in tracks) / len(tracks),
        "story_accuracy": story_scores,
        "tracks": tracks,
        "response_formats": dict(Counter(row.get("response_format", "unrecorded") for row in all_states)),
        "turn_timing": timing_summary(all_states),
    }


def rescore(dataset, run_dir, response_parser=None):
    """Re-evaluate saved content without contacting a model or changing transcripts."""
    if response_parser is None:
        metadata = read_json(run_dir / "run.json")
        response_parser = metadata["settings"].get("response_parser", LEGACY_PARSER)
    result = {}
    for track in dataset.tracks:
        validator = Draft202012Validator(track.schema)
        rows = latest_turns(run_dir / "tracks" / track.track_id)
        result[track.track_id] = [
            {
                "turn": ref["turn"],
                **grade(
                    rows.get(ref["turn"], {}).get("assistant_message"),
                    ref["state"],
                    validator,
                    response_parser,
                ),
            }
            for ref in track.references
        ]
    return result
