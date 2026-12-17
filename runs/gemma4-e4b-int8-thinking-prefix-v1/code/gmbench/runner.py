"""Async API calls; parallel tracks, strictly sequential turns, durable checkpoints."""

import asyncio
import csv
import json
import logging
import shutil
import subprocess
import sys
import time
import uuid
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from jsonschema import Draft202012Validator

from . import __version__
from .data import (
    append_json,
    journal,
    load_dataset,
    read_json,
    sha256,
    strict_json,
    write_json,
)
from .parsing import LEGACY_PARSER, PARSERS
from .scoring import grade, latest_turns, summarize

logger = logging.getLogger(__name__)


def now():
    return datetime.now(UTC).isoformat()


def token_counts(usage):
    """Expose reported counts without treating an unavailable breakdown as zero."""
    usage = usage or {}
    values = {key: usage.get(key) for key in ("prompt_tokens", "completion_tokens", "total_tokens")}
    values["reasoning_tokens"] = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
    values["cached_prompt_tokens"] = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    values = {key: value if type(value) is int and value >= 0 else None for key, value in values.items()}
    completion, reasoning = values["completion_tokens"], values["reasoning_tokens"]
    values["non_reasoning_tokens"] = (
        completion - reasoning
        if completion is not None and reasoning is not None and reasoning <= completion
        else None
    )
    return values


def runner_hashes():
    return {p.name: sha256(p.read_bytes()) for p in Path(__file__).parent.glob("*.py")}


def create_run(dataset, settings, output):
    """A run owns its data snapshot; future edits cannot silently change its answers."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    for relative, content in dataset.files.items():
        path = output / "dataset" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    for path in Path(__file__).parent.glob("*.py"):
        target = output / "code" / "gmbench" / path.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    revision = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=False)
    metadata = {
        "created_at": now(),
        "runner_version": __version__,
        "runner_files": runner_hashes(),
        "client_runtime": {
            "python": sys.version.split()[0],
            "httpx": version("httpx"),
            "jsonschema": version("jsonschema"),
        },
        "git_commit": revision.stdout.strip() if revision.returncode == 0 else None,
        "git_dirty": bool(dirty.stdout.strip()) if dirty.returncode == 0 else None,
        "benchmark_id": dataset.manifest["benchmark_id"],
        "dataset_version": dataset.manifest["dataset_version"],
        "track_ids": [t.track_id for t in dataset.tracks],
        "settings": settings,
        "dataset_files": {p: sha256(content) for p, content in dataset.files.items()},
    }
    write_json(output / "run.json", metadata)
    return metadata


def load_run(output):
    output = Path(output)
    metadata = read_json(output / "run.json")
    for relative, digest in metadata["dataset_files"].items():
        if sha256((output / "dataset" / relative).read_bytes()) != digest:
            raise ValueError(f"Run snapshot was modified: {relative}")
    return load_dataset(output / "dataset" / "manifest.json", metadata["track_ids"]), metadata


def validate_endpoint(base):
    url = urlsplit(base)
    if (
        url.scheme not in ("http", "https")
        or not url.netloc
        or url.username
        or url.password
        or url.query
        or url.fragment
    ):
        raise ValueError("Use an HTTP(S) API base URL without embedded credentials or query parameters")


class API:
    def __init__(self, client, settings, session_id):
        self.client, self.settings, self.session_id = client, settings, session_id

    async def complete(self, directory, turn, messages):
        cfg = self.settings
        payload = {
            "model": cfg["model"],
            "messages": messages,
            "temperature": cfg["temperature"],
            "max_tokens": cfg["max_output_tokens"],
            "stream": False,
            **cfg["extra_body"],
        }
        request_id, start = uuid.uuid4().hex, time.perf_counter()
        append_json(
            directory / "requests.jsonl",
            {
                "request_id": request_id,
                "session_id": self.session_id,
                "turn": turn,
                "timestamp": now(),
                "endpoint": cfg["base_url"],
                "body": payload,
            },
        )
        error, status = None, "transport_error"
        for attempt in range(1, cfg["retries"] + 2):
            attempt_start = time.perf_counter()
            response, retryable = None, True
            try:
                response = await self.client.post(
                    cfg["base_url"].rstrip("/") + "/chat/completions", json=payload
                )
                retryable = response.status_code == 429 or response.status_code >= 500
                error = None if response.status_code == 200 else f"HTTP {response.status_code}"
                status = "rate_limited" if response.status_code == 429 else "api_error"
                if response.status_code == 400 and any(
                    word in response.text.lower()
                    for word in (
                        "maximum context",
                        "context length",
                        "context_length_exceeded",
                        "max_model_len",
                    )
                ):
                    status = "context_limit"
            except httpx.TransportError as exc:
                error, status = str(exc), "transport_error"
            append_json(
                directory / "responses.jsonl",
                {
                    "request_id": request_id,
                    "session_id": self.session_id,
                    "turn": turn,
                    "attempt": attempt,
                    "timestamp": now(),
                    "http_status": response.status_code if response is not None else None,
                    "elapsed_s": time.perf_counter() - attempt_start,
                    "raw_body": response.text if response is not None else None,
                    "error": error,
                },
            )
            if error is None:
                try:
                    body = strict_json(response.text)
                    choice = body["choices"][0]
                    message = choice["message"]
                    content = message["content"]
                    reasoning = message.get("reasoning") or message.get("reasoning_content")
                    # A model can spend its entire budget thinking without a final answer.
                    # This is a scored empty answer, not a broken API or a reason to retry.
                    if content is None and isinstance(reasoning, str) and reasoning:
                        content = ""
                    if not isinstance(content, str):
                        raise TypeError("API response did not contain assistant text")
                    return {
                        "request_id": request_id,
                        "assistant_message": content,
                        "reasoning_message": reasoning if isinstance(reasoning, str) else None,
                        "usage": body.get("usage") if isinstance(body.get("usage"), dict) else None,
                        "finish_reason": choice.get("finish_reason"),
                        "model_response_id": body.get("id"),
                        "model": body.get("model"),
                        "system_fingerprint": body.get("system_fingerprint"),
                        "attempt_count": attempt,
                        "elapsed_s": time.perf_counter() - start,
                    }
                except (ValueError, KeyError, IndexError, TypeError) as exc:
                    error, status, retryable = str(exc), "invalid_api_response", False
            if not retryable or attempt > cfg["retries"]:
                break
            # Retrying infrastructure failures never changes the player action or history.
            delay = min(2 ** (attempt - 1), 30)
            if response is not None:
                try:
                    delay = min(max(delay, float(response.headers.get("retry-after", 0))), 30)
                except ValueError:
                    pass
            await asyncio.sleep(delay)
        return {
            "request_id": request_id,
            "assistant_message": None,
            "status": status,
            "error": error,
            "usage": None,
            "finish_reason": None,
            "attempt_count": attempt,
            "elapsed_s": time.perf_counter() - start,
        }


async def run_track(track, system, api, directory):
    directory.mkdir(parents=True, exist_ok=True)
    rows, messages = latest_turns(directory), [{"role": "system", "content": system}]
    completed = sorted(n for n, row in rows.items() if isinstance(row.get("assistant_message"), str))
    if completed != list(range(1, len(completed) + 1)):
        raise ValueError(f"Nonconsecutive checkpoint: {track.track_id}")
    validator = Draft202012Validator(track.schema)
    for turn, reference in zip(track.turns, track.references):
        number = turn["turn"]
        user = {"player_action": turn["player_action"]}
        if number == 1:
            user = {"story_setup": track.setup, **user}
        content = json.dumps(user, ensure_ascii=False, separators=(",", ":"))
        if number in completed:
            row = rows[number]
            if strict_json(row["user_message"]) != user:
                raise ValueError(f"Checkpoint does not match the frozen input: {track.track_id}/{number}")
            messages.extend(
                [
                    {"role": "user", "content": row["user_message"]},
                    {"role": "assistant", "content": row["assistant_message"]},
                ]
            )
            continue
        messages.append({"role": "user", "content": content})
        reply = await api.complete(directory, number, messages)
        scored = grade(
            reply["assistant_message"],
            reference["state"],
            validator,
            api.settings.get("response_parser", LEGACY_PARSER),
        )
        row = {
            "session_id": api.session_id,
            "turn": number,
            "timestamp": now(),
            "user_message": content,
            **scored,
            **reply,
        }
        append_json(directory / "turns.jsonl", row)
        if reply["assistant_message"] is not None:
            messages.append({"role": "assistant", "content": reply["assistant_message"]})
        write_json(directory / "conversation.json", messages)
        if reply["assistant_message"] is None:
            break
    rows = latest_turns(directory)
    print(
        f"{track.track_id}: {sum(row['score'] for row in rows.values())}/{len(track.turns)} correct; "
        f"{sum(isinstance(row.get('assistant_message'), str) for row in rows.values())} responses",
        flush=True,
    )


async def run_session(dataset, settings, output, api_key="", transport=None):
    validate_endpoint(settings["base_url"])
    if settings.get("response_parser", LEGACY_PARSER) not in PARSERS:
        raise ValueError("Unsupported response parser")
    reserved = {"model", "messages", "stream", "temperature", "max_tokens"}
    if reserved & settings["extra_body"].keys():
        raise ValueError("extra_body cannot override model, messages, stream, temperature or max_tokens")
    output, session_id, start = Path(output), uuid.uuid4().hex, time.perf_counter()
    concurrency = min(settings["concurrency"], len(dataset.tracks))
    if concurrency < 1:
        raise ValueError("Concurrency must be positive")
    append_json(
        output / "sessions.jsonl",
        {
            "event": "start",
            "session_id": session_id,
            "timestamp": now(),
            "effective_concurrency": concurrency,
            "endpoint": settings["base_url"],
            "runner_files": runner_hashes(),
            "server_info": settings.get("server_info"),
        },
    )
    semaphore = asyncio.Semaphore(concurrency)
    errors = []
    headers = {"Authorization": "Bearer " + api_key} if api_key else {}
    print(
        f"Run: {output}\nTracks: {len(dataset.tracks)}; maximum simultaneous requests: {concurrency}",
        flush=True,
    )
    try:
        async with httpx.AsyncClient(
            headers=headers,
            timeout=settings["timeout"],
            transport=transport,
            limits=httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency),
        ) as client:
            api = API(client, settings, session_id)

            async def worker(track):
                async with semaphore:
                    try:
                        await run_track(
                            track,
                            dataset.system,
                            api,
                            output / "tracks" / track.track_id,
                        )
                    except Exception as exc:
                        logger.exception("Runner failed on track %s", track.track_id)
                        errors.append(
                            {
                                "track_id": track.track_id,
                                "error": f"{type(exc).__name__}: {exc}",
                            }
                        )

            await asyncio.gather(*(worker(track) for track in dataset.tracks))
    finally:
        elapsed = time.perf_counter() - start
        rows = [
            row
            for track in dataset.tracks
            for row in journal(output / "tracks" / track.track_id / "turns.jsonl")
            if row["session_id"] == session_id
        ]
        counts = [token_counts(row.get("usage")) for row in rows]
        usage, reported = {}, {}
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            available = [row[key] for row in counts if row[key] is not None]
            usage[key] = sum(available) if available else None
            reported[key] = len(available)
        session = {
            "event": "end",
            "session_id": session_id,
            "timestamp": now(),
            "elapsed_s": elapsed,
            "usage": usage,
            "usage_reported_turns": reported,
            "recorded_turn_events": len(rows),
            "output_tokens_per_s": (
                usage["completion_tokens"] / elapsed if usage["completion_tokens"] is not None else None
            ),
            "runner_errors": errors,
        }
        append_json(output / "sessions.jsonl", session)
        summary = {**summarize(dataset, output), "last_session": session}
        write_json(output / "summary.json", summary)
        with (output / "turn_timings.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "story_id",
                    "track_id",
                    "turn",
                    "elapsed_s",
                    "completion_tokens",
                    "reasoning_tokens",
                    "finish_reason",
                    "status",
                    "score",
                    "prompt_tokens",
                    "total_tokens",
                    "non_reasoning_tokens",
                    "cached_prompt_tokens",
                ]
            )
            for track in dataset.tracks:
                for number, row in sorted(latest_turns(output / "tracks" / track.track_id).items()):
                    counts = token_counts(row.get("usage"))
                    writer.writerow(
                        [
                            track.story_id,
                            track.track_id,
                            number,
                            row.get("elapsed_s"),
                            counts["completion_tokens"],
                            counts["reasoning_tokens"],
                            row.get("finish_reason"),
                            row["status"],
                            row["score"],
                            counts["prompt_tokens"],
                            counts["total_tokens"],
                            counts["non_reasoning_tokens"],
                            counts["cached_prompt_tokens"],
                        ]
                    )
    return summary
