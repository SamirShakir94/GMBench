"""Protocol and recovery tests use a synthetic future story, never a paid API."""

import asyncio
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
from jsonschema import Draft202012Validator

from gmbench.data import Track, actions_hash, append_json, journal, load_dataset, read_json, write_json
from gmbench.parsing import LEGACY_PARSER, RESPONSE_PARSER
from gmbench.runner import create_run, load_run, run_session, token_counts
from gmbench.scoring import grade, latest_turns, rescore, summarize, timing_summary

SCHEMA = {
    "type": "object",
    "properties": {
        "count": {"type": "integer"},
        "flag": {"type": "boolean"},
        "mission_completed": {"type": "boolean"},
    },
    "required": ["count", "flag", "mission_completed"],
    "additionalProperties": False,
}


def state(count):
    return {"count": count, "flag": False, "mission_completed": count > 0}


def answer(count):
    return json.dumps({"narration": "Resolved.", "state": state(count)})


def response(content):
    return httpx.Response(
        200,
        json={
            "id": "test-reply",
            "model": "test-model",
            "choices": [
                {
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
        },
    )


def fixture(root, ids=("A",), turns=3):
    """An arbitrary story family verifies the runner has no current-story assumptions."""
    write_json(root / "prompt.json", {"role": "system", "content": "You are the GM."})
    write_json(root / "schema.json", SCHEMA)
    write_json(root / "initial.json", state(0))
    write_json(
        root / "story.json",
        {
            "format_version": "2.0",
            "story_id": "FUTURE",
            "scenario_version": "1",
            "model_input": {
                "story": "A tiny test world.",
                "rules_and_constraints": "Each action increments count; completion does not end play.",
                "gm_only_information": "A fixed hidden world fact.",
                "state_contract": [],
            },
            "initial_state_file": "initial.json",
            "state_schema_file": "schema.json",
        },
    )
    entries = []
    for tid in ids:
        actions = [{"turn": n, "player_action": f"{tid} action {n}"} for n in range(1, turns + 1)]
        metadata = {
            "format_version": "2.0",
            "story_id": "FUTURE",
            "scenario_version": "1",
            "track_id": tid,
            "track_version": "1",
            "turn_count": turns,
        }
        write_json(root / f"{tid}.json", {**metadata, "turns": actions})
        write_json(
            root / f"{tid}-refs.json",
            {
                **metadata,
                "actions_sha256": actions_hash(actions),
                "diagnostics": {"purpose": "EVALUATOR_ONLY_DO_NOT_SEND"},
                "expected_states": [{"turn": n, "state": state(n)} for n in range(1, turns + 1)],
            },
        )
        entries.append(
            {
                "track_id": tid,
                "track_version": "1",
                "turn_count": turns,
                "track_file": f"{tid}.json",
                "reference_file": f"{tid}-refs.json",
                "actions_sha256": actions_hash(actions),
            }
        )
    write_json(
        root / "manifest.json",
        {
            "benchmark_id": "FutureBenchmark",
            "dataset_version": "1",
            "format_version": "2.0",
            "system_prompt_file": "prompt.json",
            "stories": [
                {
                    "story_id": "FUTURE",
                    "scenario_version": "1",
                    "scenario_file": "story.json",
                    "state_schema_file": "schema.json",
                    "initial_state_file": "initial.json",
                    "tracks": entries,
                }
            ],
        },
    )
    return load_dataset(root / "manifest.json")


def settings(concurrency=2, retries=0):
    return {
        "base_url": "https://model.test/v1",
        "model": "test-model",
        "temperature": 0,
        "max_output_tokens": 256,
        "timeout": 5,
        "retries": retries,
        "concurrency": concurrency,
        "extra_body": {},
        "server_info": None,
        "response_parser": RESPONSE_PARSER,
    }


class ScoringTests(unittest.TestCase):
    def test_story_track_and_pooled_averages_remain_distinct(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = fixture(root)
            data.tracks = []
            for tid, sid, length, score in [("A", "ONE", 1, 1), ("B", "TWO", 3, 0), ("C", "TWO", 3, 0)]:
                data.tracks.append(
                    Track(sid, tid, {}, [{"turn": n} for n in range(1, length + 1)], [], SCHEMA)
                )
                for number in range(1, length + 1):
                    append_json(
                        root / "tracks" / tid / "turns.jsonl",
                        {
                            "turn": number,
                            "score": score,
                            "status": "correct" if score else "state_mismatch",
                            "assistant_message": answer(number),
                        },
                    )
            result = summarize(data, root)
            self.assertAlmostEqual(result["average_story_accuracy"], 0.5)
            self.assertAlmostEqual(result["average_track_accuracy"], 1 / 3)
            self.assertAlmostEqual(result["pooled_turn_accuracy"], 1 / 7)

    def test_strict_output_and_json_types(self):
        validator = Draft202012Validator(SCHEMA)
        expected = state(1)
        valid = '{"state":{"flag":false,"count":1.0,"mission_completed":true},"narration":"ok"}'
        self.assertEqual(grade(valid, expected, validator)["score"], 1)
        invalid = [
            answer(1).replace("false", "0"),
            answer(1).replace("1,", "NaN,"),
            answer(1).replace("1,", "1e999,"),
            '{"narration":"ok","state":{"count":1,"count":1,"flag":false,"mission_completed":true}}',
            json.dumps({"narration": "ok", "state": expected, "extra": 1}),
        ]
        for text in invalid:
            with self.subTest(text=text):
                self.assertEqual(grade(text, expected, validator)["score"], 0)
        result = grade(answer(9), expected, validator)
        self.assertEqual(result["differences"][0]["path"], "/count")
        self.assertEqual(result["score"], 0)

    def test_response_extraction_accepts_wrappers_without_changing_json_values(self):
        validator = Draft202012Validator(SCHEMA)
        value = {"narration": 'Braces {here}, brackets [here], quote " and backslash \\.', "state": state(1)}
        text = json.dumps(value)
        cases = [
            (text, "plain_json"),
            ("```json\n" + text + "\n```", "fenced_json"),
            ("```JSON\n" + text + "\n```", "fenced_json"),
            ("Here is the answer:\n" + text + "\nDone.", "surrounding_text"),
            ("Answer:\n```json\n" + text + "\n```\nDone.", "surrounding_text"),
        ]
        for content, fmt in cases:
            with self.subTest(fmt=fmt):
                result = grade(content, state(1), validator)
                self.assertEqual(result["score"], 1)
                self.assertEqual(result["response_format"], fmt)
                self.assertEqual(result["format_compliant"], fmt == "plain_json")
        self.assertEqual(grade(cases[1][0], state(1), validator, LEGACY_PARSER)["status"], "invalid_json")

    def test_extraction_rejects_ambiguous_broken_or_nested_answers(self):
        text = answer(1)
        invalid = [
            text + text,
            "Example: " + text + " Answer: " + text,
            "```json\n" + text + "\n```\n```json\n" + text + "\n```",
            "[" + text + "]",
            '{"answer":' + text + "}",
            '{"narration":"first","narration":"second","state":' + json.dumps(state(1)) + "}",
            "Prefix " + text[:-1],
            "Prefix {broken: " + text + "}",
            text + "}",
            "Prefix " + text.replace('"count": 1', '"count": NaN'),
            "Prefix " + text.replace('"count": 1', '"count": 1e999'),
            "Prefix " + text.replace('"count": 1', '"count": true'),
        ]
        for content in invalid:
            with self.subTest(content=content):
                self.assertEqual(grade(content, state(1), Draft202012Validator(SCHEMA))["score"], 0)

    def test_turn_latency_statistics(self):
        rows = [{"assistant_message": "", "elapsed_s": i} for i in range(1, 21)]
        rows += [{"assistant_message": None, "elapsed_s": 1000}]
        self.assertEqual(
            timing_summary(rows),
            {"count": 20, "mean_s": 10.5, "median_s": 10.5, "p95_s": 19, "min_s": 1, "max_s": 20},
        )
        self.assertEqual(timing_summary([]), {"count": 0})

    def test_bad_data_is_rejected_before_inference(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fixture(root)
            path = root / "A.json"
            track = read_json(path)
            track["turns"][0]["player_action"] = "Changed action"
            write_json(path, track)
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                load_dataset(root / "manifest.json")


class ExecutionTests(unittest.IsolatedAsyncioTestCase):
    async def test_parser_version_is_preserved_and_wrapped_raw_history_is_unchanged(self):
        for legacy in (False, True):
            with self.subTest(legacy=legacy), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                data, cfg, output = fixture(root, turns=2), settings(), root / "run"
                if legacy:
                    cfg.pop("response_parser")
                create_run(data, cfg, output)
                wrapped = "```json\n" + answer(1) + "\n```"
                calls = 0

                async def handler(request):
                    nonlocal calls
                    calls += 1
                    if calls == 2:
                        self.assertEqual(json.loads(request.content)["messages"][2]["content"], wrapped)
                    return response(wrapped if calls == 1 else answer(2))

                result = await run_session(data, cfg, output, transport=httpx.MockTransport(handler))
                self.assertEqual(result["correct_turns"], 1 if legacy else 2)
                self.assertEqual(
                    [r["score"] for r in rescore(data, output)["A"]], [0, 1] if legacy else [1, 1]
                )
                self.assertEqual([r["score"] for r in rescore(data, output, RESPONSE_PARSER)["A"]], [1, 1])
                with (output / "turn_timings.csv").open(newline="") as handle:
                    timings = list(csv.DictReader(handle))
                self.assertEqual([int(row["turn"]) for row in timings], [1, 2])
                self.assertTrue(all(float(row["elapsed_s"]) >= 0 for row in timings))
                self.assertEqual(result["turn_timing"]["count"], 2)

    async def test_reasoning_is_recorded_separately_and_no_final_answer_is_scored(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data, cfg, output = fixture(root), settings(), root / "run"
            create_run(data, cfg, output)
            calls = 0

            async def handler(request):
                nonlocal calls
                calls += 1
                payload = json.loads(request.content)
                self.assertNotIn("PRIVATE_REASONING", request.content.decode())
                if calls > 1:
                    self.assertEqual(payload["messages"][2]["content"], answer(1))
                if calls == 3:
                    self.assertEqual(payload["messages"][4]["content"], "")
                body = response(answer(calls)).json()
                choice = body["choices"][0]
                field = "reasoning_content" if calls == 3 else "reasoning"
                choice["message"][field] = "PRIVATE_REASONING"
                if calls == 2:
                    choice["message"]["content"] = None
                    choice["finish_reason"] = "length"
                return httpx.Response(200, json=body)

            summary = await run_session(data, cfg, output, transport=httpx.MockTransport(handler))
            self.assertEqual(calls, 3)
            self.assertEqual(summary["status"], "complete")
            self.assertEqual(summary["correct_turns"], 2)
            rows = latest_turns(output / "tracks/A")
            self.assertEqual(rows[2]["status"], "invalid_json")
            self.assertEqual(rows[2]["assistant_message"], "")
            for row in rows.values():
                self.assertEqual(row["reasoning_message"], "PRIVATE_REASONING")
            self.assertNotIn("PRIVATE_REASONING", (output / "tracks/A/conversation.json").read_text())

    async def test_usage_exports_absolute_context_and_preserves_unknown_counts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data, cfg, output = fixture(root), settings(), root / "run"
            create_run(data, cfg, output)
            usage = [
                {
                    "prompt_tokens": 27000,
                    "completion_tokens": 120,
                    "total_tokens": 27120,
                    "completion_tokens_details": {"reasoning_tokens": 75},
                    "prompt_tokens_details": {"cached_tokens": 4000},
                },
                {"prompt_tokens": 28000, "completion_tokens": 10, "total_tokens": 28010},
                None,
            ]
            calls = 0

            async def handler(request):
                nonlocal calls
                body = response(answer(calls + 1)).json()
                body["usage"] = usage[calls]
                calls += 1
                return httpx.Response(200, json=body)

            summary = await run_session(data, cfg, output, transport=httpx.MockTransport(handler))
            with (output / "turn_timings.csv").open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(rows[0]["prompt_tokens"], "27000")
            self.assertEqual(rows[0]["reasoning_tokens"], "75")
            self.assertEqual(rows[0]["non_reasoning_tokens"], "45")
            self.assertEqual(rows[0]["cached_prompt_tokens"], "4000")
            self.assertEqual(rows[1]["reasoning_tokens"], "")
            self.assertEqual(rows[1]["non_reasoning_tokens"], "")
            self.assertEqual(rows[2]["prompt_tokens"], "")
            self.assertEqual(summary["last_session"]["usage"]["completion_tokens"], 130)
            self.assertEqual(summary["last_session"]["usage_reported_turns"]["completion_tokens"], 2)
            self.assertEqual(summary["last_session"]["recorded_turn_events"], 3)
            self.assertEqual(latest_turns(output / "tracks/A")[1]["usage"], usage[0])
            self.assertTrue(all(value is None for value in token_counts(None).values()))

    async def test_missing_usage_does_not_report_zero_throughput(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data, cfg, output = fixture(root), settings(), root / "run"
            create_run(data, cfg, output)
            calls = 0

            async def handler(request):
                nonlocal calls
                calls += 1
                body = response(answer(calls)).json()
                del body["usage"]
                return httpx.Response(200, json=body)

            summary = await run_session(data, cfg, output, transport=httpx.MockTransport(handler))
            self.assertIsNone(summary["last_session"]["usage"]["completion_tokens"])
            self.assertIsNone(summary["last_session"]["output_tokens_per_s"])
            self.assertEqual(summary["last_session"]["usage_reported_turns"]["completion_tokens"], 0)

    async def test_parallel_tracks_sequential_turns_and_no_evaluator_leakage(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = fixture(root, ("A", "B", "C"))
            cfg, output = settings(2), root / "run"
            create_run(data, cfg, output)
            active, peak, seen = 0, 0, {}

            async def handler(request):
                nonlocal active, peak
                payload = json.loads(request.content)
                self.assertNotIn("EVALUATOR_ONLY", request.content.decode())
                self.assertNotIn("expected_states", request.content.decode())
                self.assertNotIn("api_key", request.content.decode())
                messages = payload["messages"]
                first = json.loads(messages[1]["content"])
                self.assertEqual(set(first), {"story_setup", "player_action"})
                self.assertEqual(
                    set(first["story_setup"]),
                    {
                        "story",
                        "rules_and_constraints",
                        "gm_only_information",
                        "state_contract",
                        "state_schema",
                        "initial_state",
                    },
                )
                current = json.loads(messages[-1]["content"])["player_action"]
                tid, _, number = current.split()
                number = int(number)
                self.assertEqual(number, seen.get(tid, 0) + 1)
                self.assertEqual(len(messages), 2 * number)
                if number > 1:
                    self.assertEqual(set(json.loads(messages[-1]["content"])), {"player_action"})
                active += 1
                peak = max(peak, active)
                await asyncio.sleep(0.01)
                active -= 1
                seen[tid] = number
                return response(answer(number))

            summary = await run_session(data, cfg, output, "private-test-key", httpx.MockTransport(handler))
            self.assertEqual(peak, 2)
            self.assertEqual(seen, {"A": 3, "B": 3, "C": 3})
            self.assertEqual(summary["average_story_accuracy"], 1)
            self.assertEqual(summary["authored_turns"], 9)
            self.assertEqual(len(read_json(output / "tracks/A/conversation.json")), 7)
            for path in output.rglob("*"):
                if path.is_file():
                    self.assertNotIn(b"private-test-key", path.read_bytes())

    async def test_malformed_model_output_is_retained_and_not_repaired(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data, cfg, output = fixture(root), settings(), root / "run"
            create_run(data, cfg, output)
            calls = 0

            async def handler(request):
                nonlocal calls
                calls += 1
                payload = json.loads(request.content)
                if calls == 1:
                    return response("This is not JSON.")
                self.assertEqual(payload["messages"][2]["content"], "This is not JSON.")
                return response(answer(calls))

            summary = await run_session(data, cfg, output, transport=httpx.MockTransport(handler))
            self.assertEqual(calls, 3)
            self.assertEqual(summary["correct_turns"], 2)
            self.assertEqual(summary["tracks"][0]["first_incorrect_turn"], 1)
            self.assertEqual(summary["status"], "complete")

    async def test_resume_uses_actual_history_and_frozen_data(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data, cfg, output = fixture(root, turns=2), settings(), root / "run"
            create_run(data, cfg, output)
            calls = 0

            async def failing(request):
                nonlocal calls
                calls += 1
                return (
                    response(answer(99))
                    if calls == 1
                    else httpx.Response(503, text="Temporarily unavailable")
                )

            first = await run_session(data, cfg, output, transport=httpx.MockTransport(failing))
            self.assertEqual(first["status"], "incomplete")
            self.assertEqual(first["responses_received"], 1)
            write_json(root / "initial.json", state(999))
            frozen, _ = load_run(output)
            cfg = {**cfg, "server_info": {"max_model_len": 65536, "prefix_caching": False}}

            async def recovered(request):
                payload = json.loads(request.content)
                original_request = journal(output / "tracks/A/requests.jsonl")[1]["body"]
                self.assertEqual(payload, original_request)
                self.assertEqual(
                    json.loads(payload["messages"][1]["content"])["story_setup"]["initial_state"],
                    state(0),
                )
                self.assertEqual(payload["messages"][2]["content"], answer(99))
                self.assertEqual(
                    json.loads(payload["messages"][-1]["content"])["player_action"],
                    "A action 2",
                )
                return response(answer(2))

            final = await run_session(frozen, cfg, output, transport=httpx.MockTransport(recovered))
            self.assertEqual(final["status"], "complete")
            self.assertEqual(final["correct_turns"], 1)
            self.assertEqual(len(journal(output / "tracks/A/turns.jsonl")), 3)
            starts = [row for row in journal(output / "sessions.jsonl") if row["event"] == "start"]
            self.assertEqual(starts[-1]["server_info"]["max_model_len"], 65536)
            scored = rescore(frozen, output)
            self.assertEqual([row["score"] for row in scored["A"]], [0, 1])

            async def never(request):
                self.fail("Completed tracks must not generate again on resume")

            await run_session(frozen, cfg, output, transport=httpx.MockTransport(never))

    async def test_transient_retry_reuses_request_and_context_errors_stop_track(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data, cfg, output = (
                fixture(root, turns=1),
                settings(retries=1),
                root / "retry",
            )
            create_run(data, cfg, output)
            bodies = []

            async def rate_limited(request):
                bodies.append(request.content)
                return httpx.Response(429, text="Rate limit") if len(bodies) == 1 else response(answer(1))

            with patch("gmbench.runner.asyncio.sleep", new=AsyncMock()):
                result = await run_session(data, cfg, output, transport=httpx.MockTransport(rate_limited))
            self.assertEqual(result["correct_turns"], 1)
            self.assertEqual(bodies[0], bodies[1])
            self.assertEqual(len(journal(output / "tracks/A/responses.jsonl")), 2)
            self.assertEqual(latest_turns(output / "tracks/A")[1]["attempt_count"], 2)

            data, cfg, output = (
                fixture(root, turns=3),
                settings(retries=2),
                root / "context",
            )
            create_run(data, cfg, output)

            async def context_error(request):
                return httpx.Response(400, json={"error": "Maximum context length exceeded"})

            result = await run_session(data, cfg, output, transport=httpx.MockTransport(context_error))
            self.assertEqual(result["authored_turns"], 3)
            self.assertEqual(result["responses_received"], 0)
            self.assertEqual(result["tracks"][0]["status_counts"], {"context_limit": 1, "not_run": 2})
            self.assertEqual(len(journal(output / "tracks/A/responses.jsonl")), 1)


if __name__ == "__main__":
    unittest.main()
