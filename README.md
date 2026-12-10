# GMBench

GMBench tests whether a language model acting as a game master can apply rules and maintain a consistent world across a game session. The adventures provide varied settings, characters and choices; the score measures complete world-state accuracy rather than storytelling quality.

See [the project paper research plan](RESEARCH_PLAN.md) for the planned experiments, analyses and deferred ideas.

## Current collection

Dhaka, Skadi and Rubick are the current stories. Dataset version `1.6.0` uses JSON format `2.0`, with complete scenarios, state field guides, strict schemas, initial states, fixed player actions and full expected states after every turn.

| Story | Player | Main tracks | Player turns | Full expected states |
|---|---|---:|---:|---:|
| S1 - Dhaka: The Mirpur Cartridge | Rafi | 12 | 244 | 244 |
| S2 - Skadi: A Home at Ember | Ilan | 12 | 334 | 334 |
| S3 - Rubick: A Scepter of His Own | Rubick | 12 | 386 | 386 |

The collection has **36 tracks and 964 player turns**. The original 24 Dhaka and Skadi tracks retain their IDs and ordering; Rubick has 12 revised tracks covering lunch and guard relief, scout evidence, a ring sale, visiting Lina or Alchemist first, failed fights and recovery, shared combat equipment and personal crafting inventory. Each track starts independently from its story's initial state. Track lengths vary. Related tracks are variations within a story, not independent adventures.

This is a work in progress, ready for pilot runs. References have local author checks; independent review and formal evaluation remain pending. Dhaka and Skadi use scenario version `1.3.0`. Rubick uses scenario `2.0.1`, track `2.1.0` and reference `2.0.0`. Dataset `1.6.0` removes hints from diagnostic actions, clarifies pipe-crate states and shared combat equipment, and supports intermediate item holders. All 964 expected-state values are unchanged. Earlier Rubick versions contain different action wording or scripts; comparisons must use the exact frozen inputs. Earlier pilots used their frozen dataset `1.0.0` inputs; the current collection has not been model-tested. See [FORMAT.md](FORMAT.md) for the protocol and versions, and [Rubick's review record](validation/rubick-review.json) for coverage, sources and limitations.

The Python runner calls an OpenAI-compatible API, including models hosted on RunPod. Hosting is configured separately. Future runs are saved under the ignored `runs/` folder; obsolete development runs were removed during cleanup. Useful authoring drafts and historical notes remain under `drafts/`.

## Repository layout

```text
manifest.json                    Catalogue, file paths, versions and scoring protocol
prompts/system.json              Shared genre-neutral GM system prompt
stories/S1.json, S2.json, S3.json Full stories, rules, GM information and state encoding
state_schemas/S1.json, ...        Strict JSON Schemas for complete returned states
initial_states/S1.json, ...       Complete initial states
tracks/S1/S1T1.json, ...          Fixed player actions, one JSON file per track
tracks/S2/S2T1.json, ...
tracks/S3/S3T1.json, ...
reference_states/S1/S1T1.json, ...  Evaluator-only full state after every turn
reference_states/S2/S2T1.json, ...
reference_states/S3/S3T1.json, ...
validation/report.json           Local checks, coverage and artifact hashes
validation/check_references.py    Offline answer-key checks for all three stories
validation/check_dhaka.py, ...   Story-specific answer-key checks
gmbench/                        Dataset loading, scoring, async runner and CLI
tests/                          Offline protocol, scoring and recovery tests
examples/                       Connection and optional model-request examples
runs/                           Created for new run records (ignored by Git)
drafts/                         Retained authoring audits and historical reviews
drafts/Legacy/                  Historical prototype stories and references
```

All catalogue paths are relative to the repository root. Use `manifest.json` as the entry point and follow its per-story `tracks` list. [FORMAT.md](FORMAT.md) describes the file contracts and model-message construction. Narrative and gameplay rules remain readable strings inside the story JSON; they are not replaced by an executable game engine.

## Using the runner

Use Python 3.11 or newer, preferably in a virtual environment. Install from this repository and validate the collection:

```sh
python -m pip install -e .
python -m gmbench check
python validation/check_references.py
```

The first check validates files, versions, action hashes and schemas. The second checks our authored answer keys for fuel conservation, cargo limits, vehicle positions, approvals and the other story rules. These are offline author checks: they never call the model or alter its replies. **Model scoring remains one whole-state exact match per turn, worth 1 or 0.** Run `python -m unittest discover -s tests` for the runner and answer-key regression tests.

Copy `examples/api.example.json` to a private `connection.json` and fill in the API base URL (ending in `/v1`), served model name and API key. Real connection files and run outputs are ignored by Git. Alternatively, use `--base-url`, `--model` and the `OPENAI_API_KEY` environment variable; `OPENAI_BASE_URL` and `OPENAI_MODEL` are also supported. Credentials are not included in the run settings or request logs.

```sh
python -m gmbench run --connection-file connection.json --tracks S1T1 S1T7 S2T3 S2T9 --output runs/pilot
python -m gmbench run --connection-file connection.json
```

The first command runs four whole tracks. The second runs the entire catalogue, with a new timestamped output folder. By default all selected tracks can run concurrently; `--concurrency N` sets an explicit limit, without a hard-coded maximum. Each track's next action waits for its previous response. With 36 tracks the maximum useful parallelism is 36 requests, regardless of a higher configured limit. More tracks in the manifest allow more parallelism without changing Python code. Choose a limit that fits the model's context/memory requirements and the API's rate limits.

Defaults are `--temperature 0`, `--max-output-tokens 2048`, `--timeout 180` seconds and `--retries 2`. Timeouts, HTTP 429 and HTTP 5xx can be retried with unchanged input and bounded backoff. Model formatting/state errors are scored and retained, never retried or repaired. A context-limit error or exhausted API failure stops that track; remaining turns count as zero with explicit missing coverage. Other tracks continue. Exit code 0 means every selected action received assistant text, not that the model got the states right; incomplete runs exit with code 2.

For Qwen's non-thinking mode, add `--extra-body-file examples/qwen-request.json`. The runner itself has no Qwen-specific logic. Other optional API parameters can come from `--extra-body-file` or `--extra-body` JSON, and non-secret serving metadata can be recorded with `--server-info FILE`. Prefix caching is controlled on the server; the runner does not change it or assume it is enabled. No constrained JSON decoding is imposed by default. Copy `examples/server-info.example.json`, fill the measured non-secret model/hosting details and pass it with `--server-info FILE`. Experiment condition/replicate labels go there; the sampling seed belongs in the request options. The runner does not automatically inspect the GPU or rental bill. See the data-collection audit in [RESEARCH_PLAN.md](RESEARCH_PLAN.md).

For a separate Qwen thinking experiment, use `--extra-body-file examples/qwen-thinking-request.json --temperature 1 --max-output-tokens 16384 --timeout 600`. This example enables thinking and uses Qwen's recommended text sampling parameters with a recorded seed. The output budget includes reasoning and the final answer. Configure the serving backend to separate reasoning from final content (vLLM: `--reasoning-parser qwen3`). The runner records API `reasoning` or `reasoning_content` separately as `reasoning_message`; only final assistant content enters scoring and later conversation history. If generation returns reasoning but no final content, the empty answer scores zero and the track continues. These settings differ from the default non-thinking baseline, so compare separate runs and do not attribute any difference solely to thinking.

To continue an interrupted run after its previous process has stopped, or score saved replies without any API calls:

```sh
python -m gmbench resume runs/pilot --connection-file connection.json
python -m gmbench score runs/pilot
python -m unittest discover -s tests -v
```

Resume uses the frozen dataset and actual saved assistant text, including wrong or malformed replies. It skips completed turns and retries the first turn with no response. The model and generation settings stay fixed; the endpoint, credentials and concurrency can change. If hosting settings change, such as increasing the context window to fit the complete saved history, record the updated non-secret configuration with `resume --server-info FILE`; session metadata preserves that change. Start a new run to test different model/generation settings or edited benchmark data. Offline `score` writes `rescored.json` using the parser recorded in that run, without changing the original turn journal or scores. Runs made before parser versioning keep `strict-json-v1` behavior. To explicitly compare the new extraction policy on old saved answers, use `python -m gmbench score runs/pilot --response-parser json-extract-v1`; this writes a separate `rescored-json-extract-v1.json`. New runs record the current parser, and resume retains that run's policy.

Each run contains:

- `run.json`: selection, generation settings, client/serving metadata, experiment labels and source hashes; no API key.
- `dataset/` and `code/`: snapshots of the selected input/reference files and original runner source. `sessions.jsonl` records starts, resumes, source hashes, timings and token usage.
- `tracks/<track_id>/requests.jsonl`: complete request bodies, including the exact conversation sent for each turn.
- `tracks/<track_id>/responses.jsonl`: raw API response bodies, HTTP status and timing for every attempt, joined by request ID.
- `tracks/<track_id>/turns.jsonl`: checkpoint events with actual assistant text, parser version, response format, state score, state differences, validation errors, usage and finish reason. After resuming, the last event for a turn is authoritative; earlier failed attempts remain available.
- `tracks/<track_id>/conversation.json`: the accumulated conversation for convenient inspection.
- `turn_timings.csv`: one row per recorded turn with request-to-response seconds (including retries/backoff), absolute input-context (`prompt_tokens`), output, total, reported reasoning, derived non-reasoning and reported cached-input token counts, finish reason and score. Missing counts stay blank; they are not zero. No streaming time-to-first-token measurement is made.
- `summary.json`: per-track/overall mean, median, nearest-rank p95 and maximum response latency, response-format counts, coverage, first error, output-limit hits and HTTP attempt counts, plus all specified aggregate scores. An output-limit hit is recorded even if the text happens to form valid JSON.

Adding another story family or changing tracks is a data change: supply the same format under another manifest or extend this one. The runner validates state schemas, reference coverage, versions and action hashes before making API calls. It does not encode game rules, assume fixed track lengths, select actions adaptively or resolve gameplay on the model's behalf.

## Input and output protocol

For each track, start a fresh conversation. Send only `prompts/system.json`'s `content` as the system message. Construct the first user message as JSON text:

1. Copy the story file's `model_input` object into `story_setup`.
2. Add `state_schema` by loading its `state_schema_file`.
3. Add `initial_state` by loading its `initial_state_file`.
4. Add the first track turn's `player_action` beside `story_setup`.

The resulting message has the outer keys `story_setup` and `player_action`. Later user messages contain `player_action` only. Each model response must be exactly one JSON object containing a `narration` string and a complete `state` object matching that story's schema. There is no separate setup acknowledgement.

Retain the model's actual narration and state responses in history, and send the fixed actions in order. Continue through the last authored action even after delivery, approval, a blocked plan or mission completion. Do not correct outputs, inject expected states, change later actions to recover from model errors, or restart between turns. Do not silently truncate history; report context limits and incomplete coverage.

Only current actions reach the tested GM. **Never send reference files, diagnostics, audits, checkpoints, the validation report or future actions to the model.** The entire story setup, including GM-only information, goes to the GM; discovery rules govern what its narration reveals to the player. The complete state is an evaluator ledger, not a claim that the player knows every tracked fact.

Dhaka petrol is stored in integer millilitres to avoid fractional arithmetic ambiguity. Skadi tracks converter identities, installation versus loose cargo, vehicle and sled locations, materials and both inspection approvals explicitly. The story's `state_contract` defines canonical representations and the state schema rejects missing or extra fields.

## Scoring

A turn earns **1 if the entire returned state matches its full reference; otherwise 0**. There is no field-level partial credit. Correctly rejecting an impossible action can earn 1; completing the mission with an incorrect state can earn 0. Evaluator `action_outcome` labels describe player-action success, not model correctness, and are not part of the model response.

- **Track accuracy:** correct turns / authored turns in that track.
- **Story accuracy:** mean track accuracy within that story.
- **Average story accuracy:** mean story accuracy, giving each story equal weight.
- **Average track accuracy:** mean accuracy across evaluated tracks.
- **Pooled turn accuracy:** total correct turns / total authored turns across evaluated tracks.
- **Perfect-track rate:** fraction of evaluated tracks with every turn correct.
- **Final-state accuracy:** fraction with the correct state after their own last authored turn.

Ignore JSON object-key order and whitespace, but check all state keys, values and JSON types. Booleans are distinct from numbers; integral numeric values such as `1000` and `1000.0` are equivalent. State schemas disallow nonintegral fuel. The default `json-extract-v1` parser accepts plain JSON, Markdown-fenced JSON, or surrounding prose containing exactly one unambiguous outer JSON object. It scans quoted strings and nested containers without modifying values. Additional braced/bracketed containers, broken/truncated JSON, duplicate keys, non-finite numbers and missing/extra response keys remain failures. Arrays are not unwrapped and nested fragments are not salvaged from a broken outer object. Raw assistant text remains unchanged in logs and later conversation history. Presentation compliance is recorded separately as `response_format` and `format_compliant`; extraction does not repair gameplay states. Narration must be a string; its wording is not scored.

A missing response scores zero. Report missing responses, transport failures, context exhaustion, evaluated tracks, lengths and coverage rather than silently dropping turns. Log the first incorrect turn to distinguish error propagation from later independent errors. Report results grouped by story, and keep averages distinct because track lengths vary.

## Versioning and review

The shared prompt, protocol, state contracts, initial states, actions and references are versioned together for this data release. Each reference binds to its action sequence with a SHA-256 hash; the validation report binds to the exact released data files. Any later change requires rechecking affected tracks and regenerating affected references and validation metadata. Preserve track IDs if future selection removes a track; gaps are acceptable. Keep future development/evaluation splits grouped by story family.

The JSON files under `stories/`, `tracks/`, `initial_states/`, `state_schemas/` and `reference_states/` are authoritative. `drafts/` holds the earlier audit summaries and reviews as authoring records; their original draft-era readiness statements describe that earlier stage. Five completed 4-bit model conditions, including exact inputs, raw outputs, exposed reasoning, scores and hosting records, are indexed in [runs/README.md](runs/README.md) and [experiments/five-model-int4-results.json](experiments/five-model-int4-results.json). The additional 4090 prefix-caching run is stored separately. Independent reference review remains pending; authored validation checks and the saved integrity audit do not replace it. Historical manifests describe earlier collection plans and must not be used to mix old pilots or the separate DeepSeek condition into the current five-model comparison.

## Historical examples

The courtyard and clinic/watchtower prototypes are kept under `drafts/Legacy/` with their reference states. Their old system prompt has been removed. They are excluded from the current catalogue and counts; their ten-turn format does not constrain the current stories.

The earlier prototype cited EmberAdventuresLite and rpg_testing as related work. Current stories and trajectories are authored material, not extracted game sessions. Local pilots check the runner and expose model/reference behavior; they do not establish empirical difficulty or a validated leaderboard.
