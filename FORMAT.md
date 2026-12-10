# GMBench JSON format 2.0

## Loading a track

Read `manifest.json`. Every entry in `stories` names one shared scenario, one state schema, one initial state and an ordered list of tracks. Each track entry names a `track_file` and a `reference_file`. Paths use `/` and are relative to the repository root on Windows and Linux. Files are UTF-8 JSON with no dependencies on local paths, RunPod, model names or API vendors.

Story IDs are `S1`, `S2` and `S3`; each currently has tracks T1 through T12 (for example, `S3T1`). Dataset version is `1.6.0`, JSON format `2.0` and shared prompt `2.1`.

| Story | Scenario | Track | Reference |
|---|---|---|---|
| S1 - Dhaka | 1.3.0 | 1.1.0 | 1.1.0 |
| S2 - Skadi | 1.3.0 | 1.0.0 | 1.1.0 |
| S3 - Rubick | 2.0.1 | 2.1.0 | 2.0.0 |

The format version describes file layout; dataset version identifies the collection; scenario version identifies the story, rules and state encoding; track version identifies player actions; reference version identifies expected states. Require matching IDs, scenario versions, track versions and action hashes before evaluation. Rubick 2.0.0 rewrites the earlier 1.0.0 mechanics and tracks while retaining their IDs. Historical comparisons must use frozen run inputs, not current files with an old track ID.

## Story files

Each `stories/{story_id}.json` contains:

| Key | Meaning |
|---|---|
| `format_version`, `story_id`, `scenario_version` | Format and scenario identity |
| `title`, `player` | Human-readable names |
| `model_input.story` | Complete player-facing narrative |
| `model_input.rules_and_constraints` | Complete player-facing gameplay rules |
| `model_input.gm_only_information` | Fixed hidden world facts and discovery mechanics |
| `model_input.state_contract` | Short field guide explaining location IDs, item holders and state markers |
| `state_schema_file` | Path to the complete-state JSON Schema |
| `initial_state_file` | Path to the complete initial state |

Schemas use JSON Schema Draft 2020-12. Every state object, including nested objects, specifies all required keys and forbids additional properties. Enums fix item, location and installation IDs. Boolean flags are booleans; resource quantities are nonnegative integers with explicit capacities. The initial-state files are bare state objects, without wrappers. No turn counter is included unless the scenario itself requires one.

## Track files

Each `tracks/{story_id}/{track_id}.json` contains identity/version metadata, a `title`, `turn_count` and a `turns` array. Each turn is exactly:

```json
{
  "turn": 1,
  "player_action": "I ask Hasan where to find the replacement cartridge and how to access it."
}
```

Turn numbers start at 1 and are consecutive. `turn_count` equals the array length. **This example is the actual first action of S1T1.** A track file is an evaluator playlist: never send its full `turns` array to the GM.

## Reference files

Each `reference_states/{story_id}/{track_id}.json` contains matching identity/version fields, a `reference_version`, `reference_status`, `independent_review_complete`, `turn_count`, `actions_sha256`, evaluator-only `diagnostics`, and `expected_states`.

Every `expected_states` entry contains `turn`, `action_outcome` and `state`. `state` is the full snapshot after resolving that turn, never a patch. Match entries to actions by turn number. There is exactly one reference per authored turn, including failed actions and turns after mission completion. The first reference is after action 1, not the initial state.

`action_outcome` is `success`, `failure` (the requested action made no tracked change), or `partial` (earlier requested steps changed state before a later step failed). These are evaluator annotations. Neither `action_outcome` nor `diagnostics` is sent to or required from the model. A reference contains no target narration.

`actions_sha256` is the SHA-256 hex digest of the UTF-8 encoding of the track's `turns` array serialized as compact JSON with sorted object keys, no insignificant whitespace, and Unicode characters unescaped. In Python these serialization settings are `ensure_ascii=False, sort_keys=True, separators=(",", ":")`. Array order and action text are preserved exactly. Reference and manifest hashes must agree with the current track before scoring.

## Constructing model messages

For turn 1, load the story's `model_input` into a new `story_setup` object, then add the loaded `state_schema` and `initial_state`. JSON-serialize the outer object with `story_setup` and the current `player_action` as the user message. Send the shared prompt's `content` as the system message, not its metadata wrapper. For turn 2 onward, JSON-serialize only the current `player_action`. The numeric `turn` and all file metadata stay with the evaluator.

Do not pass `$ref` strings or filenames instead of loading the actual schema and state. A later runner must supply the full setup as message text. Keep the model's actual responses in history; never replace them with reference states. Never pre-resolve actions with an external engine. Each track starts a fresh independent conversation with the same shared story initial state.

The requested response is `{ "narration": "...", "state": { ... } }`, with no extra top-level keys. Evaluation policy `json-extract-v1` also accepts Markdown fences or surrounding prose when it contains exactly one unambiguous outer JSON object. It does not repair broken JSON, unwrap arrays, salvage nested objects or choose between multiple containers. Duplicate keys and non-finite numbers remain invalid. Raw replies stay unchanged; format compliance is recorded separately. Parser versions are recorded per run, and old runs retain their original strict policy by default. The ellipses here describe the envelope; use the actual schema to validate `state`. Treat narrative wording as free text. The state, not the action-outcome label or final objective alone, determines exact-match credit.

## State representations

Rubick records physical holders, scout evidence, consumed lunch, companion positions, integer gold and one combat victory. The economy is exactly 100 starting gold + 50 for the unique Ring of Protection - 150 for the Staff of Wizardry. Winning the fixed encounter requires Rubick and Tusk at the workshop with the Ogre Axe, Blade of Alacrity and Staff of Wizardry carried between them. The same shared inventory does not permit assembly: Rubick must personally hold all four components. The fight rules and prices are original scenario terms, not Dota combat-balance or shop-price claims. Run `python validation/check_references.py` for offline checks of all three stories; the checkers are not used during inference or scoring.

Dhaka uses integer millilitres for petrol. `items.cartridge=padded_case` points to the unique case; `items.padded_case` identifies its holder. The gas charge is tracked in the cylinder even before it is connected. Only a connected cylinder in the selected gas mode can power processing. Knowledge flags distinguish discovering facts from acquiring items. `regulator_fitting=babul` records the handover before Babul installs it.

Skadi uses single-owner item locations rather than duplicated inventories. `pipe_sections` is the pair of exactly two pipes. `boxed_landing_field` means the unopened crate; `landing_field` includes pipes available in the opened crate. Loose cargo can be left at the named sites without being installed. `rover_rear`, `rover_rack` and `sled` are containers whose physical locations follow their vehicles. Each converter retains its own ID, condition, location and on/off state. Derived electricity and heating facts are calculated from those fields and are not extra output keys. Both approval flags and completion must persist or invalidate according to the shared rules.

The story's `state_contract` defines all exact encodings. It is model input, alongside the narrative and rules. Resource conservation, item exclusivity, vehicle attachment and approval dependencies are semantic constraints in those rules; structural schema validity alone is not sufficient for a correct state.

The shared prompt handles general GM behaviour and response format. Story rules cover travel, work and objectives; GM notes cover private facts and interactions; state contracts define exact encodings. Historical editing reviews are archived under `drafts/reviews/` and are not loaded by the runner.

## Validation and limits

`validation/report.json` records local author checks and SHA-256 hashes of the exact data, prompt and documentation files. Hashes are computed over file bytes, including UTF-8 encoding and line endings. Do not interpret a report as applying to edited files whose hashes no longer match. Reference hashes cover actions separately, while the report also binds to rules, schemas and initial states.

The original Dhaka and Skadi traces were constructed from their rules and checked against 578 per-turn audits, 24 final audits, schemas and semantic invariants. Rubick 2.0.0 supplies 386 full snapshots with schema, transition, gold conservation, evidence, lunch, combat and companion-inventory checks recorded in `validation/rubick-review.json`. These are local author checks; independent oracle review and formal model comparisons remain pending. The Python runner and local pilot records are described in README.md; hosting/deployment is separate from the dataset format.

The maintained offline checkers validate necessary physical and resource constraints in the authored traces; they are not complete game engines or independent proof of the answer keys. Regression tests include intentionally incorrect states and valid intermediate handovers/unloading. Dataset `1.6.0` preserves all 964 expected states while tightening wording and schemas. Model message construction, parsing and exact-match scoring are unchanged.

## Run records

The runner snapshots the selected data files and their hashes at the start of each run. Dataset snapshots retain the full catalogue but only copy the files needed by the recorded `track_ids`; they are not full repository copies. Resume and offline rescoring load that frozen selection and reject modified snapshot files.

Every attempted turn has a complete request in its track's `requests.jsonl`, and every API attempt has a raw response/error in `responses.jsonl`, joined by `request_id`. Only model input is transmitted; evaluator references remain local. Turn checkpoints contain the original user and assistant text, exact-state score, JSON-pointer differences, schema errors, token usage and finish reason. There is no JSON repair or gold-state substitution. A bad model reply remains in subsequent history.

An exhausted transport/API failure produces a zero-scored event with no assistant text and stops further requests for that track. Unattempted turns remain in the denominator and are reported as `not_run`. On resume the first missing response is requested again using the same fixed action/history; completed turns are never regenerated. Multiple events for a retried turn remain in the journal, and the last event is used for the final score. A truncated/corrupt journal is rejected rather than silently discarded.

Each track starts its own conversation. Concurrency only interleaves independent tracks; no two turns within one track are issued simultaneously. The maximum useful concurrency is the number of selected tracks, bounded by the operator's optional limit and the serving infrastructure. Generation options, endpoint, source hashes, timings and usage are recorded so runs can be inspected as the benchmark develops. API credentials are passed in headers and excluded from these records.


Runner `0.3.0` adds absolute prompt/input, total, cached-input and derived non-reasoning token columns to the CSV without changing model input or scores. Full provider usage stays in the turn journal. A missing breakdown is unknown, not zero. Session usage totals sum only reported values and include `usage_reported_turns` and `recorded_turn_events` so incomplete usage coverage is visible. Reported-output throughput uses those reported counts and session wall time; it is not a measurement of the GPU's intrinsic decoding speed.

Serving metadata is supplied through `--server-info` and snapshotted per session. The example template is a collection checklist, not automatic host instrumentation. Exact model revisions, quantization, engine/cache/context settings, hardware and hourly rate must be filled from the actual deployment. GPU telemetry and final billed duration require separate host-side measurements stored beside the run. See RESEARCH_PLAN.md for coverage and limits.
