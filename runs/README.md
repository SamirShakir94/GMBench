# Saved benchmark runs

The primary 4-bit release contains five completed model conditions on dataset 1.6.0: 36 tracks / 964 turns per model, 4,820 turns total. Thinking was enabled, prefix caching was disabled, and the output limit was 16,384 tokens. Use [the results manifest](../experiments/five-model-int4-results.json) to select the intended conditions and aggregate Gemma 12B's four shards. Separate 8-bit and Q2_K collections with prefix caching are documented below.

| Model | Correct turns | Pooled exact-match accuracy | Weight quantization |
|---|---:|---:|---|
| Qwen3.5 2B | 32/964 | 3.32% | AWQ W4A16 |
| Qwen3.5 4B | 279/964 | 28.94% | AWQ W4A16 |
| Qwen3.5 9B | 533/964 | 55.29% | AWQ W4A16 |
| Gemma 4 E4B | 526/964 | 54.56% | AWQ W4A16 |
| Gemma 4 12B | 720/964 | 74.69% | QAT W4A16 |

## Primary folders

- **Qwen3.5 2B**: `qwen35-2b-int4-thinking-recommended`
- **Qwen3.5 4B**: `qwen35-4b-int4-thinking-recommended`
- **Qwen3.5 9B**: `qwen35-9b-int4-thinking-recommended`
- **Gemma 4 E4B**: `gemma4-e4b-int4-thinking-recommended`
- **Gemma 4 12B**: `gemma4-12b-qat-int4-thinking-shard1`, `gemma4-12b-qat-int4-thinking-shard2`, `gemma4-12b-qat-int4-thinking-shard3`, `gemma4-12b-qat-int4-thinking-shard4`

## Records

Each run includes a complete summary, frozen dataset and runner snapshots, settings, sessions, token/timing tables, and per-track records:

- `tracks/<track>/requests.jsonl`: exact system/user/assistant history sent to the model.
- `tracks/<track>/responses.jsonl`: original API response bodies, including exposed reasoning and usage.
- `tracks/<track>/turns.jsonl`: final text, reasoning text, token counts, timing, score, schema errors and state differences.
- `tracks/<track>/conversation.json`: final conversation history, preserving actual replies without inserting reference states.
- `hosting/`: pinned checkpoint, serving configuration, GPU/engine measurements and deployment diagnostics. Pilot files here are separate from formal scored turns.

Gemma E4B exposed no reasoning text on 223 turns; Gemma 12B exposed none on one turn. These are present records with zero reported reasoning tokens. All three Qwen conditions exposed reasoning on every turn. Reasoning is never added to later conversation history.

## Separate caching experiment

`gemma4-12b-qat-int4-thinking-4090-prefix-cache` contains another complete 964-turn Gemma 12B run with prefix caching on, using one RTX 4090 and nine concurrent tracks. It scored 706/964 (73.24%). Its manifest is [here](../experiments/gemma12-4090-prefix-cache-v1.json). Do not pool it with the primary condition. Pilot and formal cache namespaces were isolated. Hardware, caching and concurrency differences limit causal speed comparisons.

## Separate INT8 collection with prefix caching

All five models completed the same 36 tracks / 964 turns with thinking and prefix
caching enabled. These are a separate condition from the primary 4-bit runs.
The [manifest](../experiments/int8-prefix-thinking-v1.json),
[results](../analysis/int8-prefix-thinking-v1-results.json),
[integrity audit](../analysis/int8-prefix-thinking-v1-audit.json), and
[SHA256 inventory](../analysis/int8-prefix-thinking-v1-files.sha256) identify the
locally verified records.

| Model | Correct turns | Accuracy | Run folder |
|---|---:|---:|---|
| Qwen3.5 2B | 54/964 | 5.60% | `qwen35-2b-int8-thinking-prefix-v1` |
| Qwen3.5 4B | 405/964 | 42.01% | `qwen35-4b-int8-thinking-prefix-v1` |
| Qwen3.5 9B | 503/964 | 52.18% | `qwen35-9b-int8-thinking-prefix-v1` |
| Gemma 4 E4B | 599/964 | 62.14% | `gemma4-e4b-int8-thinking-prefix-v1` |
| Gemma 4 12B | 807/964 | 83.71% | `gemma4-12b-awq-int8-thinking-prefix-v1` |

Every request received HTTP 200 without an infrastructure retry. Qwen 2B hit the
16,384-token output limit on 17 turns; those outcomes remain scored. One Qwen 9B
reply ended during thinking without a final answer and is retained as a failure.
All five runs have measured prefix-cache hits. Gemma E4B generated no exposed
reasoning on 390 turns; the other four generated exposed reasoning on every turn.
Checkpoints use pinned AWQ INT8 W8A16 releases. Gemma 12B's primary 4-bit condition
uses QAT, and caching/hosting also differ, so this is not an isolated bit-width
comparison.

## Separate Q2_K collection with prefix caching

All five model conditions are locally finalized against the same frozen 36 tracks /
964 authored turns, thinking enabled, seed 123, 64K context and a 16,384-token output
ceiling. See the [manifest](../experiments/gguf-q2k-prefix-thinking-v1.json),
[results](../analysis/gguf-q2k-prefix-thinking-v1-results.json),
[integrity audit](../analysis/gguf-q2k-prefix-thinking-v1-audit.json), and
[SHA256 inventory](../analysis/gguf-q2k-prefix-thinking-v1-files.sha256).

| Model | Correct / authored turns | Accuracy | Returned replies |
|---|---:|---:|---:|
| Qwen3.5 2B | 0/964 | 0.00% | 964 |
| Qwen3.5 4B | 97/964 | 10.06% | 964 |
| Qwen3.5 9B | 450/964 | 46.68% | 964 |
| Gemma 4 E4B | 57/964 | 5.91% | 964 |
| Gemma 4 12B | 55/964 | 5.71% | 808 |

Q2_K is **mixed precision 2-bit-class GGUF**, not uniform two-bit storage. Pinned
checkpoint revisions, tensor types and effective stored bits per parameter are
in each run's `hosting/gguf-metadata.json`. This stage uses llama.cpp b12977 with
an output-only repetition-penalty compatibility patch. Backend, quantization
method, GPU and batching differ from the 4-bit and 8-bit stages; these are deployed
checkpoint comparisons, not a controlled estimate of bit width alone.

Gemma 12B reached the 64K context limit in 9 tracks.
Following the user's fixed-context failure policy, those requests and all
subsequent authored turns in those tracks count 0. It returned
808 actual replies; 156 turns
count as context failures, including unattempted turns after a terminal failure.
No replies were invented, no history was shortened and those context requests
were not retried. Raw core summaries retain `incomplete` where replies are
missing; `collection_status.json` records `complete_with_context_failures` and
the complete terminal disposition. The accuracy denominator stays 964.

Use **`usage.prompt_tokens`** (or `turns.jsonl.usage.prompt_tokens`) for absolute
context size. Failed context requests retain native `n_prompt_tokens` inside
the HTTP 400 error. The auxiliary `serving_adapter.rendered_prompt_tokens` field
in Gemma 12B was incorrectly 2 because a tokenizer call returned a mapping; it is
not used by the runner or scores. Every actual Gemma input and its canonical
native usage count were independently verified against the frozen HF template
and tokenizer in `hosting/lossless-full-io-audit.json`. Full output IDs decode
exactly, native unparsed messages are preserved, and the installed vLLM Gemma
reasoning parser reproduces the exposed thought/final split. The slot and shared
KV limits enforce capacity independently of that auxiliary telemetry field.

Native `__verbose.truncated=true` with `--no-context-shift` can mean generation
stopped at context capacity; the audit verifies that the full input was retained.
Result fields separate length finishes at the requested 16K output cap from
output clipped by the 64K context boundary.

Native APIs do not provide a reasoning-token usage breakdown. Each run has a
`reasoning_token_audit.csv` derived from original token IDs and explicit thinking
markers, with the span definition in its adjacent README. These are separately
derived counts, not a claim that missing API usage means zero. The reproducible
derivation is [here](../analysis/audit_native_reasoning.py). All raw text, exposed
reasoning and output IDs remain available in the original responses.

Qwen 4B's manifest combines four disjoint checkpoints, preserving every completed
source answer byte-for-byte. Final Gemma 12B combines five disjoint track shards.
Its earlier 337-response native PEG integration was retired in full after the
server discarded malformed output with HTTP 500; it is retained as provenance
and excluded from scores. Native Q8 diagnostic and pilot results are also
excluded. Follow only canonical `run`/`shards` entries in the manifest, and
deduplicate imported sessions by `session_id` when measuring GPU time/cost.

## Interpretation and preservation

Accuracy requires the expected response envelope, a valid state schema and equality of the complete state. Object-key order and whitespace do not matter. Narration quality is not scored. Sequential errors can propagate; report first-error reliability and failure types alongside pooled accuracy.

In the primary 4-bit collection, Gemma 12B uses official QAT while the other four conditions use community AWQ checkpoints. Across these collections, compare deployed checkpoints rather than attributing every difference to quantization alone. Single sampled runs and three story families limit generalization.

These original records are byte-preserved through `.gitattributes`; never normalize or edit frozen dataset/code snapshots, inputs or outputs. Future analysis should create additional artifacts. Other historical/pilot runs remain local and ignored. Credentials and operational connection files are outside this repository.
