# Saved 4-bit benchmark runs

The primary release contains five completed model conditions on dataset 1.6.0: 36 tracks / 964 turns per model, 4,820 turns total. Thinking was enabled, prefix caching was disabled, and the output limit was 16,384 tokens. Use [the results manifest](../experiments/five-model-int4-results.json) to select the intended conditions and aggregate Gemma 12B's four shards.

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

## Interpretation and preservation

Accuracy requires the expected response envelope, a valid state schema and equality of the complete state. Object-key order and whitespace do not matter. Narration quality is not scored. Sequential errors can propagate; report first-error reliability and failure types alongside pooled accuracy.

Gemma 12B uses official QAT, while the other four conditions use community AWQ checkpoints. This is a comparison of deployed checkpoints rather than an isolated quantization-method experiment. Single sampled runs and three story families limit generalization.

These original records are byte-preserved through `.gitattributes`; never normalize or edit frozen dataset/code snapshots, inputs or outputs. Future analysis should create additional artifacts. Other historical/pilot runs remain local and ignored. Credentials and operational connection files are outside this repository.
