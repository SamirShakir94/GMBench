# GMBench project paper research plan

Updated 2026-12-10.

The planned paper combines an authored game-state benchmark, comparisons across models, failure analysis and two focused experiments on one model. The current five-model comparison is complete: Qwen3.5 2B, 4B and 9B, Gemma 4 E4B and Gemma 4 12B, with 36 tracks / 964 turns per model, 4,820 turns total. Frozen inputs, evaluator code and complete records are indexed in `experiments/five-model-int4-results.json` and `runs/README.md`. DeepSeek is retained locally as a separate compatibility condition; earlier generic-sampling runs remain separate baselines. A complete 4090 prefix-caching experiment is also saved separately. The focused quantization and thinking experiments still require additional collection.

## Agreed scope

| Area | Plan |
|---|---|
| Stories | Dhaka, Skadi and Rubick are authored. Rubick adds gradual discovery, scout evidence, conjunctive gift conditions, a sale-and-purchase economy, alternate visit orders, a fixed equipment-dependent fight and component assembly. Review the three stories before freezing the collection. |
| Reference validation | Review expected states, resolve ambiguities and check state contracts before freezing the collection. Run the maintained offline answer-key checks for all three stories before evaluation. These checks do not change exact-match scoring or constitute independent review. |
| Main model comparison | Qwen3.5 2B, 4B and 9B; Gemma 4 E4B and 12B. Evaluate with thinking enabled and 4-bit weights on the same frozen 36 tracks / 964 turns. The current selection and pinned checkpoints are in `experiments/five-model-int4-results.json`; earlier collection protocols remain unchanged as historical records. |
| Quantization experiment | Compare 4-bit and 8-bit on one model, likely Qwen3.5-9B. Keep thinking and other generation settings fixed. |
| Thinking experiment | Compare thinking enabled and disabled on that same model. Keep quantization and other settings fixed. |

The two focused experiments can share a baseline: 9B 4-bit with thinking enabled, compared with 9B 8-bit with thinking enabled and 9B 4-bit with thinking disabled. These three configurations answer the two comparisons without requiring every combination for every model. Use the same client concurrency that both quantizations can support, and record serving differences.

## Analyses to include

| Analysis | Measures and questions |
|---|---|
| State accuracy | Lead with pooled whole-state exact-match turn accuracy by model: correct turns divided by all 964 authored turns. Keep per-story, per-track and story-weighted results as supporting breakdowns and sensitivity checks, rather than the main presentation. Final-state accuracy and perfect-track rate are additional summaries. Keep weighting and denominators explicit. |
| Formatting and schema compliance | Separate JSON syntax/extraction failures, response-envelope failures, state-schema violations and valid-but-incorrect states. Report output-limit hits and missing responses. |
| Accuracy conditional on valid output | Report state accuracy among structurally valid answers alongside overall accuracy and coverage, so format failures remain visible. |
| Gameplay error categories | Classify observable differences in resource arithmetic, inventory and ownership, locations, prerequisites, equipment configuration, approvals and mission status. Distinguish observed differences from inferred causes. |
| First-error reliability | Measure consecutive correct turns before the first error, distinct from turn accuracy. A first mistake on turn 4 means 3 correct turns before failure. Plot error-free survival across turn positions; tracks that finish without an error are right-censored at their final turn. Do not drop perfect tracks or invent a failure after completion. Report observed correct-prefix lengths with track lengths; a simple mean first-error index among failed tracks alone is misleading. |
| Error progression and recovery | After the first error, measure persistence and propagation of differences, recovery to the complete expected state, and recovery sustained across subsequent turns. Preserve the model's actual history. Report how many failed tracks have subsequent turns available to observe recovery. |
| Conversation length | Examine accuracy, input-token growth and response latency across turn positions. Action difficulty, track length and story differences can confound apparent context effects. |
| Reasoning usage | Reasoning tokens per turn, total generated tokens, reasoning share, budget exhaustion and association with correctness. Longer reasoning does not by itself demonstrate better reasoning. |
| Token efficiency | Total generated tokens per correct turn, input-token costs and non-reasoning output estimated as completion tokens minus reasoning tokens when the API reports both. Report model-quality measures alongside efficiency. |
| Runtime and throughput | Per-turn mean, median, p95 and maximum latency, total elapsed time, aggregate output tokens per second and generation lengths. Distinguish request latency from amortized parallel runtime. |
| Memory and practical cost | Record model-loading memory and serving/cache settings. Distinguish reserved VRAM from minimum required memory; estimate monetary costs using the actual recorded rental rate and elapsed time. |

These analyses can use the completed primary collection without additional inference. The runner saves exact requests, raw API responses, final assistant text, separate reasoning, state differences, parser and model metadata, token usage and per-turn timings. Reasoning-token availability depends on the serving backend; input-token totals include repeated conversation history.

## Preferred analysis and plot structure

Lead with model-level performance and conversational reliability. The three story families provide scenarios for this benchmark; they do not establish broad coverage of story types. Keep story and track breakdowns available to check whether one family or a few tracks dominate a result, but do not organize the headline findings around explaining each story's accuracy.

The current shortlist is six main figures:

| Figure | Proposed plot and interpretation |
|---|---|
| 1. Accuracy by model | Bar or dot plot of pooled exact-match turn accuracy across the common 964 turns. State explicitly that the complete structured state must match; narration quality is not scored. |
| 2. Reliability before the first error | Error-free survival curves: the fraction of tracks still entirely correct through each turn. Handle different track lengths through right-censoring and show the number of tracks still under observation. Summarize correct-prefix lengths alongside the curves if useful. This is a reliability measure, not a second definition of accuracy. |
| 3. Failure types | Stacked model-level bars separating correct answers, valid-but-incorrect states, state-schema violations, response-envelope failures and JSON syntax/extraction failures. Keep categories mutually exclusive. Mark output-limit hits separately because they can overlap these outcomes; show infrastructure/missing-response failures separately if present. |
| 4. Accuracy versus context size | Bin absolute API-reported input/prompt tokens and plot accuracy by model, with observation counts and visible coverage. Context length is associated with turn position, action difficulty, story and prior model outputs; do not interpret the plot as a causal context-window experiment. Avoid comparisons in token ranges where other models have no observations. |
| 5. Token efficiency | Compare total generated tokens per correct turn, with reasoning/output-token distributions as supporting panels where useful. Include tokens spent on failed turns in the numerator; zero-correct conditions have undefined efficiency rather than zero cost. Use audited DeepSeek reasoning counts and retain reported/missing-count distinctions. |
| 6. Latency versus accuracy | Show observed quality versus median per-turn latency, with p95 latency or distributions as supporting detail. Label GPU, concurrency and serving settings. Request latency, aggregate throughput and full-run elapsed time answer different questions; heterogeneous hardware prevents an architecture-only speed comparison. |

Two particularly useful companion analyses are recovery after the first failure (including sustained recovery) and accuracy conditional on structurally valid output. Show conditional accuracy beside overall accuracy and valid-output coverage so it cannot hide formatting failures. Structurally valid means the response envelope and state schema both pass, not merely that some JSON can be parsed.

Supporting/appendix figure ideas are a model-by-track accuracy heatmap grouped by story and a model-by-gameplay-error-category heatmap. Keep per-story summaries as supporting checks. Sampled VRAM, serving throughput and practical cost can accompany the deployment discussion; reserved cache memory is not minimum required VRAM, and inference time alone is not the full rental bill.

Start analysis with model accuracy, the failure breakdown and the track heatmap to inspect the results before interpreting reasoning or context associations. Turns within a conversation are dependent, and related tracks share a story family; do not treat 4,820 turns as independent trials or present this single collection as repeated-run reliability evidence. If uncertainty intervals are used, explain the resampling unit and the limited three-family coverage.

## Deferred experiments

- **Schema-constrained generation versus free generation: on hold.** Keep the idea for later, but do not include it in the current experiment schedule. Both conditions would use the same expected-state comparison; generation constraints would never include reference answers.
- **Repeated fresh runs of identical tracks: deferred until the end if time and budget permit.** Use recorded, distinct seeds and fixed conditions if this is pursued. Decide the repeat count before the main reliability evaluation. Five repeats was discussed as a possible starting point, not a committed requirement.

## Evaluation decisions to settle

- Freeze response extraction and envelope handling before the main comparison. The current parser accepts plain JSON, fences and surrounding prose around one unambiguous object. Accepting a bare state object is a proposed extension, not implemented behavior.
- Fix model revisions, quantization checkpoints, thinking settings, sampling parameters, output budgets, context limits and caching policy. Record necessary model-specific serving choices.
- Keep formatting compliance distinct from world-state accuracy. The historical 9B pilot illustrated why a zero aggregate score needs an error-type breakdown. Its raw logs have been retired, so future paper examples must be drawn from new preserved runs.
- Treat turns in the same conversation as dependent and related tracks as belonging to a story family. More repeated runs measure reliability on the same scenarios; they do not add story diversity.
- Reserve narration quality and narration/state consistency for manual discussion or future evaluation. The current deterministic score checks structured state correctness.

## Suggested work order

1. Review all three authored stories and their expected states; resolve any peer-review findings before freezing.
2. Finalize and freeze the input, parser and scoring policies.
3. Run a fresh small pilot on the frozen collection to validate error categories and reporting tools.
4. Run the main model comparison on the frozen benchmark.
5. Run the quantization and thinking comparisons on the selected single model.
6. Produce accuracy, failure-progression, token-efficiency and timing analyses.
7. Revisit repeated trials and schema-constrained generation only if resources remain.

Obsolete development runs and frozen old prompt copies were removed on 2026-12-09. Small historical observations remain in `drafts/pilot-observations.txt`; they are not reproducible paper results. New runs will be written under the Git-ignored `runs/` directory and must remain traceable to their frozen inputs, model revisions, generation settings and evaluator code.


## Data-collection audit

The current logs support the planned state-consistency analyses. GPU memory and monetary cost still need host-side measurements; they cannot be reconstructed from an LLM response. Analysis scripts and paper figures remain separate work from recording the underlying data.

| Research question | Recorded source | Collection requirement or limit |
|---|---|---|
| Track/story accuracy and valid-output accuracy | Per-turn exact-match scores, status, schema errors, summaries and frozen references | Preserve every turn, including failures and unattempted turns; do not report only completed successes. |
| Error categories | JSON-pointer differences, actual replies and full expected states | Define field/category mappings before paper analysis. A difference does not by itself prove the model's internal cause. |
| First error, persistence and recovery | Ordered turn journals and actual model history | Use the last event per turn; earlier infrastructure failures remain in the journal. |
| Performance as context fills | Provider `prompt_tokens` per turn, also exported in the CSV | This is the absolute input count, including setup and retained history. `total_tokens` also includes the new output and is not the input-context count. Verify backend usage reporting in the pilot. |
| Thinking and token efficiency | Raw usage, separate reasoning text when returned, reasoning/output/total counts and CSV | Derive non-reasoning output only when both counts are reported. Missing thinking counts do not mean no thinking; text length is not a substitute for tokens. |
| Latency and throughput | Per-attempt times, per-turn elapsed time, timestamps, session wall time, retries and token totals | Turn time includes retries/backoff. Token totals cover reported responses; session coverage fields expose missing usage. Non-streaming calls do not record time to first token. |
| Main model comparison | Frozen dataset/code, generation options, served model name and `server_info` | Record the checkpoint and tokenizer revisions, quantization, serving version/command and chat-template identity. A served alias alone does not identify the weights. |
| 4-bit versus 8-bit | Separate run folders plus the same model revision, prompt, sampling, thinking and concurrency | Record actual quantization checkpoints and serving differences. The runner does not verify the server's quantization itself. |
| Thinking on versus off | Explicit request options and recorded model/serving metadata | Verify what each backend actually enables. Do not infer the mode solely from absent reasoning text. |
| Repeated-track reliability, if later enabled | Separate run folders, recorded request seeds and experiment replicate labels | Repeating each track needs fresh conversations and different preselected seeds. This experiment remains deferred. |
| Loaded and peak VRAM | Deployment metadata plus timestamped GPU measurements saved beside the run | Not sampled automatically. Record loaded-engine usage and peak under load, GPU capacity, concurrency and context settings. Engine occupancy can include reserved KV cache; it is not minimum weight memory. |
| Practical cost | Actual hourly rate plus total billed duration and storage charges | Record provisioning/model-loading/swap/idle time as well as inference. Benchmark session duration alone is not the pod bill. |

Before each paper condition:

Future RunPod pods must have persistent storage, or the user must be asked before using an ephemeral-only pod.

1. Fill a copy of `examples/server-info.example.json` with actual non-secret deployment values; pass it using `--server-info FILE`. Keep unknown values null rather than guessing. Record study/condition/replicate labels and the model/quantization/thinking identity.
2. Record the seed and all sampling options in the API request configuration. Record the server's context limit, prefix-cache setting, maximum sequence count and launch command separately from client concurrency.
3. Check a short request for input/output token usage and, for a thinking model, the reasoning breakdown. Inspect the full input and output and confirm that the endpoint serves the intended model.
4. Capture timestamped GPU memory samples on the serving host during the run. Save the samples and a final `hosting-metrics.json` beside the run, with measurement source, UTC interval, loaded/peak memory, actual hourly rate, billed seconds and relevant storage costs. Include the run-folder name and session ID to join records. This file is an external measurement, not an invented runner statistic.
5. Keep the complete new run directory through paper analysis. Do not delete or overwrite formal runs during future cleanups. Freeze the same benchmark and scoring policy for every model/condition.

Schema-constrained generation and repeated trials remain deferred as agreed. Narration quality, secret-information leaks and narrative/state agreement remain unscored and require manual review or a future evaluation method.

## Main-collection compatibility notes

A separate full-benchmark timing experiment on one RTX 4090 uses prefix caching, the same frozen Gemma 4 12B checkpoint, BF16 KV cache, and nine concurrent tracks. Its manifest is `experiments/gemma12-4090-prefix-cache-v1.json`; its results live in `runs/gemma4-12b-qat-int4-thinking-4090-prefix-cache/`, outside the primary model comparison. Record cached prompt tokens and engine cache-hit counters alongside normal token usage and latency. Pilot and formal requests have separate cache-key salts, so pilot validation cannot warm the formal run. Full-benchmark wall time excludes environment setup, model loading and pilots. Hardware-adjusted comparisons against the uncached heterogeneous four-GPU condition are exploratory estimates, not an isolated causal measurement of prefix caching.

An additional Gemma 4 12B condition is recorded in `experiments/gemma12-thinking-int4-v1.json`. It uses Google's official QAT W4A16 compressed-tensors checkpoint with thinking enabled and the published Gemma sampling preset. Four independent GPU servers split the same 36 tracks / 964 turns into disjoint complete-track shards. Small real-input pilots, including sequential turns and a nine-request concurrency check, are saved separately from formal results. Pilot correctness is not a launch criterion: serving, reasoning separation, token reporting and normal termination are checked; model format and state errors remain scored failures. The earlier E4B condition used community AWQ, so this comparison does not isolate parameter count from quantization method. Keep per-shard hardware metadata for timing analysis.

The primary collection uses `experiments/main-thinking-int4-v2.json`. Version 1 records the earlier generic-sampling baselines. Input files and evaluator code are frozen in every run; deployment records accompany the raw requests and responses. Local run folders are mirrored periodically while collection is active, so an incomplete folder is a checkpoint, not a final result.

An additional Nemotron Nano 9B v2 thinking/4-bit condition was prepared under `experiments/nemotron-thinking-int4-v1.json`. It keeps the shared system/user message format and evaluator unchanged. Four independent GPU servers receive disjoint sets of nine complete tracks (242, 241, 241 and 240 turns), covering all 36 tracks / 964 turns once. Preserve each shard's hosting metadata when aggregating results; multi-GPU collection wall time is not a single-GPU speed measurement. The original DeepSeek run and the five-model primary manifest remain intact. Full collection is currently held after three real first-turn preflights (one per story) all exhausted 16,384 tokens: two stayed in repetitive reasoning, and one produced repetitive invalid JSON. Basic API probes passed. The tokenizer vocabulary and effective chat template match the official model; this does not establish whether quantization or model behavior causes the loops. Saved diagnostics are separate from formal results; no formal Nemotron benchmark turns have started.

The generic preset caused all 36 first turns of the 2B pilot to exhaust the 16,384-token budget. Three matched checks using Qwen's published text-thinking preset terminated after 4,369, 7,085 and 8,160 tokens. The primary protocol was amended before the corrected full runs: all Qwen sizes use temperature 1.0, top-p 0.95, top-k 20 and presence penalty 1.5; Gemma uses temperature 1.0, top-p 0.95 and top-k 64. The selected DeepSeek preset remains temperature 0.6 and top-p 0.95, so its existing complete run is reused. This is a documented protocol amendment prompted by termination behavior, not selection by state accuracy. Preserve the generic-sampling records separately and do not merge conditions when ranking models.

The request option files are `examples/qwen35-thinking-extra.json` and `examples/gemma4-thinking-extra.json`; use `--temperature 1.0 --max-output-tokens 16384` with these profiles. The main comparison uses model-specific published sampling presets, rather than one common temperature. It cannot isolate architecture from training, quantization or decoding differences. The three Qwen sizes share the same corrected sampling settings.

- DeepSeek's serving tokenizer needed a compatibility override to retain the official ByteLevel tokenizer. The original `tokenizer.json` is unchanged; the tokenizer class declaration selects the generic backend. Exact official token IDs and text roundtripping were checked. Failed tokenizer preflights are retained outside the formal run folders.
- vLLM 0.32 reports zero reasoning tokens for DeepSeek when `<think>` is already in the rendered prompt. Use `reasoning_token_audit.csv`, generated by `analysis/audit_reasoning_tokens.py` from original output token IDs and the rendered prompt. It preserves the API-reported count beside the audited count. Original usage, turn journals and scores remain unchanged. Join by the request ID used in the scored turn.
- GPU hosts are heterogeneous: two RTX 3090s and one RTX PRO 4500 Blackwell. Report hardware, sequence concurrency and serving arguments with timing results. Timestamped GPU and engine samples are collected by the external controller; reserved cache memory is not a minimum-VRAM requirement.
