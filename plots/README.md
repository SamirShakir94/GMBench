# Research figures

Open **index.html** for the full-size gallery or **overview.png** for a contact sheet. Each numbered figure is also available as PNG, vector PDF and SVG. Source scripts and plotting dependencies live separately in `../plot_scripts/`.

Figure exports omit bottom footnotes for presentation use. Explanations remain below and in `data/*_notes.txt` for speaker-note reference; axis labels and legends remain on the figures.

1. **01_accuracy_8bit** — exact-state turn accuracy at 8-bit.
2. **02_accuracy_by_quantization** — accuracy across 2/4/8-bit.
3. **03_correct_prefix** — mean consecutive correct turns from track start.
4. **04_qwen4b_accuracy_vs_context** — the Qwen3.5 4B panel alone, introducing the context analysis with the same data, bins, colors and axes as the five-model figure.
5. **05_accuracy_vs_context** — five accuracy panels, one per model, versus measured occupied input tokens. Larger points represent more turns; there is no separate row of count graphs.
6. **06_output_tokens** — average output, split into observable thinking and other output/control tokens.
7. **07_accuracy_vs_work** — accuracy versus estimated model work, using effective active parameters × mean total output tokens × calibrated relative time/token multiplier. One panel, with logarithmic horizontal scale and units of trillion weighted parameter-tokens per turn.

**07a_model_work_by_quantization** is an additional grouped bar chart of estimated model work, in trillion weighted parameter-tokens per turn. It uses the same formula as the scatter plot and precedes it in the slide deck. Reproduce it with `plot_scripts/model_work_bars.py`.

Failure-type analysis is deferred.

## Reading these figures

- Accuracy is pooled over **964 authored turns per condition**, across 36 tracks and three stories. It is not an average of story percentages. Exact state match is scored after the existing tolerant JSON extraction. Context failures and remaining unattempted turns contribute failures.
- There is one sampled rollout per track and condition. Turns within a track depend on previous outputs. No independent-turn confidence intervals or repeated-trial reliability claims are implied.
- Correct prefix length is averaged over all 36 tracks. An error on turn one contributes zero; perfect tracks contribute their full observed length. This is not an uncensored estimate of time to failure.
- The context figure includes only **14,304 returned responses** with actual `usage.prompt_tokens`, including cached input. It excludes 156 missing responses from Gemma 12B Q2_K context failures. It never uses the known-invalid auxiliary adapter token-count field. Bins are left-closed/right-open; 1k means 1,024 tokens. Empty bins are absent, not zero accuracy; hollow points flag fewer than 20 samples. Marker area is `18 + 0.14 × sample count` in square points, with a small baseline for visibility. Raw counts and accuracy are in `data/context_bins.csv`.
- Context-length trends are descriptive. Tokenizers, story/turn difficulty, accumulated errors and previous output lengths vary. They cannot isolate a causal effect of context length.
- Thinking counts prefer audited token-ID spans where available, otherwise explicit API-reported reasoning counts. Counting conventions differ across backends and malformed outputs; the split is approximate. Other output includes final text, control tokens and unclassified output. All generated tokens count toward totals, including output-capped failures.
- Token/work averages use **returned responses**: 964 per condition except Gemma 12B Q2_K, which has 808. Missing outputs are not invented as zero-token generations. Accuracy still uses 964 in every case.
- Work uses rounded effective parameter sizes: 12B, 9B, 4.5B for E4B, 4B and 2B. It omits input processing, attention and serving overhead; it is not measured FLOPs, energy, money or wall time.
- The model-work multiplier uses **0.607889 / 0.738610 / 1.000000**, calibrated only on Qwen 9B GGUF, three RTX 3090s, concurrency one, input lengths 3,758–11,345. Transferring these coefficients to other models, longer contexts and the main AWQ 4/8-bit runs is an exploratory assumption. The presentation uses this one defined proxy consistently; unweighted intermediate values remain in the data for auditing.
- Main 2-bit runs use GGUF Q2_K / llama.cpp; 4/8-bit use AWQ / vLLM. Prefix caching was off for primary 4-bit and on for 2/8-bit. These are observed model/serving conditions, not a fully isolated bit-width intervention.

`data/model_summary.csv` supplies model-level values; `data/context_turns.csv` contains minimal per-returned-turn scoring and usage data; `data/provenance.json` records input artifact hashes. Canonical manifests, rather than directory wildcards, exclude retired partial runs, pilots and the separate caching experiment.
