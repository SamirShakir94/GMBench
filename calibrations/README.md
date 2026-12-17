# Qwen3.5 9B throughput calibration

This calibration is separate from the scored benchmark. All raw inputs, outputs, returned token IDs, engine timings, GPU samples and serving metadata are retained in the three rotation directories.

Each quant ran once on each of three RTX3090 cards. All conditions replayed the same 15 saved S1T10 inputs, generating exactly 512 tokens per request (EOS stopping disabled for timing). Thinking and prefix caching were enabled; concurrency was 1, context capacity 65,536 and KV dtype BF16. New outputs were not fed into subsequent replay inputs.

| Format | Decode TPS per GPU | End-to-end TPS per GPU | Relative decode time/token (Q8=1) |
|---|---:|---:|---:|
| Q2_K | 120.04 | 109.64 | 0.608 |
| Q4_K_M | 98.88 | 92.33 | 0.739 |
| Q8_0 | 73.12 | 69.61 | 1.000 |

Decode TPS is total engine-predicted tokens divided by total engine decode seconds across the three cards. End-to-end TPS also includes prefill and HTTP overhead. Relative factors are the geometric mean of within-card time-per-token ratios to Q8. Cache hits and card clocks/power remain in the raw records.

Q4_K_M and Q8_0 are GGUF calibration variants, not the AWQ 4/8 checkpoints used in the main study. Q2_K and Q4_K_M use mixed tensor precisions. Factors apply only to this model, backend, context range and concurrency, not universally to other models, GPU types, batching or energy.

Validation: 135 matched requests and 69,120 generated tokens; all inputs/settings and rendered prompts matched across formats, all outputs had 512 returned token IDs, and all backups passed SHA256 verification. Original benchmark records remain unchanged.
